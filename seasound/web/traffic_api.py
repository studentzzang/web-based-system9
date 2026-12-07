"""AIS map endpoints and file-backed Traffic snapshots."""

import math
from functools import lru_cache
from pathlib import Path

import yaml
from flask import Blueprint, abort, current_app, jsonify, request
from werkzeug.exceptions import HTTPException

from data_io.ais import load_ais, parse_utc
from data_io.ais_config import file_sha256, resolve_ais_path
from logging_utils.map_runs import list_runs, read_run, save_run


traffic_bp = Blueprint("traffic_data", __name__, url_prefix="/api/traffic")


@traffic_bp.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@lru_cache(maxsize=4)
def _settings(path: str, modified_ns: int):
    del modified_ns
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("Traffic YAML 설정 형식이 올바르지 않습니다.")
    return loaded


def _source():
    config_path = Path(current_app.config.get(
        "TRAFFIC_CONFIG", Path(__file__).resolve().parents[1] / "configs" / "traffic.yaml"))
    settings = _settings(str(config_path), config_path.stat().st_mtime_ns)
    source = resolve_ais_path(current_app.config["AIS_CSV"], settings.get("ais_csv"))
    return source, settings


def _runs_root():
    return current_app.config["SIMULATOR_RUNS_ROOT"]


def store():
    try:
        source, _settings_value = _source()
        return load_ais(source)
    except (OSError, ValueError) as error:
        abort(503, description=f"AIS 데이터를 읽을 수 없습니다: {error}")


@traffic_bp.get("/meta")
def metadata():
    return jsonify(store().metadata())


@traffic_bp.get("/positions")
def positions():
    data = store()
    at_text = request.args.get("at", data.start_utc)
    try:
        at = parse_utc(at_text)
        label = request.args.get("class", "").strip()
        vessels = data.positions_at(at, label)
    except ValueError as error:
        abort(400, description=str(error))
    return jsonify(at_utc=at.isoformat(timespec="seconds").replace("+00:00", "Z"),
                   count=len(vessels), vessels=vessels)


@traffic_bp.get("/track/<mmsi>")
def track(mmsi):
    if len(mmsi) != 9 or not mmsi.isdigit():
        abort(400, description="MMSI는 9자리 숫자여야 합니다.")
    try:
        result = store().vessel_track(mmsi)
    except KeyError:
        abort(404, description="해당 선박의 항적이 없습니다.")
    return jsonify(result)


def _map_number(value, low, high):
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError("지도 위치 또는 확대 수준이 올바르지 않습니다.")
    return number


@traffic_bp.get("/runs")
def runs():
    return jsonify(runs=list_runs(_runs_root(), "traffic"))


@traffic_bp.post("/runs")
def save_snapshot():
    body = request.get_json(silent=True) or {}
    data = store()
    try:
        at = parse_utc(body["at"])
        label = str(body.get("class", "")).strip()
        vessels = data.positions_at(at, label)
        mmsi = str(body.get("selected_mmsi", "")).strip()
        if mmsi and (len(mmsi) != 9 or not mmsi.isdigit() or mmsi not in data.tracks):
            raise ValueError("선택 선박이 올바르지 않습니다.")
        center = body["center"]
        view = {"lat": _map_number(center["lat"], -90, 90),
                "lon": _map_number(center["lon"], -180, 180),
                "zoom": _map_number(body["zoom"], 1, 18)}
        speed = int(body.get("playback_speed", 4))
        if speed not in (1, 4, 12):
            raise ValueError("재생 속도가 올바르지 않습니다.")
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        abort(400, description=str(error))
    source, settings = _source()
    config = {"module": "traffic", "ais_csv": str(source),
              "ais_sha256": file_sha256(source), "at_utc": at.isoformat().replace("+00:00", "Z"),
              "class_filter": label, "selected_mmsi": mmsi, "map": view,
              "playback_speed": speed, "traffic_settings": settings}
    result = {"at_utc": config["at_utc"], "count": len(vessels),
              "vessels": vessels,
              "selected_track": data.vessel_track(mmsi) if mmsi else None}
    run_id = save_run(_runs_root(), "traffic", config, result)
    return jsonify(id=run_id), 201


@traffic_bp.get("/runs/<run_id>")
def saved_snapshot(run_id):
    try:
        run = read_run(_runs_root(), "traffic", run_id)
    except (OSError, ValueError, yaml.YAMLError) as error:
        abort(404, description=str(error))
    source = Path(run["config"]["ais_csv"])
    run["source_matches"] = source.is_file() and file_sha256(source) == run["config"]["ais_sha256"]
    return jsonify(run)
