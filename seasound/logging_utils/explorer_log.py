"""Save one experiment folder and completion event per Explorer analysis request."""
import csv
import json
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache, wraps
from pathlib import Path, PureWindowsPath

import soundfile as sf
import yaml
from flask import current_app, g, request

from logging_utils.logger import JsonlLogger

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "runs/explorer"


@lru_cache(maxsize=4)
def _catalog_ids(path, stamp, size):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {Path(row["path"]).as_posix(): row["recording_id"] for row in csv.DictReader(stream)
                if row.get("recording_id") and row.get("path")}


def _identity():
    raw = request.args.get("path", "").strip().replace(chr(92), "/")
    path = Path(raw)
    if not raw or (path.is_absolute() or PureWindowsPath(raw).root) or ":" in raw or ".." in path.parts or path.suffix.lower() != ".wav":
        return None, None, None
    name = path.as_posix()
    manifest = current_app.config.get("RECORDINGS_CSV")
    if manifest and Path(manifest).is_file():
        source = Path(manifest)
        try:
            stat = source.stat()
            rid = _catalog_ids(source, stat.st_mtime_ns, stat.st_size).get(name)
        except (OSError, UnicodeError, csv.Error):
            rid = None
        if rid:
            return name, rid, "catalog"
    return name, path.with_suffix("").as_posix(), "path"


def save_analysis(root, run_id, response, **fields):
    """Publish a complete folder only after the settings, log and result exist."""
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=root) as temp:
        directory = Path(temp)
        log_path = directory / "analysis.jsonl"
        JsonlLogger(log_path).log("analysis_finished", schema_version=1, run_id=run_id, **fields)
        # The JSONL serializer already normalizes NumPy and Path values.
        record = json.loads(log_path.read_text("utf8"))
        settings = {key: record[key] for key in ("run_id", "request_id", "recording_id", "path",
                    "kind", "scope", "methods", "parameters")}
        settings["request"] = request.args.to_dict(flat=False)
        for key, config_key in (("wav_root", "AUDIO_ROOT"), ("catalog_csv", "RECORDINGS_CSV")):
            value = current_app.config.get(config_key)
            settings[key] = str(value) if value is not None else None
        (directory / "settings.yaml").write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), "utf8")
        if response is not None and response.is_json:
            (directory / "result.json").write_bytes(response.get_data())
        else:
            (directory / "result.json").write_text(json.dumps({
                "status": record["status"], "http_status": record["http_status"], "error": record["error"]
            }, ensure_ascii=False) + "\n", "utf8")
        os.replace(directory, root / run_id)


def logged(kind, method):
    def decorate(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            request_id = uuid.uuid4().hex
            run_id = f"analysis-{stamp}-{request_id[:8]}"
            g.analysis_params = {}
            g.analysis_methods = [method] if method else []
            g.analysis_result = {}
            g.analysis_stage = "request"
            status = 500
            error = None
            response = None
            try:
                response = current_app.make_response(view(*args, **kwargs))
                status = response.status_code
                if status >= 400:
                    error = dict(stage=g.analysis_stage, type="request_error",
                                 message=(response.get_json(silent=True) or {}).get("error"))
                return response
            except Exception as exc:
                status = (404 if isinstance(exc, FileNotFoundError) else
                          422 if isinstance(exc, sf.LibsndfileError) else
                          400 if isinstance(exc, ValueError) else 500)
                error = dict(stage=g.analysis_stage, type=type(exc).__name__, message=str(exc))
                raise
            finally:
                try:
                    path, rid, origin = _identity()
                    result = g.analysis_result
                    estimate = next(iter(result.get("shafts", [])), {})
                    rpm = estimate.get("rpm", result.get("shaft_rpm"))
                    state = "not_evaluated"
                    if error and g.analysis_stage == "demon":
                        state = "error"
                    elif result.get("background"):
                        state = "not_applicable"
                    elif "tonals" in result:
                        state = "estimated" if rpm is not None else "not_estimated"
                    demon = dict(status=state, method=result.get("shaft_method") if rpm is not None else None,
                                 modulation_hz=result.get("modulation_hz"), shaft_hz=estimate.get("hz", result.get("shaft_hz")),
                                 rpm=rpm, assumption=estimate.get("assumption") or result.get("note"),
                                 reason=None if rpm is not None else result.get("note", state),
                                 reference=result.get("rpm_reference"))
                    root = Path(current_app.config.get("EXPLORER_LOG_ROOT", DEFAULT_ROOT))
                    save_analysis(root, run_id, response, request_id=request_id,
                            recording_id=rid, id_source=origin, path=path, kind=kind,
                            scope=request.args.get("scope", "segment") if kind == "metrics" else None,
                            methods=g.analysis_methods, parameters=g.analysis_params, tonals=result.get("tonals"),
                            demon=demon, status="error" if error else "ok", http_status=status,
                            elapsed_sec=round(time.perf_counter()-start, 6),
                            cache=getattr(g, "analysis_cache", "unknown" if method == "stft" else "not_used"),
                            error=error)
                except Exception:
                    current_app.logger.exception("Explorer analysis log write failed")
        return wrapped
    return decorate
