"""File-backed snapshots for the Traffic and Simulator pages."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml


KINDS = {"traffic": "traffic.jsonl", "simulator": "simulation.jsonl"}
ID_PATTERN = re.compile(r"^(traffic|sim)-\d{8}T\d{6}Z-[0-9a-f]{8}$")


def save_run(root: str | Path, kind: str, config: dict, result: dict,
             audio: bytes | None = None) -> str:
    if kind not in KINDS:
        raise ValueError("지원하지 않는 실험 유형입니다.")
    parent = Path(root) / kind
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{'sim' if kind == 'simulator' else kind}-{stamp}-{uuid.uuid4().hex[:8]}"
    pending = parent / f".pending-{run_id}"
    final = parent / run_id
    pending.mkdir()
    try:
        (pending / "config.yaml").write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=True), encoding="utf-8")
        (pending / KINDS[kind]).write_text(
            json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        if audio is not None:
            (pending / "preview.wav").write_bytes(audio)
        os.replace(pending, final)
    except Exception:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    return run_id


def read_run(root: str | Path, kind: str, run_id: str) -> dict:
    if kind not in KINDS or not ID_PATTERN.fullmatch(run_id):
        raise FileNotFoundError("실험 기록이 없습니다.")
    folder = Path(root) / kind / run_id
    config_path, result_path = folder / "config.yaml", folder / KINDS[kind]
    if not config_path.is_file() or not result_path.is_file():
        raise FileNotFoundError("실험 기록이 없습니다.")
    with result_path.open(encoding="utf-8") as stream:
        result = json.loads(stream.readline())
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(result, dict):
        raise ValueError("실험 기록 형식이 올바르지 않습니다.")
    return {"id": run_id, "config": config, "result": result,
            "has_audio": (folder / "preview.wav").is_file()}


def list_runs(root: str | Path, kind: str) -> list[dict]:
    if kind not in KINDS:
        raise ValueError("지원하지 않는 실험 유형입니다.")
    parent = Path(root) / kind
    if not parent.is_dir():
        return []
    rows = []
    for folder in sorted(parent.iterdir(), reverse=True):
        if not folder.is_dir() or not ID_PATTERN.fullmatch(folder.name):
            continue
        try:
            run = read_run(root, kind, folder.name)
            result = run["result"]
            rows.append({"id": folder.name, "at_utc": result.get("at_utc"),
                         "vessel_count": result.get("vessel_count", result.get("count")),
                         "total_rl_db": result.get("total_rl_db"),
                         "radius_km": result.get("radius_km"),
                         "has_audio": run["has_audio"]})
        except (OSError, ValueError, json.JSONDecodeError, yaml.YAMLError):
            continue
    return rows
