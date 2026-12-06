"""Save receiver simulation settings, per-time vessel results and audio."""

from __future__ import annotations

from pathlib import Path

import yaml

from data_io.ais_config import file_sha256
from logging_utils.map_runs import save_run


def _record(config_path, ais_path, scene, used_samples):
    settings = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    config = {**settings, "module": "simulator", "ais_csv": str(ais_path),
              "ais_sha256": file_sha256(ais_path),
              "web": {"at_utc": scene["at_utc"], "receiver": scene["receiver"],
                      "radius_km": scene["radius_km"],
                      "window_minutes": scene["window_minutes"],
                      "map_zoom": scene["map_zoom"]}}
    record = {**scene, "sample_sources": used_samples,
              "sample_dataset": settings["sample_dataset"]}
    sample_paths = settings["sample_paths"]
    for frame in record.get("series", []):
        for vessel in frame.get("vessels", []):
            vessel["configured_sample_path"] = sample_paths.get(
                vessel["unified_label"], sample_paths.get("Other"))
    return config, record


def save_preview_run(runs_root, config_path, scene, used_samples, audio_bytes,
                     ais_path=None):
    if ais_path is None:
        raise ValueError("AIS 입력 경로가 필요합니다.")
    config, record = _record(config_path, ais_path, scene, used_samples)
    return save_run(runs_root, "simulator", config, record, audio_bytes)


def save_scene_run(runs_root, config_path, scene, ais_path):
    config, record = _record(config_path, ais_path, scene, [])
    return save_run(runs_root, "simulator", config, record)
