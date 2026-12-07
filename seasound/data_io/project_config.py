"""Shared input and output paths for the web and evaluation scripts."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def project_settings(config_path=None):
    path = Path(config_path or os.environ.get("SEASOUND_SETTINGS", ROOT / "configs/setting.yaml"))
    with path.open(encoding="utf8") as stream:
        config = yaml.safe_load(stream)
    paths = config["paths"]
    env = {"wav_root": "SEASOUND_AUDIO_ROOT", "catalog_csv": "SEASOUND_RECORDINGS_CSV",
           "ais_csv": "SEASOUND_AIS_CSV", "runs_root": "SEASOUND_RUNS_ROOT"}
    values = {"dataset": config["dataset"], **{
        name: (ROOT / Path(os.environ.get(variable, paths[name])).expanduser()).resolve()
        for name, variable in env.items()
    }}
    values["simulator_config"] = (ROOT / Path(os.environ.get("SEASOUND_SIMULATOR_CONFIG",
        paths.get("simulator_config", "configs/simulator.yaml"))).expanduser()).resolve()
    return values
