"""Resolve the AIS input from YAML while preserving explicit app overrides."""

from __future__ import annotations

import hashlib
from pathlib import Path


SEASOUND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AIS = SEASOUND_ROOT / "data" / "ais_clean.csv"


def resolve_ais_path(configured: str | Path, yaml_value: str | None) -> Path:
    selected = Path(configured).expanduser().resolve()
    if selected != DEFAULT_AIS.resolve() or not yaml_value:
        return selected
    proposed = Path(yaml_value).expanduser()
    return (proposed if proposed.is_absolute() else SEASOUND_ROOT / proposed).resolve()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
