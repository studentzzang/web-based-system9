"""Prepare a San Francisco Bay AIS CSV from NOAA's 2026 daily point file."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import zstandard as zstd
import yaml


SOURCE_URL = (
    "https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/"
    "ais-2026-06-30.csv.zst"
)
DAY = "2026-06-30"
BOUNDS = {"lat_min": 37.30, "lat_max": 38.25, "lon_min": -123.20, "lon_max": -121.60}
FIELDS = (
    "mmsi", "timestamp_utc", "lat", "lon", "sog_kn", "cog_deg",
    "vessel_type_code", "unified_label", "vessel_name",
)


def vessel_class(code):
    if 70 <= code <= 79:
        return "Cargo"
    if 80 <= code <= 89:
        return "Tanker"
    if 60 <= code <= 69:
        return "Passenger"
    if code in (31, 32, 52):
        return "Tug/Work"
    if code == 30:
        return "Fishing"
    if code in (36, 37):
        return "Small craft"
    return "Other"


def optional_number(value, lower, upper):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number) or not lower <= number <= upper:
        return ""
    return f"{number:.2f}".rstrip("0").rstrip(".")


def normalize_timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    parsed = parsed.astimezone(timezone.utc)
    if parsed.date().isoformat() != DAY:
        return None
    return parsed.isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(source_zst, output_csv, runs_root=None, config_path=None):
    counts = Counter()
    by_minute = {}
    names = {}

    with source_zst.open("rb") as compressed:
        with zstd.ZstdDecompressor().stream_reader(compressed) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
            needed = {
                "mmsi", "base_date_time", "latitude", "longitude", "sog", "cog",
                "vessel_type", "vessel_name",
            }
            if not needed.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing NOAA columns: {sorted(needed - set(reader.fieldnames or []))}")

            for source_row in reader:
                counts["source_rows"] += 1
                try:
                    lat = float(source_row["latitude"])
                    lon = float(source_row["longitude"])
                except (TypeError, ValueError):
                    counts["bad_position"] += 1
                    continue
                if not (math.isfinite(lat) and math.isfinite(lon)):
                    counts["bad_position"] += 1
                    continue
                if not (BOUNDS["lat_min"] <= lat <= BOUNDS["lat_max"] and
                        BOUNDS["lon_min"] <= lon <= BOUNDS["lon_max"]):
                    counts["out_of_bounds"] += 1
                    continue
                counts["in_bounds"] += 1

                mmsi = (source_row["mmsi"] or "").strip()
                if not re.fullmatch(r"\d{9}", mmsi) or mmsi == "000000000":
                    counts["bad_mmsi"] += 1
                    continue
                timestamp = normalize_timestamp(source_row["base_date_time"])
                if timestamp is None:
                    counts["bad_timestamp"] += 1
                    continue

                try:
                    type_code = int(float(source_row["vessel_type"]))
                except (TypeError, ValueError):
                    type_code = -1
                vessel_name = " ".join((source_row["vessel_name"] or "").split())
                if vessel_name:
                    names[mmsi] = vessel_name
                row = {
                    "mmsi": mmsi,
                    "timestamp_utc": timestamp,
                    "lat": f"{lat:.6f}",
                    "lon": f"{lon:.6f}",
                    "sog_kn": optional_number(source_row["sog"], 0, 60),
                    "cog_deg": optional_number(source_row["cog"], 0, 360),
                    "vessel_type_code": "" if type_code < 0 else str(type_code),
                    "unified_label": vessel_class(type_code),
                    "vessel_name": vessel_name,
                }
                key = (mmsi, timestamp[:16])
                if key in by_minute:
                    counts["same_minute_replaced"] += 1
                by_minute[key] = row

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(by_minute.values(), key=lambda row: (row["timestamp_utc"], row["mmsi"]))
    for row in rows:
        if not row["vessel_name"]:
            row["vessel_name"] = names.get(row["mmsi"], "")
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "source_url": SOURCE_URL,
        "source_zst_sha256": sha256(source_zst),
        "date_utc": DAY,
        "bounds": BOUNDS,
        "method": "valid coordinates and MMSI; one last observed point per vessel per UTC minute",
        "source_rows": counts["source_rows"],
        "in_bounds_rows": counts["in_bounds"],
        "out_of_bounds_rows": counts["out_of_bounds"],
        "bad_position_rows": counts["bad_position"],
        "bad_mmsi_rows_in_bounds": counts["bad_mmsi"],
        "bad_timestamp_rows_in_bounds": counts["bad_timestamp"],
        "same_minute_replaced_rows": counts["same_minute_replaced"],
        "output_rows": len(rows),
        "vessel_count": len({row["mmsi"] for row in rows}),
        "class_counts": dict(Counter(row["unified_label"] for row in rows)),
        "vessel_type_mapping_counts": [
            {"vessel_type_code": code, "unified_label": label, "rows": count}
            for (code, label), count in sorted(Counter(
                (row["vessel_type_code"], row["unified_label"]) for row in rows
            ).items())
        ],
        "time_min_utc": rows[0]["timestamp_utc"] if rows else None,
        "time_max_utc": rows[-1]["timestamp_utc"] if rows else None,
        "output_csv_sha256": sha256(output_csv),
    }
    output_csv.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if runs_root is not None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"ais-clean-{stamp}-{uuid.uuid4().hex[:8]}"
        folder = Path(runs_root) / "traffic" / run_id
        folder.mkdir(parents=True)
        settings = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) if config_path else {}
        settings.update(source_file=str(source_zst), output_file=str(output_csv))
        (folder / "config.yaml").write_text(
            yaml.safe_dump(settings, allow_unicode=True, sort_keys=True), encoding="utf-8")
        (folder / "ais_clean.jsonl").write_text(
            json.dumps({"experiment_id": run_id, **summary}, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build cleaned AIS CSV and JSONL audit log")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=root / "configs" / "traffic.yaml")
    parser.add_argument("--runs-root", type=Path, default=root / "runs")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    DAY = str(settings["date_utc"])
    BOUNDS = settings["bounds"]
    SOURCE_URL = settings.get("source_url", SOURCE_URL)
    build(args.source, args.output, args.runs_root, args.config)
