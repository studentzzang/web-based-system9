"""Run controlled distance, vessel-type, and speed receiver-level comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.propagation import load_settings, source_level_db, transmission_loss_db  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "simulator.yaml")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    settings = load_settings(args.config)
    frequency = float(settings["frequency_hz"])
    minimum_distance = float(settings["minimum_distance_m"])
    cases = []
    cases.extend(("distance", "Tanker", 10, distance)
                 for distance in (500, 1000, 2000, 5000))
    cases.extend(("vessel_type", label, 10, 1000)
                 for label in settings["source_level_db"])
    cases.extend(("speed", "Tanker", speed, 1000)
                 for speed in (5, 10, 20))
    rows = []
    for comparison, label, speed, distance in cases:
        sl = source_level_db(label, speed, settings)
        tl = transmission_loss_db(distance, frequency, minimum_distance)
        rows.append({
            "comparison": comparison,
            "vessel_type": label,
            "speed_kn": speed,
            "distance_m": distance,
            "frequency_hz": frequency,
            "sl_db": round(sl, 4),
            "tl_db": round(tl, 4),
            "rl_db": round(sl - tl, 4),
            "assumption": "single hypothetical vessel; other inputs held constant",
        })
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"conditions-{stamp}-{uuid.uuid4().hex[:8]}"
    folder = args.runs_root / "simulator" / run_id
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_bytes(args.config.read_bytes())
    with (folder / "conditions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({"experiment_id": run_id, **row}, ensure_ascii=False) + "\n")
    with (folder / "conditions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"id": run_id, "directory": str(folder), "cases": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
