"""Verify reproducibility and one-hour request latency against a running local server."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def request_json(url: str, method: str = "GET") -> dict:
    with urlopen(Request(url, method=method), timeout=60) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    parser.add_argument("--runs-root", type=Path, required=True)
    args = parser.parse_args()
    query = urlencode({"at": "2026-06-30T12:30:00Z", "lat": 37.750087,
                       "lon": -122.357483, "radius_km": 5, "window_minutes": 60})
    url = args.base_url.rstrip("/") + "/api/simulator"
    ids, durations, records = [], [], []
    for _ in range(3):
        started = time.perf_counter()
        saved = request_json(f"{url}/runs?{query}", "POST")
        durations.append(round(time.perf_counter() - started, 3))
        ids.append(saved["id"])
        records.append(request_json(f"{url}/runs/{saved['id']}"))
    same_result = all(run["result"] == records[0]["result"] for run in records[1:])
    same_config = all(run["config"] == records[0]["config"] for run in records[1:])
    started = time.perf_counter()
    with urlopen(f"{url}/audio?{query}", timeout=60) as response:
        audio = response.read()
        audio_id = response.headers["X-Simulation-Run-Id"]
    audio_seconds = round(time.perf_counter() - started, 3)
    audio_run = request_json(f"{url}/runs/{audio_id}")
    verification = {
        "method": "three identical 60-minute scene saves, followed by a 60-minute audio request",
        "query": query,
        "scene_ids": ids,
        "scene_seconds": durations,
        "identical_results": same_result,
        "identical_configs": same_config,
        "audio_id": audio_id,
        "audio_seconds": audio_seconds,
        "audio_under_30_seconds": audio_seconds < 30,
        "audio_bytes": len(audio),
        "audio_log_has_samples": bool(audio_run["result"]["sample_sources"]),
        "audio_time_points": len(audio_run["result"]["series"]),
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = args.runs_root / "simulator" / f"verification-{stamp}-{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True)
    (folder / "verification.json").write_text(
        json.dumps(verification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(verification, indent=2, ensure_ascii=False))
    if not all((same_result, same_config, audio_seconds < 30, audio_run["has_audio"],
                verification["audio_log_has_samples"])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
