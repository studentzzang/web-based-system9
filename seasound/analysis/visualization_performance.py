"""Precompute Explorer displays, then measure real Edge canvas rendering."""
import argparse
import csv
import json
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from werkzeug.serving import make_server
from data_io.project_config import project_settings
from web.app import app

ROOT = Path(__file__).resolve().parents[1]
MODES = ("stft", "logmel", "lofar", "demon")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", type=Path, default=Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))
    parser.add_argument("recordings", nargs="*", default=["vessel/0.wav", "background/6.wav"])
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = project_settings()["runs_root"] / "explorer" / f"performance-{stamp}"
    out.mkdir(parents=True)
    app.config["EXPLORER_LOG_ROOT"] = str(out / "logs")
    client = app.test_client()
    api_rows = []
    for path in args.recordings:
        for mode in MODES:
            endpoint = "/api/stft" if mode == "stft" else "/api/recordings/spectrogram"
            query = dict(path=path, mode=mode, detail="frequency")
            for attempt in ("prepare", "cached"):
                begin = time.perf_counter()
                response = client.get(endpoint, query_string=query)
                elapsed = time.perf_counter() - begin
                if response.status_code != 200:
                    raise RuntimeError(response.get_data(as_text=True))
                payload = response.get_json()
                row = dict(path=path, mode=mode, attempt=attempt, api_sec=elapsed,
                           display_cache_hit=payload["display_cache_hit"], bytes=len(response.data))
                api_rows.append(row)
                print(row, flush=True)
                if attempt == "cached" and not payload["display_cache_hit"]:
                    raise RuntimeError("Display cache was not reused")
    write_csv(out / "api_times.csv", api_rows)

    server = make_server("127.0.0.1", 0, app, threaded=True)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            process = subprocess.Popen([
                str(args.edge), "--headless=new", "--disable-gpu", "--remote-debugging-port=0",
                f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
                "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "about:blank",
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                port_file = Path(profile) / "DevToolsActivePort"
                for _ in range(100):
                    if port_file.exists():
                        break
                    if process.poll() is not None:
                        raise RuntimeError("Edge could not start")
                    time.sleep(.1)
                port = port_file.read_text().splitlines()[0]
                browser = subprocess.run([
                    "node", str(Path(__file__).with_name("visualization_browser.cjs")),
                    port, f"http://127.0.0.1:{server.server_port}", *args.recordings,
                ], capture_output=True, text=True, encoding="utf8", timeout=600)
                if browser.returncode:
                    raise RuntimeError(browser.stderr or browser.stdout)
                rows = json.loads(browser.stdout)
            finally:
                process.terminate()
                process.wait(timeout=10)
                time.sleep(.5)
    finally:
        server.shutdown()
        server.server_close()
    for row in rows:
        row["passed"] = row["browser_sec"] <= 2 and row["pixel_alpha"] == 255
    write_csv(out / "browser_times.csv", rows)
    (out / "settings.json").write_text(json.dumps(dict(recordings=args.recordings,
        repeats=2, threshold_sec=2, modes=MODES, browser="Edge headless, fresh Explorer page",
        http_browser_cache_disabled=True), indent=2), "utf8")
    print(out)
    print(f"Browser passes: {sum(r['passed'] for r in rows)}/{len(rows)}")
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
