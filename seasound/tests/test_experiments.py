"""Exercise the common experiment page with stored results from each module."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from web.app import app


class ExperimentBrowserTests(unittest.TestCase):
    def test_launch_and_return_links_for_every_module(self):
        with app.test_client() as client:
            for module, endpoint in (("explorer", "/explorer"), ("classifier", "/classifier"),
                                     ("traffic", "/traffic"), ("simulator", "/simulator"),
                                     ("robustness", "/robustness")):
                page = client.get("/experiments", query_string={"module": module})
                self.assertEqual(page.status_code, 200)
                self.assertIn(f'href="{endpoint}"'.encode(), page.data)
                self.assertIn("목록 새로 읽기".encode(), page.data)
                view = client.get(endpoint)
                self.assertEqual(view.status_code, 200)
                self.assertIn(f'href="/experiments?module={module}"'.encode(), view.data)
            inference = client.get("/experiments?module=classifier")
            self.assertIn(b'value="inference" selected', inference.data)
            study = client.get("/experiments?module=robustness&kind=study")
            self.assertIn(b"python -m analysis.robustness_conditions", study.data)

    def test_existing_run_formats_and_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def save(folder, config, result, log="environment.jsonl"):
                folder.mkdir(parents=True, exist_ok=True)
                config_name = "settings.yaml" if log == "environment.jsonl" else "config.yaml"
                (folder / config_name).write_text(yaml.safe_dump(config), "utf8")
                (folder / log).write_text(json.dumps(result) + "\n", "utf8")

            ids = ["a" * 32, "b" * 32]
            for key, distance, rate in zip(ids, (100, 1000), (.8, .2)):
                save(root / "robust" / key, {"distance_m": distance}, {
                    "recording": "vessel/5.wav", "distance_m": distance, "created": "2026-12-07T10:00:00+00:00",
                    "conditions": [{"target_snr_db": 20, "actual_snr_db": 20 if distance == 100 else 0,
                                    "tonal_rate": rate, "difference_hz": .5, "classifier": {"label": "Cargo"}}],
                })

            for kind, prefix, log in [("traffic", "traffic", "traffic.jsonl"), ("simulator", "sim", "simulation.jsonl")]:
                folder = root / kind / f"{prefix}-20261207T100000Z-aaaaaaaa"
                save(folder, {"module": kind}, {"at_utc": "2026-07-01T12:00:00Z", "vessel_count": 2}, log)

            folder = root / "20261207-100000_model_s42"
            save(folder, {"seed": 42}, {"recording": {"macro_f1": .8, "accuracy": .9}}, "test_metrics.json")
            explorer = root / "explorer"
            explorer.mkdir()
            log = explorer / "analysis-20261207-1.jsonl"
            log.write_text(json.dumps({"kind": "metrics", "request_id": "request-1", "recording_id": "vessel/5",
                                       "tonals": [{"hz": 50}], "demon": {"rpm": 120}}) + "\ninvalid line\n", "utf8")
            new_run = explorer / "analysis-20261207T100000000000Z-aaaaaaaa"
            new_run.mkdir()
            (new_run / "analysis.jsonl").write_text(json.dumps({"kind": "metrics", "request_id": "request-2",
                "recording_id": "vessel/6", "tonals": [{"hz": 120}], "demon": {"rpm": 90}}) + "\n", "utf8")
            (new_run / "settings.yaml").write_text("parameters: {}\n", "utf8")
            (new_run / "result.json").write_text('{"tonals": [{"hz": 120}]}', "utf8")
            save(root / "traffic" / "ais-clean-20261207T100000Z-aaaaaaaa", {"module": "traffic"},
                 {"source_rows": 10, "output_rows": 8, "out_of_bounds_rows": 2,
                  "vessel_type_mapping_counts": [{"vessel_type_code": "70", "unified_label": "Cargo", "rows": 8}]},
                 "ais_clean.jsonl")

            inference = root / "inference.jsonl"
            inference.write_text(json.dumps({"event": "inference", "recording_id": "vessel/5", "label": "Cargo"}) + "\n", "utf8")
            classifier_config = root / "web.yaml"
            classifier_config.write_text(yaml.safe_dump({"log_path": str(inference)}), "utf8")
            with patch.dict(app.config, RUNS_ROOT=str(root), SIMULATOR_RUNS_ROOT=str(root),
                            ROBUSTNESS_RUNS_ROOT=str(root), EXPLORER_LOG_ROOT=str(explorer),
                            CLASSIFIER_CONFIG=str(classifier_config)):
                with app.test_client() as client:
                    query = dict(module="robustness", kind="single", a=ids[0], b=ids[1])
                    response = client.get("/experiments", query_string=query)
                    self.assertEqual(response.status_code, 200)
                    html = response.get_data(as_text=True)
                    for expected in ("vessel/5.wav", "LOFAR 재검출률 (%)", "LOFAR 재검출률 (%p) -60",
                                     "distance_m", "변경된 설정", "settings.yaml"):
                        self.assertIn(expected, html)
                    for module, kind, expected in [
                        ("explorer", "metrics", "request-1"), ("classifier", "training", "recording Macro F1"),
                        ("classifier", "inference", "Cargo"), ("traffic", "traffic", "2026-07-01T12:00:00Z"),
                        ("traffic", "ais-clean", "원본 행 수"),
                        ("simulator", "simulator", "2026-07-01T12:00:00Z"),
                    ]:
                        response = client.get("/experiments", query_string={"module": module, "kind": kind})
                        self.assertEqual(response.status_code, 200)
                        self.assertIn(expected, response.get_data(as_text=True))
                    file_query = {"module": "robustness", "kind": "single", "run": ids[0]}
                    with client.get("/experiments/file/environment.jsonl", query_string=file_query) as response:
                        self.assertEqual(response.status_code, 200)
                    self.assertEqual(client.get("/experiments/file/missing.yaml", query_string=file_query).status_code, 404)
                    file_query["run"] = "../configs"
                    self.assertEqual(client.get("/experiments/file/settings.yaml", query_string=file_query).status_code, 404)
                    self.assertIn("서로 다른 두 실험", client.get("/experiments", query_string=dict(query, b=ids[0])).get_data(as_text=True))
                    self.assertIn("저장된 기록이 없습니다", client.get("/experiments", query_string=dict(query, q="missing")).get_data(as_text=True))
                    with client.get("/experiments/file/result.json", query_string={"module": "explorer",
                                    "kind": "metrics", "run": new_run.name}) as response:
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(json.loads(response.data)["tonals"][0]["hz"], 120)

    def test_aggregate_study_matches_conditions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for day, count, rate in [("01", 2, .75), ("02", 3, .25)]:
                folder = root / "robust" / f"condition-study-202612{day}T100000Z"
                folder.mkdir(parents=True)
                config = {"cohort": [{}] * count, "distances_m": [100], "experiment": {"snr_db": [20]}}
                (folder / "settings.yaml").write_text(yaml.safe_dump(config), "utf8")
                (folder / "conditions.png").write_bytes(b"test image")
                with (folder / "conditions.csv").open("w", encoding="utf8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["distance_m", "target_snr_db", "n", "tonal_rate", "macro_f1"])
                    writer.writeheader()
                    writer.writerow(dict(distance_m="", target_snr_db="", n=count, tonal_rate=1, macro_f1=.8))
                    writer.writerow(dict(distance_m=100, target_snr_db=20, n=count, tonal_rate=rate, macro_f1=.4))
            with patch.dict(app.config, ROBUSTNESS_RUNS_ROOT=str(root)):
                with app.test_client() as client:
                    html = client.get("/experiments", query_string={"module": "robustness", "kind": "study"}).get_data(as_text=True)
                    self.assertIn("테스트 녹음 2개", html)
                    self.assertIn("테스트 녹음 3개", html)
                    self.assertIn("100 m · 기준 SNR 20 dB", html)
                    self.assertIn("LOFAR 재검출률 (%p) +50", html)


if __name__ == "__main__":
    unittest.main()
