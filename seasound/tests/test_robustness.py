import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import soundfile as sf
import yaml
from PIL import Image

from web.app import app


class RobustnessTests(unittest.TestCase):
    def test_distance_mix_reproducibility_and_pages(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root/"audio"
            noise = root/"noise"
            audio.mkdir()
            noise.mkdir()
            sr = 8000
            t = np.arange(sr * 6)/sr
            sf.write(audio/"sample.wav", .1*np.sin(2*np.pi*50*t) +
                     (.2+.1*np.sin(2*np.pi*8*t))*np.sin(2*np.pi*1200*t), sr)
            sf.write(noise/"test.wav", np.random.default_rng(42).normal(0,.1, sr), sr)
            config = root/"experiment.yaml"
            config.write_text(yaml.safe_dump(dict(reference_distance_m=100, max_distance_m=5000,
                frequency_hz=1000, snr_db=[20,10,0], seed=42, noise_root=str(noise))))
            with patch.dict(app.config, AUDIO_ROOT=str(audio), RECORDINGS_CSV="",
                            ROBUSTNESS_RUNS_ROOT=root/"runs", ROBUSTNESS_CONFIG=config), patch(
                            "web.robustness_api._get_classifier", side_effect=ImportError("torch")):
                client = app.test_client()
                prior = None
                keys = []
                for distance in (100, 100, 100, 200):
                    response = client.post("/robustness", data={"path":"sample.wav","distance":distance})
                    self.assertEqual(response.status_code, 303)
                    url = response.headers["Location"]
                    parsed = urlsplit(url)
                    self.assertEqual(parsed.fragment, "experiment-results")
                    page = client.get(url)
                    self.assertEqual(page.status_code, 200)
                    self.assertIn(f"sample.wav · {distance} m".encode("utf8"), page.data)
                    self.assertIn(f'name="distance" min="100" max="5000" value="{distance:g}"'.encode(), page.data)
                    key = parse_qs(parsed.query)["run"][0]
                    keys.append(key)
                    folder = root/"runs"/("robust-"+key)
                    result = json.loads((folder/"environment.jsonl").read_text("utf8"))
                    rows = result["conditions"]
                    self.assertEqual(len(rows),4)
                    self.assertEqual(rows[0]["tonal_rate"],1)
                    self.assertEqual(rows[0]["difference_hz"],0)
                    loss = 0 if distance==100 else 6.03
                    for row,target in zip(rows[1:],[20,10,0]):
                        self.assertAlmostEqual(row["actual_snr_db"],target-loss,delta=.1)
                    if distance==100:
                        content = [p.read_bytes() for p in sorted(folder.glob("*.png"))+sorted(folder.glob("*.wav"))]
                        if prior:
                            self.assertEqual(prior,(content,rows))
                        prior = content,rows
                    for ext in ("png","wav"):
                        asset = client.get(f"/robustness/results/{key}/1.{ext}")
                        self.assertEqual(asset.status_code,200)
                        if ext == "png":
                            with Image.open(BytesIO(asset.data)) as colored, Image.open(folder/"1.png") as stored:
                                self.assertEqual(colored.mode, "P")
                                np.testing.assert_array_equal(np.asarray(colored), np.asarray(stored))
                                palette = colored.getpalette()
                                self.assertEqual(palette[:3], [15, 25, 70])
                                self.assertEqual(palette[-3:], [250, 230, 90])
                        asset.close()
                comparison = client.get("/robustness", query_string={"run": keys[0], "compare": keys[-1]})
                self.assertEqual(comparison.status_code, 200)
                page = comparison.get_data(as_text=True)
                for mode in ("stft", "logmel", "lofar", "demon"):
                    self.assertEqual(page.count(f'data-comparison-graph="{mode}"'), 2)
                    for index in (0, 1, 3):
                        graph = client.get(f"/robustness/results/{keys[-1]}/{index}.png",
                                           query_string={"mode": mode})
                        self.assertEqual(graph.status_code, 200)
                        with Image.open(BytesIO(graph.data)) as image:
                            self.assertEqual(image.mode, "P")
                            self.assertGreater(image.width, 1)
                        graph.close()
                self.assertEqual(page.count('data-condition="3" hidden'), 2)
