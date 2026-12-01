import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import yaml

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
                for distance in (100, 100, 100, 200):
                    response = client.post("/robustness", data={"path":"sample.wav","distance":distance})
                    self.assertEqual(response.status_code, 303)
                    url = response.headers["Location"]
                    self.assertEqual(client.get(url).status_code, 200)
                    key = url.split("=")[1]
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
                        asset.close()
