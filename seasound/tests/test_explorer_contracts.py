"""Isolated Explorer integration checks using generated audio."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import yaml

from data_io import build_features
from dsp import demon, stft_cache
from web.app import app


class ExplorerContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "vessel").mkdir()
        self.path = self.root / "vessel/a.wav"
        self.csv = self.root / "catalog.csv"
        self.csv.write_text("path,dataset,class,unified_label,recording_id,split\nvessel/a.wav,test,Cargo,Cargo,R1,train\n")
        for change in (patch.dict(app.config, AUDIO_ROOT=str(self.root), RECORDINGS_CSV=str(self.csv),
                                  EXPLORER_LOG_ROOT=str(self.root / "logs")),
                       patch.object(stft_cache, "WAV_ROOT", self.root),
                       patch.object(stft_cache, "CACHE_ROOT", self.root / "cache")):
            change.start()
            self.addCleanup(change.stop)
        self.client = app.test_client()

    def signal(self, seconds, tone=50, modulation=8.17):
        rate = 16000
        t = np.arange(seconds * rate) / rate
        samples = .3*np.cos(2*np.pi*t*tone) + (.2+.1*np.cos(2*np.pi*t*modulation))*np.cos(2*np.pi*t*1300)
        sf.write(self.path, samples, rate)

    def get(self, endpoint, **args):
        response = self.client.get("/api/"+endpoint, query_string=dict(path="vessel/a.wav", **args))
        self.assertEqual(response.status_code, 200, response.data[:300])
        return response.get_json()

    def logs(self):
        return [json.loads(line) for p in sorted((self.root/"logs").glob("analysis-*/analysis.jsonl"))
                for line in p.read_text("utf8").splitlines()]

    def test_frequencies_cache_and_panels(self):
        for tone in (50, 120):
            self.signal(20, tone)
            st = self.get("stft", detail="frequency")
            self.assertFalse(st["cache_hit"])
            self.assertTrue(self.get("stft")["cache_hit"])
            for mode in ("stft","lofar","logmel","demon"):
                r = st if mode == "stft" else self.get("recordings/spectrogram", mode=mode)
                f, db = np.array(r["frequencies"]), np.array(r["db"])
                self.assertEqual(list(db.shape), r["shape"])
                if mode != "logmel":
                    ix = np.where((f >= (0.5 if mode == "demon" else 10)) & (f <= 200))[0]
                    peak = f[ix[np.argmax(db[ix].mean(axis=1))]]
                    target = 8.17 if mode == "demon" else tone
                    print(mode, target, peak)
                    self.assertLessEqual(abs(peak-target), {"stft":7.8125,"lofar":1,"demon":.1}[mode])
        page = self.client.get("/explorer").data
        for slot in (b"a", b"b"):
            self.assertIn(b'id="spectrogram-'+slot+b'"', page)
        records = self.logs()
        self.assertEqual(len(records),10)
        self.assertEqual(len({row["run_id"] for row in records}), 10)
        for row in records:
            self.assertEqual(row["recording_id"], "R1")
            self.assertEqual(row["demon"]["status"], "not_evaluated")
            self.assertTrue(set("ts event schema_version request_id recording_id id_source path kind scope methods parameters tonals demon status http_status elapsed_sec cache error".split()) <= row.keys())
            folder = self.root / "logs" / row["run_id"]
            settings = yaml.safe_load((folder / "settings.yaml").read_text("utf8"))
            result = json.loads((folder / "result.json").read_bytes())
            self.assertEqual(settings["parameters"], row["parameters"])
            self.assertEqual(settings["recording_id"], "R1")
            self.assertEqual(result["shape"], [len(result["frequencies"]), len(result["times"])])
        print("log sample", {k:records[1][k] for k in ("recording_id","methods","cache","parameters","status")})

    def test_windows_rpm_and_errors(self):
        self.signal(41, modulation=8)
        graph = self.get("recordings/spectrogram", mode="demon")
        self.assertEqual(graph["times"], [10,30.5])
        cfg = yaml.safe_load(demon.CONFIG_PATH.read_text("utf8"))
        cfg["demon"].update(window_seconds=10, overlap=.5)
        config = self.root/"analysis.yaml"
        config.write_text(yaml.safe_dump(cfg))
        with patch.object(demon,"CONFIG_PATH",config):
            graph = self.get("recordings/spectrogram",mode="demon")
            result = self.get("recordings/analysis",scope="clip",blades=4)
            self.assertEqual(graph["times"], [5,10,15,20,25,30,35,36])
            self.assertEqual((result["segments"],result["tonal_segments"]), (8,2))
            self.assertAlmostEqual(result["shafts"][0]["rpm"],120,delta=.2)
            print("BPF conversion",result["shafts"][0]["rpm"])
        self.assertEqual(self.logs()[-1]["demon"]["status"],"estimated")
        sf.write(self.path,np.zeros(48000),16000)
        self.get("recordings/analysis",scope="clip")
        self.assertEqual(self.logs()[-1]["demon"]["status"],"not_estimated")
        self.assertEqual(self.client.get("/api/stft").status_code,400)
        self.assertEqual(self.logs()[-1]["status"],"error")
        folder = self.root / "logs" / self.logs()[-1]["run_id"]
        self.assertIn("error", json.loads((folder / "result.json").read_bytes()))

    def test_yaml_lofar_and_logmel_settings(self):
        self.signal(20, tone=50)
        config = yaml.safe_load(stft_cache.CONFIG_PATH.read_text("utf8"))
        config["lofar"].update(n_fft=1000, hop_length=250, max_frequency_hz=300)
        config["logmel"].update(n_mels=64, fmax=4000)
        path = self.root/"analysis.yaml"
        path.write_text(yaml.safe_dump(config), "utf8")
        with patch.object(stft_cache, "CONFIG_PATH", path):
            lofar = self.get("recordings/spectrogram", mode="lofar")
            self.assertEqual(lofar["frequencies"], list(np.arange(0, 301, 2)))
            self.assertAlmostEqual(lofar["times"][1] - lofar["times"][0], .125)
            self.assertEqual(self.logs()[-1]["parameters"]["n_fft"], 1000)
            mel = self.get("recordings/spectrogram", mode="logmel")
            self.assertEqual(mel["shape"][0], 64)
            self.assertLess(mel["frequencies"][-1], 4000)
            self.assertEqual(self.logs()[-1]["parameters"]["n_mels"], 64)
            metrics = self.get("recordings/analysis", scope="clip")
            self.assertEqual(metrics["tonal_band_hz"], [10, 300])
            self.assertAlmostEqual(metrics["tonals"][0]["hz"], 50, delta=2)
            self.assertEqual(self.logs()[-1]["parameters"]["lofar"]["n_fft"], 1000)

    def test_strict_cached_stereo(self):
        sf.write(self.path,np.zeros((16000,2)),16000)
        self.get("stft")
        with self.assertRaises(ValueError):
            stft_cache.load_or_compute_stft("vessel/a.wav")
        self.assertTrue(self.get("stft")["cache_hit"])

    def test_cache_recovery_and_background(self):
        self.signal(20)
        self.get("stft")
        next((self.root/"cache").rglob("*.npz")).write_bytes(b"broken")
        self.assertFalse(stft_cache.load_or_compute_stft("vessel/a.wav")[3])
        self.assertTrue(self.get("stft")["display_cache_hit"])
        next((self.root/"cache"/"display-v1").rglob("*.json")).write_bytes(b"broken")
        self.assertFalse(self.get("stft")["display_cache_hit"])
        self.csv.write_text(self.csv.read_text().replace("Cargo", "Background"))
        for scope in ("segment", "clip"):
            result = self.get("recordings/analysis", scope=scope)
            self.assertEqual(self.logs()[-1]["demon"]["status"], "not_applicable")
            if scope == "segment":
                self.assertIsNone(result["shaft_rpm"])
                self.assertAlmostEqual(result["modulation_hz"], 8.17, delta=.1)
        with patch.object(demon, "spectrum", side_effect=ValueError("diagnostic failure")):
            response = self.client.get("/api/recordings/spectrogram",
                                       query_string={"path":"vessel/a.wav", "mode":"demon"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.logs()[-1]["demon"]["status"], "error")

    def test_display_cache_reuse_and_invalidation(self):
        self.signal(20)
        for mode in ("stft", "logmel", "lofar", "demon"):
            endpoint = "stft" if mode == "stft" else "recordings/spectrogram"
            first = self.get(endpoint, mode=mode)
            second = self.get(endpoint, mode=mode)
            self.assertFalse(first["display_cache_hit"])
            self.assertTrue(second["display_cache_hit"])
            for key in ("frequencies", "times", "db", "shape"):
                self.assertEqual(first[key], second[key])
        self.signal(21)
        for mode in ("stft", "lofar", "logmel", "demon"):
            endpoint = "stft" if mode == "stft" else "recordings/spectrogram"
            self.assertFalse(self.get(endpoint, mode=mode)["display_cache_hit"])

    def test_preprocess_log(self):
        self.signal(6)
        cfg = yaml.safe_load(Path("configs/preprocess.yaml").read_text("utf8"))
        cfg.update(wav_root=str(self.root), catalog=str(self.csv), output_root=str(self.root/"features"))
        config = self.root/"pre.yaml"
        config.write_text(yaml.safe_dump(cfg))
        with self.csv.open("a") as stream:
            stream.write("vessel/missing.wav,test,Cargo,Cargo,R2,train\n")
        with patch.object(sys,"argv",["build_features","--config",str(config)]), patch.object(build_features,"env_info",return_value={}):
            build_features.main()
        log = next((self.root/"features").rglob("preprocess.jsonl"))
        rows = [json.loads(s) for s in log.read_text("utf8").splitlines()]
        ok, err = [r for r in rows if r["event"]=="recording"]
        for row in (ok,err):
            self.assertTrue(set("file orig_sr target_sr requested_target_sr n_segments elapsed_sec".split()) <= row.keys())
        self.assertEqual((ok["n_segments"],err["failed_stage"],err["n_segments"]),(1,"load",None))

    def test_failure_after_resampling(self):
        self.signal(6)
        cfg = yaml.safe_load(Path("configs/preprocess.yaml").read_text("utf8"))
        cfg.update(wav_root=str(self.root), catalog=str(self.csv), output_root=str(self.root/"features"))
        config = self.root/"pre.yaml"
        config.write_text(yaml.safe_dump(cfg))
        with patch.object(sys, "argv", ["build_features","--config",str(config)]), \
                patch.object(build_features, "env_info", return_value={}), \
                patch.object(build_features, "logmel", side_effect=ValueError("feature failure")), \
                self.assertRaises(SystemExit):
            build_features.main()
        log = next((self.root/"features").rglob("preprocess.jsonl"))
        row = json.loads(log.read_text("utf8").splitlines()[-1])
        self.assertEqual((row["orig_sr"], row["target_sr"], row["n_segments"], row["failed_stage"]),
                         (16000, 16000, 1, "feature"))
