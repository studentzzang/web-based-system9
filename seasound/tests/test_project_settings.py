"""Verify alternate WAV, AIS and run roots through a startup YAML profile."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml


ROOT = Path(__file__).resolve().parents[1]


class ProjectSettingsTests(unittest.TestCase):
    def test_alternate_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root/"audio"
            (audio/"Cargo").mkdir(parents=True)
            t = np.arange(96000)/16000
            sf.write(audio/"Cargo"/"sample.wav", .3*np.sin(2*np.pi*50*t), 16000)
            catalog = root/"catalog.csv"
            catalog.write_text("recording_id,path,dataset,unified_label,split,duration_sec\n"
                               "alternate/1,Cargo/sample.wav,TestSea,Cargo,test,6\n", "utf8")
            ais = root/"ais.csv"
            with ais.open("w", encoding="utf8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["mmsi","timestamp_utc","lat","lon","sog_kn","cog_deg",
                                 "vessel_type_code","unified_label","vessel_name"])
                writer.writerows([["123456789","2026-06-30T00:00:00Z",35.1,129.1,10,90,70,"Cargo","A"],
                                  ["123456789","2026-06-30T00:05:00Z",35.11,129.11,10,90,70,"Cargo","A"]])
            config = root/"setting.yaml"
            simulator = yaml.safe_load((ROOT/"configs/simulator.yaml").read_text("utf8"))
            simulator.update(sample_dataset="TestSea", sample_paths={"Cargo":"Cargo/sample.wav"})
            sim_cfg = root/"simulator.yaml"
            sim_cfg.write_text(yaml.safe_dump(simulator), "utf8")
            config.write_text(yaml.safe_dump(dict(dataset="TestSea", paths=dict(
                wav_root=str(audio), catalog_csv=str(catalog), ais_csv=str(ais),
                runs_root=str(root/"runs"), simulator_config=str(sim_cfg)))), "utf8")
            env = dict(os.environ)
            for key in ("SEASOUND_AUDIO_ROOT","SEASOUND_RECORDINGS_CSV","SEASOUND_AIS_CSV",
                        "SEASOUND_RUNS_ROOT","EXPLORER_LOG_ROOT","SEASOUND_SIMULATOR_RUNS_ROOT","SEASOUND_SIMULATOR_CONFIG"):
                env.pop(key, None)
            env.update(SEASOUND_SETTINGS=str(config), PYTHONDONTWRITEBYTECODE="1")
            code = """
from pathlib import Path
from unittest.mock import patch
from web.app import app
from data_io.loader import load_wav
from dsp import stft_cache
app.testing = True
root = Path(app.config['AUDIO_ROOT']).parent
stft_cache.CACHE_ROOT = root/'cache'
client = app.test_client()
assert client.get('/api/recordings').json['recordings'][0]['dataset'] == 'TestSea'
assert load_wav('Cargo/sample.wav', wav_root=root/'audio')[1] == 16000
assert client.get('/api/stft?path=Cargo/sample.wav').status_code == 200
assert client.get('/api/recordings/spectrogram?path=Cargo/sample.wav&mode=lofar').status_code == 200
assert len(list((root/'runs'/'explorer').glob('analysis-*/analysis.jsonl'))) == 2
assert b'Cargo/sample.wav' in client.get('/experiments?module=explorer&kind=spectrogram').data
assert client.get('/api/traffic/meta').json['point_count'] == 2
meta = client.get('/api/simulator/meta').json
assert meta['sample_dataset'] == 'TestSea'
assert 35 <= meta['default_receiver']['lat'] <= 36
audio = client.get('/api/simulator/audio?at=2026-06-30T00:00:00Z&lat=35.1&lon=129.1')
assert audio.status_code == 200 and audio.data[:4] == b'RIFF'
assert list((root/'runs'/'simulator').glob('sim-*/simulation.jsonl'))
assert b'sim-' in client.get('/experiments?module=simulator').data
with patch('web.robustness_api._get_classifier', side_effect=ImportError('fixture')):
    response = client.post('/robustness', data={'path':'Cargo/sample.wav','distance':100})
assert response.status_code == 303
assert list((root/'runs'/'robust').glob('*/environment.jsonl'))
assert b'Cargo/sample.wav' in client.get('/experiments?module=robustness').data
"""
            result = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT,
                                    capture_output=True, text=True, encoding="utf8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
