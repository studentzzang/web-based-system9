"""Replay logged DEMON peaks with the ship and the background isolated or replaced."""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from data_io.preprocess import resample_audio
from data_io.project_config import ROOT
from dsp import demon
from robustness.experiment import mono, rms


def replay(study, recording, replacement_id):
    settings = yaml.safe_load((study / "settings.yaml").read_text("utf8"))
    with (study / "environment.jsonl").open(encoding="utf8") as stream:
        far = [row for row in map(json.loads, stream) if row["distance_m"] == 5000]
    def selected(row):
        return next(c for c in row["conditions"] if c["target_snr_db"] == 20)

    row = next(r for r in far if r["recording_id"] == recording)
    root = Path(settings["wav_root"])
    with Path(settings["catalog_csv"]).open(encoding="utf-8-sig", newline="") as stream:
        catalog = {r["recording_id"]: r for r in csv.DictReader(stream) if r["dataset"] == settings["dataset"]}
    replacement = catalog[replacement_id]
    if replacement["unified_label"].casefold() != "background":
        raise ValueError("Select a catalog recording labeled Background.")
    x, rate = mono(root / catalog[recording]["path"])
    rain, rain_rate = mono(ROOT / settings["experiment"]["noise_root"] / row["noise_file"])
    rain, _ = resample_audio(rain, rain_rate, rate)
    rain = np.resize(np.roll(rain, -row["noise_offset_samples"]), len(x))
    with sf.SoundFile(root / replacement["path"]) as wav:
        samples = wav.read(int(np.ceil(len(x) * wav.samplerate / rate)), dtype="float32", always_2d=True)
        other, _ = resample_audio(samples.mean(axis=1), wav.samplerate, rate)
    if len(other) < len(x):
        raise ValueError("Select a replacement background at least as long as the ship clip.")
    reference_noise_rms = rms(x) * 10**(-20 / 20)
    rain = rain * (reference_noise_rms / rms(rain))
    other = other[:len(x)] * (reference_noise_rms / rms(other[:len(x)]))
    ship = x * 10**(-row["loss_db"] / 20)
    cfg = settings["demon"]
    windows = demon.window_ranges(len(x), rate, cfg)
    results = []
    for name, signal, background in [
        ("original", x, None), ("distance_only", ship, None),
        ("logged_noise_only", None, rain), ("logged_mixture", ship, rain),
        ("replacement_noise_only", None, other), ("replacement_mixture", ship, other),
    ]:
        if signal is None:
            mixed = background
        else:
            mixed = signal if background is None else signal + background
        hz, _, _ = demon.analyze_clip_modulation((mixed[a:b] for a, b in windows), rate, cfg)
        actual = float(20 * np.log10(rms(signal) / rms(background))) if signal is not None and background is not None else None
        results.append(dict(condition=name, dominant_modulation_hz=hz, actual_snr_db=actual))
    original = next(c for c in row["conditions"] if c["target_snr_db"] is None)
    if (results[0]["dominant_modulation_hz"] != original["modulation_hz"] or
            results[3]["dominant_modulation_hz"] != selected(row)["modulation_hz"] or
            abs(results[3]["actual_snr_db"] - selected(row)["actual_snr_db"]) > .01):
        raise ValueError("Log replay disagrees with the source experiment.")
    counts = Counter(selected(r)["modulation_hz"] for r in far)
    out = study.parent / ("background-modulation-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    out.mkdir()
    snapshot = dict(source_study=study.name, dataset=settings["dataset"], recording=recording,
                    source_path=catalog[recording]["path"], noise_file=row["noise_file"],
                    noise_offset_samples=row["noise_offset_samples"], replacement_id=replacement_id,
                    replacement_path=replacement["path"], replacement_start_seconds=0,
                    duration_seconds=len(x)/rate, distance_m=row["distance_m"], reference_distance_m=row["reference_distance_m"],
                    target_snr_db=20, loss_db=row["loss_db"], sample_rate=rate, demon=cfg,
                    cohort_peak_counts={str(k): v for k, v in counts.items()})
    (out / "settings.yaml").write_text(yaml.safe_dump(snapshot, allow_unicode=True), encoding="utf8")
    with (out / "reexperiment.jsonl").open("w", encoding="utf8") as stream:
        for result in results:
            print(json.dumps(result, allow_nan=False), file=stream)
            print(result)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--recording", default="vessel/102")
    parser.add_argument("--replacement", default="background/2")
    args = parser.parse_args()
    replay(args.study, args.recording, args.replacement)
