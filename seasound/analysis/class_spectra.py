"""Compare classes using Explorer LOFAR spectra and tonal detections."""
import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from data_io.project_config import project_settings
from dsp.demon import window_ranges
from dsp.explorer_spectrogram import read_mode_settings, lofar_chunk
from dsp.tonal import tonal_band, representative_tonal

ROOT = Path(__file__).resolve().parents[1]


def recording_spectrum(source, windows, lofar=None):
    """Keep centered frames in their own interval, with context across cuts."""
    rate = source.samplerate
    lofar = read_mode_settings("lofar") if lofar is None else lofar
    context = max(rate, int(np.ceil(rate * lofar["n_fft"] / (2 * lofar["target_rate_hz"]))))
    total = None
    count = 0
    for first, last in windows:
        start = max(0, first - context)
        end = min(source.frames, last + context)
        source.seek(start)
        samples = source.read(end - start, dtype="float32", always_2d=True).mean(axis=1)
        hz, times, db = lofar_chunk(samples, rate, lofar)
        centers = start + np.rint(times * rate).astype(int)
        frames = db[:, (centers >= first) & (centers < last)]
        power = (10.0 ** (frames.astype(float) / 10)).sum(axis=1)
        total = power if total is None else total + power
        count += frames.shape[1]
    if not count:
        raise ValueError("No usable LOFAR frames")
    return hz, total / count


def run(split, out):
    lofar = read_mode_settings("lofar")
    config = project_settings()
    catalog = config["catalog_csv"]
    with catalog.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["dataset"] == config["dataset"] and
                (split == "all" or r["split"] == split)]
    if not rows:
        raise ValueError(f"No {config['dataset']} recordings in split {split}")
    spectra = defaultdict(list)
    peaks = defaultdict(list)
    details = []
    for row in rows:
        label = row["unified_label"]
        with sf.SoundFile(config["wav_root"] / row["path"]) as source:
            windows = window_ranges(source.frames, source.samplerate, {"window_seconds": 20, "overlap": 0})
            hz, power = recording_spectrum(source, windows, lofar)
            tonals = representative_tonal(source, windows, lofar)
        spectra[label].append(power)
        for tonal in tonals:
            peaks[label].append(tonal["hz"])
        details.append((row["recording_id"], row["path"], label, len(windows),
                        tonals[0]["hz"] if tonals else "", tonals[0]["segments"] if tonals else 0))

    out.mkdir(parents=True, exist_ok=False)
    def write_csv(filename, header, records):
        with (out / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)

    write_csv("recordings.csv", ["recording_id", "path", "class", "windows", "tonal_hz", "hit_windows"], details)
    panel_rows = math.ceil(len(spectra) / 2)
    fig, axes = plt.subplots(panel_rows, 2, figsize=(12, 3*panel_rows), sharex=True, sharey=True, layout="constrained")
    fig2, axes2 = plt.subplots(panel_rows, 2, figsize=(12, 3*panel_rows), sharex=True, sharey=True, layout="constrained")
    edges = np.arange(0, 501, 25)
    spectrum_rows, histogram_rows = [], []
    for axis, hist, label in zip(axes.flat, axes2.flat, sorted(spectra), strict=False):
        n = len(spectra[label])
        db = 10 * np.log10(np.mean(spectra[label], axis=0))
        spectrum_rows.extend((label, n, f, d) for f, d in zip(hz, db))
        axis.plot(hz, db, lw=1)
        axis.set_title(f"{label} (n={n})")
        counts, _ = np.histogram(peaks[label], edges)
        histogram_rows.extend((label, n, lo, hi, k, k/n) for lo, hi, k in zip(edges[:-1], edges[1:], counts))
        hist.bar(edges[:-1], counts / n, width=24, align="edge")
        hist.set_title(f"{label} ({len(peaks[label])}/{n} detected)")
    for unused in list(axes.flat)[len(spectra):] + list(axes2.flat)[len(spectra):]:
        unused.set_visible(False)
    fig.supxlabel("Frequency (Hz)")
    fig.supylabel("Mean LOFAR power (dB re 1 digital power unit)")
    fig2.supxlabel("Representative tonal frequency (Hz), 25 Hz bins")
    fig2.supylabel("Fraction of all recordings in class")
    fig.savefig(out / "mean_spectra.png", dpi=140)
    fig2.savefig(out / "tonal_distribution.png", dpi=140)
    plt.close("all")
    write_csv("class_spectra.csv", ["class", "recordings", "frequency_hz", "mean_power_db"], spectrum_rows)
    write_csv("tonal_distribution.csv", ["class", "recordings", "low_hz", "high_hz", "count", "fraction"], histogram_rows)
    settings = dict(dataset=config["dataset"], catalog_csv=str(catalog), wav_root=str(config["wav_root"]),
                    split=split, recordings=len(rows), lofar=lofar,
                    tonal_band_hz=tonal_band(lofar), window_seconds=20, overlap=0, histogram_bin_hz=25,
                    averaging="linear power across frames then equally across recordings", db_reference=1)
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", help="catalog split, or all")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run(args.split, project_settings()["runs_root"] / f"class-spectra-{stamp}")
