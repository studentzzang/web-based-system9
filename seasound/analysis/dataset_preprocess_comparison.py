"""LOFAR comparisons across available datasets and analysis preprocessing."""
import csv
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import yaml

from analysis.class_spectra import recording_spectrum
from data_io.project_config import ROOT, project_settings
from dsp.demon import window_ranges
from dsp.explorer_spectrogram import read_mode_settings
from dsp.tonal import representative_tonal


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inspect_recording(root, row, lofar, seconds, *, spectrum=False):
    with sf.SoundFile(root / row["path"]) as source:
        windows = window_ranges(source.frames, source.samplerate,
                                {"window_seconds": seconds, "overlap": 0})
        if not windows:
            raise ValueError(f"Too short: {row['path']}")
        tones = representative_tonal(source, windows, lofar)
        if spectrum:
            frequencies, power = recording_spectrum(source, windows, lofar)
        duration = source.frames / source.samplerate
    tonal = tones[0] if tones else {}
    result = dict(dataset=row["dataset"], recording_id=row["recording_id"], vessel_class=row["unified_label"],
                  duration_sec=duration, tonal_hz=tonal.get("hz"), hit_windows=tonal.get("segments", 0),
                  windows=len(windows), fft_size=lofar["n_fft"], window_sec=seconds)
    return (result, frequencies, power) if spectrum else result


def main():
    project = project_settings()
    cfg = yaml.safe_load((ROOT/"configs/comparison.yaml").read_text("utf8"))
    external = cfg["external"]
    other_root = ROOT/external["wav_root"]
    with project["catalog_csv"].open(encoding="utf-8-sig", newline="") as stream:
        primary = [r for r in csv.DictReader(stream) if r["dataset"] == project["dataset"] and r["split"] == "test"]
    other = []
    for folder, label in external["class_map"].items():
        for path in sorted((other_root/folder).glob("*.wav")):
            relative = path.relative_to(other_root).as_posix()
            other.append(dict(recording_id=f"{external['dataset']}/{relative}", path=relative,
                              dataset=external["dataset"], unified_label=label, split="analysis",
                              duration_sec=sf.info(path).duration))
    common = sorted({r["unified_label"] for r in primary} & {r["unified_label"] for r in other})
    if not common:
        raise ValueError("No common classes between datasets")
    primary = [r for r in primary if r["unified_label"] in common]
    other = [r for r in other if r["unified_label"] in common]
    lofar = read_mode_settings("lofar")
    out = project["runs_root"]/"dataset-comparison"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    (out/"settings.yaml").write_text(yaml.safe_dump(dict(comparison=cfg, dataset=project["dataset"],
        wav_root=str(project["wav_root"]), catalog_csv=str(project["catalog_csv"]), lofar=lofar,
        primary_cohort=primary, external_cohort=other), allow_unicode=True), "utf8")
    write_csv(out/"external_catalog.csv", other)
    rows, spectra = [], defaultdict(list)
    for root, cohort in ((project["wav_root"], primary), (other_root, other)):
        for r in cohort:
            record, frequencies, power = inspect_recording(root, r, lofar, 20, spectrum=True)
            rows.append(record)
            spectra[(r["dataset"], r["unified_label"])].append(power)
    write_csv(out/"dataset_recordings.csv", rows)
    summary = []
    fig, axes = plt.subplots(len(common), 2, figsize=(12, 3*len(common)), squeeze=False, layout="constrained")
    band = (frequencies >= 10) & (frequencies <= 500)
    for i, label in enumerate(common):
        for dataset in (project["dataset"], external["dataset"]):
            selected = [r for r in rows if r["dataset"] == dataset and r["vessel_class"] == label]
            values = [r["tonal_hz"] for r in selected if r["tonal_hz"] is not None]
            power = np.mean(spectra[(dataset, label)], axis=0)
            total = power[band].sum()
            low = power[(frequencies >= 10) & (frequencies < 100)].sum()
            summary.append(dict(dataset=dataset, vessel_class=label, n=len(selected), detected=len(values),
                median_tonal_hz=float(np.median(values)) if values else None,
                low_band_power_fraction=low/total if total else None,
                spectrum_peak_hz=frequencies[band][np.argmax(power[band])]))
            axes[i,0].plot(frequencies, 10*np.log10(np.maximum(power, 1e-30)), label=f"{dataset} (n={len(selected)})")
            axes[i,1].hist(values, bins=np.arange(0, 501, 25), weights=np.full(len(values), 1/len(selected)),
                           histtype="step", linewidth=1.6, label=dataset)
        axes[i,0].set(title=label, xlabel="Hz", ylabel="Mean digital power (dB)")
        axes[i,1].set(title=label, xlabel="Representative tonal frequency (Hz)", ylabel="Fraction of recordings")
        axes[i,0].legend()
        axes[i,1].legend()
    write_csv(out/"dataset_summary.csv", summary)
    fig.savefig(out/"dataset_comparison.png", dpi=130)
    plt.close(fig)

    # Matched preprocessing comparison: the shortest two clips of each common
    # class (where available) keep runtime bounded and use identical inputs.
    pre = cfg["preprocessing"]
    selected = []
    for label in common:
        candidates = sorted((r for r in primary if r["unified_label"] == label),
                            key=lambda r: (float(r["duration_sec"]), r["recording_id"]))
        selected.extend(candidates[:pre["per_class"]])
    preprocessing = []
    for n_fft in pre["fft_sizes"]:
        options = read_mode_settings("lofar", {"lofar": dict(lofar, n_fft=n_fft)})
        for seconds in pre["tonal_window_seconds"]:
            for r in selected:
                preprocessing.append(inspect_recording(project["wav_root"], r, options, seconds))
    write_csv(out/"preprocessing_recordings.csv", preprocessing)
    groups = []
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for n_fft in pre["fft_sizes"]:
        fractions = []
        for seconds in pre["tonal_window_seconds"]:
            group = [r for r in preprocessing if r["fft_size"] == n_fft and r["window_sec"] == seconds]
            fraction = sum(r["hit_windows"] for r in group)/sum(r["windows"] for r in group)
            groups.append(dict(fft_size=n_fft, bin_hz=lofar["target_rate_hz"]/n_fft, window_sec=seconds,
                n=len(group), detected=sum(r["tonal_hz"] is not None for r in group),
                hit_fraction=fraction))
            fractions.append(fraction)
        ax.plot(pre["tonal_window_seconds"], fractions, "o-", label=f"FFT {n_fft}")
    ax.set(xlabel="Tonal analysis segment (s)", ylabel="Representative tonal supported-window fraction", ylim=(0,1))
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(out/"preprocessing_comparison.png", dpi=140)
    plt.close(fig)
    write_csv(out/"preprocessing_summary.csv", groups)
    print(out, flush=True)


if __name__ == "__main__":
    main()
