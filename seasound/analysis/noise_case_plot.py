"""Plot signal and noise power near the tonal group for the saved noise case."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from data_io.project_config import ROOT, project_settings
from data_io.preprocess import resample_audio
from dsp.explorer_spectrogram import lofar_chunk, read_mode_settings
from robustness.experiment import mono, rms


def mean_spectrum(samples, rate, options):
    f, _, db = lofar_chunk(samples, rate, options)
    return f, 10*np.log10(np.maximum(np.mean(10**(db.astype(float)/10), axis=1), 1e-30))


def main(directory):
    settings = yaml.safe_load((directory/"settings.yaml").read_text("utf8"))
    control = json.loads((directory/"noise_control.json").read_text("utf8"))
    recording = control["recording_id"]
    original = next(r for r in (json.loads(line) for line in (directory/"environment.jsonl").read_text("utf8").splitlines())
                    if r["recording_id"] == recording and r["distance_m"] == control["distance_m"])
    row = next(r for r in original["conditions"] if r["target_snr_db"] == max(settings["experiment"]["snr_db"]))
    source = next(r for r in settings["cohort"] if r["recording_id"] == recording)
    root = Path(settings.get("wav_root", project_settings()["wav_root"]))
    cfg = settings["experiment"]
    signal, rate = mono(root/source["path"])
    noise, noise_rate = mono(ROOT/cfg["noise_root"]/original["noise_file"])
    noise, _ = resample_audio(noise, noise_rate, rate)
    noise = np.resize(np.roll(noise, -original["noise_offset_samples"]), len(signal))
    attenuated = signal * 10**(-original["loss_db"]/20)
    gain = rms(signal)/rms(noise) * 10**(-row["target_snr_db"]/20)
    options = read_mode_settings("lofar", settings)
    f, ship_db = mean_spectrum(attenuated, rate, options)
    low, high = row["tonal_group_hz"]
    band = (f >= low) & (f <= high)
    fig, axes = plt.subplots(1,2,figsize=(11,4),sharey=True,layout="constrained")
    rows = []
    for ax, name, factor, expected in (
        (axes[0], "5 km, original background", 1.0, row["actual_snr_db"]),
        (axes[1], "5 km, reduced background", 10**(-original["loss_db"]/20),
         control["conditions"][1]["actual_snr_db"]),
    ):
        added = noise * gain * factor
        actual = 20*np.log10(rms(attenuated)/rms(added))
        assert abs(actual-expected) < .1
        _, noise_db = mean_spectrum(added, rate, options)
        _, mix_db = mean_spectrum(attenuated+added, rate, options)
        ax.plot(f, ship_db, label="Attenuated ship")
        ax.plot(f, noise_db, label="Added background")
        ax.plot(f, mix_db, label="Mixture", alpha=.8)
        ax.axvspan(low, high, color="gold", alpha=.3)
        ax.set(xlim=(10,100),xlabel="Frequency (Hz)",title=f"{name}\nactual SNR {actual:.2f} dB")
        ax.grid(alpha=.2)
        group_ratio = 10*np.log10(np.sum(10**(ship_db[band]/10))/np.sum(10**(noise_db[band]/10)))
        rows.append(dict(condition=name, actual_snr_db=float(actual), group_low_hz=low,
                         group_high_hz=high, group_ship_to_noise_db=float(group_ratio)))
    axes[0].set_ylabel("Mean digital power (dB re 1)")
    axes[1].legend(fontsize=8)
    fig.savefig(directory/"noise_case_spectrum.png",dpi=150)
    plt.close(fig)
    with (directory/"noise_case_spectrum.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    main(parser.parse_args().directory)
