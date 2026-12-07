"""Replay a logged 10 dB misclassification and test two preprocessing changes."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
import yaml

from analysis.noise_case_plot import mean_spectrum
from data_io.project_config import ROOT, project_settings
from data_io.preprocess import resample_audio
from dsp.explorer_spectrogram import read_mode_settings
from ml.infer import AudioClassifier
from robustness.experiment import mono, rms, measurements


def main(study, recording):
    settings = yaml.safe_load((study/"settings.yaml").read_text("utf8"))
    saved = next(row for row in (json.loads(line) for line in
                 (study/"environment.jsonl").read_text("utf8").splitlines())
                 if row["recording_id"] == recording and row["distance_m"] == 100)
    conditions = {row["target_snr_db"]: row for row in saved["conditions"]}
    source = next(row for row in settings["cohort"] if row["recording_id"] == recording)
    x, rate = mono(Path(settings["wav_root"])/source["path"])
    noise, noise_rate = mono(ROOT/settings["experiment"]["noise_root"]/saved["noise_file"])
    noise, _ = resample_audio(noise, noise_rate, rate)
    noise = np.resize(np.roll(noise, -saved["noise_offset_samples"]), len(x))
    noise_20 = noise * (rms(x)/rms(noise)*10**(-20/20))
    noise_10 = noise * (rms(x)/rms(noise)*10**(-10/20))
    lofar = read_mode_settings("lofar", settings)
    dsp = settings["demon"]
    low, high = conditions[None]["tonal_group_hz"]
    ref_hz, original_hits, _, bins, _ = measurements(x, rate, dsp, lofar)
    index = next(i for i in range(len(bins)-1) if bins[i] == low and bins[i+1] == high)
    original_hits = original_hits[:,index]
    expected = int(original_hits.sum())
    assert expected == conditions[None]["eligible"]
    torch.set_num_threads(2)
    classifier = AudioClassifier(Path(settings["model"]["model_path"]), settings["model"]["device"])
    filt = butter(4, (10,500), btype="bandpass", fs=rate, output="sos")
    filtered_x = sosfiltfilt(filt,x).astype(np.float32)
    filtered_noise = sosfiltfilt(filt,noise_10).astype(np.float32)
    clean_rms = rms(x)
    scale = clean_rms/rms(x+noise_10)
    band_scale = clean_rms/rms(filtered_x+filtered_noise)
    variants = [
        ("Original", x, None, None, 1.0, False),
        ("20 dB", x, noise_20, 20, 1.0, False),
        ("10 dB", x, noise_10, 10, 1.0, False),
        ("10 dB + bandpass", filtered_x, filtered_noise, 10, 1.0, True),
        ("10 dB + RMS", x, noise_10, 10, scale, False),
        ("10 dB + bandpass + RMS", filtered_x, filtered_noise, 10, band_scale, True),
    ]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = project_settings()["runs_root"]/"robust"/f"snr10-case-{stamp}"
    directory.mkdir(parents=True)
    snapshot = dict(source_study=study.name, recording=recording, truth=saved["truth"],
                    noise_file=saved["noise_file"], noise_offset_samples=saved["noise_offset_samples"],
                    distance_m=100, original_rms=clean_rms, model=classifier.info, lofar=lofar,
                    demon=dsp, bandpass_hz=[10,500], butterworth_order=4, filter="sosfiltfilt",
                    rms_reference="unfiltered clean recording RMS; controlled experiment only")
    (directory/"settings.yaml").write_text(yaml.safe_dump(snapshot,allow_unicode=True),"utf8")
    results=[]
    f, original_db = mean_spectrum(x,rate,lofar)
    band=(f>=low)&(f<=high)
    spectra = {}
    for name, ship, background, target, gain, filtered in variants:
        signal = (ship * gain).astype(np.float32)
        added = None if background is None else (background * gain).astype(np.float32)
        mixed = signal if added is None else signal+added
        hz, hits, _, _, _=measurements(mixed,rate,dsp,lofar)
        prediction=classifier.predict(mixed,rate)
        prediction.pop("segments",None)
        detected=int(np.count_nonzero(original_hits & hits[:,index]))
        actual = None if added is None else float(20*np.log10(rms(signal)/rms(added)))
        _, ship_db=mean_spectrum(signal,rate,lofar)
        group_snr=None
        if added is not None:
            _, noise_db=mean_spectrum(added,rate,lofar)
            _, mix_db=mean_spectrum(mixed,rate,lofar)
            group_snr=float(10*np.log10(np.sum(10**(ship_db[band]/10))/np.sum(10**(noise_db[band]/10))))
            spectra[name]=(ship_db,noise_db,mix_db)
        row=dict(condition=name, target_snr_db=target, actual_snr_db=actual, group_snr_db=group_snr,
                 tonal_group_hz=[low,high], redetected=detected, eligible=expected,
                 modulation_hz=hz, difference_hz=abs(hz-ref_hz) if hz is not None and ref_hz is not None else None,
                 rms_gain=float(gain), bandpass_hz=[10,500] if filtered else None,
                 input_rms=rms(mixed), classifier=prediction)
        if name in ("Original","20 dB","10 dB"):
            old=conditions[target]
            assert old["redetected"]==detected and old["classifier"]["label"]==prediction["label"]
            assert max(abs(old["classifier"]["probabilities"][k]-v) for k,v in prediction["probabilities"].items())<.001
            if target is not None: assert abs(old["actual_snr_db"]-actual)<.1
        results.append(row)
        print(name,actual,group_snr,detected,prediction["label"],prediction["probabilities"],flush=True)
    (directory/"reexperiment.jsonl").write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in results),"utf8")
    flat=[{k:v for k,v in row.items() if k!="classifier"} |
          {"prediction":row["classifier"]["label"],"truth_probability":row["classifier"]["probabilities"][saved["truth"]]} |
          {f"prob_{k}":v for k,v in row["classifier"]["probabilities"].items()} for row in results]
    with (directory/"reexperiment.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    fig, axes=plt.subplots(1,2,figsize=(11,4),sharey=True,layout="constrained")
    for ax,name in zip(axes,("20 dB","10 dB")):
        ship_db,noise_db,mix_db=spectra[name]
        ax.plot(f,ship_db,label="Ship")
        ax.plot(f,noise_db,label="Added background")
        ax.plot(f,mix_db,label="Mixture",alpha=.8)
        ax.axvspan(low,high,color="gold",alpha=.4)
        ax.set(xlim=(max(10,low-25),high+25),xlabel="Frequency (Hz)",title=name)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean digital power (dB re 1)")
    axes[1].legend(fontsize=8)
    fig.savefig(directory/"tonal_masking.png",dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4),layout="constrained")
    width=.18
    positions=np.arange(len(results))
    for i,label in enumerate(classifier.class_names):
        ax.bar(positions+(i-1.5)*width,[r["classifier"]["probabilities"][label] for r in results],width,label=label)
    ax.set(xticks=positions,xticklabels=[r["condition"] for r in results],ylabel="Mean class probability",ylim=(0,1))
    ax.tick_params(axis="x",rotation=15)
    ax.legend()
    fig.savefig(directory/"classification.png",dpi=150)
    plt.close(fig)
    print(directory)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--recording",default="vessel/28")
    args=parser.parse_args()
    main(args.study,args.recording)
