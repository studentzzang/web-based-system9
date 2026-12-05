"""Compare matched VTUAD test recordings with the deployed Lab analysis and model."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

from data_io.loader import WAV_ROOT
from dsp import demon
from dsp.explorer_spectrogram import read_mode_settings
from ml.infer import AudioClassifier
from robustness.experiment import run

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, labels):
    values = [r["difference_hz"] for r in rows if r["difference_hz"] is not None]
    hits = sum(r["redetected"] for r in rows)
    eligible = sum(r["eligible"] for r in rows)
    snrs = [r["actual_snr_db"] for r in rows if r["actual_snr_db"] is not None]
    return dict(n=len(rows), redetected=hits, eligible=eligible, tonal_rate=hits/eligible if eligible else None,
                demon_n=len(values), mean_difference_hz=np.mean(values) if values else None,
                macro_f1=f1_score([r["truth"] for r in rows], [r["prediction"] for r in rows],
                                  labels=labels, average="macro", zero_division=0),
                mean_actual_snr_db=np.mean(snrs) if snrs else None)


def write_class_comparison(out, rows, labels):
    groups = {}
    for row in rows:
        key = row["distance_m"], row["target_snr_db"], row["truth"]
        groups.setdefault(key, []).append(row)
    results = []
    for (distance, target, label), group in groups.items():
        metrics = summarize(group, labels)
        results.append(dict(distance_m=distance, target_snr_db=target, vessel_class=label,
                            n=len(group), correct=sum(r["prediction"] == label for r in group),
                            redetected=metrics["redetected"], eligible=metrics["eligible"],
                            tonal_rate=metrics["tonal_rate"], demon_n=metrics["demon_n"],
                            mean_difference_hz=metrics["mean_difference_hz"]))
    write_csv(out/"by_class.csv", results)


def main():
    cfg = yaml.safe_load((ROOT/"configs/robustness.yaml").read_text("utf8"))
    web = yaml.safe_load((ROOT/"configs/web.yaml").read_text("utf8"))
    dsp = demon.read_settings()
    lofar = read_mode_settings("lofar")
    model = ROOT / web["model_path"]
    torch.set_num_threads(2)
    clf = AudioClassifier(model, web["device"])
    labels = [x for x in clf.class_names if x != "Background"]
    test_ids = {r["recording_id"] for r in read_csv(model.parent/"test_predictions_recording.csv")}
    catalog = [r for r in read_csv(ROOT/"data/catalog.csv") if r["split"] == "test"
               and r["dataset"] == "VTUAD" and r["recording_id"] in test_ids]
    selected = []
    for label in labels:
        pool = sorted((r for r in catalog if r["unified_label"] == label),
                      key=lambda r: (float(r["duration_sec"]), r["recording_id"]))
        if len(pool) < 2:
            raise ValueError(f"Need two test recordings for {label}")
        selected.extend(pool[:2])
    noise = sorted((ROOT/cfg["noise_root"]).glob(cfg["noise_pattern"]))
    distances = [100, 1000, 5000]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT/"runs"/"robust"/f"condition-study-{stamp}"
    out.mkdir(parents=True)
    settings = dict(experiment=cfg, demon=dsp, lofar=lofar, model=clf.info, distances_m=distances,
                    cohort=selected, labels_for_macro_f1=labels, selection="two shortest test clips per vessel class")
    (out/"settings.yaml").write_text(yaml.safe_dump(settings, allow_unicode=True), "utf8")
    rows = []
    for r in selected:
        for distance in distances:
            with TemporaryDirectory(dir=out) as temp:
                result = run(WAV_ROOT/r["path"], noise, distance, cfg, dsp, Path(temp), clf, lofar=lofar)
            result.update(recording_id=r["recording_id"], truth=r["unified_label"])
            with (out/"environment.jsonl").open("a", encoding="utf8") as log:
                log.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+"\n")
            for c in result["conditions"]:
                if c["index"] == 0 and distance != distances[0]:
                    continue
                if c["index"] and abs(c["actual_snr_db"]-c["expected_snr_at_distance_db"]) > .1:
                    raise ValueError("SNR mismatch")
                rows.append(dict(recording_id=r["recording_id"], truth=r["unified_label"],
                                 prediction=c["classifier"]["label"], distance_m=distance if c["index"] else None,
                                 **{k:c[k] for k in ("target_snr_db","actual_snr_db","redetected","eligible","difference_hz")}))
            print(r["recording_id"], distance, flush=True)
    write_csv(out/"recordings.csv", rows)
    write_class_comparison(out, rows, labels)
    summary = []
    for distance, target in [(None,None)]+[(d,s) for d in distances for s in cfg["snr_db"]]:
        group = [r for r in rows if r["distance_m"] == distance and r["target_snr_db"] == target]
        assert len(group) == len(selected)
        summary.append(dict(distance_m=distance, target_snr_db=target, **summarize(group, labels)))
    write_csv(out/"conditions.csv", summary)
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax, key, title in zip(axes, ["tonal_rate","mean_difference_hz","macro_f1"],
                              ["LOFAR redetection (fraction)","DEMON mean absolute shift (Hz)","Vessel-class Macro F1"]):
        for distance in distances:
            group = [r for r in summary if r["distance_m"] == distance]
            ax.plot([r["target_snr_db"] for r in group], [r[key] for r in group], "o-", label=f"{distance} m")
        ax.axhline(summary[0][key], ls="--", color="black", label="Original")
        ax.set(title=title, xlabel="SNR at 100 m (dB)", xticks=cfg["snr_db"], xlim=(21,-1))
        ax.grid(alpha=.2)
    axes[-1].legend()
    fig.savefig(out/"conditions.png", dpi=150)
    print(out)


if __name__ == "__main__":
    main()
