"""Compare matched test recordings with the deployed Lab analysis and model."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

from data_io.project_config import project_settings
from dsp import demon
from dsp.explorer_spectrogram import read_mode_settings
from ml.infer import AudioClassifier
from robustness.experiment import run_distances, tonal_detection_settings
from robustness.evaluation import write_report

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


def condition_rows(result, first_distance):
    distance = result["distance_m"]
    for condition in result["conditions"]:
        if condition["index"] == 0 and distance != first_distance:
            continue
        if condition["index"] and abs(condition["actual_snr_db"]-condition["expected_snr_at_distance_db"]) > .1:
            raise ValueError("SNR mismatch")
        yield dict(recording_id=result["recording_id"], truth=result["truth"],
                   prediction=condition["classifier"]["label"],
                   distance_m=distance if condition["index"] else None,
                   **{k:condition[k] for k in ("target_snr_db","actual_snr_db","redetected","eligible","difference_hz")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=0, help="0 uses all eligible test recordings")
    parser.add_argument("--resume", type=Path, help="resume an interrupted study using identical settings")
    args = parser.parse_args()
    if args.per_class < 0:
        parser.error("--per-class must be nonnegative")
    project = project_settings()
    cfg = yaml.safe_load((ROOT/"configs/robustness.yaml").read_text("utf8"))
    web = yaml.safe_load(Path(os.environ.get("SEASOUND_CLASSIFIER_CONFIG", ROOT/"configs/web.yaml")).read_text("utf8"))
    dsp = demon.read_settings()
    lofar = read_mode_settings("lofar")
    model = ROOT / web["model_path"]
    torch.set_num_threads(2)
    clf = AudioClassifier(model, web["device"])
    labels = [x for x in clf.class_names if x != "Background"]
    test_ids = {r["recording_id"] for r in read_csv(model.parent/"test_predictions_recording.csv")}
    catalog = [r for r in read_csv(project["catalog_csv"]) if r["split"] == "test"
               and r["dataset"] == project["dataset"] and r["recording_id"] in test_ids]
    selected = []
    for label in labels:
        pool = sorted((r for r in catalog if r["unified_label"] == label),
                      key=lambda r: (float(r["duration_sec"]), r["recording_id"]))
        if not pool:
            raise ValueError(f"No matching test recordings for {label}")
        selected.extend(pool[:args.per_class] if args.per_class else pool)
    noise = sorted((ROOT/cfg["noise_root"]).glob(cfg["noise_pattern"]))
    distances = cfg.get("evaluation_distances_m", [100, 1000, 5000])
    if not distances or len(set(distances)) != len(distances):
        raise ValueError("Evaluation distances must be distinct and nonempty")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    settings = dict(experiment=cfg, demon=dsp, lofar=lofar, tonal_detection=tonal_detection_settings(lofar),
                    model=clf.info, distances_m=distances,
                    dataset=project["dataset"], wav_root=str(project["wav_root"]), catalog_csv=str(project["catalog_csv"]),
                    cohort=selected, labels_for_macro_f1=labels,
                    selection=f"{args.per_class} shortest per class" if args.per_class else "all matching test vessel recordings")
    out = args.resume if args.resume is not None else project["runs_root"]/"robust"/f"condition-study-{stamp}"
    rows = []
    completed = set()
    if args.resume is not None:
        saved = yaml.safe_load((out/"settings.yaml").read_text("utf8"))
        # Older studies already used these constants, but did not store them.
        saved.setdefault("tonal_detection", settings["tonal_detection"])
        if saved != settings:
            raise ValueError("Resume requires the same model, dataset, cohort and analysis settings")
        log_path = out/"environment.jsonl"
        if log_path.is_file():
            with log_path.open(encoding="utf8") as log:
                for line in log:
                    result = json.loads(line)
                    key = (result["recording_id"], result["distance_m"])
                    if key in completed:
                        raise ValueError(f"Duplicate recorded condition: {key}")
                    completed.add(key)
                    rows.extend(condition_rows(result, distances[0]))
    else:
        out.mkdir(parents=True)
        (out/"settings.yaml").write_text(yaml.safe_dump(settings, allow_unicode=True), "utf8")
    for r in selected:
        missing = [d for d in distances if (r["recording_id"], d) not in completed]
        if not missing:
            continue
        for result in run_distances(project["wav_root"]/r["path"], noise, missing, cfg, dsp, clf, lofar=lofar):
            distance = result["distance_m"]
            result.update(run_id=out.name, recording=r["path"], recording_id=r["recording_id"],
                          dataset=r["dataset"], truth=r["unified_label"])
            with (out/"environment.jsonl").open("a", encoding="utf8") as log:
                log.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+"\n")
            rows.extend(condition_rows(result, distances[0]))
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
    write_report(out, settings, summary)
    print(out)


if __name__ == "__main__":
    main()
