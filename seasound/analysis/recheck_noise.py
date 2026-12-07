"""At the far distance, lower the noise by the same loss as the source."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from analysis.robustness_conditions import ROOT
from data_io.project_config import project_settings
from dsp.explorer_spectrogram import read_mode_settings
from ml.infer import AudioClassifier
from robustness.experiment import run
from sim.propagation import transmission_loss_db


def main(directory, recording_id):
    settings = yaml.safe_load((directory/"settings.yaml").read_text("utf8"))
    cfg = dict(settings["experiment"])
    ref = cfg["reference_distance_m"]
    distance = max(settings["distances_m"])
    freq = cfg["frequency_hz"]
    loss = transmission_loss_db(distance, freq, ref) - transmission_loss_db(ref, freq, ref)
    target = max(cfg["snr_db"])
    cfg["snr_db"] = [target + loss]
    recording = next(r for r in settings["cohort"] if r["recording_id"] == recording_id)
    torch.set_num_threads(2)
    clf = AudioClassifier(settings["model"]["model_path"], settings["model"]["device"])
    with TemporaryDirectory(dir=directory) as temp:
        result = run(Path(settings.get("wav_root", project_settings()["wav_root"]))/recording["path"], sorted((ROOT/cfg["noise_root"]).glob(cfg["noise_pattern"])),
                     distance, cfg, settings["demon"], Path(temp), clf,
                     lofar=read_mode_settings("lofar", settings))
    result.update(recording_id=recording_id, truth=recording["unified_label"], experiment=cfg,
                  intervention="reduce background amplitude by the same loss as the vessel signal")
    (directory/"noise_control.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("recording_id")
    args = parser.parse_args()
    main(args.directory, args.recording_id)
