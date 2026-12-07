import json
import csv
import os
import re
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import soundfile as sf
import yaml
from flask import Blueprint, abort, current_app, redirect, render_template, request, send_file, send_from_directory, url_for
from PIL import Image

from dsp import demon
from dsp.explorer_spectrogram import read_mode_settings
from dsp.stft_cache import load_config
from robustness.experiment import run
from robustness.evaluation import largest_changes
from robustness.graphs import graphs_for_mode
from web.classifier_api import _get_classifier
from web.explorer_api import catalog, resolve_recording

bp = Blueprint("lab", __name__)
ROOT = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9), "KST")
GRAPH_MODES = (
    ("stft", "STFT", "주파수 · 0–8,000 Hz"),
    ("logmel", "Log-Mel", "Mel 대역 · 10–8,000 Hz"),
    ("lofar", "LOFAR", "주파수 · 0–500 Hz"),
    ("demon", "DEMON", "변조 주파수"),
)


def graph_modes_for(result):
    lofar = result.get("lofar", {})
    mel = result.get("logmel", {})
    axes = {
        "lofar": f"주파수 · 0–{lofar.get('max_frequency_hz', 500):g} Hz",
        "logmel": f"Mel 대역 · {mel.get('fmin', 10):g}–{mel.get('fmax', 8000):g} Hz",
    }
    return [(mode, label, axes.get(mode, axis)) for mode, label, axis in GRAPH_MODES]


def lofar_palette():
    """Map the stored intensity to Explorer's navy, teal and yellow scale."""
    navy, teal, yellow = (15, 25, 70), (35, 160, 160), (250, 230, 90)
    palette = []
    for index in range(256):
        position = 2 * index / 255
        if position < 1:
            start, end, weight = navy, teal, position
        else:
            start, end, weight = teal, yellow, position - 1
        palette.extend(round(a + (b - a) * weight) for a, b in zip(start, end))
    return palette


LOFAR_PALETTE = lofar_palette()


def runs_root():
    return Path(current_app.config.get("ROBUSTNESS_RUNS_ROOT", ROOT / "runs"))


def latest_condition_study():
    """Only published, complete aggregate evaluations are displayed."""
    for directory in sorted((runs_root() / "robust").glob("condition-study-*"), reverse=True):
        if not all((directory / name).is_file() for name in ("settings.yaml", "conditions.csv", "conditions.png")):
            continue
        try:
            settings = yaml.safe_load((directory / "settings.yaml").read_text("utf8"))
            with (directory / "conditions.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            baseline = next(row for row in rows if not row["distance_m"])
            count = len(settings["cohort"])
            if not count or any(int(row["n"]) != count for row in rows):
                continue
            expected = {(float(d), float(s)) for d in settings["distances_m"] for s in settings["experiment"]["snr_db"]}
            if {(float(row["distance_m"]), float(row["target_snr_db"])) for row in rows if row["distance_m"]} != expected:
                continue
            return dict(id=directory.name, count=count, rows=rows,
                        dataset=settings.get("dataset", settings["cohort"][0]["dataset"]),
                        labels=settings["labels_for_macro_f1"], baseline=baseline,
                        model=settings.get("model", {}).get("run_id"),
                        changes=largest_changes(rows))
        except (OSError, ValueError, KeyError, TypeError, StopIteration, yaml.YAMLError):
            current_app.logger.warning("Could not read complete evaluation %s", directory.name)
    return None


def pending_condition_study(completed_study):
    for directory in sorted((runs_root() / "robust").glob("condition-study-*"), reverse=True):
        if completed_study and directory.name <= completed_study["id"]:
            break
        if (directory / "conditions.png").is_file():
            continue
        try:
            settings = yaml.safe_load((directory / "settings.yaml").read_text("utf8"))
            count = len(settings["cohort"])
            total = count * len(settings["distances_m"])
            log = directory/"environment.jsonl"
            done = 0
            if log.is_file():
                with log.open(encoding="utf8") as stream:
                    done = sum(line.endswith("\n") for line in stream)
            return dict(count=count, done=min(done, total), total=total)
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
            continue
    return None


@bp.get("/robustness/evaluation/<study_id>/<filename>")
def evaluation_asset(study_id, filename):
    if not re.fullmatch(r"condition-study-\d{8}T\d{6,12}Z", study_id) or filename not in ("conditions.png", "conditions.csv"):
        abort(404)
    directory = runs_root() / "robust" / study_id
    if not (directory / "conditions.png").is_file() or not (directory / "conditions.csv").is_file():
        abort(404)
    return send_from_directory(directory, filename, conditional=True)


def run_directory(key):
    root = runs_root()
    directory = root / "robust" / key
    if directory.is_dir():
        return directory
    return root / ("robust-" + key)


def report(run_id):
    try:
        key = uuid.UUID(run_id).hex
    except ValueError:
        abort(404)
    path = run_directory(key) / "environment.jsonl"
    if not path.is_file():
        abort(404)
    return json.loads(path.read_text("utf8"))


def experiment_label(result):
    name = Path(result["recording"]).name
    distance = result["distance_m"]
    created = datetime.fromisoformat(result["created"]).astimezone(KST)
    return f"{name} · {distance:g} m · {created:%m/%d %H:%M:%S} KST"


@bp.route("/robustness", methods=["GET", "POST"])
def robustness():
    config_path = current_app.config.get("ROBUSTNESS_CONFIG", ROOT / "configs/robustness.yaml")
    cfg = yaml.safe_load(Path(config_path).read_text("utf8"))
    noise_dir = ROOT / cfg["noise_root"]
    noises = sorted(p for p in noise_dir.rglob(cfg.get("noise_pattern", "*.wav"))
                    if p.suffix.lower() == ".wav" and p.is_file())
    listing = catalog()
    recordings = [r for r in listing["items"] if r["class"].strip().casefold() != "background"]
    error = None
    if request.method == "POST":
        try:
            path = request.form.get("path","")
            recording = next((r for r in recordings if r["path"] == path), None)
            if recording is None:
                raise ValueError("목록에서 선박 녹음을 선택하세요.")
            if not noises:
                raise ValueError(f"ShipsEar E 배경 WAV를 {noise_dir}에 넣으세요.")
            source = resolve_recording(path)
            distance = float(request.form.get("distance",""))
            if not distance.is_integer() or not cfg["reference_distance_m"] <= distance <= cfg["max_distance_m"]:
                raise ValueError("설정된 거리 범위에서 1 m 단위로 입력하세요.")
            distance = int(distance)
            clf, model_error = None, None
            try:
                clf, _ = _get_classifier()
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                model_error = str(exc)
            root = runs_root() / "robust"
            root.mkdir(parents=True, exist_ok=True)
            key = uuid.uuid4().hex
            with tempfile.TemporaryDirectory(dir=root) as staging:
                directory = Path(staging)
                dsp_cfg = demon.read_settings()
                stft_cfg = load_config()
                lofar = read_mode_settings("lofar", stft_cfg)
                mel = read_mode_settings("logmel", stft_cfg)
                stft_cfg = dict(stft_cfg, lofar=lofar, logmel=mel)
                data = run(source, noises, distance, cfg, dsp_cfg, directory, clf, model_error, lofar=lofar)
                data.update(run_id=key, recording=path, recording_id=recording["recording_id"],
                            dataset=recording["dataset"], created=datetime.now(timezone.utc).isoformat(),
                            model=clf.info if clf else None, demon_max_hz=dsp_cfg["modulation_range_hz"][1],
                            lofar=lofar, logmel=mel)
                settings = dict(run_id=key, experiment=cfg, recording=path, recording_id=recording["recording_id"],
                                distance_m=distance, dataset=recording["dataset"],
                                noise_file=data["noise_file"], noise_path=data["noise_path"],
                                noise_offset_samples=data["noise_offset_samples"], tonal_detection=data["tonal_detection"],
                                wav_root=str(current_app.config["AUDIO_ROOT"]), catalog_csv=str(current_app.config["RECORDINGS_CSV"]),
                                demon=dsp_cfg, stft_analysis=stft_cfg, model=data["model"])
                (directory/"settings.yaml").write_text(yaml.safe_dump(settings), "utf8")
                (directory/"environment.jsonl").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n","utf8")
                os.replace(directory, root/key)
            return redirect(url_for(".robustness", run=key, _anchor="experiment-results"), code=303)
        except (ValueError, OSError, sf.LibsndfileError) as exc:
            error = str(exc)
    selected = report(request.args["run"]) if request.method == "GET" and request.args.get("run") else {}
    if selected:
        selected["display_name"] = experiment_label(selected)
    study = latest_condition_study()
    return render_template("robustness.html", page="lab.robustness", title="환경 변화 실험", cfg=cfg,
                           recordings=recordings, run=selected, graph_modes=graph_modes_for(selected),
                           study=study, pending_study=pending_condition_study(study),
                           selected_path=request.form.get("path", selected.get("recording")),
                           selected_distance=request.form.get("distance", f"{selected.get('distance_m', cfg['reference_distance_m']):g}"),
                           noise_dir=noise_dir if not noises else None, notices=listing["notices"], error=error), 400 if error else 200


@bp.get("/robustness/results/<key>/<int:index>.<ext>")
def asset(key,index,ext):
    if len(key) != 32 or any(c not in "0123456789abcdef" for c in key) or index not in range(4) or ext not in ("png","wav"):
        abort(404)
    directory = run_directory(key)
    if ext == "wav":
        return send_from_directory(directory, f"{index}.wav", conditional=True)

    mode = request.args.get("mode", "lofar")
    if mode not in {key for key, _, _ in GRAPH_MODES} or not directory.is_dir():
        abort(404)
    try:
        if mode != "lofar":
            directory = graphs_for_mode(directory, mode)
        path = directory / f"{index}.png"
        modified = path.stat().st_mtime
        with Image.open(path) as image:
            colored = image.convert("L")
            colored.putpalette(LOFAR_PALETTE)
            output = BytesIO()
            colored.save(output, format="PNG")
    except FileNotFoundError:
        abort(404)
    except (ValueError, OSError, sf.LibsndfileError):
        current_app.logger.exception("Could not generate %s graph for %s", mode, key)
        abort(422)
    output.seek(0)
    return send_file(output, mimetype="image/png", last_modified=modified, conditional=True)
