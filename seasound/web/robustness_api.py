import json
import os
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
from dsp.stft_cache import load_config
from robustness.experiment import run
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


def report(run_id):
    try:
        key = uuid.UUID(run_id).hex
    except ValueError:
        abort(404)
    path = runs_root() / ("robust-" + key) / "environment.jsonl"
    if not path.is_file():
        abort(404)
    return json.loads(path.read_text("utf8"))


def experiment_label(result):
    name = Path(result["recording"]).name
    distance = result["distance_m"]
    created = datetime.fromisoformat(result["created"]).astimezone(KST)
    return f"{name} · {distance:g} m · {created:%m/%d %H:%M:%S} KST"


def saved_experiments():
    history = []
    for path in runs_root().glob("robust-*/environment.jsonl"):
        try:
            result = json.loads(path.read_text("utf8"))
            history.append((result["created"], result["run_id"], experiment_label(result)))
        except (OSError, KeyError, ValueError, TypeError):
            current_app.logger.warning("Could not read experiment metadata from %s", path)
    history.sort(reverse=True)
    return [{"id": run_id, "label": label} for _, run_id, label in history]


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
            if not any(r["path"] == path for r in recordings):
                raise ValueError("목록에서 선박 녹음을 선택하세요.")
            if not noises:
                raise ValueError(f"ShipsEar E 배경 WAV를 {noise_dir}에 넣으세요.")
            source = resolve_recording(path)
            distance = float(request.form.get("distance",""))
            clf, model_error = None, None
            try:
                clf, _ = _get_classifier()
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                model_error = str(exc)
            root = runs_root()
            root.mkdir(parents=True, exist_ok=True)
            key = uuid.uuid4().hex
            with tempfile.TemporaryDirectory(dir=root) as staging:
                directory = Path(staging)
                dsp_cfg = demon.read_settings()
                stft_cfg = load_config()
                data = run(source, noises, distance, cfg, dsp_cfg, directory, clf, model_error)
                data.update(run_id=key, recording=path, created=datetime.now(timezone.utc).isoformat(),
                            model=clf.info if clf else None, demon_max_hz=dsp_cfg["modulation_range_hz"][1])
                settings = dict(experiment=cfg, demon=dsp_cfg, stft_analysis=stft_cfg)
                (directory/"settings.yaml").write_text(yaml.safe_dump(settings), "utf8")
                (directory/"environment.jsonl").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n","utf8")
                os.replace(directory, root/("robust-"+key))
            return redirect(url_for(".robustness", run=key, _anchor="experiment-results"), code=303)
        except (ValueError, OSError, sf.LibsndfileError) as exc:
            error = str(exc)
    results = [report(request.args[k]) for k in ("run","compare") if request.args.get(k)]
    for result in results:
        result["display_name"] = experiment_label(result)
    selected = results[0] if results else {}
    return render_template("robustness.html", page="lab.robustness", title="환경 변화 실험", cfg=cfg,
                           recordings=recordings, results=results, history=saved_experiments(), graph_modes=GRAPH_MODES,
                           selected_path=request.form.get("path", selected.get("recording")),
                           selected_distance=request.form.get("distance", f"{selected.get('distance_m', cfg['reference_distance_m']):g}"),
                           noise_dir=noise_dir if not noises else None, notices=listing["notices"], error=error), 400 if error else 200


@bp.get("/robustness/results/<key>/<int:index>.<ext>")
def asset(key,index,ext):
    if len(key) != 32 or any(c not in "0123456789abcdef" for c in key) or index not in range(4) or ext not in ("png","wav"):
        abort(404)
    directory = runs_root() / ("robust-" + key)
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
