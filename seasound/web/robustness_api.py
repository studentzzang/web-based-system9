import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf
import yaml
from flask import Blueprint, abort, current_app, redirect, render_template, request, send_from_directory, url_for

from dsp import demon
from robustness.experiment import run
from web.classifier_api import _get_classifier
from web.explorer_api import catalog, resolve_recording

bp = Blueprint("lab", __name__)
ROOT = Path(__file__).resolve().parents[1]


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
                data = run(source, noises, distance, cfg, dsp_cfg, directory, clf, model_error)
                data.update(run_id=key, recording=path, created=datetime.now(timezone.utc).isoformat(),
                            model=clf.info if clf else None)
                (directory/"settings.yaml").write_text(yaml.safe_dump(dict(experiment=cfg, demon=dsp_cfg)), "utf8")
                (directory/"environment.jsonl").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n","utf8")
                os.replace(directory, root/("robust-"+key))
            return redirect(url_for(".robustness", run=key), code=303)
        except (ValueError, OSError, sf.LibsndfileError) as exc:
            error = str(exc)
    results = [report(request.args[k]) for k in ("run","compare") if request.args.get(k)]
    history = sorted(runs_root().glob("robust-*/environment.jsonl"), key=lambda p:p.stat().st_mtime, reverse=True)
    return render_template("robustness.html", page="lab.robustness", title="환경 변화 실험", cfg=cfg,
                           recordings=recordings, results=results, history=[p.parent.name[7:] for p in history],
                           noise_dir=noise_dir if not noises else None, notices=listing["notices"], error=error), 400 if error else 200


@bp.get("/robustness/results/<key>/<int:index>.<ext>")
def asset(key,index,ext):
    if len(key) != 32 or any(c not in "0123456789abcdef" for c in key) or index not in range(4) or ext not in ("png","wav"):
        abort(404)
    return send_from_directory(runs_root()/("robust-"+key), f"{index}.{ext}", conditional=True)
