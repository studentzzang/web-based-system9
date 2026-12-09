"""Read-only experiment list, comparison page and result downloads."""
import json
import os
from pathlib import Path

import yaml
from flask import Blueprint, abort, current_app, render_template, request, send_file

from logging_utils.experiment_runs import MODULES, catalog


bp = Blueprint("experiments", __name__)
ROOT = Path(__file__).resolve().parents[1]

MODULE_ACTIONS = {
    "explorer": ("explorer", "Explorer에서 분석 실행", "녹음을 불러오고 분석 또는 시각화를 실행하면 결과가 자동 저장됩니다."),
    "classifier": ("classifier", "Classifier에서 분류 실행", "새 WAV를 업로드해 분류하면 추론 로그가 저장됩니다."),
    "traffic": ("traffic", "Traffic Map에서 실험 실행", "관측 시각과 선종 필터를 선택한 뒤 현재 상태 저장을 누르세요."),
    "simulator": ("simulator", "Simulator에서 실험 실행", "청음기 위치·반경·시간을 지정한 뒤 현재 결과 저장을 누르세요."),
    "robustness": ("lab.robustness", "Robustness Lab에서 실험 실행", "녹음과 거리를 선택해 실험을 실행하면 결과가 자동 저장됩니다."),
}

BATCH_COMMANDS = {
    ("explorer", "spectra"): "python -m analysis.class_spectra --split test",
    ("explorer", "performance"): "python -m analysis.visualization_performance",
    ("explorer", "dataset"): "python -m analysis.dataset_preprocess_comparison",
    ("explorer", "validation"): "python -m analysis.numerical_validation",
    ("classifier", "training"): "python -m ml.train --config configs/train.yaml",
    ("traffic", "ais-clean"): "python scripts/build_ais.py --config configs/traffic.yaml",
    ("robustness", "study"): "python -m analysis.robustness_conditions",
    ("robustness", "background-case"): "python -m analysis.background_modulation_case <종합평가폴더> --recording vessel/102 --replacement background/2",
    ("robustness", "snr-case"): "python -m analysis.snr10_case <종합평가폴더> --recording vessel/28",
}


def selection():
    module = request.args.get("module", "robustness")
    if module not in MODULES:
        abort(404)
    label, kinds = MODULES[module]
    kind = request.args.get("kind")
    if kind not in kinds:
        kind = "inference" if module == "classifier" else next(iter(kinds))
    return module, label, kinds, kind


def available_runs(module, kind):
    config = current_app.config
    root = Path(config["RUNS_ROOT"])
    log = ROOT / "logs/inference.jsonl"
    if module == "classifier" and kind == "inference":
        path = Path(config.get("CLASSIFIER_CONFIG", os.environ.get(
            "SEASOUND_CLASSIFIER_CONFIG", ROOT / "configs/web.yaml")))
        try:
            log = ROOT / yaml.safe_load(path.read_text("utf8")).get("log_path", "logs/inference.jsonl")
        except (OSError, ValueError, AttributeError, yaml.YAMLError):
            pass
    return catalog(module, kind, root=root, map_root=Path(config["SIMULATOR_RUNS_ROOT"]),
                   robust_root=Path(config["ROBUSTNESS_RUNS_ROOT"]),
                   explorer_root=Path(config["EXPLORER_LOG_ROOT"]), inference_log=log)


def display(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if isinstance(value, dict):
        return "\n".join(f"{key} {display(item)}" for key, item in value.items())
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            return ", ".join(value) or "—"
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def comparison_rows(left, right):
    keys = list(dict.fromkeys([*left, *right]))
    rows = []
    for key in keys:
        a, b = left.get(key), right.get(key)
        delta = ""
        if isinstance(a, dict) and isinstance(b, dict):
            delta = "\n".join(f"{metric.replace('(%)', '(%p)')} {change}"
                              for metric, _, _, change, _ in comparison_rows(a, b) if change)
        elif (isinstance(a, (int, float)) and not isinstance(a, bool) and
              isinstance(b, (int, float)) and not isinstance(b, bool)):
            difference = round(b - a, 4)
            delta = f"{difference:+.4f}".rstrip("0").rstrip(".") if difference else "0"
        rows.append((key, display(a), display(b), delta, a != b))
    return rows


def flatten_settings(config, prefix=""):
    leaves = {}
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            leaves.update(flatten_settings(value, name))
        else:
            leaves[name] = value
    return leaves


def settings_differences(a, b):
    if not a or not b:
        return []
    rows = comparison_rows(flatten_settings(a.config), flatten_settings(b.config))
    return [(key, f"{left[:180]} …" if len(left) > 180 else left,
             f"{right[:180]} …" if len(right) > 180 else right, delta, different)
            for key, left, right, delta, different in rows if different]


@bp.get("/experiments")
def index():
    module, label, kinds, kind = selection()
    runs = available_runs(module, kind)
    query = request.args.get("q", "").strip()[:200]
    if query:
        needle = query.casefold()
        runs = [r for r in runs if needle in f"{r.key} {r.title}".casefold()]
    by_key = {r.key: r for r in runs}
    first = request.args.get("a")
    second = request.args.get("b")
    a = by_key.get(first) if first is not None else (runs[0] if runs else None)
    b = by_key.get(second) if second is not None else (runs[1] if len(runs) > 1 else None)
    error = None
    if (first and a is None) or (second and b is None):
        error = "선택한 실험을 찾을 수 없습니다. 목록에서 다시 선택하세요."
    elif a and b and a.key == b.key:
        error = "서로 다른 두 실험을 선택하세요."
        b = None
    page = max(1, request.args.get("p", 1, type=int))
    page_size = 25
    pages = max(1, (len(runs) + page_size - 1) // page_size)
    page = min(pages, page)
    return render_template(
        "experiments.html", title="실험 관리", page="experiments.index",
        modules=MODULES, module=module, module_label=label, kinds=kinds, kind=kind, query=query,
        action=MODULE_ACTIONS[module], batch_command=BATCH_COMMANDS.get((module, kind)),
        runs=runs, visible=runs[(page-1)*page_size:page*page_size], current_page=page, pages=pages,
        a=a, b=b, error=error, summary=comparison_rows(a.summary if a else {}, b.summary if b else {}),
        conditions=comparison_rows(a.conditions if a else {}, b.conditions if b else {}),
        changed_settings=settings_differences(a, b),
        different_cohorts=bool(a and b and kind == "study" and a.config.get("cohort") != b.config.get("cohort")),
        configs=[yaml.safe_dump(r.config, allow_unicode=True, sort_keys=False) if r else "" for r in (a, b)],
    )


@bp.get("/experiments/file/<filename>")
def asset(filename):
    module, _, _, kind = selection()
    run_id = request.args.get("run", "")
    for run in available_runs(module, kind):
        if run.key == run_id and filename in run.files:
            path = run.files[filename]
            download = path.suffix.lower() not in (".png", ".wav")
            return send_file(path.resolve(), as_attachment=download, conditional=True, download_name=filename)
    abort(404)
