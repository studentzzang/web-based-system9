# -*- coding: utf-8 -*-
"""web/classifier_api.py — Classifier 블루프린트 (WAV 업로드 -> 통합 클래스 판정)

app.py 에 두 줄 추가:
  from web.classifier_api import classifier_bp
  app.register_blueprint(classifier_bp)

API:
  GET  /api/classifier/model                현재 모델 정보 (어떤 best.pt 인지)
  POST /api/classifier/predict              form-data 'file' = WAV  -> 판정 JSON
  GET  /api/classifier/recordings           서버 녹음 목록 (catalog.csv 의 정답·split 포함)
       ?split=test&label=Cargo&q=검색어&model_classes=1&offset=0&limit=100
  POST /api/classifier/predict_recording    JSON {"path": 목록의 path}  -> 판정 + 정답 비교
  GET  /api/classifier/gradcam/<이름>.png   Grad-CAM 그림 (판정 결과의 gradcam.url)

Grad-CAM: 판정 후 '예측 클래스로 가장 확신한 5초 구간'에 대해 계산해 logs/gradcam/ 에 PNG 로 저장하고
          응답의 gradcam 항목과 추론 로그의 gradcam_path 에 남긴다. (목록 전체 판정(brief)에서는 생략)

모델 교체: configs/web.yaml 의 model_path 만 바꾸면, 다음 요청 때 자동으로 새 모델을 읽는다 (서버 재시작 불필요).

속도: web.yaml 의 max_segments (예: 32) 를 두면 긴 녹음은 고르게 뽑은 그 개수의 구간만 판정한다 (없거나 0 = 전체).
캐시: 서버 녹음 판정 결과는 logs/predict_cache.jsonl 에 저장되어, 같은 모델·같은 녹음·같은 max_segments 면
      다시 계산하지 않고 바로 돌려준다 (서버를 다시 켜도 유지). {"refresh": true} 로 다시 계산.
"""
import hashlib
import io
import json
import re
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf
import yaml
from flask import Blueprint, abort, current_app, jsonify, request, send_from_directory

from web.explorer_api import audio_root, resolve_recording

ROOT = Path(__file__).resolve().parents[1]
classifier_bp = Blueprint("classifier_api", __name__)

_state = {"cfg_mtime": None, "cfg": None, "clf": None, "model_path": None, "error": None}
_lock = threading.Lock()
_rec_cache = {"key": None, "items": None}
_rec_lock = threading.Lock()
_pred_cache = {"loaded": False, "items": {}}
_pred_lock = threading.Lock()


GRADCAM_DIR = ROOT / "logs" / "gradcam"


def _gradcam(clf, res, source_id, get_audio):
    """예측 클래스 확률이 가장 높은 구간의 Grad-CAM. 같은 모델·녹음·구간이면 저장된 그림 재사용."""
    segs = res.get("segments") or []
    if not segs:
        return None
    best = max(segs, key=lambda s: s["probabilities"].get(res["label"], 0))
    key = f"{clf.info['run_id']}|{source_id}|{best['start_sec']}|{res['label']}"
    name = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16] + ".png"
    out = GRADCAM_DIR / name
    meta_path = out.with_suffix(".json")
    if out.exists() and meta_path.exists():
        info = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
        audio, sr = get_audio()
        info = clf.explain(audio, sr, best["start_sec"], res["label"], out)
        meta_path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return {**info, "url": f"/api/classifier/gradcam/{name}",
            "path": out.relative_to(ROOT).as_posix()}


@classifier_bp.get("/api/classifier/gradcam/<name>")
def gradcam_image(name):
    if not re.fullmatch(r"[0-9a-f]{16}\.png", name):
        abort(404)
    return send_from_directory(GRADCAM_DIR, name, mimetype="image/png", max_age=3600)


def _max_segments(cfg):
    v = cfg.get("max_segments")
    return int(v) if v else None


def _cache_key(run_id, rel, max_seg):
    return f"{run_id}|{rel}|{max_seg or 'all'}"


def _cache_path():
    return ROOT / "logs" / "predict_cache.jsonl"


def _cache_load():
    with _pred_lock:
        if not _pred_cache["loaded"]:
            p = _cache_path()
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    try:
                        rec = json.loads(line)
                        _pred_cache["items"][rec["key"]] = rec["result"]
                    except (json.JSONDecodeError, KeyError):
                        continue
            _pred_cache["loaded"] = True
        return _pred_cache["items"]


def _cache_put(key, result):
    _cache_load()
    with _pred_lock:
        _pred_cache["items"][key] = result
        p = _cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")


def _cfg_path():
    return Path(current_app.config.get(
        "CLASSIFIER_CONFIG", os.environ.get("SEASOUND_CLASSIFIER_CONFIG", ROOT / "configs" / "web.yaml")))


def _get_classifier():
    """설정 파일이 바뀌었으면 다시 읽고, model_path 가 바뀌었으면 모델을 다시 로딩."""
    path = _cfg_path()
    with _lock:
        mtime = path.stat().st_mtime
        if mtime != _state["cfg_mtime"]:
            _state["cfg"] = yaml.safe_load(path.read_text(encoding="utf-8"))
            _state["cfg_mtime"] = mtime
        cfg = _state["cfg"]
        model_path = (ROOT / cfg["model_path"]).resolve()
        if model_path != _state["model_path"]:
            if not model_path.exists():
                raise FileNotFoundError(f"모델 파일이 없습니다: {model_path}. "
                                        f"{path.name} 의 model_path 를 확인하세요.")
            from ml.infer import AudioClassifier  # torch 로딩은 첫 요청 때만
            t0 = time.perf_counter()
            _state["clf"] = AudioClassifier(model_path, cfg.get("device", "auto"))
            _state["model_path"] = model_path
            _log(cfg, {"event": "model_loaded", **_state["clf"].info,
                       "load_sec": round(time.perf_counter() - t0, 2)})
        return _state["clf"], cfg


def _log(cfg, record):
    log_path = ROOT / cfg.get("log_path", "logs/inference.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "event": "inference", **record}
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


@classifier_bp.get("/api/classifier/model")
def model_info():
    try:
        clf, _ = _get_classifier()
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify(clf.info)


@classifier_bp.post("/api/classifier/predict")
def predict():
    t0 = time.perf_counter()
    try:
        clf, cfg = _get_classifier()
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    max_mb = int(cfg.get("max_upload_mb", 50))

    def fail(msg, code, **extra):
        _log(cfg, {"status": "rejected", "error": msg, **extra})
        return jsonify({"error": msg}), code

    up = request.files.get("file")
    if up is None or not up.filename:
        return fail("파일이 없습니다 (form 필드 이름: file)", 400)
    name = up.filename
    if not name.lower().endswith(".wav"):
        return fail("WAV 파일만 받습니다", 400, input_file=name)
    data = up.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        return fail(f"{max_mb}MB 이하만 받습니다", 413, input_file=name)
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return fail("WAV 형식이 아닙니다", 400, input_file=name)
    try:
        res = clf.predict_bytes(data, min_duration_sec=float(cfg.get("min_duration_sec", 1.0)),
                                max_segments=_max_segments(cfg))
    except ValueError as e:
        return fail(str(e), 400, input_file=name)
    except Exception as e:
        return fail(f"읽을 수 없는 WAV입니다: {e}", 400, input_file=name)
    try:
        res["gradcam"] = _gradcam(clf, res, "upload:" + hashlib.sha256(data).hexdigest(),
                                  lambda: sf.read(io.BytesIO(data), dtype="float32", always_2d=False))
    except Exception as e:  # Grad-CAM 실패해도 판정 결과는 돌려줌
        res["gradcam"] = None
        res["gradcam_error"] = str(e)
    res["response_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    res["model"] = {"run_id": clf.info["run_id"], "n_fft": clf.info["n_fft"]}
    _log(cfg, {"status": "ok", "input_file": name, "input_bytes": len(data),
               "input_sha256": hashlib.sha256(data).hexdigest(),
               "model_run_id": clf.info["run_id"], "model_path": clf.info["model_path"],
               "label": res["label"], "probabilities": res["probabilities"],
               "duration_sec": res["duration_sec"], "n_segments": res["n_segments"],
               "padded": res["padded"], "gradcam_path": (res.get("gradcam") or {}).get("path"),
               "gradcam_segment": [(res.get("gradcam") or {}).get("start_sec"), (res.get("gradcam") or {}).get("end_sec")],
               "inference_ms": res["elapsed_ms"], "response_ms": res["response_ms"]})
    return jsonify(res)


# ---------------- 서버 녹음 (catalog.csv 대조) ----------------

def _recording_index():
    """AUDIO_ROOT 아래 WAV 와 catalog.csv 를 '폴더/파일명'(예: vessel/0.wav)으로 맞춰 목록을 만든다.

    catalog 의 path 는 ./vessel/0.wav 형식이고 실제 WAV 는 AUDIO_ROOT 아래 어느 깊이에 있어도 된다.
    catalog.csv 나 WAV 폴더가 바뀌면 다시 만든다.
    """
    root = audio_root()
    csv_path = Path(current_app.config.get("RECORDINGS_CSV", ROOT / "data" / "catalog.csv"))
    if not csv_path.is_file():
        raise FileNotFoundError(f"catalog.csv 가 없습니다: {csv_path}")
    key = (str(root), str(csv_path), csv_path.stat().st_mtime_ns,
           root.stat().st_mtime_ns if root.is_dir() else 0)
    with _rec_lock:
        if _rec_cache["key"] == key:
            return _rec_cache["items"]
        import csv
        files = {}
        if root.is_dir():
            for f in root.rglob("*"):
                if f.suffix.lower() == ".wav" and f.is_file():
                    files[f"{f.parent.name}/{f.name}".casefold()] = f.relative_to(root).as_posix()
        items = []
        with open(csv_path, encoding="utf-8-sig", newline="") as fp:
            for row in csv.DictReader(fp):
                cat_path = row["path"].replace("\\", "/")
                parts = Path(cat_path).parts
                short = "/".join(parts[-2:])
                rel = files.get(short.casefold())
                items.append({
                    "path": rel,                       # AUDIO_ROOT 기준 (판정 요청에 사용)
                    "name": short,                     # 화면 표시용 (vessel/0.wav)
                    "recording_id": row.get("recording_id", short),
                    "label": row.get("unified_label") or row.get("class", ""),
                    "split": row.get("split", ""),
                    "duration": float(row["duration_sec"]) if row.get("duration_sec") else None,
                    "available": rel is not None,
                })
        _rec_cache.update(key=key, items=items)
        return items


@classifier_bp.get("/api/classifier/recordings")
def recordings():
    try:
        items = _recording_index()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    classes = None
    if request.args.get("model_classes", "1") == "1":
        try:
            classes = set(_get_classifier()[0].class_names)
        except Exception:
            classes = None
    split = request.args.get("split", "")
    label = request.args.get("label", "")
    q = request.args.get("q", "").strip().casefold()
    offset = max(int(request.args.get("offset", 0)), 0)
    limit = min(max(int(request.args.get("limit", 100)), 1), 600)
    sel = [r for r in items if r["available"]
           and (not split or r["split"] == split)
           and (not label or r["label"] == label)
           and (classes is None or r["label"] in classes)
           and (not q or q in (r["name"] + " " + r["label"]).casefold())]
    # 현재 모델로 이미 판정한 결과가 있으면 같이 내려줌 (화면에 바로 표시)
    try:
        clf_now, cfg_now = _get_classifier()
        cache, mseg = _cache_load(), _max_segments(cfg_now)
        out = []
        for r in sel[offset:offset + limit]:
            c = cache.get(_cache_key(clf_now.info["run_id"], r["path"], mseg))
            out.append({**r, "pred": {k: c[k] for k in ("label", "confidence", "correct")} if c else None})
    except Exception:
        out = sel[offset:offset + limit]
    missing = sum(1 for r in items if not r["available"])
    notices = [f"catalog.csv 에 있지만 WAV 폴더에서 찾지 못한 녹음 {missing}개는 목록에서 뺐습니다."] if missing else []
    return jsonify(recordings=out, total=len(sel), offset=offset, limit=limit,
                   splits=sorted({r["split"] for r in items if r["split"]}),
                   labels=sorted({r["label"] for r in items if r["label"]
                                  and (classes is None or r["label"] in classes)}),
                   notices=notices)


@classifier_bp.post("/api/classifier/predict_recording")
def predict_recording():
    t0 = time.perf_counter()
    try:
        clf, cfg = _get_classifier()
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    body = request.get_json(silent=True) or {}
    rel = body.get("path", "")
    try:
        path = resolve_recording(rel)          # Explorer 와 같은 안전 경로 검사 (AUDIO_ROOT 밖 차단)
    except (ValueError, FileNotFoundError) as e:
        return jsonify({"error": str(e)}), 400
    meta = next((r for r in _recording_index() if r["path"] == rel), {})
    mseg = _max_segments(cfg)
    key = _cache_key(clf.info["run_id"], rel, mseg)
    cached = None if body.get("refresh") else _cache_load().get(key)
    if cached:   # 이미 판정한 녹음: 계산 없이 바로 반환
        res = dict(cached)
        res.update(cached_result=True, response_ms=round((time.perf_counter() - t0) * 1000, 1),
                   model={"run_id": clf.info["run_id"], "n_fft": clf.info["n_fft"]})
        if body.get("brief"):
            res.pop("segments", None)
        else:
            try:
                res["gradcam"] = _gradcam(clf, res, rel, lambda: sf.read(str(path), dtype="float32", always_2d=False))
            except Exception as e:
                res["gradcam"], res["gradcam_error"] = None, str(e)
        return jsonify(res)
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        res = clf.predict(audio, sr, min_duration_sec=float(cfg.get("min_duration_sec", 1.0)),
                          max_segments=mseg)
    except Exception as e:
        _log(cfg, {"status": "rejected", "source": "server", "input_file": rel, "error": str(e)})
        return jsonify({"error": f"판정 실패: {e}"}), 400
    truth = meta.get("label")
    res.update(true_label=truth, split=meta.get("split"), name=meta.get("name", rel),
               correct=(truth == res["label"]) if truth in clf.class_names else None,
               response_ms=round((time.perf_counter() - t0) * 1000, 1),
               model={"run_id": clf.info["run_id"], "n_fft": clf.info["n_fft"]})
    _cache_put(key, {k: v for k, v in res.items() if k not in ("model", "response_ms")})
    res["cached_result"] = False
    if not body.get("brief"):
        try:
            res["gradcam"] = _gradcam(clf, res, rel, lambda: (audio, sr))
        except Exception as e:
            res["gradcam"], res["gradcam_error"] = None, str(e)
        res["response_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    else:
        res.pop("segments", None)
    _log(cfg, {"status": "ok", "source": "server", "input_file": rel,
               "recording_id": meta.get("recording_id"), "split": meta.get("split"),
               "true_label": truth, "correct": res["correct"],
               "model_run_id": clf.info["run_id"], "model_path": clf.info["model_path"],
               "label": res["label"], "probabilities": res["probabilities"],
               "duration_sec": res["duration_sec"], "n_segments": res["n_segments"],
               "padded": res["padded"], "max_segments": mseg, "n_segments_total": res.get("n_segments_total"),
               "gradcam_path": (res.get("gradcam") or {}).get("path"),
               "inference_ms": res["elapsed_ms"], "response_ms": res["response_ms"]})
    return jsonify(res)
