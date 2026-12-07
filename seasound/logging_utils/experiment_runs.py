"""Read the existing experiment formats for the common experiment browser."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import re
from collections import defaultdict
from statistics import median

import yaml


MODULES = {
    "explorer": ("Explorer", {"metrics": "녹음 분석", "spectrogram": "시각화", "spectra": "선종별 스펙트럼",
                             "performance": "시각화 응답 시간", "dataset": "데이터셋·전처리 비교", "validation": "수치 검증"}),
    "classifier": ("Classifier", {"training": "학습·테스트 평가", "inference": "추론 기록"}),
    "traffic": ("Traffic Map", {"traffic": "AIS 항적", "ais-clean": "AIS 전처리"}),
    "simulator": ("Simulator", {"simulator": "가상 청음기"}),
    "robustness": ("Robustness Lab", {"single": "개별 환경 변화", "study": "조건별 종합 평가",
                                     "background-case": "배경음 교체 재실험", "snr-case": "SNR 재실험"}),
}
FILE_SUFFIXES = {".yaml", ".yml", ".json", ".jsonl", ".csv", ".png", ".wav", ".md"}


@dataclass
class Run:
    key: str
    title: str
    timestamp: str
    config: dict
    summary: dict
    files: dict[str, Path]
    conditions: dict = field(default_factory=dict)


def mapping(path):
    value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected a mapping")
    return value


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for index, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                yield index, value


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def files(folder):
    return {p.name: p for p in sorted(folder.iterdir())
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in FILE_SUFFIXES}


def timestamp(folder):
    # Most runs have a UTC timestamp in the experiment ID.
    match = re.search(r"(\d{8})T(\d{6})(?:\d{1,6})?Z", folder.name)
    if match:
        return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).isoformat()
    match = re.match(r"(\d{8})-(\d{6})_", folder.name)
    if match:
        # Older training IDs use the machine's local time. Keep the ID as recorded.
        return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S").isoformat()
    return datetime.fromtimestamp(folder.stat().st_mtime, timezone.utc).isoformat()


def fmt(value, digits=3):
    return "—" if value is None or value == "" else f"{float(value):.{digits}f}"


def percent(value):
    return "—" if value is None or value == "" else f"{100 * float(value):.1f}%"


def number(value, scale=1):
    return None if value is None or value == "" else float(value) * scale


def condition_label(distance, snr):
    if snr is None or snr == "":
        return "원본"
    distance_text = "" if distance is None else f"{float(distance):g} m · "
    return f"{distance_text}기준 SNR {float(snr):g} dB"


def robustness_run(folder, kind):
    config = mapping(folder / "settings.yaml")
    conditions = {}
    if kind == "single":
        result = next(records(folder / "environment.jsonl"))[1]
        summary = {"녹음": result.get("recording"), "데이터셋": result.get("dataset", config.get("dataset")),
                   "거리 (m)": result.get("distance_m"), "감쇠 (dB)": result.get("loss_db"),
                   "잡음": result.get("noise_file"), "모델": (result.get("model") or {}).get("run_id")}
        for row in result["conditions"]:
            ai = row.get("classifier") or {}
            label = condition_label(None, row.get("target_snr_db"))
            conditions[label] = {"실제 SNR (dB)": row.get("actual_snr_db"),
                                 "LOFAR 재검출률 (%)": number(row.get("tonal_rate"), 100),
                                 "우세 변조 (Hz)": row.get("modulation_hz"),
                                 "DEMON 차이 (Hz)": row.get("difference_hz"),
                                 "AI 예측": ai.get("label") or "사용 불가",
                                 "AI 확신도 (%)": number(ai.get("confidence"), 100)}
        title = f"{result.get('recording', folder.name)} · {result.get('distance_m', '—')} m"
        stamp = result.get("created") or timestamp(folder)
    elif kind == "study":
        rows = csv_rows(folder / "conditions.csv")
        # Only show the completed aggregate result, using the stored conditions.
        if not rows or not (folder / "conditions.png").is_file():
            raise ValueError("Incomplete study")
        dataset = config.get("dataset") or next((r.get("dataset") for r in config["cohort"] if r.get("dataset")), None)
        summary = {"녹음 수": len(config["cohort"]), "데이터셋": dataset,
                   "평가 선종": config.get("labels_for_macro_f1"), "모델": (config.get("model") or {}).get("run_id")}
        expected = {(float(d), float(s)) for d in config["distances_m"] for s in config["experiment"]["snr_db"]}
        actual = {(float(r["distance_m"]), float(r["target_snr_db"])) for r in rows if r["distance_m"]}
        if actual != expected or len(rows) != len(expected) + 1 or any(int(r["n"]) != summary["녹음 수"] for r in rows):
            raise ValueError("Incomplete study")
        for row in rows:
            conditions[condition_label(row.get("distance_m"), row.get("target_snr_db"))] = {
                "실제 평균 SNR (dB)": number(row.get("mean_actual_snr_db")),
                "LOFAR 재검출률 (%)": number(row.get("tonal_rate"), 100),
                "DEMON 차이 (Hz)": number(row.get("mean_difference_hz")),
                "Macro F1": number(row.get("macro_f1")),
            }
        title, stamp = f"테스트 녹음 {summary['녹음 수']}개 종합 평가", timestamp(folder)
    else:
        summary = {"녹음": config.get("recording"), "거리 (m)": config.get("distance_m"),
                   "원본 실험": config.get("source_study"), "잡음": config.get("noise_file")}
        for _, row in records(folder / "reexperiment.jsonl"):
            hz = row.get("dominant_modulation_hz", row.get("modulation_hz"))
            metrics = {"실제 SNR (dB)": row.get("actual_snr_db"), "우세 변조 (Hz)": hz}
            if "classifier" in row:
                metrics["AI 예측"] = (row.get("classifier") or {}).get("label")
            conditions[row["condition"]] = metrics
        title, stamp = f"{config.get('recording', folder.name)} · 재실험", timestamp(folder)
    return Run(folder.name, title, stamp, config, summary, files(folder), conditions)


def map_run(folder, kind):
    if kind == "ais-clean":
        result = next(records(folder / "ais_clean.jsonl"))[1]
        config = mapping(folder / "config.yaml")
        summary = {"원본 행 수": result.get("source_rows"), "출력 행 수": result.get("output_rows"),
                   "해역 밖": result.get("out_of_bounds_rows"), "좌표 오류": result.get("bad_position_rows"),
                   "MMSI 오류": result.get("bad_mmsi_rows_in_bounds"),
                   "시간 오류": result.get("bad_timestamp_rows_in_bounds"),
                   "동일 분 중복": result.get("same_minute_replaced_rows")}
        conditions = {f"{row['vessel_type_code'] or '(빈 코드)'} → {row['unified_label']}": row["rows"]
                      for row in result.get("vessel_type_mapping_counts", [])}
        return Run(folder.name, "AIS 원본 정제", timestamp(folder), config, summary, files(folder), conditions)
    log = "traffic.jsonl" if kind == "traffic" else "simulation.jsonl"
    result = next(records(folder / log))[1]
    config = mapping(folder / "config.yaml")
    summary = {"AIS 시각 (UTC)": result.get("at_utc"),
               "선박 수": result.get("vessel_count", result.get("count"))}
    conditions = {}
    if kind == "simulator":
        summary.update({"반경 (km)": result.get("radius_km"), "수신 레벨 (dB)": result.get("total_rl_db"),
                        "주파수 (Hz)": result.get("frequency_hz"), "청음기": result.get("receiver"),
                        "샘플 데이터셋": result.get("sample_dataset")})
        for row in result.get("series", []):
            conditions[row["at_utc"]] = {"수신 레벨 (dB)": row.get("total_rl_db"), "선박 수": row.get("vessel_count")}
    else:
        summary["선종 필터"] = config.get("class_filter")
        for vessel in result.get("vessels", []):
            label = vessel.get("unified_label") or "Unknown"
            conditions[label] = conditions.get(label, 0) + 1
    return Run(folder.name, str(result.get("at_utc") or folder.name), timestamp(folder),
               config, summary, files(folder), conditions)


def training_run(folder):
    result = mapping(folder / "test_metrics.json")
    config = mapping(folder / "config.yaml")
    summary = {"최적 에폭": result.get("best_epoch"), "클래스": config.get("data", {}).get("classes"),
               "시드": config.get("seed")}
    conditions = {}
    for level in ("recording", "segment"):
        row = result.get(level, {})
        summary[f"{level} Macro F1"] = row.get("macro_f1")
        summary[f"{level} Accuracy"] = row.get("accuracy")
        for cls in row.get("per_class", []):
            conditions[f"{level} · {cls['class']}"] = {
                "Precision": cls.get("precision"), "Recall": cls.get("recall"),
                "F1": cls.get("f1"), "표본 수": cls.get("support")}
    return Run(folder.name, folder.name, timestamp(folder), config, summary, files(folder), conditions)


def explorer_record(path, index, row, kind, *, folder=None):
    rid = row.get("request_id") or f"line-{index}"
    summary = {"녹음 ID": row.get("recording_id"), "기법": row.get("methods"), "상태": row.get("status"),
               "소요 시간 (초)": row.get("elapsed_sec"), "캐시": row.get("cache")}
    if kind == "metrics":
        demon = row.get("demon") or {}
        summary.update({"대표 토널 (Hz)": [tone.get("hz") for tone in (row.get("tonals") or []) if isinstance(tone, dict)],
                        "DEMON 변조 (Hz)": demon.get("modulation_hz"),
                        "추정 축 회전수 (RPM)": demon.get("rpm"), "DEMON 상태": demon.get("status"),
                        "추정 방식": demon.get("method")})
    key = folder.name if folder else f"{path.name}:{rid}:{index}"
    config = mapping(folder / "settings.yaml") if folder else row.get("parameters") or {}
    artifacts = files(folder) if folder else {path.name: path}
    return Run(key, str(row.get("path") or row.get("recording_id") or rid),
               str(row.get("ts", "")), config, summary, artifacts)


def inference_record(path, index, row):
    summary = {"녹음 ID": row.get("recording_id"), "정답": row.get("true_label"),
               "예측": row.get("label"), "상태": row.get("status"), "응답 시간 (ms)": row.get("response_ms"),
               "모델": row.get("model_run_id"), "클래스별 확률": row.get("probabilities")}
    config = {k: row.get(k) for k in ("model_run_id", "split", "max_segments", "duration_sec", "n_segments")}
    return Run(f"{path.name}:line-{index}", str(row.get("recording_id") or row.get("input_file") or index),
               str(row.get("ts", "")), config, summary, {path.name: path})


def explorer_study(folder, kind):
    config_path = folder / ("settings.json" if kind in ("spectra", "performance") else "settings.yaml")
    config = mapping(config_path)
    summary = {"데이터셋": config.get("dataset"), "분할": config.get("split"), "녹음": config.get("recordings")}
    conditions = {}
    if kind == "spectra":
        by_class = defaultdict(list)
        for row in csv_rows(folder / "recordings.csv"):
            by_class[row["class"]].append(row)
        for label, rows in sorted(by_class.items()):
            peaks = [float(r["tonal_hz"]) for r in rows if r.get("tonal_hz")]
            hits = sum(int(r["hit_windows"]) for r in rows if r.get("hit_windows"))
            windows = sum(int(r["windows"]) for r in rows)
            conditions[label] = (f"{len(rows)}개 녹음 · 대표 토널 중앙값 {fmt(median(peaks) if peaks else None, 2)} Hz"
                                 f" · 검출 {hits}/{windows}구간")
    elif kind == "performance":
        rows = csv_rows(folder / "browser_times.csv")
        summary.update({"측정 수": len(rows), "최대 표시 시간 (초)": max(float(r["browser_sec"]) for r in rows),
                        "통과 수": sum(str(r["passed"]).lower() == "true" for r in rows)})
    elif kind == "validation":
        rows = csv_rows(folder / "results.csv")
        summary.update({"검증 수": len(rows), "통과 수": sum(str(r["passed"]).lower() == "true" for r in rows)})
        conditions = {f"{r['method']} · {r['case']}": f"{r['actual']} {r['unit']} / 허용 오차 {r['tolerance']} · {r['passed']}"
                      for r in rows}
    else:
        summary.update({"기준 데이터 녹음 수": len(config.get("primary_cohort", [])),
                        "외부 데이터 녹음 수": len(config.get("external_cohort", []))})
        for row in csv_rows(folder / "dataset_summary.csv"):
            conditions[f"{row['dataset']} · {row['vessel_class']}"] = (
                f"{row['n']}개 · 대표 토널 중앙값 {fmt(row.get('median_tonal_hz'), 2)} Hz · "
                f"저주파 파워 비중 {percent(row.get('low_band_power_fraction'))}")
        for row in csv_rows(folder / "preprocessing_summary.csv"):
            conditions[f"FFT {row['fft_size']} · {row['window_sec']}초"] = f"{row['n']}개 · 구간 검출 {percent(row.get('hit_fraction'))}"
    return Run(folder.name, folder.name, timestamp(folder), config, summary, files(folder), conditions)


def catalog(module, kind, *, root, map_root, robust_root, explorer_root, inference_log):
    """Discover existing runs. Malformed, incomplete and temporary runs are skipped."""
    result = []
    if module == "explorer" and kind in ("metrics", "spectrogram"):
        for folder in sorted(explorer_root.glob("analysis-*")):
            if not folder.is_dir() or folder.is_symlink():
                continue
            if not all((folder / name).is_file() for name in ("settings.yaml", "analysis.jsonl", "result.json")):
                continue
            try:
                path = folder / "analysis.jsonl"
                index, row = next(records(path))
                if row.get("kind") == kind:
                    result.append(explorer_record(path, index, row, kind, folder=folder))
            except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration, yaml.YAMLError):
                continue
        for path in sorted(explorer_root.glob("analysis-*.jsonl")):
            if path.is_symlink():
                continue
            try:
                for index, row in records(path):
                    if row.get("kind") != kind:
                        continue
                    try:
                        result.append(explorer_record(path, index, row, kind))
                    except (AttributeError, ValueError, TypeError):
                        continue
            except (OSError, ValueError):
                continue
    elif module == "classifier" and kind == "inference":
        try:
            result.extend(inference_record(inference_log, index, row) for index, row in records(inference_log)
                          if row.get("event") == "inference")
        except (OSError, ValueError):
            pass
    else:
        if module == "robustness":
            pattern = {"single": "*", "study": "condition-study-*", "background-case": "background-modulation-*",
                       "snr-case": "snr10-case-*"}[kind]
            folders = list((robust_root / "robust").glob(pattern))
            if kind == "single":
                folders = [p for p in folders if re.fullmatch(r"[0-9a-f]{32}", p.name)]
            load = robustness_run
        elif module in ("traffic", "simulator"):
            prefix = {"traffic": "traffic-", "simulator": "sim-", "ais-clean": "ais-clean-"}[kind]
            folders = list((map_root / module).glob(prefix + "*"))
            folders += list(map_root.glob(prefix + "*"))  # older simulator runs
            load = map_run
        elif module == "classifier":
            folders = [p.parent for p in root.glob("*/test_metrics.json")]
            load = lambda folder, _: training_run(folder)
        else:
            patterns = {"spectra": "class-spectra-*", "performance": "explorer/performance-*",
                        "dataset": "dataset-comparison/*", "validation": "numerical-validation/*"}
            folders = list(root.glob(patterns[kind]))
            load = explorer_study
        seen = set()
        for folder in folders:
            if not folder.is_dir() or folder.is_symlink() or folder.name in seen:
                continue
            try:
                result.append(load(folder, kind))
                seen.add(folder.name)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration, yaml.YAMLError):
                continue
    return sorted(result, key=lambda run: (run.timestamp, run.key), reverse=True)
