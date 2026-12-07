"""Summarize measured changes between adjacent environment conditions."""
from collections import Counter
import csv


def largest_changes(rows):
    conditions = [r for r in rows if r["distance_m"] not in ("", None)]
    pairs = []
    for axis, fixed, reverse in (("target_snr_db", "distance_m", True),
                                 ("distance_m", "target_snr_db", False)):
        for value in sorted({float(r[fixed]) for r in conditions}):
            group = sorted((r for r in conditions if float(r[fixed]) == value),
                           key=lambda r: float(r[axis]), reverse=reverse)
            pairs.extend((a, b) for a, b in zip(group, group[1:]))
    result = []
    for key, label, scale, unit, direction in (
        ("tonal_rate", "LOFAR 재검출률", 100, "%p", -1),
        ("mean_difference_hz", "DEMON 원본 대비 차이", 1, "Hz", 1),
        ("macro_f1", "AI Macro F1", 1, "", -1),
    ):
        candidates = [(direction*(float(b[key])-float(a[key]))*scale, a, b)
                      for a,b in pairs if a[key] not in ("", None) and b[key] not in ("", None)]
        if not candidates:
            continue
        change, a, b = max(candidates, key=lambda item: item[0])
        if change <= 0:
            continue
        result.append(dict(label=label, start=f"{float(a['distance_m']):g} m / {float(a['target_snr_db']):g} dB",
                           end=f"{float(b['distance_m']):g} m / {float(b['target_snr_db']):g} dB",
                           change=f"{change:.3f}".rstrip("0").rstrip("."),
                           unit=unit, direction="증가" if direction > 0 else "감소"))
    return result


def write_report(directory, settings, rows):
    cohort = settings["cohort"]
    labels = settings["labels_for_macro_f1"]
    baseline = next(r for r in rows if r["distance_m"] in ("", None))
    def fmt(value, digits=3):
        return "—" if value in ("", None) else f"{float(value):.{digits}f}"
    lines = [
        "# 환경 변화 조건별 종합 평가", "",
        f"{settings['dataset']}의 모델 테스트 선박 녹음 {len(cohort)}개를 사용했다.",
        f"대상 선종은 {', '.join(labels)}이며 클래스별 녹음 수는 " +
        ", ".join(f"{label} {sum(r['unified_label']==label for r in cohort)}개" for label in labels) + "이다.",
        f"기준 거리 {settings['experiment']['reference_distance_m']} m에서 목표 SNR을 설정하고 "
        "각 거리에서 선박 신호에만 전달손실을 적용했다. 같은 WAV는 동일한 잡음 위치와 시드를 사용했다.",
        "LOFAR 재검출률은 원본에서 대표 토널이 검출된 구간 중 열화 후에도 동일 주파수 그룹이 검출된 구간의 비율이다. "
        "DEMON은 원본 검출 변조 주파수와 열화 신호 변조 주파수 간 절대 차이의 평균이다. "
        "Macro F1은 지정된 선박 클래스의 녹음 단위 정답 및 예측에서 계산했다.", "",
        "![조건별 변화](conditions.png)", "",
        "| 거리(m) | 기준 SNR(dB) | 평균 실제 SNR(dB) | LOFAR 검출/기준 구간 | DEMON 평균 차이(Hz) | DEMON 유효 녹음 | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['distance_m'] or '원본'} | {fmt(r['target_snr_db'],0)} | "
                     f"{fmt(r['mean_actual_snr_db'],2)} | {r['redetected']}/{r['eligible']} | "
                     f"{fmt(r['mean_difference_hz'])} | {r['demon_n']} | {fmt(r['macro_f1'])} |")
    lines.extend(["", "## 성능 저하 구간", "",
                  f"원본 Macro F1은 {fmt(baseline['macro_f1'])}이었다. 측정한 거리·SNR의 인접 조건 중 가장 큰 성능 변화는 다음과 같다.", ""])
    for change in largest_changes(rows):
        lines.append(f"- {change['label']}: {change['start']} → {change['end']}, "
                     f"{change['change']} {change['unit']} {change['direction']}.")
    prediction_file = directory/"recordings.csv"
    if prediction_file.is_file():
        with prediction_file.open(encoding="utf-8-sig", newline="") as stream:
            predictions = list(csv.DictReader(stream))
        lines.extend(["", "## 분류 결과 편중", "",
                      "| 거리(m) | 기준 SNR(dB) | 예측 클래스별 녹음 수 | 정답 수 |",
                      "|---|---:|---|---:|"])
        for row in rows:
            distance = "" if row["distance_m"] in ("", None) else f"{float(row['distance_m']):g}"
            target = "" if row["target_snr_db"] in ("", None) else f"{float(row['target_snr_db']):g}"
            group = [r for r in predictions if r["distance_m"] == distance and r["target_snr_db"] == target]
            counts = Counter(r["prediction"] for r in group)
            text = ", ".join(f"{label} {n}" for label,n in counts.most_common())
            lines.append(f"| {distance or '원본'} | {target or '—'} | {text} | "
                         f"{sum(r['prediction']==r['truth'] for r in group)}/{len(group)} |")
        lines.extend(["", "Macro F1은 조건이 악화되더라도 항상 단조 감소하지는 않는다. "
                      "예측이 하나의 클래스에 집중되면 표본의 클래스별 녹음 수와 그 클래스의 F1에 따라 "
                      "일부 조건에서 값이 높아질 수 있으므로 클래스별 예측 분포를 함께 확인한다."])
    lines.extend(["", "각 변화는 측정한 인접 조건에서의 차이다. 그 사이의 정확한 임계점은 측정하지 않았다. "
                  "실제 축 회전 정답이 없어 DEMON 차이는 실측 RPM 오차로 해석할 수 없다. "
                  "지원 선박 클래스 외의 예측은 정답 선종에 대한 오류로 반영하며 Background 녹음은 열화 대상에 포함하지 않았다.", "",
                  "## 재실행 및 자료", "",
                  "seasound에서 python -m analysis.robustness_conditions 실행.", "",
                  "- [실험 설정](settings.yaml)", "- [환경 변화 로그](environment.jsonl)",
                  "- [조건별 평가](conditions.csv)", "- [선종별 평가](by_class.csv)",
                  "- [녹음별 판정](recordings.csv)"])
    (directory/"report.md").write_text("\n".join(lines)+"\n", "utf8")
