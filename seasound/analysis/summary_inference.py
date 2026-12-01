# -*- coding: utf-8 -*-
"""analysis/summary_inference.py — 웹 판정 로그(logs/inference.jsonl)에서 서버 녹음 판정 결과 요약

실행 (seasound/ 폴더에서):
  python -m analysis.summary_inference              # 모델·split 별 정확도, macro F1, 혼동행렬
  python -m analysis.summary_inference --split test # test 만
  python -m analysis.summary_inference --csv        # 녹음별 결과를 logs/inference_summary.csv 로 저장

같은 모델로 같은 녹음을 여러 번 판정했으면 마지막 결과만 쓴다.
"""
import argparse
import warnings
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", module="sklearn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / "logs" / "inference.jsonl"))
    ap.add_argument("--split", default=None)
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()

    path = Path(args.log)
    if not path.exists():
        raise SystemExit(f"로그 파일이 없습니다: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("status") == "ok" and r.get("source") == "server" and r.get("correct") is not None:
            rows.append(r)
    if not rows:
        raise SystemExit("서버 녹음 판정 기록이 없습니다 (웹에서 서버 녹음을 판정하면 쌓입니다).")

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["model_run_id", "input_file"], keep="last")
    if args.split:
        df = df[df["split"] == args.split]

    pd.set_option("display.width", 200)
    for (model, split), g in df.groupby(["model_run_id", "split"]):
        labels = sorted(set(g["true_label"]) | set(g["label"]))
        acc = (g["true_label"] == g["label"]).mean()
        present = sorted(set(g["true_label"]))
        mf1 = f1_score(g["true_label"], g["label"], labels=present, average="macro", zero_division=0)
        print(f"\n== 모델 {model} · split={split} · 녹음 {len(g)}개")
        print(f"   정확도 {acc:.3f} · macro F1 {mf1:.3f}  (기간 {g['ts'].min()} ~ {g['ts'].max()})")
        per = f1_score(g["true_label"], g["label"], labels=present, average=None, zero_division=0)
        print("   " + " · ".join(f"{c} F1 {f:.3f} (n={(g['true_label'] == c).sum()})" for c, f in zip(present, per)))
        cm = pd.DataFrame(confusion_matrix(g["true_label"], g["label"], labels=labels),
                          index=[f"정답 {l}" for l in labels], columns=[f"예측 {l}" for l in labels])
        print(cm.to_string())
        wrong = g[g["true_label"] != g["label"]][["input_file", "true_label", "label"]]
        if len(wrong):
            print(f"   틀린 녹음 {len(wrong)}개: " + ", ".join(
                f"{Path(f).parent.name}/{Path(f).name}({t}→{p})" for f, t, p in wrong.itertuples(index=False)))

    if args.csv:
        out = ROOT / "logs" / "inference_summary.csv"
        cols = ["ts", "model_run_id", "split", "input_file", "true_label", "label", "correct",
                "probabilities", "duration_sec", "n_segments", "response_ms"]
        df[[c for c in cols if c in df.columns]].to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
