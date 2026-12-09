# -*- coding: utf-8 -*-
"""analysis/plot_run.py — 실험 하나의 학습 곡선과 혼동행렬 그림 + 과적합 진단

실행 (seasound/ 폴더에서):
  python -m analysis.plot_run runs/20261123-042924_resnet18_4cls_s42

출력 (같은 실험 폴더 안):
  curves.png            손실·macro F1 곡선 (best 에폭 표시)
  confusion_matrix.png  녹음 단위 테스트 혼동행렬 (개수 + 행 비율)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def diagnose(h, best_epoch):
    """history.csv로 과적합 여부를 간단히 판정."""
    msgs = []
    min_val = h["val_loss"].idxmin()
    ep_min_val = int(h.loc[min_val, "epoch"])
    last = h.iloc[-1]
    gap = last["val_loss"] / max(last["train_loss"], 1e-9)
    val_rise = last["val_loss"] - h["val_loss"].min()
    if ep_min_val <= 2 and val_rise > 0.3:
        msgs.append(f"[과적합] val_loss가 {ep_min_val}에폭에서 최저 후 계속 증가 "
                    f"({h['val_loss'].min():.3f} → {last['val_loss']:.3f})")
    elif val_rise > 0.3:
        msgs.append(f"[과적합 경향] val_loss 최저 {ep_min_val}에폭 이후 +{val_rise:.3f} 증가")
    else:
        msgs.append("[양호] val_loss가 크게 오르지 않음")
    msgs.append(f"마지막 에폭 val_loss / train_loss = {gap:.1f}배 "
                f"({'차이 큼' if gap > 5 else '보통'})")
    if best_epoch is not None and best_epoch <= 3:
        msgs.append(f"best 에폭이 {best_epoch} — 학습 초반에 이미 최고점, 이후는 외우기만 하는 중일 가능성")
    f1 = h["val_rec_macro_f1"]
    msgs.append(f"val 녹음 macro F1 범위 {f1.min():.3f} ~ {f1.max():.3f} "
                f"(에폭 간 출렁임 {f1.max() - f1.min():.3f})")
    return msgs


def main():
    if len(sys.argv) < 2:
        raise SystemExit("사용법: python -m analysis.plot_run runs/<실험ID>")
    d = Path(sys.argv[1])
    h = pd.read_csv(d / "history.csv")
    m = json.loads((d / "test_metrics.json").read_text(encoding="utf-8"))
    best = m.get("best_epoch")

    # ---- 1. 학습 곡선 ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(h["epoch"], h["train_loss"], "o-", label="train loss")
    a1.plot(h["epoch"], h["val_loss"], "o-", label="val loss")
    a1.set_xlabel("epoch"); a1.set_title("Loss"); a1.legend(); a1.grid(alpha=.3)
    a2.plot(h["epoch"], h["train_acc"], "o-", label="train acc (segment)")
    a2.plot(h["epoch"], h["val_seg_macro_f1"], "o-", label="val macro F1 (segment)")
    a2.plot(h["epoch"], h["val_rec_macro_f1"], "o-", label="val macro F1 (recording)")
    a2.axhline(0.60, ls="--", c="gray", lw=1, label="목표 0.60")
    a2.set_xlabel("epoch"); a2.set_title("Accuracy / Macro F1"); a2.set_ylim(0, 1.02)
    a2.legend(fontsize=8); a2.grid(alpha=.3)
    for ax in (a1, a2):
        if best:
            ax.axvline(best, c="red", ls=":", lw=1.2)
    fig.suptitle(f"{d.name}   (빨간 점선 = best epoch {best})", fontsize=10)
    fig.tight_layout()
    fig.savefig(d / "curves.png", dpi=130)
    plt.close(fig)

    # ---- 2. 혼동행렬 (녹음 단위) ----
    rec = m["recording"]
    names = [c["class"] for c in rec["per_class"]]
    cm = np.array(rec["confusion_matrix"])
    rate = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.3 * len(names) + 2, 1.1 * len(names) + 1.5))
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n{rate[i, j]:.0%}", ha="center", va="center",
                    color="white" if rate[i, j] > .5 else "black", fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("예측"); ax.set_ylabel("정답")
    ax.set_title(f"Test confusion (recording)  macro F1={rec['macro_f1']:.3f}  acc={rec['accuracy']:.3f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(d / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # ---- 3. 텍스트 요약 ----
    print(f"== {d.name}")
    print(f"test 녹음 macro F1 {rec['macro_f1']:.4f} / acc {rec['accuracy']:.4f} | "
          f"segment macro F1 {m['segment']['macro_f1']:.4f}")
    print("\n[클래스별 (녹음 단위)]")
    for c in rec["per_class"]:
        print(f"  {c['class']:12s} P={c['precision']:.3f} R={c['recall']:.3f} "
              f"F1={c['f1']:.3f} n={c['support']}")
    print("\n[주요 오분류 (정답 → 예측: 개수)]")
    off = [(cm[i, j], names[i], names[j]) for i in range(len(names))
           for j in range(len(names)) if i != j and cm[i, j] > 0]
    for n, t, p in sorted(off, reverse=True)[:5]:
        print(f"  {t} → {p}: {n}")
    print("\n[과적합 진단]")
    for msg in diagnose(h, best):
        print("  " + msg)
    print(f"\n그림 저장: {d / 'curves.png'}, {d / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()