# -*- coding: utf-8 -*-
"""ml/gradcam.py — ResNet18 Grad-CAM + 스펙트로그램 중첩 그림

Grad-CAM (Selvaraju et al., ICCV 2017):
  1) 마지막 합성곱 블록(layer4)의 출력 A (채널 512개, 4x8 정도의 작은 지도)를 저장
  2) 목표 클래스 점수를 A로 미분한 기울기의 채널별 평균 = 채널 가중치 w
  3) cam = ReLU(sum_c w_c * A_c)  -> 입력 크기(mel 128 x 시간 251)로 늘리고 0~1로 정규화
  값이 큰 곳 = 모델이 그 클래스로 판단하는 데 크게 기여한 시간·주파수 영역
"""
import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, x, class_idx, layer=None):
    """x: (1, 1, F, T) 정규화된 입력. 반환: (F, T) 0~1 numpy, 목표 클래스 확률."""
    layer = layer or model.layer4
    store = {}

    def fwd_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    h = layer.register_forward_hook(fwd_hook)
    try:
        model.eval()
        with torch.enable_grad():
            x = x.clone().requires_grad_(False)
            logits = model(x)
            prob = torch.softmax(logits.float(), dim=1)[0, class_idx].item()
            model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        act, grad = store["act"].detach(), store["grad"].detach()      # (1, C, h, w)
        weights = grad.mean(dim=(2, 3), keepdim=True)                    # (1, C, 1, 1)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))           # (1, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.astype(np.float32), prob
    finally:
        h.remove()


def render_overlay(spec_db, cam, out_path, fmin, fmax, alpha=0.45):
    """스펙트로그램(회색조) 위에 Grad-CAM(색) 겹친 PNG 저장. 축 없이 칸을 꽉 채움 (웹 패널용)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8, 3), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(spec_db, origin="lower", aspect="auto", cmap="gray")
    ax.imshow(cam, origin="lower", aspect="auto", cmap="inferno", alpha=alpha, vmin=0, vmax=1)
    ax.set_axis_off()
    style = dict(color="white", fontsize=8, ha="right",
                 bbox=dict(facecolor="black", alpha=0.35, pad=1.5, edgecolor="none"))
    ax.text(0.99, 0.95, f"{fmax / 1000:g} kHz", transform=ax.transAxes, va="top", **style)
    ax.text(0.99, 0.04, f"{fmin:g} Hz", transform=ax.transAxes, va="bottom", **style)
    ax.text(0.01, 0.95, "mel scale", transform=ax.transAxes, va="top",
            **{**style, "ha": "left"})
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
