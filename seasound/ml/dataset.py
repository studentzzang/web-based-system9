# -*- coding: utf-8 -*-
"""ml/dataset.py — manifest.csv 기반 세그먼트 Dataset."""
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def spec_augment(x, n_freq=2, n_time=2, max_freq=16, max_time=24):
    """x: (1, F, T). 주파수/시간 대역을 0으로 가림 (정규화 후 0 = 평균값)."""
    _, F, T = x.shape
    for _ in range(n_freq):
        w = random.randint(0, max_freq)
        if 0 < w < F:
            f0 = random.randint(0, F - w)
            x[:, f0:f0 + w, :] = 0.0
    for _ in range(n_time):
        w = random.randint(0, max_time)
        if 0 < w < T:
            t0 = random.randint(0, T - w)
            x[:, :, t0:t0 + w] = 0.0
    return x


def _db_add(a_db, b_db):
    """dB 두 개를 전력으로 더한 뒤 다시 dB로 (소리 두 개를 섞는 것과 같음)."""
    m = np.maximum(a_db, b_db)
    return m + 10.0 * np.log10(10.0 ** ((a_db - m) / 10.0) + 10.0 ** ((b_db - m) / 10.0))


class SegmentDataset(Dataset):
    """aug (train만, 모두 기본 끔):
      gain_db: 6        -> 전체 세기 ±6 dB 랜덤 (거리·장비 게인 차이 흉내)
      time_shift: true  -> 시간축 랜덤 회전 (배가 구간 어디에 있든 같게)
      freq_shift: 2     -> mel 칸 ±2 랜덤 이동 (속도·회전수에 따른 토널 위치 변화)
      bg_mix_prob: 0.5  -> 이 확률로 train의 Background 구간을 섞음 (실제 바다 잡음)
      bg_snr_db: [0, 20]-> 섞을 때 신호 대 잡음비 범위
    """
    def __init__(self, manifest, feature_dir, class_to_idx, mean, std, augment=False, aug=None, spec_aug=True):
        self.feature_dir = Path(feature_dir)
        self.files = manifest["feature_file"].tolist()
        self.seg_idx = manifest["seg_idx"].astype(int).tolist()
        self.labels = [class_to_idx[c] for c in manifest["label"]]
        self.rec_ids = manifest["recording_id"].tolist()
        self.mean, self.std, self.augment = float(mean), float(std), augment
        self._arrays = {}  # 워커마다 녹음 파일을 한 번만 열어 둠 (mmap)
        self.aug = dict(aug or {})
        self.spec_aug = spec_aug
        bg = class_to_idx.get("Background")
        self.bg_idx = [i for i, y in enumerate(self.labels) if y == bg] if bg is not None else []

    def _raw(self, i):
        f = self.files[i]
        arr = self._arrays.get(f)
        if arr is None:
            arr = np.load(self.feature_dir / f, mmap_mode="r")
            self._arrays[f] = arr
        return np.array(arr[self.seg_idx[i]], dtype=np.float32)  # (1, F, T) dB

    def _augment_db(self, x, label):
        a = self.aug
        p = float(a.get("bg_mix_prob", 0.0))
        is_vessel = bool(self.bg_idx) and label != self.labels[self.bg_idx[0]]
        if p > 0 and is_vessel and random.random() < p:
            b = self._raw(random.choice(self.bg_idx))
            lo, hi = a.get("bg_snr_db", [0.0, 20.0])
            snr = random.uniform(float(lo), float(hi))
            ps = np.mean(10.0 ** (x / 10.0)); pb = np.mean(10.0 ** (b / 10.0))
            b = b + 10.0 * np.log10(ps / (pb * 10.0 ** (snr / 10.0)) + 1e-12)
            x = _db_add(x, b)
        g = float(a.get("gain_db", 0.0))
        if g > 0:
            x = x + random.uniform(-g, g)
        fs = int(a.get("freq_shift", 0))
        if fs > 0:
            k = random.randint(-fs, fs)
            if k > 0:
                x = np.concatenate([np.repeat(x[:, :1], k, axis=1), x[:, :-k]], axis=1)
            elif k < 0:
                x = np.concatenate([x[:, -k:], np.repeat(x[:, -1:], -k, axis=1)], axis=1)
        if a.get("time_shift", False):
            x = np.roll(x, random.randint(0, x.shape[-1] - 1), axis=-1)
        return x

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x = self._raw(i)
        if self.augment and self.aug:
            x = self._augment_db(x, self.labels[i])
        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        x = (x - self.mean) / self.std
        if self.augment and self.spec_aug:
            x = spec_augment(x)
        return x, self.labels[i], i
