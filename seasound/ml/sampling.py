# -*- coding: utf-8 -*-
"""ml/sampling.py — 녹음 균형 샘플러 (torch 없이 numpy만 사용)."""
import numpy as np


class RecordingBalancedSampler:
    """매 에폭 녹음마다 같은 개수(per_recording)의 세그먼트를 뽑는다.

    긴 녹음(세그먼트 수백 개)이 학습을 지배하지 않도록, 모든 녹음이 한 에폭에
    같은 비중으로 들어간다. 세그먼트가 모자란 녹음은 중복 허용으로 채운다.
    set_epoch(epoch)를 부르면 에폭마다 다른 세그먼트를 뽑되, 같은 seed면 항상 같은 순서.
    """

    def __init__(self, rec_ids, per_recording, seed):
        self.per_recording = int(per_recording)
        self.seed = int(seed)
        self.epoch = 0
        groups = {}
        for i, r in enumerate(rec_ids):
            groups.setdefault(r, []).append(i)
        self.groups = [np.asarray(groups[r]) for r in sorted(groups)]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.groups) * self.per_recording

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        picks = []
        for idx in self.groups:
            replace = len(idx) < self.per_recording
            picks.append(rng.choice(idx, size=self.per_recording, replace=replace))
        out = np.concatenate(picks)
        rng.shuffle(out)
        return iter(out.tolist())


def effective_label_counts(labels, rec_ids, per_recording, n_classes):
    """균형 샘플링 시 에폭당 클래스별 샘플 수 = 클래스별 녹음 수 × per_recording."""
    seen = {}
    for lab, r in zip(labels, rec_ids):
        seen[r] = lab
    counts = np.bincount(list(seen.values()), minlength=n_classes).astype(np.float64)
    return counts * per_recording


class ClassBalancedSampler:
    """매 에폭 클래스마다 같은 개수(per_class)를 뽑는다.

    클래스 안에서는 녹음을 먼저 고르게 고르고(긴 녹음 편향 방지) 그 녹음의 세그먼트를 하나 뽑는다.
    Tug/Work 처럼 녹음이 많은 클래스와 Fishing 처럼 적은 클래스가 한 에폭에 같은 비중으로 학습된다.
    """

    def __init__(self, labels, rec_ids, per_class, seed):
        self.per_class = int(per_class)
        self.seed = int(seed)
        self.epoch = 0
        by_class = {}
        for i, (lab, r) in enumerate(zip(labels, rec_ids)):
            by_class.setdefault(lab, {}).setdefault(r, []).append(i)
        # 클래스 -> [녹음별 세그먼트 인덱스 배열, ...]
        self.classes = {lab: [np.asarray(recs[r]) for r in sorted(recs)]
                        for lab, recs in sorted(by_class.items())}

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.classes) * self.per_class

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch, 1])
        picks = []
        for lab in sorted(self.classes):
            recs = self.classes[lab]
            which = rng.integers(0, len(recs), size=self.per_class)      # 녹음을 고르게
            for w in which:
                seg = recs[w]
                picks.append(int(seg[rng.integers(0, len(seg))]))        # 그 녹음의 세그먼트 하나
        out = np.asarray(picks)
        rng.shuffle(out)
        return iter(out.tolist())
