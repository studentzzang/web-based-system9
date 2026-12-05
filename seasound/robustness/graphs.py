"""Generate comparable views from the WAV files saved with a run."""
import os
import tempfile
from threading import Lock

import numpy as np
import yaml
from PIL import Image

from dsp import demon
from dsp.explorer_spectrogram import spectrogram_levels
from dsp.stft_cache import load_config


_mode_locks = {mode: Lock() for mode in ("stft", "logmel", "demon")}


def graphs_for_mode(directory, mode):
    destination = directory / f"{mode}-graphs-v1"
    with _mode_locks[mode]:
        if destination.is_dir():
            return destination
        settings = yaml.safe_load((directory / "settings.yaml").read_text(encoding="utf8"))
        demon_cfg = settings.get("demon")
        stft_cfg = settings.get("stft_analysis")
        if mode == "demon" and demon_cfg is None:
            demon_cfg = demon.read_settings()
        if mode == "stft" and stft_cfg is None:
            stft_cfg = load_config()

        graphs = []
        for index in range(4):
            duration, _, _, times, levels = spectrogram_levels(
                directory / f"{index}.wav", mode, demon_cfg=demon_cfg, stft_cfg=stft_cfg,
                analysis_cfg=settings.get("stft_analysis") or {},
            )
            # Project the window centers onto a uniform time axis, including the short tail.
            width = min(600, max(1, int(np.ceil(duration * 20))))
            display_times = (np.arange(width) + 0.5) * duration / width
            right = np.searchsorted(times, display_times).clip(0, len(times) - 1)
            left = np.maximum(right - 1, 0)
            nearest = np.where(np.abs(times[left] - display_times) <= np.abs(times[right] - display_times),
                               left, right)
            graphs.append(levels[::-1, nearest])

        peak = max(graph.max() for graph in graphs)
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            for index, graph in enumerate(graphs):
                intensity = np.clip((graph - peak + 80) / 80, 0, 1) if peak > -299.99 else np.zeros_like(graph)
                Image.fromarray(np.rint(intensity * 255).astype(np.uint8)).save(os.path.join(staging, f"{index}.png"))
            try:
                os.replace(staging, destination)
            except OSError:
                if not destination.is_dir():
                    raise
        return destination
