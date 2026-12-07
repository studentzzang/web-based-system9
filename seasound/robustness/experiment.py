"""Compare one recording under fixed background noise and relative propagation loss."""
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from data_io.preprocess import resample_audio
from dsp import demon
from dsp.explorer_spectrogram import lofar_chunk, mode_hop, read_mode_settings
from dsp.tonal import (sustained_excess_power, tonal_band, context_seconds,
                       MIN_PEAK_DB, MIN_STANDARD_SCORE, MIN_TEMPORAL_SUPPORT)
from sim.propagation import transmission_loss_db

TONAL_WINDOW_SECONDS = 20
MIN_DETECTION_FRAMES = 2


def tonal_detection_settings(lofar):
    return dict(window_seconds=TONAL_WINDOW_SECONDS, overlap=0, band_hz=list(tonal_band(lofar)),
                context_seconds=context_seconds(lofar), min_peak_db=MIN_PEAK_DB,
                min_standard_score=MIN_STANDARD_SCORE, min_temporal_support=MIN_TEMPORAL_SUPPORT,
                min_detection_frames=MIN_DETECTION_FRAMES)


def mono(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("빈 WAV 또는 유효하지 않은 샘플입니다.")
    return x.mean(axis=1), rate


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def measurements(x, rate, settings, lofar=None):
    lofar = read_mode_settings("lofar") if lofar is None else lofar
    hop = mode_hop("lofar", lofar)
    context = int(np.ceil(context_seconds(lofar) * rate))
    low, high = tonal_band(lofar)
    windows = demon.window_ranges(len(x), rate, settings)
    if not windows:
        raise ValueError("2초 이상의 녹음을 선택하세요.")
    hz, _, _ = demon.analyze_clip_modulation((x[a:b] for a,b in windows), rate, settings)
    tonal_windows = demon.window_ranges(len(x), rate, {"window_seconds": TONAL_WINDOW_SECONDS, "overlap": 0})
    hits = []
    scores = None
    # Plot all variants on identical time/frequency bins and a shared dB scale.
    width = min(600, max(1, int(np.ceil(len(x) / rate / hop))))
    image = None
    for start, end in tonal_windows:
        left = max(0, start - context)
        right = min(len(x), end + context)
        f, t, levels = lofar_chunk(x[left:right], rate, lofar)
        if image is None:
            image = np.full((len(f), width), -300.0)
        t += left / rate
        valid = t < right / rate
        t, levels = t[valid], levels[:, valid]
        own = (t >= start/rate) & (t < end/rate)
        excess = sustained_excess_power(levels)[:, own]
        band = (f >= low) & (f <= high)
        excess = excess[band]
        combined = np.maximum(excess[:-1], excess[1:])
        detected = np.count_nonzero(combined, axis=1) >= MIN_DETECTION_FRAMES
        hits.append(detected)
        power = (combined @ np.minimum(hop, end/rate - t[own])) * detected
        scores = power if scores is None else scores + power
        cols = np.minimum((t[own]*rate/len(x)*width).astype(int), width-1)
        np.maximum.at(image.T, cols, levels[:,own].T)
    return hz, np.array(hits), scores, f[band], image


def run(source, noises, distance, cfg, dsp_cfg, directory, classifier, model_error=None, *, lofar=None):
    return next(run_distances(source, noises, [distance], cfg, dsp_cfg, classifier, model_error,
                              lofar=lofar, directory=directory))


def run_distances(source, noises, distances, cfg, dsp_cfg, classifier, model_error=None, *, lofar=None, directory=None):
    """Evaluate matched conditions, reusing the original measurements across distances."""
    lofar = read_mode_settings("lofar") if lofar is None else lofar
    ref = cfg["reference_distance_m"]
    if any(not ref <= distance <= cfg["max_distance_m"] for distance in distances):
        raise ValueError("선택 거리가 설정 범위를 벗어났습니다.")
    x, rate = mono(source)
    rng = np.random.default_rng(cfg["seed"])
    noise_path = noises[int(rng.integers(len(noises)))]
    noise, noise_rate = mono(noise_path)
    noise, _ = resample_audio(noise, noise_rate, rate)
    offset = int(rng.integers(len(noise)))
    noise = np.resize(np.roll(noise, -offset), len(x))
    sx, sn = rms(x), rms(noise)
    if not sx or not sn:
        raise ValueError("무음 파일에서는 SNR을 계산할 수 없습니다.")
    freq = cfg["frequency_hz"]
    levels = cfg["snr_db"]
    gains = [sx/sn * 10**(-s/20) for s in levels]
    ref_hz, hits, scores, bins, original_image = measurements(x, rate, dsp_cfg, lofar)
    index = max(range(len(scores)), key=lambda k: (scores[k], hits[:, k].sum()))
    original_hits = hits[:,index]
    possible = int(original_hits.sum())

    def classify(mixed):
        ai = {"error": model_error} if classifier is None else classifier.predict(mixed, rate)
        ai.pop("segments", None)
        return ai

    def condition(i, target, actual, loss, hz, hits, ai):
        detected = int(np.count_nonzero(original_hits & hits[:,index]))
        return dict(index=i, target_snr_db=target, actual_snr_db=actual,
                         expected_snr_at_distance_db=target-loss if target is not None else None,
                         modulation_hz=hz, difference_hz=abs(hz-ref_hz) if hz is not None and ref_hz is not None else None,
                         tonal_group_hz=[float(bins[index]),float(bins[index+1])] if possible else None,
                         redetected=detected, eligible=possible, tonal_rate=detected/possible if possible else None,
                         classifier=ai)

    original = condition(0, None, None, 0, ref_hz, hits, classify(x))
    for distance in distances:
        loss = transmission_loss_db(distance, freq, ref) - transmission_loss_db(ref, freq, ref)
        attenuated = x * 10**(-loss/20)
        # One playback gain prevents clipping without erasing level differences.
        peak_bound = max(float(np.abs(x).max()), float(np.abs(attenuated).max()) + max(gains)*float(np.abs(noise).max()))
        playback_gain = min(1.0, .99/peak_bound)
        rows, images = [original], [original_image]
        if directory is not None:
            sf.write(directory/"0.wav", x * playback_gain, rate, subtype="PCM_16")
        for i, (target, gain) in enumerate(zip(levels, gains), 1):
            added = noise * gain
            mixed = attenuated + added
            actual = float(20*np.log10(rms(attenuated)/rms(added)))
            hz, hits, _, _, image = measurements(mixed, rate, dsp_cfg, lofar)
            if directory is not None:
                sf.write(directory/f"{i}.wav", mixed * playback_gain, rate, subtype="PCM_16")
            rows.append(condition(i, target, actual, loss, hz, hits, classify(mixed)))
            images.append(image)
        if directory is not None:
            peak = max(im.max() for im in images)
            for i, im in enumerate(images):
                gray = np.clip((im[::-1]-peak+80)/80, 0, 1)
                Image.fromarray(np.uint8(gray*255)).save(directory/f"{i}.png")
        yield dict(source_path=str(Path(source).resolve()), noise_file=Path(noise_path).name,
                   noise_path=str(Path(noise_path).resolve()), noise_original_rate_hz=noise_rate,
                   tonal_detection=tonal_detection_settings(lofar), noise_offset_samples=offset, sample_rate=rate,
                   duration_sec=len(x)/rate, reference_distance_m=ref, distance_m=distance,
                   loss_db=loss, playback_gain=playback_gain, conditions=rows)
