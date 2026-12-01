"""Bounded spectrogram data for Explorer's supplementary views."""
import math
from functools import partial

import numpy as np
import soundfile as sf
from scipy.signal import stft

from data_io.preprocess import resample_audio
from dsp import demon
from dsp.stft import compute_stft


BLOCK_SECONDS = 20
MODE_PARAMETERS = {
    "logmel": dict(target_rate_hz=16000, n_fft=1024, hop_length=320, n_mels=128,
                   fmin=10, fmax=8000, ref=1.0, amin=1e-30, top_db=None),
    "lofar": dict(target_rate_hz=2000, n_fft=2000, hop_length=500, max_frequency_hz=500),
}



def mode_hop(mode):
    options = MODE_PARAMETERS[mode]
    return options["hop_length"] / options["target_rate_hz"]


def logmel_chunk(samples, rate):
    import librosa
    from dsp.mel import logmel

    opts = MODE_PARAMETERS["logmel"].copy()
    mono, rate = resample_audio(samples, rate, target_rate=opts.pop("target_rate_hz"))
    levels = logmel(mono, rate, **opts)
    times = np.arange(levels.shape[1]) * opts["hop_length"] / rate
    centers = librosa.mel_frequencies(n_mels=opts["n_mels"] + 2, fmin=opts["fmin"], fmax=opts["fmax"])[1:-1]
    return centers, times, levels


def lofar_chunk(samples, rate):
    opts = MODE_PARAMETERS["lofar"]
    mono, rate = resample_audio(samples, rate, target_rate=opts["target_rate_hz"])
    mono = mono - mono.mean()
    if len(mono) < rate:
        mono = np.pad(mono, (0, rate - len(mono)))
    f, t, z = stft(mono, fs=rate, nperseg=rate, noverlap=rate - opts["hop_length"])
    low = f <= opts["max_frequency_hz"]
    return f[low], t, power_db(np.abs(z[low]) ** 2)


def power_db(power):
    return 10 * np.log10(np.maximum(power, 1e-30))


def demon_chunk(samples, rate, cfg=None):
    cfg = demon.read_settings() if cfg is None else cfg
    f, power, _ = demon.spectrum(samples, rate, cfg, min_fft_seconds=cfg["window_seconds"])
    band = f <= cfg["modulation_range_hz"][1]
    return f[band], np.zeros(1), power_db(power[band, None])


MODES = {
    "logmel": (logmel_chunk, mode_hop("logmel"), "mel_center_hz"),
    "lofar": (lofar_chunk, mode_hop("lofar"), "frequency_hz"),
    "demon": (demon_chunk, BLOCK_SECONDS, "modulation_hz"),
}


def stft_chunk(samples, rate, cfg):
    samples, rate = resample_audio(samples, rate, cfg["sample_rate"])
    options = cfg["stft"]
    f, t, power = compute_stft(samples, rate, options["n_fft"], options["hop_length"])
    return f, t, power_db(power)


def spectrogram_levels(path, mode, parameters=None, *, stage=None, demon_cfg=None, stft_cfg=None):
    """Return the display bins and their unnormalized dB levels."""
    if mode == "stft":
        transform = partial(stft_chunk, cfg=stft_cfg)
        hop = stft_cfg["stft"]["hop_length"] / stft_cfg["sample_rate"]
        axis = "frequency_hz"
    else:
        transform, hop, axis = MODES[mode]
    if mode == "demon":
        cfg = demon.read_settings() if demon_cfg is None else demon_cfg
        transform = partial(transform, cfg=cfg)
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        duration = source.frames / rate
        if not duration:
            raise ValueError("빈 녹음입니다.")

        if mode == "demon" and duration < 2:
            raise ValueError("DEMON 분석에는 최소 2초의 녹음이 필요합니다.")
        windows = (demon.window_ranges(source.frames, rate, cfg) if mode == "demon" else
                   [(i, min(source.frames, i + BLOCK_SECONDS * rate))
                    for i in range(0, source.frames, BLOCK_SECONDS * rate)])
        width = min(600, len(windows) if mode == "demon" else math.ceil(duration / hop))
        if parameters is not None:
            parameters.update(original_rate_hz=rate, display_columns_limit=600)
            if mode == "demon":
                parameters.update(cfg, windows=len(windows), effective_bands_hz=[
                    [lo, min(hi, rate / 2)] for lo, hi in cfg["carrier_bands_hz"] if lo < rate / 2])
            elif mode in MODE_PARAMETERS:
                parameters.update(MODE_PARAMETERS[mode])
        time_sum = np.zeros(width)
        time_count = np.zeros(width, dtype=int)
        output = None
        for index, (first, last) in enumerate(windows):
            begin = max(0, first - rate)
            end = min(source.frames, last + rate)
            if mode == "demon":
                begin, end = first, last
            source.seek(begin)
            samples = source.read(end - begin, dtype="float32", always_2d=True).mean(axis=1)
            if not np.isfinite(samples).all():
                raise ValueError("WAV에 유효하지 않은 신호 값이 있습니다.")

            if stage:
                stage(mode)
            frequencies, times, levels = transform(samples, rate)
            times += (first + last) / (2 * rate) if mode == "demon" else begin / rate
            inside = (times >= first / rate) & (times < last / rate)
            frame_times = times[inside]
            columns = np.minimum(np.round(frame_times * width / duration, 9).astype(int), width - 1)
            if mode == "demon":
                columns = np.array([index * width // len(windows)])
                # A short tail merged into the preceding window can change its native FFT grid.
                grid = np.arange(math.floor(cfg["modulation_range_hz"][1] * cfg["window_seconds"]) + 1) / cfg["window_seconds"]
                levels = np.interp(grid, frequencies, levels[:, 0])[:, None]
                frequencies = grid
            if output is None:
                output = np.full((len(frequencies), width), -np.inf)
            np.maximum.at(output.T, columns, levels[:, inside].T)
            np.add.at(time_sum, columns, frame_times)
            np.add.at(time_count, columns, 1)

    populated = time_count > 0
    if not populated.any():
        raise ValueError("스펙트로그램을 계산할 수 있는 구간이 없습니다.")
    times = time_sum[populated] / time_count[populated]
    return duration, axis, frequencies, times, output[:, populated]


def recording_spectrogram(path, mode, parameters=None, *, stage=None):
    duration, axis, frequencies, times, output = spectrogram_levels(path, mode, parameters, stage=stage)
    peak = float(output.max())
    db = np.clip(output - peak, -120, 0) if peak > -299.99 else np.full_like(output, -120)
    return {
        "mode": mode, "duration": duration, "axis": axis,
        "frequencies": frequencies.round(6).tolist(), "times": times.round(6).tolist(),
        "db": db.round(2).tolist(), "shape": list(db.shape),
    }
