"""Recording catalog, safe WAV playback, waveform overview and signal measurements.

The existing /api/stft blueprint is intentionally kept separate.
"""
import csv
import hashlib
import math
import os
from pathlib import Path
import tempfile
import threading
import time

import numpy as np
import soundfile as sf
from logging_utils.explorer_log import logged
from flask import g, Blueprint, current_app, jsonify, request, send_file
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, welch

from dsp import demon, tonal as tonal_settings
from dsp.display_cache import cached_display
from dsp.explorer_spectrogram import MODES, recording_spectrogram, read_mode_settings
from dsp.tonal import representative_tonal

explorer_bp = Blueprint('recordings', __name__, url_prefix='/api/recordings')
_catalog_cache = {}
_catalog_lock = threading.Lock()


def audio_root():
    return Path(current_app.config['AUDIO_ROOT']).expanduser().resolve()


def resolve_recording(value):
    value = str(value).replace('\\', '/')
    relative = Path(value)
    if not value or relative.is_absolute() or ':' in value or '..' in relative.parts:
        raise ValueError('녹음 폴더 내부의 상대 WAV 경로를 지정하세요.')
    root = audio_root()
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or target.suffix.lower() != '.wav':
        raise ValueError('허용된 WAV 경로가 아닙니다.')
    if not target.is_file():
        raise FileNotFoundError('WAV 파일을 찾지 못했습니다.')
    return target


def number(key, default, low, high):
    try:
        value = float(request.args.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f'{key}: 올바른 숫자를 입력하세요.')
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{key}: {low}~{high} 범위로 입력하세요.')
    return value


@explorer_bp.errorhandler(ValueError)
def bad_request(error):
    return jsonify(error=str(error)), 400


@explorer_bp.errorhandler(FileNotFoundError)
def not_found(error):
    return jsonify(error=str(error)), 404


@explorer_bp.errorhandler(sf.LibsndfileError)
def bad_audio(error):
    return jsonify(error='WAV 파일을 해석하지 못했습니다. 파일 형식을 확인하세요.'), 422


def catalog(refresh=False):
    root = audio_root()
    manifest_name = current_app.config.get('RECORDINGS_CSV', '')
    stamp = Path(manifest_name).stat().st_mtime_ns if manifest_name and Path(manifest_name).is_file() else 0
    key = (str(root), str(manifest_name), stamp)
    with _catalog_lock:
        cached = _catalog_cache.get(key)
        if not refresh and cached and time.monotonic() - cached[0] < 60:
            return cached[1]
        overrides, notices = {}, []
        if manifest_name:
            if not Path(manifest_name).is_file():
                notices.append('메타데이터 CSV를 찾지 못해 폴더 구조로 분류했습니다.')
            else:
                with open(manifest_name, encoding='utf-8-sig', newline='') as handle:
                    reader = csv.DictReader(handle)
                    fields = set(reader.fieldnames or [])
                    label = 'class' if 'class' in fields else 'unified_label'
                    if not {'path', 'dataset', label}.issubset(fields):
                        raise ValueError('CSV에 path, dataset, class 또는 unified_label이 필요합니다.')
                    for row in reader:
                        relative = Path(row['path'].replace(chr(92), '/')).as_posix()
                        overrides[relative] = {'dataset': row['dataset'], 'class': row[label],
                                               'recording_id': row.get('recording_id')}
        items, skipped = [], 0
        if root.is_dir():
            for candidate in sorted(root.rglob('*')):
                if candidate.suffix.lower() != '.wav' or not candidate.is_file():
                    continue
                try:
                    resolved = candidate.resolve()
                    if not resolved.is_relative_to(root):
                        continue
                    rel = candidate.relative_to(root).as_posix()
                    info = sf.info(resolved)
                    if info.frames <= 0 or info.samplerate <= 0:
                        skipped += 1
                        continue
                    parts = Path(rel).parts
                    meta = overrides.get(rel, {})
                    dataset = meta.get('dataset') or (parts[0] if len(parts) >= 3 else '미지정')
                    category = meta.get('class') or (parts[-2] if len(parts) >= 2 else '미지정')
                    items.append(dict(path=rel, name=candidate.name, dataset=dataset,
                                      recording_id=meta.get('recording_id') or Path(rel).with_suffix('').as_posix(),
                                      **{'class': category}, duration=round(info.duration, 6),
                                      sample_rate=info.samplerate, channels=info.channels))
                except (RuntimeError, OSError, ValueError):
                    skipped += 1
        else:
            notices.append('녹음 폴더가 없습니다. SEASOUND_AUDIO_ROOT를 실제 WAV 폴더로 설정하세요.')
        if skipped:
            notices.append(f'읽을 수 없는 녹음 {skipped}개를 목록에서 제외했습니다.')
        result = dict(items=items, notices=notices)
        # Bound this process-local cache when configurations change during tests.
        if len(_catalog_cache) > 8:
            _catalog_cache.clear()
        _catalog_cache[key] = (time.monotonic(), result)
        return result


@explorer_bp.get('', strict_slashes=False)
def recordings():
    result = catalog(request.args.get('refresh') == '1')
    dataset, category = request.args.get('dataset', ''), request.args.get('class', '')
    query = request.args.get('q', '').strip().casefold()
    lo, hi = number('min_duration', 0, 0, 1e9), number('max_duration', 1e9, 0, 1e9)
    if lo > hi:
        raise ValueError('최소 길이는 최대 길이보다 작거나 같아야 합니다.')
    offset, limit = int(number('offset', 0, 0, 1e9)), int(number('limit', 100, 1, 200))
    all_items = result['items']
    items = [r for r in all_items if (not dataset or r['dataset'] == dataset)
             and (not category or r['class'] == category) and lo <= r['duration'] <= hi
             and (not query or query in (r['path'] + ' ' + r['dataset'] + ' ' + r['class']).casefold())]
    return jsonify(recordings=items[offset:offset + limit], total=len(items),
                   offset=offset, limit=limit, notices=result['notices'],
                   datasets=sorted({r['dataset'] for r in all_items}),
                   classes=sorted({r['class'] for r in all_items if not dataset or r['dataset'] == dataset}))


@explorer_bp.get('/audio')
def audio():
    path = resolve_recording(request.args.get('path', ''))
    info = sf.info(path)
    # Browsers consistently decode PCM16 WAV. Preserve sample rate and all channels.
    if info.subtype == 'PCM_16':
        return send_file(path, mimetype='audio/wav', conditional=True)
    stat = path.stat()
    key = hashlib.sha256(f'{path}:{stat.st_mtime_ns}:{stat.st_size}'.encode()).hexdigest()
    folder = Path(current_app.config['AUDIO_PLAYBACK_CACHE'])
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'{key}.wav'
    if not target.is_file():
        fd, temporary = tempfile.mkstemp(suffix='.wav', dir=folder)
        os.close(fd)
        try:
            with sf.SoundFile(path) as source, sf.SoundFile(temporary, 'w', samplerate=info.samplerate,
                    channels=info.channels, subtype='PCM_16', format='WAV') as destination:
                for block in source.blocks(blocksize=65536, dtype='float32', always_2d=True):
                    destination.write(np.clip(block, -1, 1))
            os.replace(temporary, target)
        finally:
            if Path(temporary).exists():
                Path(temporary).unlink()
    return send_file(target, mimetype='audio/wav', conditional=True, download_name=path.stem + '.wav')


@explorer_bp.get('/waveform')
def waveform():
    path = resolve_recording(request.args.get('path', ''))
    with sf.SoundFile(path) as source:
        count = min(source.frames, 1200)
        if not count:
            raise ValueError('빈 녹음입니다.')
        edges = np.linspace(0, source.frames, count + 1, dtype=np.int64)
        minima, maxima, times = [], [], []
        for left, right in zip(edges[:-1], edges[1:]):
            # Bounded memory even for long, high-rate recordings.
            remaining, low, high = int(right - left), float('inf'), float('-inf')
            while remaining:
                block = source.read(min(remaining, 65536), dtype='float32', always_2d=True)
                if not len(block):
                    raise ValueError('WAV 파일 길이가 올바르지 않습니다.')
                if not np.isfinite(block).all():
                    raise ValueError('WAV에 유효하지 않은 신호 값이 있습니다.')
                mono = block.mean(axis=1)
                low, high = min(low, float(mono.min())), max(high, float(mono.max()))
                remaining -= len(block)
            minima.append(low)
            maxima.append(high)
            times.append(float((left + right) / 2 / source.samplerate))
        return jsonify(duration=source.frames / source.samplerate, sample_rate=source.samplerate,
                       times=times, min=minima, max=maxima, channel_mix='mean')


def measure_signal(samples, rate, bounds, band_limits, cfg, blades=None, *, background=False, stage=None):
    """Welch tonal peaks plus conditional RPM evidence for the segment API."""
    x = np.asarray(samples, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('WAV에 유효하지 않은 신호 값이 있습니다.')
    x = x - x.mean()
    nperseg = min(len(x), int(rate * 4), 65536)
    f, psd = welch(x, rate, window='hann', nperseg=nperseg, noverlap=nperseg // 2)
    reference = float(psd.max())
    empty = dict(tonals=[], modulation_hz=None, shaft_hz=None, shaft_rpm=None,
                 blade_count=blades, resolution_hz=float(f[1] - f[0]), band_hz=list(band_limits), shaft_candidates=[],
                 note='변조 후보를 검출하지 못했습니다. 회전수를 추정하지 않습니다.')
    if reference <= 1e-20 or np.sqrt(np.mean(x*x)) < 1e-9:
        empty['note'] = '무음 또는 신호가 너무 약합니다.'
        return empty
    db = 10 * np.log10(np.maximum(psd / reference, 1e-12))
    peaks, properties = find_peaks(db, prominence=8)
    floor = median_filter(db, size=31, mode='nearest')
    candidates = [int(p) for p in peaks if f[p] >= 10 and db[p] - floor[p] >= 6 and db[p] >= -50]
    candidates.sort(key=lambda p: psd[p], reverse=True)
    empty['tonals'] = [dict(hz=float(f[p]), relative_db=round(float(db[p]), 2)) for p in candidates[:5]]
    if len(x) < 2 * rate:
        return empty
    if stage:
        stage("demon")
    if background:
        combined = demon.spectrum(x, rate, cfg, bounds)
        dominant, _, _ = demon.analyze_spectrum(*combined, cfg, dominant_only=True)
        empty["modulation_hz"] = round(dominant, 3) if dominant is not None else None
        return empty
    window = demon.analyze_window(x, rate, cfg, bounds)
    dominant = window[0]
    empty["modulation_hz"] = round(dominant, 3) if dominant is not None else None
    candidates, accepted = demon.rank_windows([window], cfg)
    empty["shaft_candidates"] = candidates
    if blades and dominant is not None:
        empty.update(shaft_hz=dominant/blades, shaft_rpm=round(60*dominant/blades, 2),
                     shaft_method="explicit_blade_pass",
                     note="우세 변조가 날개 통과음이라는 가정으로 환산했습니다.")
    elif accepted:
        empty.update(shaft_hz=accepted[0]["hz"], shaft_rpm=accepted[0]["rpm"],
                     shaft_method="multiband_harmonics",
                     note="기본 반복을 축 1회전으로 가정한 음향 후보입니다.")
    elif dominant is not None:
        empty["note"] = "변조 검출 · 축 RPM 근거 부족"
    return empty


def clip_analysis(source, cfg, bounds, background, blades, *, stage=None, lofar=None):
    lofar = read_mode_settings("lofar") if lofar is None else lofar
    rate = source.samplerate
    if source.frames < 2:
        raise ValueError('분석할 음향 샘플이 부족합니다.')

    windows = demon.window_ranges(source.frames, rate, cfg)
    def mono_blocks():
        for first, last in windows:
            source.seek(first)
            samples = source.read(last - first, dtype="float64", always_2d=True).mean(axis=1)
            if len(samples) != last - first:
                raise ValueError('WAV 파일 길이가 올바르지 않습니다.')
            yield samples

    candidates, shaft_groups, reference = [], [], None
    hz = None
    modulated_segments = 0
    method = "dominant_modulation"
    if not background:
        if stage:
            stage("demon")
        if blades is None:
            hz, modulated_segments, measurements = demon.analyze_clip_modulation(
                mono_blocks(), rate, cfg, bounds
            )
            ranges = [(start / rate, end / rate) for start, end in windows]
            _, shaft_groups, _ = demon.clip_shaft_evidence(measurements, ranges, cfg)
            if shaft_groups:
                method = "multiband_harmonics"
            elif hz is not None:
                shaft_groups = [dict(hz=round(hz, 3), rpm=round(hz * 60, 2),
                                     assumption="one strongest acoustic modulation period equals one shaft revolution")]
        else:
            method = "explicit_blade_pass"
            measurements = [demon.analyze_window(samples, rate, cfg, bounds) for samples in mono_blocks()]
            ranges = [(first / rate, last / rate) for first, last in windows]
            centers = [(first + last) / 2 for first, last in ranges]
            ranked, accepted = demon.rank_windows(measurements, cfg, centers, limit=12)
            candidates, _, reference = demon.clip_shaft_evidence(measurements, ranges, cfg, ranked=ranked)
            shaft_groups = demon.blade_pass_rpm(measurements, blades, cfg, centers=centers, accepted=accepted)
            modulated_segments = sum(w[0] is not None for w in measurements)

    if stage:
        stage("lofar")
    tonal_windows = demon.window_ranges(source.frames, rate, {"window_seconds": 20, "overlap": 0})
    return {
        "scope": "clip", "start": 0, "end": source.frames / rate,
        "tonal_segments": len(tonal_windows), "tonal_segment_seconds": 20,
        "segments": len(windows), "segment_seconds": cfg["window_seconds"], "background": background,
        "shaft_candidates": candidates, "shaft_method": method, "rpm_reference": reference,
        "modulated_segments": modulated_segments, "modulation_hz": hz,
        "tonals": representative_tonal(source, tonal_windows, lofar), "tonal_band_hz": tonal_settings.tonal_band(lofar),
        "shafts": shaft_groups,
    }


def is_background_recording(path):
    relative = path.relative_to(audio_root()).as_posix()
    for record in catalog()["items"]:
        if record["path"] == relative:
            return record["class"].strip().casefold() == "background"
    return path.parent.name.casefold() == "background"


def analysis_stage(value):
    g.analysis_stage = value
    if value not in g.analysis_methods:
        g.analysis_methods.append(value)


@explorer_bp.get('/analysis')
@logged("metrics", None)
def analysis():
    path = resolve_recording(request.args.get('path', ''))
    scope = request.args.get('scope', 'segment')
    if scope not in ('segment', 'clip'):
        raise ValueError('지원하지 않는 분석 범위입니다.')
    start, seconds = number('start', 0, 0, 1e9), number('seconds', 10, 2, 30)
    blade_value = request.args.get('blades', '').strip()
    blades = number('blades', 1, 1, 20) if blade_value else None
    if blades is not None and not blades.is_integer():
        raise ValueError('블레이드 수는 정수여야 합니다.')
    blades = int(blades) if blades else None
    background = is_background_recording(path)
    g.analysis_stage = "configuration"
    cfg = demon.read_settings()
    g.analysis_stage = "wav_open"
    with sf.SoundFile(path) as source:
        rate = source.samplerate
        low = number('band_low', cfg['carrier_bands_hz'][0][0], 0, rate / 2)
        high = number('band_high', min(rate / 2, cfg['carrier_bands_hz'][-1][1]), 0, rate / 2)
        if low >= high:
            raise ValueError(f'복조 대역은 0 ≤ 하한 < 상한 ≤ {rate / 2:g} Hz여야 합니다.')
        bounds = (low, high) if 'band_low' in request.args or 'band_high' in request.args else None
        bands = [bounds] if bounds else cfg["carrier_bands_hz"]
        g.analysis_params.update(original_rate_hz=rate, channel_mix="mean", blades=blades,
            demon=cfg, requested_band_hz=bounds, effective_bands_hz=[[a, min(b, rate/2)] for a,b in bands if a < rate/2])
        if scope == 'clip':
            g.analysis_methods = []
            lofar = read_mode_settings("lofar")
            g.analysis_params.update(tonal_band_hz=tonal_settings.tonal_band(lofar), tonal_segment_seconds=20,
                                     lofar=lofar, tonal_min_peak_db=tonal_settings.MIN_PEAK_DB,
                                     tonal_min_standard_score=tonal_settings.MIN_STANDARD_SCORE,
                                     tonal_min_temporal_support=tonal_settings.MIN_TEMPORAL_SUPPORT)
            result = clip_analysis(source, cfg, bounds, background, blades, stage=analysis_stage, lofar=lofar)
            g.analysis_params.update(windows=result["segments"], tonal_windows=result["tonal_segments"])
            g.analysis_result = result
            return jsonify(result)
        frame = int(start * rate)
        if frame >= source.frames:
            raise ValueError('분석 시작 시간이 녹음 길이를 벗어났습니다.')
        frames = min(int(seconds * rate), source.frames - frame)
        if frames < 2 * rate:
            raise ValueError('변조 분석에는 최소 2초의 구간이 필요합니다.')
        if frames * source.channels > 8000000:
            raise ValueError('분석 데이터가 너무 큽니다. 구간 길이를 줄이세요.')
        source.seek(frame)
        x = source.read(frames, dtype='float64', always_2d=True).mean(axis=1)
    nperseg = min(frames, int(rate * 4), 65536)
    g.analysis_params.update(start_sec=frame/rate, end_sec=(frame+frames)/rate, nperseg=nperseg, noverlap=nperseg//2)
    g.analysis_methods = ["welch"]
    g.analysis_params.update(welch_window="hann", tonal_min_hz=10, peak_prominence_db=8,
                             floor_width_bins=31, min_excess_db=6, min_relative_db=-50)
    result = measure_signal(x, rate, bounds, (low, high), cfg, blades, background=background, stage=analysis_stage)
    for tonal in result['tonals']:
        tonal['hz'] = round(tonal['hz'], 3)
    if result['shaft_hz'] is not None:
        result['shaft_hz'] = round(result['shaft_hz'], 3)
    if background:
        result.update(shaft_hz=None, shaft_rpm=None, shaft_method=None, shaft_candidates=[], note='배경 녹음')
    result.update(start=frame / rate, end=(frame + frames) / rate, method='Welch PSD / Hilbert envelope + periodogram',
                  channel_mix='mean')
    g.analysis_result = dict(result, background=background)
    return jsonify(result)


@explorer_bp.get('/spectrogram')
@logged("spectrogram", None)
def spectrogram():
    mode = request.args.get('mode', '').lower()
    if mode not in MODES:
        raise ValueError('지원하지 않는 시각화 모드입니다.')
    path = resolve_recording(request.args.get('path', ''))
    g.analysis_methods = [mode]
    g.analysis_stage = "wav_open"
    settings = demon.read_settings() if mode == "demon" else read_mode_settings(mode)
    def compute():
        return recording_spectrogram(path, mode, g.analysis_params, stage=analysis_stage,
                                     demon_cfg=settings if mode == "demon" else None,
                                     analysis_cfg={mode: settings})
    payload, hit = cached_display(path, mode, settings, g.analysis_params, compute)
    g.analysis_cache = "hit" if hit else "miss"
    return jsonify(dict(payload, cache_hit=hit, display_cache_hit=hit))

