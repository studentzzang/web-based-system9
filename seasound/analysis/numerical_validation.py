"""Reproduce the numerical accuracy examples for SeaSound's signal processing."""
import csv
import json
import math
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import yaml
from data_io.project_config import project_settings

from dsp import demon
from dsp.explorer_spectrogram import read_mode_settings, lofar_chunk, stft_chunk
from dsp.stft_cache import load_config
from dsp.tonal import representative_tonal
from robustness.experiment import run
from sim.propagation import transmission_loss_db

ROOT = Path(__file__).resolve().parents[1]


def result(method, case, expected, actual, tolerance, unit):
    error = abs(actual - expected) if actual is not None else None
    return dict(method=method, case=case, expected=expected, actual=actual,
                absolute_error=error, tolerance=tolerance, unit=unit,
                passed=error is not None and error <= tolerance)


def tone_examples(stft_cfg, lofar):
    rate = 16000
    times = np.arange(20 * rate) / rate
    rows = []
    for hz in (50, 120):
        samples = (0.5 * np.sin(2 * np.pi * hz * times)).astype(np.float32)
        for method, transform in (("STFT", lambda: stft_chunk(samples, rate, stft_cfg)),
                                  ("LOFAR", lambda: lofar_chunk(samples, rate, lofar))):
            frequencies, _, levels = transform()
            power = np.mean(10 ** (levels.astype(float) / 10), axis=1)
            detected = float(frequencies[np.argmax(power)])
            rows.append(result(method, f"{hz} Hz", hz, detected,
                               float(frequencies[1] - frequencies[0]), "Hz"))
        with sf.SoundFile(wav_buffer(samples, rate)) as source:
            windows = demon.window_ranges(source.frames, rate, {"window_seconds": 20, "overlap": 0})
            tonals = representative_tonal(source, windows, lofar)
        rows.append(result("LOFAR tonal", f"{hz} Hz", hz,
                           tonals[0]["hz"] if tonals else None, lofar["target_rate_hz"]/lofar["n_fft"], "Hz"))
    return rows


def wav_buffer(samples, rate):
    stream = BytesIO()
    sf.write(stream, samples, rate, format="WAV", subtype="FLOAT")
    stream.seek(0)
    return stream


def modulation_examples(cfg):
    rate = 16000
    duration = max(80, math.ceil(cfg["window_seconds"] * cfg["min_contiguous_windows"]))
    times = np.arange(duration * rate) / rate
    rows = []
    for hz in (8, 8.17):
        samples = ((0.2 + 0.1 * np.cos(2 * np.pi * hz * times))
                   * np.cos(2 * np.pi * 1300 * times)).astype(np.float32)
        windows = demon.window_ranges(len(samples), rate, cfg)
        blocks = (samples[first:last] for first, last in windows)
        detected, _, measures = demon.analyze_clip_modulation(blocks, rate, cfg)
        rows.append(result("DEMON", f"{hz} Hz", hz, detected, 0.1, "Hz"))
        if hz == 8:
            centers = [(first + last) / (2 * rate) for first, last in windows]
            shafts = demon.blade_pass_rpm(measures, 4, cfg, centers=centers)
            rows.append(result("RPM (known 4 blades)", "8 Hz BPF", 120,
                               shafts[0]["rpm"] if shafts else None, 0.2, "rpm"))
    return rows, duration


def loss_examples():
    # Hand-calculated Thorp absorption at 1 kHz, rounded to 0.0690 dB/km.
    alpha = 0.0690
    rows = []
    for distance in (100, 1000, 5000):
        expected = 20 * math.log10(distance) + alpha * distance / 1000
        actual = transmission_loss_db(distance, 1000)
        rows.append(result("Transmission loss", f"{distance} m, 1000 Hz", expected, actual, 0.1, "dB"))
    relative_loss = transmission_loss_db(5000, 1000) - transmission_loss_db(100, 1000)
    expected = 20 * math.log10(50) + alpha * 4.9
    rows.append(result("Relative loss", "100 m to 5000 m", expected, relative_loss, 0.1, "dB"))
    return rows


def snr_examples(cfg, dsp_cfg, lofar):
    rate = 16000
    times = np.arange(4 * rate) / rate
    # Equal-amplitude integer-cycle tones have exactly equal theoretical RMS.
    # The second tone is a controlled additive noise example.
    signal = (0.25 * np.sin(2 * np.pi * 50 * times)).astype(np.float32)
    noise = (0.25 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)
    rows = []
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        source, noise_file = directory/"source.wav", directory/"noise.wav"
        sf.write(source, signal, rate, subtype="FLOAT")
        sf.write(noise_file, noise, rate, subtype="FLOAT")
        cfg = dict(cfg, snr_db=[20, 10, 0])
        data = run(source, [noise_file], cfg["reference_distance_m"], cfg, dsp_cfg,
                   directory, classifier=None, model_error="numerical test", lofar=lofar)
        for condition in data["conditions"][1:]:
            target = condition["target_snr_db"]
            actual = condition["actual_snr_db"]
            rows.append(result("SNR mix", f"{target} dB", target, actual, 0.1, "dB"))
            # Recompute independently from the exported PCM16 mixture.
            mixed, _ = sf.read(directory/f"{condition['index']}.wav", dtype="float64")
            recovered_noise = mixed/data["playback_gain"] - signal
            measured = float(10 * np.log10(np.mean(signal.astype(float)**2) /
                                           np.mean(recovered_noise**2)))
            rows.append(result("SNR exported WAV", f"{target} dB", target, measured, 0.1, "dB"))
    return rows


def main():
    stft_cfg = load_config()
    dsp_cfg = demon.read_settings()
    cfg = yaml.safe_load((ROOT/"configs/robustness.yaml").read_text("utf8"))
    lofar = read_mode_settings("lofar", stft_cfg)
    rows = tone_examples(stft_cfg, lofar)
    mod_rows, duration = modulation_examples(dsp_cfg)
    rows += mod_rows + loss_examples() + snr_examples(cfg, dsp_cfg, lofar)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = project_settings()["runs_root"]/"numerical-validation"/stamp
    out.mkdir(parents=True)
    settings = dict(stft=stft_cfg, lofar=lofar, demon=dsp_cfg,
                    robustness=cfg, modulation_test_duration_sec=duration,
                    synthetic_rate_hz=16000, tone_seconds=20, snr_seconds=4,
                    tested_snr_db=[20, 10, 0])
    (out/"settings.yaml").write_text(yaml.safe_dump(settings), "utf8")
    with (out/"results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/"validation.jsonl").write_text("".join(json.dumps(row, allow_nan=False)+"\n" for row in rows), "utf8")
    def fmt(value):
        return "미검출" if value is None else f"{value:.8f}".rstrip("0").rstrip(".")
    lines = ["# SeaSound 신호처리 수치 검증 예제", "",
             f"총 {len(rows)}개 검증 중 {sum(r['passed'] for r in rows)}개 통과.", "",
             "| 기법 | 입력 | 정답 | 실제 결과 | 절대 오차 | 허용 오차 | 단위 | 판정 |",
             "|---|---|---:|---:|---:|---:|---|---|"]
    for row in rows:
        lines.append("| " + " | ".join([row["method"], row["case"], fmt(row["expected"]),
                     fmt(row["actual"]), fmt(row["absolute_error"]), fmt(row["tolerance"]),
                     row["unit"], "통과" if row["passed"] else "실패"]) + " |")
    lines.extend(["", "## 1. STFT·LOFAR 토널 검출", "",
                  "16 kHz에서 20초 동안 진폭 0.5의 사인파 x(t)=0.5 sin(2πft)를 각각 50 Hz, 120 Hz로 생성했다.",
                  "STFT와 LOFAR는 실제 프로젝트의 파워 스펙트럼을 시간축으로 선형 평균하고 최대 파워 빈을 찾았다. LOFAR 대표 토널 검출 함수도 별도로 실행했다.",
                  f"STFT 빈 간격은 {stft_cfg['sample_rate']}/{stft_cfg['stft']['n_fft']} Hz이고 LOFAR는 {lofar['target_rate_hz']}/{lofar['n_fft']} Hz이다. 절대 오차가 한 빈 이내면 통과다.",
                  "", "## 2. DEMON 변조 주파수 및 RPM", "",
                  f"16 kHz, {duration}초 합성 신호 x(t)=(0.2+0.1 cos(2πfm t)) cos(2π·1300t)를 생성했다.",
                  "반송 주파수는 1300 Hz, 정답 변조 주파수 fm은 각각 8 Hz 및 8.17 Hz다. 원본 DEMON 함수에서 가장 강한 클립 변조 주파수를 검출했다.",
                  "20초 분석 창의 빈 간격은 1/20=0.05 Hz다. 8.17 Hz는 빈 사이에 위치해 양자화 오차가 생길 수 있다. 허용 오차는 0.1 Hz다.",
                  "날개 4개라는 정답 조건을 제공한 별도 RPM 예제는 8/4=2 Hz, 2×60=120 RPM이다. 실제 WAV의 축 회전 정답을 검증한 값은 아니다.",
                  "", "## 3. 전달손실", "",
                  "Thorp 흡수 계수 α(f)=0.11f²/(1+f²)+44f²/(4100+f²)+0.000275f²+0.003 (f는 kHz).",
                  "1 kHz에서 α≈0.0690 dB/km. 손 계산 TL=20 log10(r)+0.0690×r/1000.",
                  "예를 들어 r=1000 m이면 60+0.0690=60.0690 dB. 100 m 기준 5 km의 추가 손실은 20 log10(50)+0.0690×4.9≈34.3175 dB다.",
                  "", "## 4. SNR 혼합", "",
                  "4초의 50 Hz 신호와 440 Hz 가산 신호를 모두 진폭 0.25로 생성했다. 정수 주기의 사인파이므로 RMS는 모두 0.25/√2, 파워는 0.03125이다.",
                  "목표 SNR S에서 잡음 진폭 배율 g=RMS(신호)/RMS(잡음)×10^(−S/20).",
                  "20, 10, 0 dB의 이론 배율은 각각 0.1, 0.31622777, 1이며 혼합 후 잡음 파워는 0.0003125, 0.003125, 0.03125이다.",
                  "실제 환경 변화 함수에서 거리 감쇠 0인 기준 거리로 혼합하여 실제 SNR을 기록하고, 저장된 PCM16 WAV에서 원본 성분을 빼 독립적으로 다시 계산했다.",
                  "판정식은 |목표 SNR−실제 SNR|≤0.1 dB이다. 이 합성 예제의 잡음은 계산 검증용이며 실제 해양 잡음 성능은 별도 환경 변화 실험에서 확인한다.",
                  "", "## 재실행", "", "seasound 디렉터리에서 `python -m analysis.numerical_validation` 실행.",
                  "입력은 코드로 생성하며 실제 데이터셋이나 AI 가중치를 사용하지 않는다. 설정 및 정량 결과는 같은 실험 폴더에 저장된다."])
    (out/"report.md").write_text("\n".join(lines)+"\n", "utf8")
    print(out)
    for row in rows:
        print(row)
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
