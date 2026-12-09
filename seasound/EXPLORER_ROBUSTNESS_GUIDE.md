# SeaSound Explorer 및 Robustness Lab 설치·실행·설정·API 설명서

## 1. 설치 및 실행

저장소 루트에서 데이터와 모델 가중치가 준비된 상태를 기준으로 한다. Windows에서는 다음 명령을 실행한다.

```powershell
cd seasound
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ../requirements.txt
python -m web.app
```

기존 가상환경이 있다면 활성화 후 설치 및 실행 명령을 사용한다. 브라우저에서 `http://127.0.0.1:5000/explorer` 또는 `http://127.0.0.1:5000/robustness`를 연다.

VTUAD 데이터셋은 팀의 배포 안내(저장소 README)에 따라 seasound/data 아래에 내려받는다. `configs/setting.yaml`의 입력 경로, `configs/robustness.yaml`의 배경 잡음 경로, `configs/web.yaml`의 모델 가중치 경로가 실제 파일과 일치해야 한다. AI 가중치가 준비되면 웹에서 사용하는 모델을 변경할 수 있다.

## 2. 설정 파일 설명 (발표용 핵심)

모든 경로 예시는 seasound 폴더 기준이다. YAML 변경 후 공통 경로와 데이터셋을 바꾼 경우 Flask 서버를 재시작한다.

### configs/setting.yaml — 공통 데이터 및 저장 경로

| 설정 | 의미 |
|---|---|
| dataset | 종합 평가에서 선택할 데이터셋 이름 |
| paths.wav_root | WAV의 최상위 폴더 |
| paths.catalog_csv | 녹음별 ID, 클래스 및 분할 목록 |
| paths.ais_csv | 정제된 AIS 데이터 경로 |
| paths.runs_root | 웹 실험 및 평가 결과 저장·조회 위치 |
| paths.simulator_config | 현재 데이터셋의 시뮬레이터 설정 경로 |

**발표 핵심** — 데이터와 저장 위치를 한곳에 지정하여 소스 코드 변경 없이 교체한다.

### configs/analysis.yaml — Explorer 음향 분석

| 분석 | 주요 설정 | 의미 |
|---|---|---|
| STFT | sample_rate=16000, n_fft=2048, hop_length=512 | 16 kHz 신호를 2,048샘플씩 FFT하고 512샘플씩 이동 |
| STFT | window=hann, center=false | Hann 창을 사용하고 중앙 패딩을 사용하지 않음 |
| Log-Mel | target_rate_hz=16000, n_fft=1024, hop_length=320 | 16 kHz, FFT 및 프레임 이동 간격 |
| Log-Mel | n_mels=128, fmin=10, fmax=8000 | 10~8,000 Hz를 128개 Mel 대역으로 표현 |
| Log-Mel | ref, amin, top_db | dB 환산 기준, 최저 파워, dB 제한 |
| LOFAR | target_rate_hz=2000, n_fft=2000, hop_length=500 | 1 Hz 주파수 빈, 0.25초 프레임 간격 |
| LOFAR | max_frequency_hz=500 | 저주파 분석 상한 |
| DEMON | carrier_bands_hz, modulation_range_hz | 반송 대역 5개에서 포락선 변조 0.5~50 Hz 탐색 |
| DEMON | envelope_rate=200, window_seconds=20, overlap=0 | 포락선을 200 Hz로 변환하고 20초 단위로 분석 |
| DEMON | min_contiguous_windows, tracking, max_drift_hz_per_second, max_gap_windows, min_shared_orders | 연속 배음 추적 및 허용 변화 |
| DEMON | min_band_power_fraction, local_noise_width_hz, min_peak_db, min_peak_power_fraction | 대역 에너지와 주변 잡음 대비 피크 조건 |
| DEMON | max_harmonic, match_bins, min_explained_power, min_window_fraction | 배음 후보 탐색과 반복·파워 근거 |
| DEMON | min_score, min_score_margin, min_rpm_orders, score_weights | 축 후보 평가 및 점수 가중치 |

**발표 핵심** — FFT 빈 간격은 샘플링레이트/FFT 크기, 이동 시간은 hop_length/샘플링레이트다. STFT는 시간·주파수, LOFAR는 저주파 토널, Log-Mel은 Mel 대역 패턴, DEMON은 진폭의 반복 주기를 분석한다. 축 회전수는 음향 기반 추정이며 실제 축 센서의 측정값은 없다.

### configs/robustness.yaml — 환경 변화 실험

| 항목 | 의미 |
|---|---|
| reference_distance_m: 100 | 원본 녹음 레벨을 가정한 기준 거리 |
| max_distance_m: 5000 | 웹 실험 최대 거리 |
| frequency_hz: 1000 | 전달손실 계산 기준 주파수 |
| snr_db: [20, 10, 0] | 기준 거리의 목표 SNR |
| seed: 42 | 잡음 파일·시작 위치 선택 재현용 시드 |
| noise_root, noise_pattern | 실제 ShipsEar 배경 잡음 파일 경로 |
| evaluation_distances_m: [100, 1000, 5000] | 종합 평가 코드에서 비교할 거리 |

**발표 핵심** — 시작 시드와 잡음 크기는 동일하게 유지하고 거리별로 선박 신호만 감쇠한다. 웹에서는 100~5,000 m 사이의 임의 정수 거리를 지정할 수 있으며 실행한 결과가 실험 ID별로 저장된다. 종합 평가에서는 지정한 거리·SNR 조합으로 여러 테스트 녹음을 비교한다.

### 나머지 설정 파일 (팀 통합)

- `preprocess.yaml` — 학습용 WAV 경로·카탈로그, 16 kHz 변환, 5초 세그먼트와 2.5초 hop, Log-Mel 특징 형식.
- `preprocess_nfft4096.yaml`, `preprocess_refmax.yaml` — FFT 크기·주파수 범위·dB 정규화 조건 비교용 프로필.
- `train.yaml` — 모델, 클래스, 특징 데이터 경로, 시드, 에폭, 학습률, 배치 크기, 모델 선택 기준.
- `web.yaml` — 웹 분류 및 환경 변화 실험에 사용할 모델 가중치, 추론 장치와 로그 경로.
- `simulator.yaml` — 선종별 음원 레벨·WAV 샘플 매핑, 거리·주파수·기준 속도, 재생 샘플 길이.
- `comparison.yaml` — 비교할 외부 데이터셋과 클래스 매핑, LOFAR FFT 크기 및 토널 분석 구간 길이.

현재 학습 설정에는 `batch_size:32` 형태의 YAML 구문이 남아 있다. 재학습 전에 AI 담당자가 `batch_size: 32`로 구문을 정리해야 한다. 기존 학습된 best.pt를 사용하는 웹 실행과 위의 담당 분석 실험은 train.yaml을 읽지 않는다.

## 3. 입력 파일 형식 및 데이터 교체

### WAV

표준 WAV 파일. Explorer는 경로를 상대 경로로 받아 원본을 읽으며 다채널은 채널 평균으로 분석한다. 학습 특징 생성기는 현재 Mono WAV를 사용한다. 파일의 샘플링레이트는 헤더에서 읽고 분석 설정에 맞게 리샘플링한다.

### catalog.csv

```csv
recording_id,path,dataset,unified_label,split,duration_sec
vessel/0,./vessel/0.wav,VTUAD,Tug/Work,train,300.0
```

`recording_id`는 유일한 녹음 ID, `path`는 WAV 루트 기준 상대 경로다. `dataset`은 데이터셋 이름, `unified_label`은 통합 클래스, `split`은 train/val/test 등의 용도, `duration_sec`는 길이다.

### ais_clean.csv

```csv
mmsi,timestamp_utc,lat,lon,sog_kn,cog_deg,vessel_type_code,unified_label,vessel_name
123456789,2026-06-30T00:00:00Z,35.1,129.1,10,90,70,Cargo,Example
```

MMSI는 9자리, 좌표는 십진 도, 속도는 노트, 진행 방향은 도, 시각은 UTC로 기록한다. 다른 해역의 정제 CSV도 같은 열 형식을 사용한다. TrafficMap 및 Simulator의 초기 지도 범위와 시각 범위가 새 AIS 데이터에 맞게 설정된다.

### 다른 녹음·해역으로 교체하는 순서

1. 새 WAV 루트, 카탈로그 및 AIS CSV를 준비한다.
2. `setting.yaml`의 dataset 및 paths를 새 파일로 지정한다. 기존 실험을 같은 폴더에서 조회하려면 runs_root를 유지하고, 결과를 분리하려면 다른 runs_root를 지정한다.
3. 환경 변화 잡음 및 시뮬레이션 샘플을 바꿀 경우 robustness.yaml, simulator.yaml의 해당 경로와 클래스 매핑을 수정한다. 새 모델을 사용하려면 web.yaml의 model_path를 지정한다.
4. 학습 전처리를 다시 할 경우 preprocess.yaml의 catalog와 wav_root도 새 입력으로 지정한다.
5. Flask를 다시 실행한다. 새 recordings API의 데이터셋 목록 및 TrafficMap의 AIS 메타데이터를 확인한다.

프로필을 별도 파일로 저장하고 `$env:SEASOUND_SETTINGS = "configs/setting_other.yaml"`로 선택할 수도 있다. 로그는 결과 및 조건 기록으로 사용하며, runs_root를 바꾸면 웹의 환경 변화 종합 평가와 분석·시뮬레이션 저장 경로도 변경된다.

실제 로컬 DeepShip 63개 WAV의 전환용 설정도 준비했다.

```powershell
$env:SEASOUND_SETTINGS = "configs/setting_deepship.yaml"
python -m web.app
```

종료 후 환경변수를 해제하면 기본 VTUAD로 돌아간다.

```powershell
Remove-Item Env:SEASOUND_SETTINGS
```

DeepShip의 외부 분석 카탈로그는 해당 비교 실험에 저장되어 있으며, `python -m analysis.class_spectra --split all`로 분석할 수 있다. 이 카탈로그에는 학습용 train/val/test 분할을 임의 지정하지 않았다. AI 종합 평가를 새 데이터로 재실행할 경우 해당 모델의 테스트 목록과 정답 라벨을 준비한다. DeepShip 시뮬레이터 프로필의 음향 샘플은 실제 제공된 네 선종만 지정되어 있다.

검증 결과: 설정을 DeepShip 프로필로 변경한 뒤 실제 녹음 63개의 목록 조회, Passengership/30.wav의 STFT·LOFAR 계산, Simulator의 데이터셋 메타데이터 확인에 성공했다. 별도의 합성 WAV·AIS(위도 35.1°, 경도 129.1° 부근) 프로필을 사용한 통합 테스트에서도 Explorer, TrafficMap, Simulator 및 Robustness 요청과 새 로그 경로 저장을 확인했다. 다른 실측 해역 AIS 전체에 대한 점검은 해당 AIS 파일을 준비한 후 진행할 수 있다.

## 4. 담당 API 설명

| 메서드·주소 | 입력 | 반환 |
|---|---|---|
| GET /api/recordings | dataset, class, min_duration, max_duration, q, offset, limit | 녹음 목록·메타데이터 |
| GET /api/recordings/audio | path | 브라우저 재생용 WAV |
| GET /api/recordings/waveform | path | 시간별 최소·최대 진폭과 길이 |
| GET /api/stft | path, detail=frequency | 주파수·시간·상대 dB 배열, 캐시 여부 |
| GET /api/recordings/spectrogram | path, mode=logmel/lofar/demon | 주파수·시간·상대 dB 배열 |
| GET /api/recordings/analysis | path, scope=clip | 전체 녹음 토널 및 DEMON 추정 |
| GET /robustness | run(선택) | 환경 변화 실험 화면과 최근 완료 종합 평가 |
| POST /robustness | path, distance (m, 정수) | 환경 변화 실행 후 실험 결과 화면으로 이동 |
| GET /robustness/results/<실험ID>/<index>.wav | index 0~3 | 원본 또는 열화 WAV |
| GET /robustness/results/<실험ID>/<index>.png | mode=stft/logmel/lofar/demon | 해당 시각화 이미지 |
| GET /robustness/evaluation/<평가ID>/conditions.png | 완료된 평가 ID | 거리·SNR 종합 비교 그래프 |
| GET /robustness/evaluation/<평가ID>/conditions.csv | 완료된 평가 ID | 정량 평가표 |
| GET /experiments | module, kind, q, a, b, p | 모듈별 저장된 실험 및 비교 화면 |
| GET /experiments/file/<파일명> | module, kind, run | 선택한 실험의 설정·로그·결과 파일 |

상대 경로는 URL 인코딩할 수 있다. 예를 들어 `/api/stft?path=vessel%2F0.wav&detail=frequency`를 요청한다. 웹 화면에는 녹음의 상대 주파수 파워를 나타내며 그래프는 미리 계산된 결과를 디스크 캐시로 재사용한다.

AIS 관련 API는 GET /api/traffic/meta, /api/traffic/positions?at=UTC시각&class=Cargo, /api/traffic/track/<MMSI> 및 GET /api/simulator/meta, /api/simulator/scene, /api/simulator/audio를 사용한다.

## 5. 실험 재실행과 로그

```powershell
python -m analysis.class_spectra --split test
python -m analysis.robustness_conditions
python -m analysis.dataset_preprocess_comparison
python -m analysis.numerical_validation
```

환경 변화 종합 실험은 현재 분류 모델의 지원 선종 중 테스트 목록과 일치하는 녹음을 전부 선택한다. 작은 시범 실험은 `python -m analysis.robustness_conditions --per-class 2`로 수행할 수 있다.

종합 평가는 녹음·거리별 환경 로그를 즉시 저장한다. 중단된 평가를 동일 설정으로 이어서 실행할 경우 `python -m analysis.robustness_conditions --resume runs/robust/condition-study-<ID>`를 사용한다. 시범 평가를 재개할 때는 기존의 --per-class 값도 전달한다.

- Explorer: runs/explorer/analysis-<ID>/settings.yaml, analysis.jsonl, result.json — 요청별 실제 설정, 녹음 ID, 기법, 분석 파라미터, 대표 토널, DEMON 추정값, 시간, 캐시 및 API 응답. 기존 runs/explorer/analysis-*.jsonl도 조회 가능.
- 환경 변화 개별 실험: runs/robust/<ID>/settings.yaml, environment.jsonl, WAV·이미지.
- 환경 변화 종합 평가: runs/robust/condition-study-<ID>/settings.yaml, environment.jsonl, recordings.csv, by_class.csv, conditions.csv, conditions.png.
- 선종별 평가: runs/class-spectra-<ID>/.
- 데이터셋·전처리 비교: runs/dataset-comparison/<ID>/.
- 수치 검증: runs/numerical-validation/<ID>/.

웹의 Robustness Lab 하단은 가장 최근 완료된 종합 평가의 그래프와 평가표를 자동 표시한다. 개별 실험은 한 녹음의 원본과 열화 결과를 보여준다. Macro F1은 여러 테스트 녹음의 정답과 예측을 모아 계산한다.

공통 Experiments 화면(`/experiments`)에서는 Explorer, Classifier, Traffic Map, Simulator, Robustness Lab의 저장 기록을 모듈과 유형으로 조회한다. 같은 유형의 두 기록을 선택하면 주요 결과와 조건별 수치, 변경된 설정을 비교하고 원본 로그 및 결과 파일을 확인할 수 있다. 이전 Explorer 분석과 Classifier 추론은 JSONL의 기록 행 단위로 표시하며, 새 Explorer 분석 및 학습·AIS 정제·시뮬레이션·환경 변화 등은 저장된 실험 ID를 사용한다. 조회·비교 과정은 기존 기록을 변경하지 않는다.

Experiments에서 모듈별 실행 화면을 열어 새 실험을 수행하고, 해당 화면 상단의 결과 비교 링크로 돌아와 저장된 결과 A/B를 선택한다. 종합 평가, 모델 학습 등 터미널 실행 유형은 해당 실행 명령을 표시하며 수행이 완료된 후 목록을 다시 읽는다.

데이터셋별 및 전처리 조건별 LOFAR 비교 실험은 [데이터셋 비교 보고서](runs/dataset-comparison/20261205T143628889871Z/report.md)에 정리했다. VTUAD 공통 네 선종 56개와 DeepShip 63개를 비교하고, 동일 7개 WAV에서 FFT 및 분석 구간을 바꾼 실험이다.

## 6. 담당 원인 분석 사례

원인 분석은 Cargo 녹음 vessel/181의 5 km, 기준 SNR 20 dB 조건을 사용했다.

- 원본: 52~53 Hz 토널 3구간, DEMON 0.55 Hz, Cargo 예측.
- 5 km: 실제 SNR −14.32 dB, 재검출 0/3구간, DEMON 0.85 Hz, Tug/Work 예측.
- 대조 실험: 같은 거리에서 잡음도 같은 전달손실만큼 낮추어 실제 SNR 20 dB로 맞춤. 토널 2/3구간, DEMON 0.55 Hz, Cargo 예측으로 복귀.

같은 선박 신호·거리에서 잡음만 감소시켰을 때 결과가 회복되므로 잡음이 해당 파일의 검출 저하에 기여했다는 근거가 된다. 실제 축 회전 정답은 없어 DEMON 변조 주파수는 원본 검출값과 비교한다. 기존 6개 시범 실험의 상세 로그와 재실험 근거는 [보고서](runs/robust/condition-study-20261205T044416896126Z/report.md)와 [noise_control.json](runs/robust/condition-study-20261205T044416896126Z/noise_control.json)에 기록했다.

추가 원인 확인용 [토널 대역 비교 그래프](runs/robust/condition-study-20261205T044416896126Z/noise_case_spectrum.png)에서 52~53 Hz 그룹의 선박 신호/가산 잡음 파워 비율은 기존 −6.52 dB에서 대조 조건 +27.80 dB로 변화했다.
