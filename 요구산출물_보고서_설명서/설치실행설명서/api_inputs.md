# SeaSound API·입력 파일 설명서

Project 2+3 · AIS 연동 수중 음향 시각화 웹 플랫폼

API 기본 주소는 `http://127.0.0.1:5000`이다. 본문의 파일 경로는 저장소의 `seasound/`를 기준으로 한다. 서버 시작과 데이터 배치는 [설치·실행 설명서](./install_run.md)를 참고한다.

## 1. 설정 YAML

### 공통 경로

기본 `configs/setting.yaml`의 구조는 다음과 같다. `paths`의 상대 경로는 `seasound/` 아래에서 해석한다.

~~~yaml
dataset: VTUAD
paths:
  wav_root: data/vtuad_wav/strict_interval_wav/inclusion_4000_exclusion_6000
  catalog_csv: data/catalog.csv
  ais_csv: data/ais_clean.csv
  runs_root: runs
  simulator_config: configs/simulator.yaml
~~~

| 환경 변수 | 변경 대상 |
| --- | --- |
| `SEASOUND_SETTINGS` | 읽을 공통 YAML. 별도 파일은 절대 경로로 지정하면 실행 위치의 영향을 받지 않는다. |
| `SEASOUND_AUDIO_ROOT`, `SEASOUND_RECORDINGS_CSV` | 각각 `paths.wav_root`와 `paths.catalog_csv` |
| `SEASOUND_AIS_CSV`, `SEASOUND_RUNS_ROOT` | 각각 `paths.ais_csv`와 `paths.runs_root` |
| `SEASOUND_SIMULATOR_CONFIG`, `SEASOUND_SIMULATOR_RUNS_ROOT` | 각각 Simulator YAML과 두 지도 모듈의 저장 루트 |
| `SEASOUND_CLASSIFIER_CONFIG`, `EXPLORER_LOG_ROOT` | 각각 Classifier YAML과 Explorer 분석 로그 위치 |

공통 경로는 서버 시작 시 적용된다. 앱에서 해석한 공통 AIS 경로가 기본 `data/ais_clean.csv`와 다르면 그 경로가 두 모듈에 우선한다. 공통 경로가 기본값이면 각 모듈 YAML의 `ais_csv`가 적용된다. 새 CSV를 두 모듈에서 함께 사용하려면 `setting.yaml`의 `paths.ais_csv`를 새 파일로 지정한다.

### 모듈별 설정

| 파일 | 주요 키와 적용 대상 |
| --- | --- |
| `configs/analysis.yaml` | `sample_rate`와 `stft`의 FFT 크기·홉·윈도, `logmel`의 멜 대역·파워 기준, `lofar`의 샘플레이트·FFT·최대 주파수, `demon`의 반송 대역·변조 주파수·창·피크 판정 조건. Explorer와 Robustness 분석에 사용한다. |
| `configs/web.yaml` | `model_path`는 체크포인트, `device`는 `auto`/`cpu`/`cuda`, `max_upload_mb`는 업로드 상한(기본 50), `min_duration_sec`는 최소 길이(기본 1초), `log_path`는 추론 로그다. 선택 키 `max_segments`는 긴 녹음의 판정 구간 수를 제한한다. 클래스·정규화·전처리 값은 체크포인트에서 읽는다. |
| `configs/traffic.yaml` | `ais_csv`는 Traffic Map 입력이다. `date_utc`, `bounds.lat_min/lat_max/lon_min/lon_max`, `source_url`은 `scripts/build_ais.py`에서 정제 날짜·범위·출처 기록에 사용한다. 원본은 명령에 파일 경로로 전달한다. |
| `configs/simulator.yaml` | `ais_csv`, `sample_dataset`, `frequency_hz`(기본 1,000 Hz), `seed`, `minimum_distance_m`(기본 100 m), `reference_speed_kn`(기본 10 kn), `speed_db_per_doubling`(기본 3 dB), `source_level_db`, `sample_paths` 및 `audio`를 사용한다. |
| `configs/robustness.yaml` | `reference_distance_m`·`max_distance_m`(기본 100–5,000 m), `frequency_hz`, `snr_db`(기본 `[20, 10, 0]`), `seed`, `noise_root`·`noise_pattern`을 사용한다. `evaluation_distances_m`는 조건별 종합 평가 거리다. 웹 재생·그래프는 원본 1개와 SNR 조건 3개를 기준으로 한다. |
| `configs/preprocess.yaml`, `configs/train*.yaml` | 전처리는 학습용 카탈로그·WAV 루트와 16 kHz 변환, 기본 5초 세그먼트·2.5초 홉, Log-Mel 설정을 관리한다. 학습 YAML은 특징 폴더·클래스·시드·학습 조건을 지정한다. 녹음 단위 분할은 카탈로그의 `split`에 보관한다. |

Simulator의 `source_level_db`는 선종별 가정 소스 레벨이며, `sample_paths`는 `wav_root` 기준 상대 WAV 경로다. 예를 들어 `Tanker: vessel/9.wav`는 `<wav_root>/vessel/9.wav`를 읽는다. `audio.seconds`·`audio.sample_rate_hz`의 기본값은 5초·16,000 Hz이며, `audio.reference_rl_db`·`audio.rms_at_reference`는 계산 수신 레벨을 재생용 음량으로 바꾸는 기준이다. 시드는 동일 입력에서 재현 가능한 샘플 선택에 쓰인다.

Simulator는 구면 확산과 Thorp 흡수로 전달손실을 계산한다. 계산 거리를 `minimum_distance_m` 이상으로 놓고 거리 m로 확산 항을, 거리 km로 흡수 항을 계산한다. 선박별 `RL = SL - TL`이며 합성 RL은 선박별 레벨을 선형 에너지로 바꿔 합산한다. 이 단순화 모델은 수심·수온·해저 지형을 생략한다. 음향과 AIS는 수집 시각·해역이 달라 **통합 선종을 기준으로** 연결한다.

## 2. WAV와 녹음 카탈로그

| 사용처 | 입력 형식과 처리 |
| --- | --- |
| Explorer | `wav_root` 아래의 WAV를 탐색한다. HTTP `path`에는 `vessel/9.wav` 같은 상대 경로를 보낸다. 절대 경로와 상위 폴더 경로는 거부된다. 재생 파일은 필요할 때 PCM 16-bit로 변환하며, 파형·분석은 멀티채널 평균을 사용한다. |
| Classifier 업로드 | `multipart/form-data`의 `file`에 실제 RIFF/WAVE 파일을 넣는다. 확장자는 `.wav`, 기본 상한은 50 MB(50 × 1,024²바이트), 기본 최소 길이는 1초다. 기본 체크포인트로 5초 미만 입력을 판정할 때는 뒤를 0으로 채운다. 긴 녹음은 세그먼트별 확률을 평균한다. |
| Classifier 서버 녹음 | 목록 API가 반환한 `path`를 사용한다. 서버는 카탈로그와 `wav_root`의 실제 WAV를 대조한다. |
| Simulator | `sample_paths`의 WAV를 모노로 평균하고 필요하면 출력 샘플레이트로 변환한다. 짧은 샘플은 반복한다. 출력은 모노 PCM 16-bit WAV다. |
| Robustness Lab | 탐색된 선박 WAV와 `noise_root`·`noise_pattern`에 맞는 배경 WAV를 읽는다. 배경음을 선박 녹음과 같은 샘플레이트로 변환한다. 기준 거리에서 `snr_db`의 조건을 만들고, 더 먼 거리에서는 선박음에 거리 감쇠를 적용해 실제 SNR을 기록한다. |

녹음 카탈로그는 UTF-8 CSV다. Explorer의 최소 헤더는 `path`, `dataset`, `unified_label`이며 `class`를 `unified_label` 대신 쓸 수 있다. `recording_id`는 선택이다. Classifier에서 정답·분할·길이도 표시하려면 아래 여섯 열을 사용한다. `path`는 `wav_root`를 기준으로 작성하고 분할은 `train`, `val`, `test`를 사용한다.

~~~csv
recording_id,path,dataset,unified_label,split,duration_sec
vessel/0,./vessel/0.wav,VTUAD,Tug/Work,train,300.0
~~~

## 3. 정제 AIS CSV

Traffic Map과 Simulator는 `data/ais_clean.csv` 형태의 UTF-8 CSV를 읽는다. 아래 아홉 열의 헤더가 모두 필요하다. 값이 비어도 되는 열은 헤더를 유지한다.

| 열 | 값 |
| --- | --- |
| `mmsi` | 선박 식별자. 숫자 9자리 문자열 |
| `timestamp_utc` | 시간대가 있는 ISO 8601. 예제의 `Z`는 UTC |
| `lat`, `lon` | 십진도. 위도 −90~90, 경도 −180~180 |
| `sog_kn` | 속력(kn). 0~100 범위 또는 빈 값. NOAA 정제 도구의 허용 범위는 0~60 |
| `cog_deg` | 침로(도). 0~360 범위 또는 빈 값 |
| `vessel_type_code` | 원본 선종 코드. 미상이면 빈 값 |
| `unified_label` | `Cargo`, `Tanker`, `Passenger`, `Tug/Work`, `Fishing`, `Small craft`, `Other`. 빈 값은 `Other`로 읽는다. |
| `vessel_name` | 선박명. 비어 있으면 다른 시점의 이름이나 MMSI를 표시한다. |

~~~csv
mmsi,timestamp_utc,lat,lon,sog_kn,cog_deg,vessel_type_code,unified_label,vessel_name
303829026,2026-06-30T00:00:00Z,37.748200,-122.381300,0,188.9,70,Cargo,CAPE SABLE
~~~

정제 도구에 전달하는 NOAA 원본 `.csv.zst`에는 `mmsi,base_date_time,latitude,longitude,sog,cog,vessel_type,vessel_name` 열이 필요하다. 정제는 설정 범위의 행을 선택하고 같은 MMSI의 같은 UTC 분에는 마지막으로 읽은 행을 보존한다. 선종 코드 70–79는 Cargo, 80–89는 Tanker, 60–69는 Passenger, 31·32·52는 Tug/Work, 30은 Fishing, 36·37은 Small craft, 나머지는 Other로 매핑한다.

조회는 CSV의 시작·종료 시각 안에서 한다. 위치는 조회 시각 이전의 최신 관측값이다. 관측값이 15분보다 오래되면 해당 시각의 지도와 시뮬레이션에서 제외한다. 지도 응답의 짧은 항적은 최근 10분 기록이다. 개별 항적 API는 해당 선박의 전체 기록을 반환한다.

## 4. HTTP API

경로 앞에 기본 서버 주소를 붙인다. 쿼리의 파일 경로와 시각은 URL 인코딩한다. JSON 본문에는 `Content-Type: application/json`을 지정한다.

### Explorer

| 메서드·경로 | 입력 | 응답 |
| --- | --- | --- |
| `GET /api/recordings` | 선택 `dataset`, `class`, `q`, `min_duration`·`max_duration`(초), `offset`, `limit`(1~200, 기본 100), `refresh=1` | `recordings`, `total`, 필터 후보, `notices` |
| `GET /api/recordings/audio` | `path` | 재생용 `audio/wav` |
| `GET /api/recordings/waveform` | `path` | `duration`, `sample_rate`, `times`, `min`, `max` |
| `GET /api/stft` | `path`, 선택 `detail=frequency` | `frequencies`, `times`, `db`, `shape`, 캐시 정보. `detail=frequency`는 원래 주파수 빈을 유지한다. |
| `GET /api/recordings/spectrogram` | `path`, `mode=logmel`, `lofar` 또는 `demon` | `mode`, `axis`, `frequencies`, `times`, `db`, `shape`와 캐시 정보 |
| `GET /api/recordings/analysis` | `path`, 선택 `scope=clip` 또는 `segment`(기본), `start`(기본 0초), `seconds`(2~30, 기본 10초), `band_low`·`band_high`(Hz), `blades`(1~20 정수) | 토널·변조 주파수 등 분석 결과와 축 회전수 추정값. `clip`은 전체 녹음을 분석한다. |

복조 대역은 `0 ≤ band_low < band_high ≤ 원본 샘플레이트/2`를 만족해야 한다. `scope=segment`는 실제 길이가 최소 2초인 구간을 요구한다.

~~~text
GET /api/recordings?dataset=VTUAD&limit=5
GET /api/recordings/spectrogram?path=vessel%2F9.wav&mode=lofar
GET /api/recordings/analysis?path=vessel%2F9.wav&scope=clip
~~~

### Classifier

| 메서드·경로 | 입력 | 응답 |
| --- | --- | --- |
| `GET /api/classifier/model` | 없음 | 모델·체크포인트 정보와 전처리 설정 일부 |
| `POST /api/classifier/predict` | `multipart/form-data`의 `file`에 WAV | `label`, `confidence`, `probabilities`, 구간별 확률, 응답 시간과 `gradcam` |
| `GET /api/classifier/recordings` | 선택 `split`, `label`, `q`, `model_classes`(기본 `1`, `0`은 클래스 필터 해제), `offset`, `limit`(1~600, 기본 100) | 서버 녹음 목록과 정답 라벨·분할·기존 판정 정보 |
| `POST /api/classifier/predict_recording` | JSON `path`, 선택 `brief`와 `refresh`(불리언) | 분류 결과와 `true_label`, `correct`, `split`, `cached_result`. `brief`는 세그먼트와 Grad-CAM을 생략하며 `refresh`는 판정을 다시 계산한다. |
| `GET /api/classifier/gradcam/<name>` | 예측 결과의 `gradcam.url` 사용 | PNG |

아래 PowerShell 요청은 `seasound/`에서 실행한다.

~~~powershell
$base = 'http://127.0.0.1:5000'
$wav = 'data/vtuad_wav/strict_interval_wav/inclusion_4000_exclusion_6000/vessel/9.wav'
curl.exe --fail -F "file=@$wav" "$base/api/classifier/predict"
$body = '{"path":"vessel/9.wav","brief":true}'
Invoke-RestMethod "$base/api/classifier/predict_recording" -Method Post -ContentType 'application/json' -Body $body
~~~

Grad-CAM은 예측 클래스 확률이 가장 높은 구간에 대해 생성된다. 생성 실패 시에도 분류 결과와 `gradcam_error`가 반환된다. 업로드 상한 초과는 `413`, WAV 형식·길이 검증 실패는 `400`, 모델 로드 실패는 `500`이다.

### Traffic Map

| 메서드·경로 | 입력 | 응답·효과 |
| --- | --- | --- |
| `GET /api/traffic/meta` | 없음 | `date_utc`, `start_utc`, `end_utc`, `bounds`, `classes`, `point_count`, `vessel_count` |
| `GET /api/traffic/positions` | 선택 `at`(기본 첫 시각), `class`(생략 시 전체) | `at_utc`, `count`, `vessels`. 선박별 위치·속도·침로·관측 시각·최근 항적 |
| `GET /api/traffic/track/<mmsi>` | 9자리 MMSI | 해당 선박의 전체 `points` |
| `GET /api/traffic/runs` | 없음 | 저장 기록 목록 `runs` |
| `POST /api/traffic/runs` | JSON `at`, `center.lat`, `center.lon`, `zoom`(1~18). 선택 `class`, `selected_mmsi`, `playback_speed`(1, 4, 12 중 하나, 기본 4) | 현재 위치·설정 저장, `201`과 `id` |
| `GET /api/traffic/runs/<run_id>` | 저장 응답의 `id` | `config`, `result`와 `source_matches` |

~~~text
GET /api/traffic/positions?at=2026-06-30T12%3A30%3A00Z&class=Tanker
GET /api/traffic/track/303829026
~~~

`POST /api/traffic/runs` 본문 예시

~~~json
{
  "at": "2026-06-30T12:30:00Z",
  "class": "Tanker",
  "selected_mmsi": "",
  "center": {"lat": 37.75, "lon": -122.36},
  "zoom": 11,
  "playback_speed": 4
}
~~~

`class`와 `selected_mmsi`의 빈 문자열은 각각 전체 선종과 선택 없음이다. 잘못된 시각·좌표·필터·MMSI 형식은 `400`, 없는 항적·저장 ID는 `404`, AIS 읽기 실패는 `503`이다.

### Simulator

| 메서드·경로 | 입력 | 응답·효과 |
| --- | --- | --- |
| `GET /api/simulator/meta` | 없음 | AIS 범위, 기본 청음기·반경, 주파수, 흡수 계수, 음원 데이터셋 |
| `GET /api/simulator/scene` | 공통 쿼리 | 청음기 `receiver`, `positions`, 반경 안 `vessels`, `total_rl_db`, 시간별 `series` |
| `GET /api/simulator/audio` | 공통 쿼리 | `audio/wav` 반환과 동시에 새 기록 저장. `X-Simulation-Run-Id` 헤더로 저장 ID 전달 |
| `GET /api/simulator/runs` | 없음 | 저장 기록 목록 `runs` |
| `POST /api/simulator/runs` | 공통 쿼리. JSON 본문 없이 요청 | 합성 WAV와 결과 저장, `201`과 `id`·`has_audio` 반환 |
| `GET /api/simulator/runs/<run_id>` | 저장 ID | `config`, `result`, `has_audio`, `source_matches` |
| `GET /api/simulator/runs/<run_id>/audio` | 저장 ID | 저장된 `preview.wav` |

| 공통 쿼리 | 범위와 기본값 |
| --- | --- |
| `at` | AIS 시간 범위 안의 시간대 포함 ISO 8601, 기본은 시작 시각 |
| `lat`, `lon` | 위도 −90~90, 경도 −180~180, 기본은 해역 중심 |
| `radius_km` | 0.5~20 km, 기본 5 km |
| `window_minutes` | 15~120분 정수, 기본 60분 |
| `map_zoom` | 1~18, 기본 11. `/audio`와 `POST /runs`의 지도 상태 저장에 사용 |

~~~text
GET /api/simulator/scene?at=2026-06-30T12%3A30%3A00Z&lat=37.750087&lon=-122.357483&radius_km=5&window_minutes=30
POST /api/simulator/runs?at=2026-06-30T12%3A30%3A00Z&lat=37.750087&lon=-122.357483&radius_km=5&window_minutes=30&map_zoom=11
~~~

`vessels`에는 `mmsi`, `unified_label`, `timestamp_utc`, `distance_m`, `sog_kn`, `sl_db`, `tl_db`, `rl_db` 등이 들어 있다. `series`는 5분 간격과 창의 마지막 시각을 포함한다. 반경 안에 선박이 없으면 `total_rl_db`는 `null`이다. 저장된 `result`에는 시각별 선박 목록과 합성에 사용한 `sample_sources`가 추가된다. 검증 오류는 `400`, 없는 입력·기록·WAV는 `404`, 샘플 WAV 해석 실패는 `422`를 반환할 수 있다.

### Robustness Lab과 실험 관리

아래 경로는 HTML, 리다이렉트 또는 결과 파일을 반환한다.

| 메서드·경로 | 입력 | 응답·효과 |
| --- | --- | --- |
| `GET /robustness` | 선택 `run=<실험 ID>` | 실험 화면 또는 저장한 결과 |
| `POST /robustness` | 폼 데이터 `path`, `distance`(m 정수, 기본 설정 100~5,000) | 원본과 설정된 SNR 조건을 실행·저장하고 `303`으로 결과 화면 이동. 잘못된 폼은 `400` HTML. |
| `GET /robustness/results/<key>/<index>.<ext>` | 32자리 실험 키, `index` 0~3(0은 원본, 1~3은 YAML의 SNR 순서), `ext`는 `wav` 또는 `png`. PNG의 선택 `mode`는 `lofar`(기본), `stft`, `logmel`, `demon`. | WAV 또는 PNG |
| `GET /robustness/evaluation/<study_id>/<filename>` | 종합 평가 ID와 `conditions.csv` 또는 `conditions.png` | 조건별 종합 평가 파일 |
| `GET /experiments` | 선택 `module`, `kind`, `q`, `p`, 비교할 ID `a`·`b` | 실험 목록과 A/B 비교 HTML |
| `GET /experiments/file/<filename>` | 목록에서 선택한 `module`, `kind`, `run`과 파일 이름 | 저장 파일 다운로드 또는 재생·표시 |

~~~powershell
curl.exe -i -d 'path=vessel/9.wav&distance=1000' http://127.0.0.1:5000/robustness
~~~

응답의 `Location`으로 이동하면 원본과 기본 SNR 20·10·0 dB 조건을 확인할 수 있다. 실험 관리의 `module`은 `explorer`, `classifier`, `traffic`, `simulator`, `robustness`다. 예를 들어 `/experiments?module=robustness&kind=single`은 개별 환경 변화 실험을 보여 준다.

### 저장 결과와 재현

Traffic Map과 Simulator의 `traffic.jsonl`과 `simulation.jsonl`은 실행 한 건을 각각 한 줄에 기록한다. 같은 폴더의 `config.yaml`에는 입력 AIS 경로와 SHA-256이 저장된다. `source_matches=false`이면 저장 당시 경로를 찾을 수 없거나 현재 파일 해시가 다르다.

Robustness Lab은 `settings.yaml`에 거리, 녹음·배경음, 배경음 오프셋과 조건을 기록한다. `environment.jsonl`에는 목표·실제 SNR, 감쇠, LOFAR 재검출, DEMON 및 분류 결과가 들어 있다. 재실험에는 YAML, 시드, 원본 데이터와 모델 체크포인트를 함께 맞춘다.

근거는 `Project 2+3.pdf` 3–7쪽과 저장소의 `web/`, `configs/`, `data_io/`, `sim/`, `robustness/`, `logging_utils/` 구현이다.
