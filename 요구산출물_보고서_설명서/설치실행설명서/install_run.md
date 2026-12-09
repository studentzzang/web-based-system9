# SeaSound 설치·실행 설명서

Project 2+3 · AIS 연동 수중 음향 시각화 웹 플랫폼

SeaSound는 Flask와 로컬 파일로 실행한다. 이 문서는 Explorer, Classifier, Traffic Map, Simulator, Robustness Lab 실행과 실험 기록 확인 방법을 다룬다. 명령은 Windows PowerShell 기준이다.

## 1. 코드와 데이터 준비

프로젝트 코드는 [SeaSound GitHub 저장소](https://github.com/studentzzang/web-based-system9)에서 받는다. Git이 설치된 PC에서는 프로젝트를 저장할 폴더에서 PowerShell을 열고 다음 명령을 실행한다.

~~~powershell
git clone https://github.com/studentzzang/web-based-system9.git
Set-Location .\web-based-system9
~~~

Git 없이 받으려면 저장소에서 **Code → Download ZIP**을 선택하고 압축을 푼다. ZIP이나 제출물로 받은 경우에는 `requirements.txt`가 있는 폴더에서 PowerShell을 연다.

저장소 루트에 `requirements.txt`가 있고, 그 아래 `seasound/web/app.py`가 있어야 한다. 64비트 Python 3.14.10과 브라우저를 준비한다. Classifier는 CPU에서 실행할 수 있다. 지도 화면을 표시하려면 브라우저에서 Leaflet CDN과 OpenStreetMap 타일 서버에 접속할 수 있어야 한다.

데이터베이스 설치는 필요 없다.

### Git 복제본에 포함된 파일

저장소를 복제하면 아래 CSV와 배경 WAV를 `seasound/data/`에서 바로 확인할 수 있다.

| 기본 경로 | 용도 |
| --- | --- |
| `seasound/data/ais_clean.csv` | Traffic Map과 Simulator가 읽는 샌프란시스코만 정제 AIS 데이터 |
| `seasound/data/catalog.csv` | Explorer와 Classifier에서 사용할 녹음 경로·선종·분할 목록 |
| `seasound/data/metadata.csv` | VTUAD 원본 녹음의 파일 경로·선종·샘플레이트 등의 메타데이터 |
| `seasound/data/background_wav/82__27_09_13_H3_lluvia.wav` | Robustness Lab 기본 ShipsEar E 클래스 배경음 |

기본 Classifier 체크포인트도 Git에 포함된다. `seasound/runs/20261125-194621_4cls_nfft4096_s42/best.pt`에 있으며 Robustness Lab의 AI 비교에도 사용한다.

### Google Drive에서 받을 데이터

VTUAD 음원은 팀 Google Drive 공유 폴더에서 `vtuad_wav` 폴더를 다운로드해 `seasound/data/` 아래에 배치한다.

[SeaSound 데이터 다운로드 (Google Drive)](https://drive.google.com/drive/folders/1vmaN0xddbcEUEyNR5cucV47nxscV3PtI)

다운로드한 파일은 하위 폴더 구조를 유지하면서 아래 기본 경로에 배치한다. 압축 파일로 받았다면 압축을 푼 뒤 최종 경로를 확인한다.

| 기본 경로 | 용도 |
| --- | --- |
| `seasound/data/vtuad_wav/strict_interval_wav/inclusion_4000_exclusion_6000/` | 기본 VTUAD 음원 루트. 내부 `vessel/` 등 하위 폴더를 유지한다. |

기본 VTUAD 음원 루트에는 WAV가 525개 있다. 음원을 다른 폴더에 유지하려면 `seasound/configs/setting.yaml`의 `paths.wav_root`를 실제 음원 루트로 바꾼다.

## 2. Python 환경과 Flask 서버 실행

처음 설치하는 경우에는 아래 [새 가상환경 설치](#새-가상환경-설치)부터 진행한다.

### 팀 실행 환경으로 시작

팀에서 의존성을 설치해 둔 환경이 있다면 저장소 루트에서 그 Python을 지정한다. 경로를 묻는 메시지가 뜨면 Python 3.14.10으로 준비된 환경의 `python.exe` 전체 경로를 입력한다. 버전 출력이 `Python 3.14.10`인지 확인한다.

~~~powershell
$python = Read-Host 'SeaSound 실행 환경의 python.exe 경로'
& $python --version
Set-Location .\seasound
& $python -m flask --app web.app run --host 127.0.0.1 --port 5000
~~~

브라우저에서 `http://127.0.0.1:5000/`을 연다. 종료할 때는 서버 터미널에서 `Ctrl+C`를 누른다. 아래 새 환경 설치 후 서버를 시작하는 명령도 같은 폴더를 기준으로 한다.

### 새 가상환경 설치

Python 3.14.10이 없다면 [Python.org 공식 배포 페이지](https://www.python.org/downloads/release/python-31410/)에서 Windows 64비트 설치 프로그램을 받는다. 설치 후 새 PowerShell을 열어 저장소 루트에서 아래 명령을 실행한다. 첫 줄의 출력이 `Python 3.14.10`인지 확인한다. `py` 실행기가 없다면 설치한 Python 3.14.10의 `python.exe` 전체 경로로 `-m venv`를 실행한다.

~~~powershell
py -3.14 --version
$venv = Join-Path $env:LOCALAPPDATA 'SeaSoundVenv314'
py -3.14 -m venv $venv
$python = Join-Path $venv 'Scripts\python.exe'
& $python -m pip install -r .\requirements.txt
if ($LASTEXITCODE -ne 0) { throw '패키지 설치에 실패했습니다. 위의 pip 오류를 확인하세요.' }
& $python -m pip check
~~~

패키지 설치가 끝나고 `pip check`가 `No broken requirements found.`를 출력하면, **설치에 사용한 PowerShell 창에서** 다음 두 줄을 실행한다. 방금 만든 가상환경의 Python으로 서버가 시작된다.

~~~powershell
Set-Location .\seasound
& $python -m flask --app web.app run --host 127.0.0.1 --port 5000
~~~

PowerShell에 `Running on http://127.0.0.1:5000`이 표시되면 브라우저에서 [SeaSound 홈](http://127.0.0.1:5000/)을 연다. 기능을 체험하는 동안 이 창은 열어 둔다. 3절의 확인 명령은 별도 PowerShell 창에서 실행하고, 체험을 마치면 서버를 실행한 창에서 `Ctrl+C`를 눌러 종료한다.

기존 Python 3.10 환경은 별도로 유지할 수 있다. 이 저장소의 현재 `requirements.txt`는 Python 3.14.10 기준이며, Python 3.10에서는 NumPy 2.5.4 등을 설치할 수 없다.

2026-12-09에 **Windows 64비트, Python 3.14.10, CPU 모드**의 새 가상환경에서 `requirements.txt` 전체 설치와 `pip check`를 확인했다. Flask 테스트 클라이언트로 `/`, `/explorer`, `/classifier`, `/traffic`, `/simulator`, `/robustness`, `/experiments`, `/api/traffic/meta`, `/api/simulator/meta`, `/api/classifier/model`이 모두 HTTP 200을 반환하는 것도 확인했다. 주요 버전은 Flask 3.1.3, Werkzeug 3.1.9, NumPy 2.5.4, SciPy 1.18.1, librosa 1.0.0, SoundFile 0.14.0, PyYAML 6.0.3, Pillow 13.0.0, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2, PyTorch 2.15.0+cpu, torchvision 0.29.2다.

## 3. 첫 실행과 기능 확인

별도 PowerShell을 열고 `seasound/`에서 기본 파일과 API를 확인한다. 공통 경로를 바꿨다면 파일 확인 명령에도 바뀐 경로를 사용한다.

~~~powershell
@(
  'data/catalog.csv'
  'data/metadata.csv'
  'data/ais_clean.csv'
  'data/vtuad_wav/strict_interval_wav/inclusion_4000_exclusion_6000/vessel/9.wav'
  'data/background_wav/82__27_09_13_H3_lluvia.wav'
  'runs/20261125-194621_4cls_nfft4096_s42/best.pt'
) | ForEach-Object { '{0}  {1}' -f (Test-Path -LiteralPath $_), $_ }

$base = 'http://127.0.0.1:5000'
(Invoke-RestMethod "$base/api/recordings?dataset=VTUAD&limit=5").recordings
Invoke-RestMethod "$base/api/classifier/model"
Invoke-RestMethod "$base/api/traffic/meta"
Invoke-RestMethod "$base/api/simulator/meta"
~~~

| 화면 | 실행 절차와 확인할 결과 |
| --- | --- |
| Explorer · `/explorer` | 목록에서 녹음을 골라 A와 B에 담는다. 재생 위치와 파형·스펙트로그램 커서를 확인하고 STFT·Log-Mel·LOFAR·DEMON을 바꿔 본다. 분석 결과의 대표 토널과 추정 축 회전수를 확인한다. |
| Classifier · `/classifier` | WAV를 업로드하거나 서버 녹음 목록에서 한 건을 판정한다. 예측 선종, 클래스별 확률, Grad-CAM을 확인한다. 서버 녹음의 정답 라벨이 현재 모델 클래스에 포함되면 정오도 비교할 수 있다. |
| Traffic Map · `/traffic` | 시간 슬라이더를 움직이고 선종을 바꾼다. 지도에서 선박을 눌러 위치·속도·침로와 항적을 확인하고 지도 상태를 저장한다. |
| Simulator · `/simulator` | 청음기를 옮기고 시각·반경·시간 창을 정한다. 반경 내 선박과 수신 레벨 그래프를 확인한 다음 **가상 청음 시작**을 누른다. **현재 결과 저장**으로 설정·결과·합성 WAV를 보관한다. |
| Robustness Lab · `/robustness` | 선박 녹음과 거리(예: 1,000 m)를 고른 뒤 **실험 실행**을 누른다. 원본과 기준 SNR 20·10·0 dB의 재생·시각화·분석을 비교한다. 종합 그래프는 조건별 평가 결과가 `runs/robust/`에 있을 때 표시된다. |
| 실험 관리 · `/experiments` | 모듈과 실험 종류를 고르고 기록 두 건을 선택한다. 주요 지표와 설정 차이, 저장 파일을 확인한다. |

## 4. 데이터 교체와 결과 확인

공통 데이터 경로는 `configs/setting.yaml`에서 수정한 뒤 서버를 다시 시작한다. 별도 설정 파일을 적용하려면 서버 실행 터미널에서 `$env:SEASOUND_SETTINGS = "C:\경로\setting.yaml"`을 지정한다. AIS를 교체하면 Traffic Map과 Simulator 양쪽의 `/meta`에서 조회 범위를 확인한다.

팀에서 NOAA 원본 `.csv.zst`를 받았다면 `seasound/`에서 다음 명령으로 별도 정제 파일을 생성할 수 있다. 기본 날짜와 해역을 사용하려면 설정 경로로 `configs/traffic.yaml`을 입력한다. 다른 날짜나 해역을 사용하려면 이 파일을 `configs/traffic_new.yaml`로 복사하고 `date_utc`, `bounds`, `source_url`을 수정한 뒤, 설정 경로로 `configs/traffic_new.yaml`을 입력한다. `$python`에는 2절에서 선택한 Python 실행 파일 경로가 들어 있어야 하며, AIS 정제에는 `zstandard`가 필요하다.

~~~powershell
$sourceAis = Read-Host 'NOAA 원본 .csv.zst 파일의 전체 경로'
$aisConfig = Read-Host '사용할 AIS 설정 YAML 경로 (seasound 폴더 기준)'
& $python scripts/build_ais.py $sourceAis data/ais_clean_new.csv --config $aisConfig --runs-root runs
~~~

정제 결과는 `data/ais_clean_new.csv`, 요약은 `data/ais_clean_new.summary.json`, 정제 로그는 `runs/traffic/ais-clean-…/ais_clean.jsonl`에 저장된다. 적용하려면 `setting.yaml`의 `paths.ais_csv`를 `data/ais_clean_new.csv`로 바꾼 뒤 서버를 다시 시작한다.

| 기능 | 기본 기록 위치 |
| --- | --- |
| Explorer 분석·시각화 | `runs/explorer/analysis-…/`의 설정·`analysis.jsonl`·`result.json` |
| Classifier | `logs/inference.jsonl`, `logs/gradcam/`, 서버 녹음 판정 캐시 `logs/predict_cache.jsonl` |
| Traffic Map | `runs/traffic/traffic-…/config.yaml`, `traffic.jsonl` |
| Simulator | `runs/simulator/sim-…/config.yaml`, `simulation.jsonl`, `preview.wav` |
| Robustness Lab | `runs/robust/<실험 ID>/settings.yaml`, `environment.jsonl`, WAV와 시각화 |
| 전처리·학습 | `data/features/`의 특징 및 전처리 기록, `runs/<학습 ID>/`의 설정·로그·체크포인트 |

재실험에는 실험 ID, 설정, 로그, 데이터와 모델 버전을 함께 보관한다. Traffic Map과 Simulator의 저장 기록은 AIS 파일 해시가 저장 시점과 일치하는지 `source_matches`로 확인할 수 있다.

### 합성 신호 수치 검증

`seasound/`에서 아래 명령을 실행하면 프로젝트의 STFT·LOFAR·DEMON·전달손실·SNR 혼합 검증 예제를 재실행한다. 입력은 스크립트가 생성한다. 결과 보고서와 설정·로그는 `runs/numerical-validation/<실험 ID>/`에서 확인한다.

~~~powershell
& $python -m analysis.numerical_validation
~~~

## 5. 실행 중 문제 확인

| 증상 | 확인할 곳 |
| --- | --- |
| `No module named web` 또는 `No module named data_io` | 저장소의 `seasound/`에서 설치에 사용한 같은 `$python`으로 실행한다. |
| 5000번 포트 사용 중 | `--port 5000`을 `--port 5001`로 바꾸고 브라우저·API 주소에 같은 포트를 사용한다. |
| 녹음 목록이 비어 있음 | `paths.wav_root` 아래의 WAV와 `catalog.csv` 경로를 확인한다. |
| 모델 정보를 불러오지 못함 | `configs/web.yaml`의 `model_path`와 PyTorch·torchvision 설치를 확인한다. CUDA를 사용할 수 없으면 `device: cpu`를 지정할 수 있다. |
| 지도에서 AIS 데이터가 비어 있음 | `ais_clean.csv`와 두 `/meta` 응답을 확인한다. API가 정상인데 배경 지도만 비면 Leaflet CDN과 지도 타일 연결을 확인한다. |
| Simulator에서 레벨은 표시되지만 WAV 재생·저장이 실패함 | `configs/simulator.yaml`의 `sample_paths`가 `wav_root` 아래의 실제 WAV를 가리키는지 확인한다. |
| Robustness Lab 실행 버튼이 비활성화됨 | 선박 녹음이 목록에 있는지, `noise_root`와 `noise_pattern`에 맞는 배경 WAV가 있는지 확인한다. |

입력 스키마와 HTTP 요청 예시는 [API·입력 파일 설명서](./api_inputs.md)를 참고한다. 제출 기준은 `Project 2+3.pdf` 3–7쪽의 기능 명세와 요구 산출물에 따른다.