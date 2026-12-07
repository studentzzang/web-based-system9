# Explorer 및 Robustness Lab 수정 사항

## 1. Explorer

| 수정 항목 | 변경 내용 | 주요 파일 |
|---|---|---|
| 웹 분석 화면 | 녹음 ID·데이터셋·선종·길이로 검색하고 두 녹음을 A/B 패널에서 비교할 수 있도록 구성 | `web/templates/explorer.html`, `web/static/explorer.js`, `web/explorer_api.py` |
| 오디오 및 파형 | 녹음 재생 위치와 파형·스펙트로그램 커서를 동기화하고 그래프를 클릭해 재생 위치를 이동 | `web/explorer_api.py`, `web/static/explorer.js`, `web/static/explorer-core.js` |
| 시각화 확장 | STFT·Log-Mel·LOFAR·DEMON 네 가지로 전환하고 A/B 공통 주파수·dB 표시 범위를 조절 | `dsp/explorer_spectrogram.py`, `dsp/stft.py`, `dsp/mel.py`, `dsp/demon.py` |
| 주파수 표시 | STFT 응답의 `db`, `frequencies`, `times` 배열을 실제 API 규격에 맞춰 표시하고 상세 주파수 요청 및 원본 시간축 처리 개선 | `web/stft_api.py`, `web/static/explorer-core.js` |
| 대표 토널 주파수 | 저주파 성분을 전체 녹음의 20초 구간별로 분석하고, 인접 빈을 묶어 시간 적분 초과 파워와 지속성을 고려해 대표값 선정 | `dsp/tonal.py`, `web/explorer_api.py` |
| DEMON 추정 | 여러 반송 대역의 진폭 포락선에서 변조 주파수를 구한다. 연속 배음 근거를 충족하면 기본 반복 주파수로, 그렇지 않으면 전체 클립 우세 변조 주파수로 RPM을 조건부 환산한다. Background 녹음은 축 회전수 해당 없음으로 표시 | `dsp/demon.py`, `web/explorer_api.py`, `web/static/explorer.js` |
| 계산 및 응답 개선 | 토널 검출 구간 분모, DEMON 시간 열 충돌, STFT 캐시 입력 검증 수정. DEMON 시간 창 설정을 공통화하고 중복 분석을 줄임 | `dsp/tonal.py`, `dsp/demon.py`, `dsp/explorer_spectrogram.py`, `dsp/stft_cache.py` |
| 시각화 캐싱 | 원본 파일 상태와 분석 설정을 기준으로 화면용 결과를 디스크에 저장하고 재사용 | `dsp/display_cache.py`, `web/stft_api.py`, `web/explorer_api.py` |
| 분석 로그 | 녹음 ID, 분석 기법, 실제 파라미터, 토널·DEMON 결과, 처리 시간, 캐시와 성공·오류 상태를 JSONL로 기록. 분석 요청마다 실험 ID 폴더에 설정 YAML과 반환 결과 JSON도 함께 저장 | `logging_utils/explorer_log.py` |

DEMON의 RPM은 음향 반복을 회전에 대응시킨 가정에 따른 추정이다. 실제 VTUAD 선박의 실측 RPM은 사용하지 않았다.

## 2. Robustness Lab

| 수정 항목 | 변경 내용 | 주요 파일 |
|---|---|---|
| 개별 환경 변화 실험 | 녹음 한 개와 100~5,000 m 거리(1 m 단위)를 선택하고 기준 SNR 20·10·0 dB 조건을 생성 | `web/robustness_api.py`, `web/templates/robustness.html`, `configs/robustness.yaml` |
| 열화 신호 생성 | 실제 ShipsEar 배경 WAV를 사용하며 100 m 기준에서 목표 SNR에 맞춰 잡음 크기를 설정한다. 거리가 늘어날 때 선박 신호에 추가 전달손실 적용 | `robustness/experiment.py`, `sim/propagation.py` |
| 원본과 열화 결과 비교 | 원본을 왼쪽, 열화 신호를 오른쪽에 표시하고 기준 SNR을 전환한다. 동일 색상 범위의 네 가지 스펙트로그램과 오디오를 비교 | `robustness/graphs.py`, `web/templates/robustness.html`, `web/static/robustness.js`, `web/static/robustness.css` |
| 조건별 수치 | 원본 토널의 동일 구간 재검출률, 원본 대비 DEMON 우세 변조 주파수 절대 차이, AI 분류 확률 계산 | `robustness/experiment.py` |
| 실험 저장 | 개별 실행마다 실험 ID를 부여하고 사용한 녹음·잡음·거리·SNR·감쇠량·분석 조건·결과를 기록 | `web/robustness_api.py`, `robustness/experiment.py` |
| 종합 평가 확장 | 선종별 2개씩 총 6건인 시범 분석에서 당시 모델의 테스트 선박 녹음 55개 전체로 확대. 100 m·1 km·5 km의 기준 SNR 3종과 원본 비교 | `analysis/robustness_conditions.py`, `configs/robustness.yaml` |
| 반복 계산 절감 및 재개 | 동일 원본과 배경 분석 조건을 거리 간 재사용하고 종합 평가에서 재생용 WAV·이미지 저장을 생략. 저장 로그를 이용해 동일 설정의 중단된 평가 재개 | `robustness/experiment.py`, `analysis/robustness_conditions.py` |
| 종합 평가 웹 연동 | 완료된 최신 평가를 읽어 LOFAR 재검출률·DEMON 평균 절대 차이·AI Macro F1 그래프와 표를 표시하고 CSV 내려받기 제공 | `web/robustness_api.py`, `web/templates/robustness.html`, `web/static/robustness.css`, `robustness/evaluation.py` |

종합 평가의 55개 녹음은 Cargo 15개, Passenger 10개, Tug/Work 30개다. Macro F1은 이 세 선종의 녹음 단위 분류 결과를 집계한다.

## 3. 공통 구조 및 실험 산출물

| 수정 항목 | 변경 내용 | 주요 파일 |
|---|---|---|
| 설정 통합 | WAV·카탈로그·AIS·저장 경로를 공통 YAML에서 읽도록 변경 | `configs/setting.yaml`, `data_io/project_config.py`, `data_io/loader.py`, `web/app.py` |
| 데이터셋 교체 | DeepShip용 설정 및 카탈로그 매핑을 추가하고 전처리 로더의 고정 폴더 구조 의존성을 줄임 | `configs/setting_deepship.yaml`, `configs/simulator_deepship.yaml`, `data_io/build_features.py`, `tests/test_project_settings.py` |
| 선종별 비교 | VTUAD 테스트 녹음 79개의 평균 스펙트럼과 대표 토널 분포 평가표·그래프 생성 | `analysis/class_spectra.py` |
| 데이터셋·전처리 조건별 비교 | VTUAD 56개와 DeepShip 63개의 LOFAR 특성을 비교하고, VTUAD 7개에서 FFT 1,000/2,000/4,000과 10/20/40초 구간을 교차 비교 | `analysis/dataset_preprocess_comparison.py`, `configs/comparison.yaml` |
| 계산 검증 | 합성 신호와 손 계산 예제로 STFT·LOFAR·DEMON·RPM 환산·전달손실·SNR 혼합을 검증 | `analysis/numerical_validation.py` |
| 응답 시간 검증 | 미리 계산된 시각화의 실제 브라우저 표시 시간 측정 | `analysis/visualization_performance.py`, `analysis/visualization_browser.cjs` |
| 최종 원인 분석 | 5 km에서 DEMON 피크가 0.85 Hz로 모인 현상을 확인하고, 한 녹음에서 감쇠 단독·배경 단독·배경 교체 대조 실험 | `analysis/background_modulation_case.py` |
| 제출 문서 및 의존성 | 설치·실행·API·입력 형식 설명서, 평가용 라이브러리 추가 | `EXPLORER_ROBUSTNESS_GUIDE.md`, `../requirements.txt` |
| 저장소 정리 | 자동 생성된 Simulator 및 Robustness 개별 실행 폴더를 Git에서 제외하고 두 모듈의 종합 평가 근거 자료는 유지 | `../.gitignore` |
| 공통 실험 관리 | 다섯 모듈의 기존 저장 기록을 한 화면에서 조회하고 같은 유형의 두 기록의 결과·설정을 비교하며 근거 파일을 확인 | `logging_utils/experiment_runs.py`, `web/experiments_api.py`, `web/templates/experiments.html`, `web/static/experiments.css`, `tests/test_experiments.py` |

## 4. 검증 및 결과 근거

- [수치 검증 보고서](../runs/numerical-validation/20261205T100935374013Z/report.md) — 19개 합성·수치 예제 모두 통과.
- [시각화 응답 시간 보고서](../../explorer_analysis/runs/explorer/performance-20261205T105038891064Z/report.md) — 실제 녹음 2개, 각 4종 시각화, 2회 반복의 16개 브라우저 측정 모두 2초 이내.
- [선종별 비교](../../explorer_analysis/runs/class-spectra-20261205T044006499082Z/report.md), [데이터셋 및 LOFAR 전처리 비교](../../explorer_analysis/runs/dataset-comparison/20261205T143628889871Z/report.md).
- [환경 변화 종합 평가](../../robust_analysis/runs/robust/condition-study-20261205T143219405069Z/report.md) — 55개 테스트 선박 녹음.
- [운영 환경 변화 원인 분석 및 권고 2건](../../robust_analysis/runs/robust/background-modulation-20261206T195409877906Z/report.md) — 거리 감쇠만 적용했을 때 8.90 Hz 유지, 기존 잡음 혼합 시 0.85 Hz, 같은 SNR에서 배경 교체 시 2.10 Hz.

## 5. 적용 범위

수정 사항은 현재 Explorer 및 Robustness Lab 소스 코드와 2026년 12월 7일까지 정리한 실험 자료를 기준으로 한다. 조건별 DEMON 차이는 원본 검출 변조 주파수를 기준으로 계산했고, FFT 및 구간 길이 비교는 LOFAR 특성에 관한 결과다. 팀 최종 AI 모델 변경에 따른 재평가는 별도 통합 항목이다.
