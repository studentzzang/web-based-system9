# 데이터셋 및 LOFAR 전처리 조건 비교

## 1. 데이터셋별 비교

동일한 Explorer LOFAR 설정을 사용하고, VTUAD 테스트 분할에서 DeepShip 폴더에 존재하는 공통 네 선종을 비교했다. VTUAD 녹음 56개와 로컬 DeepShip 녹음 63개를 전체 길이로 분석했다. DeepShip의 클래스 폴더 이름 Passengership과 Tug는 Passenger와 Tug/Work로 매핑했다. 외부 데이터의 카탈로그는 external_catalog.csv에 저장했고 분석용 분할(analysis)로 표시했다.

![데이터셋별 비교](dataset_comparison.png)

| 선종 | VTUAD 녹음 수 | DeepShip 녹음 수 | VTUAD 대표 토널 중앙값 | DeepShip 대표 토널 중앙값 | VTUAD 10~99 Hz 파워 비중 | DeepShip 10~99 Hz 파워 비중 |
|---|---:|---:|---:|---:|---:|---:|
| Cargo | 15 | 12 | 72 Hz | 71.5 Hz | 33.7% | 68.6% |
| Passenger | 10 | 20 | 65 Hz | 44 Hz | 44.8% | 45.0% |
| Tanker | 1 | 28 | 18 Hz | 35 Hz | 58.5% | 80.7% |
| Tug/Work | 30 | 3 | 79.5 Hz | 437 Hz | 25.3% | 48.4% |

대역 파워 비중은 10~500 Hz 범위의 클래스 평균 선형 파워 합에 대한 10~99 Hz 합의 비율이다. 동일 선종인 Cargo에서도 10~99 Hz 대역의 파워 비중이 약 두 배 차이 났다. Passenger의 대표 토널 중앙값은 65 Hz와 44 Hz로 달랐다. Tug/Work의 차이는 크지만 DeepShip의 Tug 녹음이 3개뿐이라 전체 데이터셋 특성으로 확정하기 어렵다. Tanker 역시 VTUAD 녹음이 하나뿐이다.

DeepShip Tanker 28개 중 27개에서 대표 토널이 검출되었고, 나머지 공통 클래스 녹음에서는 각 녹음의 검출 조건을 충족하는 값이 나왔다. 이 값은 미지의 실제 토널 정답에 대한 정확도가 아니다. 녹음 장비, 거리, 환경 및 선박 구성 차이는 통제되지 않았다. 관측된 차이의 원인을 단일 변수로 확정할 수 없으며 이 비교는 LOFAR 신호 특성에 대한 평가다.

## 2. FFT 크기 및 분석 구간 길이 비교

VTUAD의 공통 선종별 짧은 녹음 최대 2개씩, 총 7개를 동일한 조건 비교에 사용했다. Tanker 테스트 녹음은 1개다. 샘플링레이트 2,000 Hz, hop 500샘플 등 나머지 설정을 유지하며 FFT 크기 1,000/2,000/4,000과 분석 구간 10/20/40초를 바꿨다.

![전처리 조건별 비교](preprocessing_comparison.png)

| FFT 크기 | 빈 간격 | 10초 구간 | 20초 구간 | 40초 구간 |
|---|---:|---:|---:|---:|
| 1000 | 2 Hz | 66.7% | 72.9% | 79.2% |
| 2000 | 1 Hz | 63.5% | 72.9% | 83.3% |
| 4000 | 0.5 Hz | 77.1% | 89.6% | 100% |

표는 각 설정에서 선택된 대표 토널을 지지한 구간 수의 합을 전체 구간 수의 합으로 나눈 값이다. 구간 크기 및 주파수 빈 그룹화 범위가 바뀌므로 직접적인 검출 정확도 비교로 사용하지 않는다.

예를 들어 Cargo vessel/181에서 FFT를 1,000으로 설정했을 때 대표값은 60 Hz였다. FFT 2,000에서는 52 Hz, 4,000에서는 52.5 Hz로 바뀌었다. Tanker vessel/346도 FFT 1,000에서는 404 Hz, FFT 2,000 이상에서는 18 Hz가 선택됐다. FFT 크기를 늘리면 빈 간격이 줄고 인접 빈·배경 잡음 판정에 사용하는 물리적 주파수 범위도 바뀌므로 같은 WAV라도 대표 토널 후보 순위가 달라질 수 있다.

40초 구간에서는 선택된 성분을 한 구간 안에서 관측할 기회가 늘고 전체 구간 분모는 작아졌다. 따라서 100%라는 결과만으로 40초가 최적이라고 해석하기 어렵다. 실제 토널 정답을 알고 있는 합성 신호의 허용 오차 검증과 함께 해석할 필요가 있다. AI 전처리 조건별 Macro F1 비교는 학습 담당자의 실험 결과와 통합한다.

## 3. 재실행 및 근거

`python -m analysis.dataset_preprocess_comparison`을 seasound 폴더에서 실행한다. 데이터셋과 FFT/구간 조건은 configs/setting.yaml 및 configs/comparison.yaml에서 관리한다.

- [데이터셋 집계](../../../../../seasound/runs/dataset-comparison/20261205T143628889871Z/dataset_summary.csv)
- [데이터셋 녹음별 결과](../../../../../seasound/runs/dataset-comparison/20261205T143628889871Z/dataset_recordings.csv)
- [외부 데이터 카탈로그](../../../../../seasound/runs/dataset-comparison/20261205T143628889871Z/external_catalog.csv)
- [전처리 조건 집계](../../../../../seasound/runs/dataset-comparison/20261205T143628889871Z/preprocessing_summary.csv)
- [전처리 녹음별 결과](../../../../../seasound/runs/dataset-comparison/20261205T143628889871Z/preprocessing_recordings.csv)
- [실험 설정](../../../../../seasound/runs/dataset-comparison/20261205T143628889871Z/settings.yaml)
