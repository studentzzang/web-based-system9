# 운영 환경 변화 사례 · 서로 다른 선박에서 DEMON이 모두 0.85 Hz를 검출한 이유

## 로그에서 찾은 현상

VTUAD 테스트 선박 녹음 55개의 원본 우세 변조 주파수는 0.50~8.90 Hz에 걸쳐 있었다. 거리 5,000 m, 기준 SNR 20 dB에서는 55개 모두 0.85 Hz였다. 이 실험은 100 m에서 잡음 세기를 맞춘 뒤 선박 신호에만 거리 감쇠를 적용한다. 따라서 5,000 m에서 평균 실제 SNR은 −14.32 dB였다. 55개 모두 같은 배경 파일을 사용했다. [환경 로그](../../../../../seasound/runs/robust/condition-study-20261205T143219405069Z/environment.jsonl) · [조건별 평가표](../../../../../seasound/runs/robust/condition-study-20261205T143219405069Z/conditions.csv)

## 가설과 재실험

거리 감쇠만으로 검출 주파수가 바뀐다면 선박 신호만 감쇠해도 0.85 Hz가 나와야 한다. 배경의 반복 성분이 가장 강해진 것이라면 혼합음의 피크는 배경 단독 피크와 일치하고 배경을 바꾸면 함께 이동해야 한다.

원본과의 주파수 차이가 가장 컸던 Cargo 녹음 `vessel/102.wav`(180초)를 선택했다. 원래 실험의 20초 분석 창, 거리 감쇠량 34.32 dB, ShipsEar 배경 파일과 시작 위치를 재사용했다. 교체 실험에는 카탈로그에서 Background로 분류된 VTUAD `background/2.wav`의 첫 180초를 사용했다. 두 배경의 RMS를 동일하게 맞췄다.

| 입력 | DEMON 우세 변조 주파수 | 실제 혼합 SNR |
|---|---:|---:|
| 선박 원본 | 8.90 Hz | — |
| 5 km 감쇠 선박만 | 8.90 Hz | — |
| 기존 ShipsEar 배경만 | 0.85 Hz | — |
| 감쇠 선박 + 기존 배경 | 0.85 Hz | −14.32 dB |
| 교체한 VTUAD 배경만 | 2.10 Hz | — |
| 감쇠 선박 + 교체 배경 | 2.10 Hz | −14.32 dB |

감쇠만 적용했을 때 원본 피크는 유지됐다. 같은 SNR에서 배경을 바꾸자 혼합음의 피크가 새 배경의 피크로 이동했다. 이 파일에서는 수신 신호에서 배경의 변조가 우세해졌다는 설명과 일치한다. 이 실험으로 실제 선박 RPM이나 0.85 Hz를 만들어 낸 물리적 음원까지 식별할 수는 없다. 55건은 동일 배경을 사용한 관찰이고, 배경 교체 대조실험은 녹음 한 건에서 수행했다. [6조건 재실험 로그](../../../../../seasound/runs/robust/background-modulation-20261206T195409877906Z/reexperiment.jsonl) · [설정](../../../../../seasound/runs/robust/background-modulation-20261206T195409877906Z/settings.yaml)

## 상황별 분석 방법 권고

1. 여러 선박의 DEMON 결과가 같은 주파수에 몰리면, 같은 분석 설정으로 배경음만 먼저 측정하고 배경을 교체해 피크가 따라가는지 확인한다. 위 사례처럼 두 피크가 함께 움직이면 그 값을 선박 고유 특성으로 해석할 근거가 약하다. 실제 관측에서는 같은 시각의 분리된 배경음을 확보하기 어려울 수 있다.
2. 잡음 조건을 바꾼 뒤 AI 성능이 회복된 것처럼 보이면, 예측 선종별 건수와 정답 선종별 재현율을 함께 확인한다. 100 m에서 기준 SNR 10 → 0 dB로 바뀔 때 Macro F1은 0.126 → 0.235로 올랐지만, 0 dB에서 55건 모두 Tug/Work로 분류됐다. Cargo 0/15, Passenger 0/10, Tug/Work 30/30이었다. 이 비교는 현재 모델과 평가 선종 3종에 한정된다. [녹음별 예측](../../../../../seasound/runs/robust/condition-study-20261205T143219405069Z/recordings.csv) · [선종별 집계](../../../../../seasound/runs/robust/condition-study-20261205T143219405069Z/by_class.csv)

## 직접 확인하는 순서

`seasound` 폴더의 PowerShell에서 다음 명령으로 5 km·기준 20 dB의 주파수별 녹음 수를 센다.

```powershell
$study = 'runs/robust/condition-study-20261205T143219405069Z'
Get-Content "$study/environment.jsonl" | ForEach-Object { ConvertFrom-Json $_ } |
    Where-Object distance_m -eq 5000 |
    ForEach-Object { $_.conditions | Where-Object target_snr_db -eq 20 } |
    Group-Object modulation_hz | Select-Object Name, Count
```

같은 폴더에서 재실험을 실행한다. 다른 선박은 `--recording`으로 지정한다. 교체 배경은 선박 클립 이상의 길이가 필요하다. 결과는 매번 새 `runs/robust/background-modulation-*` 폴더에 남는다.

```powershell
python -m analysis.background_modulation_case $study --recording vessel/102 --replacement background/2
```
