# 미리 계산된 Explorer 시각화 2초 이내 표시 검증

## 검증 목적

과제 기준인 미리 계산된 시각화의 2초 이내 표시 여부를 확인한다. Explorer에서 녹음 불러오기 또는 시각화 전환 버튼을 누른 시점부터 Flask 응답 수신, JSON 해석, Canvas 그림 완료 및 브라우저 렌더링 프레임까지 걸린 시간을 측정했다.

## 측정 환경과 조건

- 로컬 PC의 Flask 서버와 Microsoft Edge headless 브라우저.
- 실제 VTUAD WAV인 vessel/0.wav(300초), background/6.wav(2,160초).
- STFT, Log-Mel, LOFAR, DEMON의 화면용 데이터를 먼저 계산하여 디스크에 저장했다.
- 각 녹음에 대해 새 Explorer 페이지에서 두 번씩 측정했다. 브라우저 HTTP 캐시는 비활성화했으며 서버 디스크 캐시를 사용했다.
- 일반 화면 동작과 같이 녹음 불러오기 시 파형, 음원 재생 준비, 토널 및 DEMON 수치 분석 요청도 실행됐다. 측정 종료 조건은 Canvas 그래프 표시다.

## 브라우저 측정 결과

시간 단위는 초다. 각 값은 실제 버튼 동작에서 Canvas 렌더링 프레임까지 걸린 시간이며, 소수점 셋째 자리로 반올림했다.

| 녹음 | 분석 기법 | 1회 | 2회 | 판정 |
|---|---|---:|---:|---|
| vessel/0.wav | STFT | 0.331 | 0.236 | 통과 |
| vessel/0.wav | Log-Mel | 0.081 | 0.072 | 통과 |
| vessel/0.wav | LOFAR | 0.165 | 0.133 | 통과 |
| vessel/0.wav | DEMON | 0.065 | 0.065 | 통과 |
| background/6.wav | STFT | 0.229 | 0.237 | 통과 |
| background/6.wav | Log-Mel | 0.065 | 0.065 | 통과 |
| background/6.wav | LOFAR | 0.134 | 0.132 | 통과 |
| background/6.wav | DEMON | 0.098 | 0.082 | 통과 |

**16회 모두 2.0초 이내였다. 최대 측정값은 0.3305초다.** 서버 로그에서 측정 중 시각화 요청이 캐시에 적중했음을 확인했다. 시험에 사용된 시각화 이미지는 실제 Canvas에서 픽셀도 확인했다.

## 최초 화면용 데이터 준비 시간과 캐시 응답 시간

새 화면용 캐시가 없는 상태에서 처음 실행한 API 실험의 결과다. STFT의 원본 파워 배열 캐시는 이미 존재했다. 아래 값은 서버 API의 응답 시간이며 브라우저 표시 시간과 측정 범위가 다르다.

| 녹음 | 분석 기법 | 화면용 캐시 준비 | 다음 요청 |
|---|---|---:|---:|
| vessel/0.wav | STFT | 0.683 | 0.195 |
| vessel/0.wav | Log-Mel | 2.021 | 0.042 |
| vessel/0.wav | LOFAR | 0.513 | 0.098 |
| vessel/0.wav | DEMON | 3.942 | 0.021 |
| background/6.wav | STFT | 2.015 | 0.236 |
| background/6.wav | Log-Mel | 3.014 | 0.031 |
| background/6.wav | LOFAR | 1.897 | 0.098 |
| background/6.wav | DEMON | 24.364 | 0.045 |

최초 데이터 준비에는 녹음 길이 및 분석 기법에 따라 2초 이상이 소요된다. 과제의 표시 시간 기준은 준비된 시각화에 적용한다.

## 구현 및 재현

화면용 데이터는 analysis_cache/display-v1 아래에 저장된다. 녹음 경로, 파일 크기, 수정 시간, 분석 기법 및 해당 설정으로 캐시 키를 만든다. 설정이나 WAV가 변경된 경우 새로운 키로 계산한다. STFT의 기존 원본 파워 캐시도 사용한다.

seasound 폴더에서 다음 명령을 실행한다. 로컬 Edge와 Node.js(WebSocket을 지원하는 버전)가 필요하다.

```powershell
python -m analysis.visualization_performance
```

- [브라우저 측정 CSV](../../../../../seasound/runs/explorer/performance-20261205T105038891064Z/browser_times.csv)
- [캐시 적중 API 측정 CSV](../../../../../seasound/runs/explorer/performance-20261205T105038891064Z/api_times.csv)
- [측정 설정](../../../../../seasound/runs/explorer/performance-20261205T105038891064Z/settings.json)
- [최초 화면용 캐시 생성 API 측정 CSV](../../../../../seasound/runs/explorer/performance-20261205T104930115755Z/api_times.csv)

최초 두 실행에서는 로컬 브라우저 디버깅 연결이 실행 환경의 통신 제한으로 차단됐다. 로컬 통신 허용 후 브라우저 측정을 완료했다. 해당 검증은 이 PC의 두 실제 녹음 및 A 패널을 대상으로 했으며 전체 데이터셋, 서로 다른 PC, 두 녹음 동시 표시 시간까지 전수 검증한 결과는 아니다.
