train.py 돌릴때 train.yaml에서 feature_dir 마지막 폴더를 바꾸면 그 전처리 결과로 학습함

학습 (train)결과 파일은 runs 폴더에서 확인

## Explorer 및 환경 변화 실험

`analysis.yaml`에서 STFT, Log-Mel, LOFAR, DEMON의 분석 설정을 관리한다.

- Log-Mel: `target_rate_hz`, `n_fft`, `hop_length`, `n_mels`, `fmin`, `fmax`, `ref`, `amin`, `top_db`. 비교할 녹음에는 양수인 고정 파워 기준(`ref`, 기본 1.0)을 사용한다.
- LOFAR: `target_rate_hz`, `n_fft`, `hop_length`, `max_frequency_hz`. 빈 간격은 target_rate_hz / n_fft, 프레임 간격은 hop_length / target_rate_hz(초)로 계산한다.
- LOFAR 토널 검출은 10~500 Hz 중 설정된 최대 주파수까지 수행한다. 이 범위에 적어도 두 개의 주파수 빈이 있어야 한다.

각 분석 요청에서 설정을 읽으므로 YAML 저장 후 Explorer 화면을 새로고침하고 녹음을 다시 불러오면 적용된다. 화면에서 지정하는 주파수·dB 표시 범위는 별도이며 전체 범위 버튼으로 실제 분석 범위를 표시할 수 있다.

환경 변화 실험은 실행 당시의 설정을 runs/robust/<실험 ID>/settings.yaml에 저장한다. 저장된 실험의 추가 시각화는 해당 설정을 사용한다. 기존 실험에 LOFAR·Log-Mel 설정이 없으면 과거 기본값을 적용한다.

AI 모델의 Log-Mel 전처리는 학습 당시 모델 가중치에 저장된 설정을 사용한다.
