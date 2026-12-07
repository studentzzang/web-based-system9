# SeaSound 로그 명세 점검

2026년 12월 7일 현재 코드와 로컬 실험 기록을 기준으로 점검했다.

## 1. 필수 로그 필드

| 로그 | 확인한 필드 및 근거 | 판정 |
|---|---|---|
| 전처리 | `file`, `orig_sr`, `target_sr`, `n_segments`, `elapsed_sec`. 기존 학습용 전처리 525건 모두 정상 완료. [기록](../../../seasound/data/features/3acce8e86614/preprocess.jsonl) | 충족 |
| 분석 | `recording_id`, `methods`, `parameters`, `tonals`, `demon`. DEMON 추정 상태와 값, 처리 시간, 캐시 여부 기록. [실제 분석 기록](../../../seasound/runs/explorer/analysis-20261207T092210955014Z-f9df4f3d/analysis.jsonl) | 충족 |
| 학습 | `train_loss`, `train_acc`, `val_loss`, `val_seg_acc`, `val_seg_macro_f1`, `val_rec_acc`, `val_rec_macro_f1`, 학습 시작 로그의 `seed`, `split_manifest_sha256`. 웹에서 사용 중인 모델의 11개 에폭 확인. [기록](../../../seasound/runs/20261125-194621_4cls_nfft4096_s42/train.jsonl) | 충족 |
| 추론 | `input_file`, `probabilities`, `gradcam_path`, `response_ms`. 기존 추론 1,008건의 Grad-CAM 경로는 비어 있었다. 새 상세 업로드에서는 실제 이미지 파일과 경로가 기록됨을 확인했다. 서버 녹음 캐시 반환에서는 추론 로그가 작성되지 않는다. [기록](../../../seasound/logs/inference.jsonl) | 부분 충족 |
| AIS 정제 | `source_rows`, `out_of_bounds_rows`, `bad_position_rows`, `bad_mmsi_rows_in_bounds`, `bad_timestamp_rows_in_bounds`, `same_minute_replaced_rows`, `vessel_type_mapping_counts`. [기록](../../../seasound/runs/traffic/ais-clean-20261205T122704Z-39c711c4/ais_clean.jsonl) | 충족 |
| 환경 변화 | `recording_id`, `noise_file`, `distance_m`, `loss_db`, 조건별 `target_snr_db`, `actual_snr_db`, `redetected`, `eligible`, `tonal_rate`, `modulation_hz`, `difference_hz`, `classifier`. [기록](../../../seasound/runs/robust/condition-study-20261205T143219405069Z/environment.jsonl) | 충족 |
| 시뮬레이션 | `receiver`, `series[].at_utc`, `series[].vessels[].distance_m`, `tl_db`, `rl_db`, `configured_sample_path`, 실제 재생에 사용된 `sample_sources[].sample_path`. [기록](../../../seasound/runs/simulator/sim-20261205T131229Z-9d707da7/simulation.jsonl) | 충족 |

추론 로그는 상세 업로드와 목록 전체의 간략 판정 방식이 구분되어 있다. Grad-CAM을 요청하지 않은 간략 판정에서는 경로가 null일 수 있다. 기존 캐시 분기에서도 요청 정보·확률·응답 시간·Grad-CAM 경로를 기록하도록 AI 담당자가 보강할 항목이 남아 있다.

## 2. Explorer 실험 ID별 저장 변경

새 분석 요청은 아래 구조로 저장한다.

```text
runs/
└── explorer/
    └── analysis-<실험 ID>/
        ├── settings.yaml
        ├── analysis.jsonl
        └── result.json
```

- settings.yaml에는 실제 적용한 분석 파라미터, 요청 옵션, 녹음 ID, 입력 경로, 데이터 카탈로그 위치가 기록된다.
- analysis.jsonl에는 요청당 완료 이벤트 한 줄을 저장한다. 토널·DEMON 측정은 분석 요청에서 이루어진다. 시각화 요청은 수치 분석을 별도로 실행하지 않으므로 DEMON 상태를 not_evaluated로 기록한다.
- result.json에는 반환한 API JSON을 그대로 저장한다. 실패 시 수집한 오류 정보를 기록한다.
- 설정·로그·결과 파일을 모두 작성한 후 폴더 이름을 확정한다. 캐시가 적중해도 요청마다 새 실험 ID와 완료 로그가 생긴다.
- 이전 날짜·프로세스별 JSONL도 Experiments 화면에서 조회할 수 있다. 과거 기록에 새로운 설정이나 결과 파일을 소급 생성하지 않는다.
- 자동 생성되는 요청별 폴더는 Git에서 제외한다. 제출용 사례의 설정·로그·결과는 필요할 때 별도 제출 자료에 포함한다.

실제 `vessel/102.wav` 전체 클립 분석에서 다음 결과가 저장됐다.

```text
실험 ID     analysis-20261207T092210955014Z-f9df4f3d
녹음 ID     vessel/102
기법        DEMON, LOFAR
대표 토널   36.0 Hz (5구간에서 검출)
우세 변조   8.90 Hz
추정 축     1.248 Hz → 74.88 RPM
상태        estimated
분석 시간   2.348822초
```

RPM은 배음 근거에 따른 음향 기반 추정값이다. [설정](../../../seasound/runs/explorer/analysis-20261207T092210955014Z-f9df4f3d/settings.yaml) · [로그](../../../seasound/runs/explorer/analysis-20261207T092210955014Z-f9df4f3d/analysis.jsonl) · [반환 결과](../../../seasound/runs/explorer/analysis-20261207T092210955014Z-f9df4f3d/result.json)

이 기록은 로컬 검증용 실험이다. 새로운 시각화·분석 실행에서도 같은 구조로 결과를 생성한다.

## 3. 환경 변화 실험 설정 및 로그 검증

개별 실험의 설정과 로그에 실제 녹음 ID, 원본 및 잡음 경로, 잡음 원본 샘플링레이트, 잡음 시작 샘플 번호, 실제 토널 검출 조건을 추가했다. 종합 평가에도 실험 ID·녹음 경로·데이터셋을 추가한다.

55개 종합 평가에 저장된 실험 설정을 현재 YAML로 읽은 환경 변화 설정, DEMON 설정, LOFAR 설정과 비교했으며 세 설정이 모두 일치했다.

- 녹음 55개 × 거리 3개 = 환경 로그 165건
- 기준 SNR 3개 × 환경 로그 165건 = 열화 조건 495개
- 거리 적용 후 기대 SNR과 실제 SNR 사이 최대 절대 오차는 0.0000006402 dB
- 495/495개 조건이 0.1 dB 이내

토널 검출에 적용되는 20초 구간, 10~500 Hz 대역, 최소 피크 6 dB, 표준 점수 2.5, 시간 지속성 0.5, 최소 검출 프레임 2개를 기록한다. 기존 검출 알고리즘과 계산 결과를 유지했다.

## 4. 다른 로그의 실제 확인 결과

- AIS 원본 10,622,482행 중 해역 밖 10,422,730행과 동일 분 중복 59행을 제외하여 199,693행을 출력했다. 선종 매핑 29개 항목을 기록했다.
- 현재 웹 모델을 사용해 별도 임시 로그로 실제 5초 WAV 상세 업로드를 실행했다. HTTP 200, 클래스별 확률, 입력 파일, 존재하는 Grad-CAM 이미지 경로, 응답 시간 7,353.5 ms 기록을 확인했다. 이 시간은 모델 초기 로드 및 Grad-CAM 생성까지 포함한 한 번의 측정이다. 최종 AI 모델 성능 검증은 별도 항목이다. 기존 팀 추론 로그에는 이 임시 검증을 추가하지 않았다.
- Explorer·Robustness·공통 설정·실험 비교·Traffic Map·Simulator 관련 23개 테스트가 통과했다. 새 실험 폴더의 설정과 로그 파라미터 일치 및 실제 API 반환 JSON과 저장 결과의 일치도 확인했다.
- 새 로그 저장 적용 후 두 실제 녹음의 4종 시각화 캐시 API를 재측정했다. 캐시 적중 응답은 최대 약 0.187초였다. 기존 시각화 브라우저 16회 측정은 변경 전에 수행한 결과다. 변경 후 Edge 임시 프로필 정리·실행 오류로 브라우저 기준 2초 재측정은 완료하지 못했다.

## 5. 실험 ID별 폴더 구조의 적용 범위

Explorer의 새 분석 요청과 Robustness 개별·종합 평가에는 실험 ID별 설정·로그·결과를 저장한다. Simulator 및 Traffic Map의 저장된 실행, Classifier 학습도 각각의 실험 폴더를 사용한다. 기존 전처리는 data/features/<feature_id> 단위, Classifier 추론은 누적 JSONL 단위로 유지되어 있다. 팀 단위에서 모든 추론 실행의 별도 실험 ID 저장 및 캐시 기록 정책을 최종 확정할 필요가 있다.

공통 Experiments 페이지에서는 새 Explorer 폴더와 기존 로그, 학습·추론, AIS 정제·항적, 시뮬레이션, 환경 변화 결과를 조회할 수 있다.
