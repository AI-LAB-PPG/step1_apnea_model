<img width="3178" height="1784" alt="image" src="https://github.com/user-attachments/assets/b497b584-71fa-4053-b124-0805a83ecd1f" />Apnea Detection Model (Step 1)
===================================================
스마트워치 PPG 신호 기반 실시간 숨참기(무호흡) 감지 모델 개발
-----------------------------
신변 보호 대상자가 위험 상황에서 스마트워치를 직접 조작하지 못해도 자동으로 신고가 접수될 수 있도록,
Galaxy Watch 7 의 **PPG(green) 신호만으로 숨참기 상황을 실시간 감지**하는 모델의 학습 · 추론 · 평가 코드입니다.

| 단계 | 저장소 | 내용 |
|---|---|---|
| **Step 1** | `step1_apnea_model` (현재) | PPG 기반 apnea 감지 모델 학습 / 실시간 추론 / 정확도 평가 |
| Step 2 | `step2_calib_model` | calibration(개인 기준 구간) 품질 판정 모델 |
| Step 3 | `step3_final_model` | Step 2 모델로 학습 데이터 선별 → 최종 모델 학습 및 비교 |


## Train Data Preprocessing
__*train_code.py*__ 는 스마트워치로 수집한 25 Hz PPG 데이터 중 정상 호흡 구간(```baseN.csv```)과 숨참기 구간(```apneaN.csv```)으로 잘라 둔 조각 파일을 읽어 학습 데이터를 만듭니다.

각 조각은 cutoff frequency ```[0.5, 8]``` Hz 인 band-pass filter 를 통과한 뒤 0~1 로 정규화되고, 수축기 피크(SP)를 기준으로 **beat 단위**로 나뉩니다.
- SP 검출 : 최소 간격 ```0.45 s```, 신호 IQR 에 비례하는 적응형 prominence 로 피크를 찾고 ```±0.08 s``` 안의 최댓값으로 위치 보정
- FO(발 시작점) · DN(dicrotic notch) 검출 후 순서가 맞지 않거나 간격이 비정상인 fiducial 은 제거
- 생리적으로 불가능한 RR 간격(```0.30 s``` 미만 / ```2.00 s``` 초과)은 RR·HR 값을 버리고 품질 점수를 깎음

beat 마다 아래 **5개 feature** 를 계산합니다.

| Feature | 의미 |
|---|---|
| ```FO_SP_s``` | 발 시작점 → 수축기 피크까지 걸린 시간 |
| ```Downstroke_vel``` | 피크 이후 하강 구간의 최대 하강 속도 |
| ```HR_bpm``` | 심박수 |
| ```RR_s``` | 직전 beat 와의 간격 |
| ```QI``` | beat 품질 점수 (0~1) |

3 beat 이하의 짧은 결측은 선형 보간하고, 그보다 긴 결측은 그대로 둔 뒤 정규화 단계에서 0 으로 채웁니다.


## Synthetic Stream 학습 데이터 구성
실제 사용 환경은 *정상 호흡이 이어지다가 어느 순간 숨을 참는* 연속 신호지만, 학습 데이터는 base / apnea 가 분리된 조각입니다.
그래서 같은 세션 안에서 조각을 이어 붙여 **가상의 연속 신호(synthetic stream)** 를 만듭니다.

- ```baseN``` 을 **개인 기준(reference)** 으로 사용 → 이 구간의 평균·표준편차로 모든 feature 를 z-score 정규화
- ```baseN``` + **다른 base 조각** → 정상이 이어지는 stream → 레이블 ```0```
- ```baseN``` + ```apneaN``` → 숨참기로 넘어가는 stream → 레이블 ```1```
- 기준 구간이 끝난 지점 이후로, 최근 ```20``` beat 를 한 window 로 잘라 1 beat 씩 이동하며 학습 샘플 생성

학습 중에는 feature 크기 변화(```±5%```), 가우시안 노이즈, 일부 feature 를 0 으로 만드는 dropout 으로 데이터를 증강합니다.


## Causal Transformer 모델
최근 20 beat 를 입력으로 받아 **현재 시점이 숨참기일 확률**을 출력하는 *Causal Transformer* 입니다. 미래 beat 를 보지 않도록 causal mask 를 사용해 실시간 추론과 같은 조건으로 학습합니다.

| 항목 | 값 |
|---|---|
| 입력 | ```20 beat × 5 feature``` |
| 구조 | Linear(5→64) + 위치 임베딩 → Transformer Encoder ```2 layer, 4 head, d_model 64``` → MLP head |
| 손실 | BCE (정상/숨참기 비율에 맞춘 ```pos_weight```) |
| 최적화 | AdamW ```lr 1e-3```, ```weight_decay 1e-4```, Cosine 스케줄, ```20 epoch``` (patience 5) |
| 검증 | 사람 단위 ```GroupKFold(5)``` — 같은 사람은 train / val 에 동시에 들어가지 않음 |
| threshold | 검증 데이터에서 F1 이 최대가 되는 값 (```0.1 ~ 0.9```) |

5개 fold 중 검증 F1 이 가장 높은 fold 의 모델과 threshold 가 ```best_c_stream_change_model.pt``` 로 저장되고, fold 별 결과는 ```cv_results.json```, ```summary.json``` 에 저장됩니다.

```bash
python train_code.py --data_root train_data --outdir output_train
```


## Realtime Inference
__*test_code.py*__ 는 연속으로 녹화된 PPG 파일 1개를 **실시간 스트림처럼** 처리합니다.

1. **Calibration** : 파일 앞 ```90 s``` 의 beat feature 평균·표준편차를 개인 기준으로 계산
2. **Streaming** : 이후 신호를 ```5``` sample 씩 패킷으로 흘려 넣고, 최근 ```20 s``` 버퍼에서 새로 확정된 beat 만 추출 (가장 최근 ```1 s``` 는 피크 확정 보류)
3. **추론** : 새 beat 가 생길 때마다 최근 20 beat 로 확률 계산. 시작 직후에는 calibration 마지막 19 beat 를 미리 채워 바로 추론
4. **후처리** : 확률을 5 beat 이동평균 → hysteresis 로 상태 결정 (```hi = max(0.55, threshold)``` 이상이 3 beat 연속이면 숨참기, ```lo = min(0.45, threshold − 0.1)``` 이하가 3 beat 연속이면 정상)

```bash
python test_code.py --input_csv <ppg_green.csv> --model_path output_train/best_c_stream_change_model.pt --outdir result_single
```
예측 결과(```realtime_window_predictions.csv```), beat feature, 예측 구간, 요약(```summary.json```)과 시각화가 저장됩니다.

<img width="3180" height="1777" alt="image" src="https://github.com/user-attachments/assets/95ac4ffa-805c-4d3b-b85f-4125b0559a8a" />



## Test Data Evaluation
__*beat_accuracy_real_test.py*__ 와 __*chunk_accuracy_real_test.py*__ 는 test 폴더 전체를 한 번에 추론하고 정답(GT)과 비교해 정확도를 계산합니다. 추론 과정은 __*test_code.py*__ 와 같고, **평가 단위만 다릅니다.**

- **test 파일 자동 수집** (```--test_root```) : 각 폴더의 ```*ppg_green.csv``` 를 test 로 사용하며, ```*_part1``` / ```*_part2``` 로 나뉜 경우 __part1 만__ 사용합니다.
- **GT 매칭** (```--gt_root```) : test 세션의 ```raw/``` 조각이 들어 있는 폴더를 지정합니다 (```test_data``` 안에 ```<세션>/raw/``` 가 있으면 ```--gt_root test_data```). test 파일이 든 폴더와 이름이 같은 폴더를 찾아 그 안의 ```cali``` / ```base``` / ```apnea``` 조각을 정답으로 사용합니다. 조각의 timestamp 근처에서 raw 값이 정확히 일치하는 위치를 찾아 test 파일 안의 시간을 맞춥니다.
- **Calibration** (```--calib_mode auto```) : __```cali``` 조각이 있으면 cali, 없으면 첫 번째 ```base```__ 로 개인 기준을 잡습니다. calibration 구간과 그 이전은 평가에서 제외합니다.

| | __*beat_accuracy_real_test.py*__ | __*chunk_accuracy_real_test.py*__ |
|---|---|---|
| 평가 단위 | 모델 예측 1개(= beat 1개) | ```12 s``` 청크, ```6 s``` 간격 |
| 정답 | base 구간 ```0``` / apnea 구간 ```1``` | 청크 안 apnea 비율 ```≥ 0.5``` 이면 ```1``` |
| 예측 | beat 의 예측 상태 | 청크 안 beat 예측의 다수결 |
| 제외 | 숨참기 시작 후 ```15 s```, GT 바깥, 구간 겹침 | 같은 기준 (청크 일부라도 걸치면 청크 전체 제외) |
| 추가 | — | 숨참기 종료 후 ```6 s``` 는 정상(```0```)으로 평가 |

지표는 accuracy, **balanced accuracy**, recall, specificity, precision, F1 이며, 전체 beat(청크)를 합친 **pooled** 값과 파일별 평균인 **macro** 값을 함께 계산합니다. 숨참기 1회 단위로 탐지 여부, 시작 지연 시간(onset delay), 탐지 비율(coverage)도 계산합니다.

```bash
python beat_accuracy_real_test.py  --test_root test_data --gt_root <GT 조각 폴더> --model_path output_train/best_c_stream_change_model.pt --outdir output_test_beat
python chunk_accuracy_real_test.py --test_root test_data --gt_root <GT 조각 폴더> --model_path output_train/best_c_stream_change_model.pt --outdir output_test_chunk
```
- ```--check_match_only``` 를 붙이면 추론 없이 test 파일 ↔ GT 폴더 매칭 결과만 확인합니다.
- 세션 폴더마다 예측 · 평가 상세 csv 와 그래프 2장(확률 곡선, GT 비교 타임라인)이 저장됩니다.

<img width="3178" height="1784" alt="image" src="https://github.com/user-attachments/assets/d0daca2d-ae4f-4ed9-aa96-323dae9aea30" />


- 전체 결과는 ```batch_summary_per_file.csv``` (파일별), ```batch_summary_overall.json``` (pooled / macro) 에 저장되고 콘솔에 표로 출력됩니다.


## Results
최종 test 셋(17명, 31 session — 학습에 사용하지 않은 사람, 남 35%, 누움:서있음 pair 58:42)에서의 결과입니다.

| 평가 단위 | Accuracy | Balanced Acc | Recall | Specificity | Precision | F1   |
|---|----------|--------------|--------|-------------|-----------|------|
| beat | 71.9  | 64.9   | 50.7   | 79.2    | 45.8    | 48.1 |
| chunk (12 s) | 73.4  | 65.6    | 50.9   | 80.5   | 45.4  | 48.0 |

- 정상 구간이 숨참기 구간보다 많아 accuracy 가 높게 나오므로, 두 클래스를 같은 비중으로 보는 **balanced accuracy** 를 주 지표로 사용합니다.
- 자세(누움 / 서있음)에 따라 성능 차이가 있어 그룹을 나눠서 확인하는 것을 권장합니다.


## 설치
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```
GPU 가 있으면 자동으로 사용합니다. 그래프의 한글 표시는 Windows 의 ```Malgun Gothic``` 폰트를 기준으로 합니다.


## File Directory Summarize
### Code
- __*train_code.py*__ : beat feature 추출 → synthetic stream 구성 → Causal Transformer 학습 (GroupKFold)
- __*test_code.py*__ : 파일 1개 실시간 스트리밍 추론 (Step 2 calibration feature 계산에도 사용)
- __*beat_accuracy_real_test.py*__ : test 폴더 전체 추론 + beat 단위 정확도
- __*chunk_accuracy_real_test.py*__ : test 폴더 전체 추론 + 청크 단위 정확도
- __*requirements.txt*__ : 필요 패키지

### train_data
- __*train_code.py*__ 의 ```--data_root``` 로 쓰는 학습 데이터. 세션 폴더마다 ```raw/``` 안에 잘라 둔 조각 파일이 있습니다.
```
train_data/
  <MMDD_이니셜_자세>/             # 자세 : l = 누움, s = 서있음
    raw/
      cali.csv                   # (있는 경우) calibration 구간
      base1.csv  apnea1.csv
      base2.csv  apnea2.csv ...
```

### test_data
- 평가 코드의 ```--test_root``` 로 쓰는 test 데이터 (학습에 사용하지 않은 사람). 세션 폴더마다 연속 녹화 파일이 있습니다.
```
test_data/
  <MMDD_이니셜_자세>/
    *_ppg_green.csv              # 또는 *_ppg_green_part1.csv / _part2.csv (part1 만 사용)
```
- 모든 csv 는 ```timestamp```, ```value``` (PPG green, 25 Hz) 열을 가집니다.

### output_train
- __*train_code.py*__ 결과 : 학습된 모델 ```best_c_stream_change_model.pt``` (모델 가중치 + threshold), ```cv_results.json```, ```summary.json```

### output_test_beat / output_test_chunk
- __*beat_accuracy_real_test.py*__ / __*chunk_accuracy_real_test.py*__ 결과
  - ```batch_summary_overall.json``` : 전체 pooled / macro 지표
  - ```batch_summary_per_file.csv``` : 세션별 지표
  - ```all_beatwise_detail.csv``` / ```all_chunkwise_detail.csv``` : 평가에 포함된 beat(청크) 전체
  - ```gt_match_table.csv```, ```test_file_selection.csv``` : test 파일 선택 및 GT 매칭 기록
  - ```<세션>/``` : 세션별 예측 csv, 평가 상세, 그래프 (```realtime_result_visualization.png```, ```event_timeline_comparison.png```)
