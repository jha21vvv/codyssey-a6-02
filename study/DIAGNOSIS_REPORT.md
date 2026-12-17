# 🩺 성능 진단 리포트 (`DIAGNOSIS_REPORT.md`)

> **핵심 목적**: 트랙 A(Few-shot 이미지 전이 학습)와 트랙 B(시계열 주가 예측)의 `Train / Validation / Test` Loss 격차를 기반으로 **편향(Bias) vs 분산(Variance)** 상태를 체계적으로 진단하고, 개선 전략 적용 전후의 정량적 효과를 증명합니다. 또한 시계열 처리 시 **Data Leakage(데이터 누수) 방지 4대 원칙**의 구현 근거를 명시합니다.

---

## 1. 편향/분산(Bias/Variance) 진단 기준

| 상태 | Train Loss | Validation Loss | 핵심 원인 | 해결 전략 |
| :--- | :--- | :--- | :--- | :--- |
| **High Bias (Underfitting)** | 높음 | 높음 (비슷) | 모델 표현력 부족, 사전 지식 부재, 학습 부족 | 사전학습 백본(ResNet18) 도입, 모델 복잡도↑ |
| **High Variance (Overfitting)** | 낮음 | 높음 (큰 격차) | 적은 데이터에 과도하게 암기, 정규화 부족 | Data Augmentation, Dropout/Weight Decay, 부분 동결, Early Stopping |
| **Balanced (Good Fit)** | 낮음 | 낮음 (작은 격차) | 편향과 분산의 균형 달성 | 오차 분석 기반 데이터 품질/미세 튜닝 유지 |

![Train vs Validation Loss Curves](../outputs/train_val_loss_curves.png)

> **차트 해독 (3개월 차 주니어용)**
> - **점선(`--`)**은 모델이 공부한 연습문제(`Train Loss`), **실선(`-`)**은 처음 보는 모의고사(`Validation Loss`)의 오차입니다.
> - **좌상단(트랙 A)**: 빨간색 `Scratch CNN`은 점선(1.09)과 실선(1.36)이 둘 다 1.0 이상으로 높게 머뭅니다 → **High Bias(과소적합)**. 반면 파란색 `Linear Probing`은 12에폭 만에 실선이 0.44까지 급락합니다.
> - **우상단(트랙 A)**: 주황색 `Full Fine-tune (Basic)`은 2에폭 만에 `Train Loss`가 `0.056`으로 바닥을 찍었지만 `Validation Loss`는 `0.30~0.57`에서 요동칩니다(큰 격차 → **High Variance**). 반면 초록색 `Improved Fine-tune`은 `Validation Loss`가 **`0.1044`**까지 매끄럽게 내려오며 격차가 극소화됩니다(**Balanced**).
> - **좌하단(트랙 B)**: 빨간색 `Vanilla LSTM (Direct Price)`은 Train/Validation 구간 내부에서는 정규화 MSE가 `0.0014 / 0.0021`로 낮아 보이지만, 실제 `Test` 구간(AAPL 신고가 돌파)에서는 Train 최댓값 스케일을 벗어나 **RMSE \$12.29**로 붕괴합니다.
> - **우하단(트랙 B)**: `Improved LSTM / GRU (Delta + Reg)`은 일일 가격 변화량($\Delta y$)을 학습하며 `Early Stopping`이 9에폭에서 조기 종료를 발동시켜 과적합을 차단합니다.

---

## 2. 트랙 A: Few-shot 이미지 전이 학습 진단 및 개선 결과

- **데이터 구성**: `Oxford Flowers 102` 8개 클래스 × **Train 30장/클래스 (< 50장 Few-shot 준수)** / Validation 20장/클래스 / Test 60장/클래스 (총 240 / 160 / 480장).

| 실험 단계 | 학습 파라미터 수 | 최종 Train Loss | 최저 Validation Loss | Test Loss | Test Accuracy | 오분류 건수 | 진단 결과 | 적용된 해결 전략 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **1. Scratch CNN (Baseline)** | 94,728 | 1.0922 | 1.3375 | 1.2970 | **56.04%** | 211 / 480 | **High Bias (Underfitting)** | 사전학습 백본(ResNet18) 도입 결정 |
| **2. ResNet18 Linear Probing** | 4,104 | 0.3070 | 0.4449 | 0.4754 | **89.79%** | 49 / 480 | **High Variance (Overfitting)** | 상위 블록 미세 조정 + 오차 분석 수행 |
| **3. ResNet18 Full Fine-tune (Basic)** | 11,180,616 | 0.0153 | 0.2486 | 0.2327 | **92.50%** | 36 / 480 | **High Variance (Overfitting)** | 전체 해제 + 증강 부재로 2에폭 만에 Train 암기(Gap=0.285) → 정규화 필요 |
| **4. ResNet18 Improved Fine-tune** | 10,497,544 | 0.0178 | **0.1044** | **0.1318** | **95.63%** | **21 / 480** | **Balanced (Good Fit)** | `conv1~layer2` 동결 + `layer3~4` 차등 lr(`1e-4`/`1e-3`) + 4종 증강 + Dropout(0.4) + Weight Decay(`1e-3`) |

### 트랙 A 핵심 인사이트
1. **직접 학습 vs 사전학습의 극명한 차이**: 클래스당 30장뿐인 Few-shot 환경에서 `Scratch CNN`은 일반적 시각 특징(선, 곡선, 질감)을 배울 데이터가 부족해 **High Bias(56.04%)**에 갇혔습니다. `ResNet18` 사전학습 백본만 도입해도(단 4,104개 파라미터 학습) **89.79%(+33.75%p)**로 도약했습니다.
2. **Layer Freezing 전략의 중요성**: `Full Fine-tune (Basic)`은 1,118만 개 파라미터를 증강 없이 한꺼번에 풀어 2에폭 만에 `Train Acc 99.58%`로 과적합(Gap = 0.2851)되었습니다.
3. **개선 성과 정량화**: 오차 분석 결과를 반영해 `conv1~layer2`의 범용 저수준 필터를 동결하고, `RandomResizedCrop · RandomHorizontalFlip · RandomRotation(20°) · ColorJitter` + `Dropout(0.4)` + `AdamW(weight_decay=1e-3)` + 차등 학습률을 적용한 결과, Validation Loss가 **0.2486 → 0.1044 (-58.0%)**로 떨어지고 Test 정확도가 **95.63%**까지 상승했습니다(Scratch 대비 **+70.65% 상대 향상**, Linear Probing 오분류 49건 중 **38건 교정**).

---

## 3. 트랙 B: 시계열 예측(AAPL) 편향/분산 진단 및 개선 결과

- **데이터 구성**: `yfinance` Apple(`AAPL`) 일봉 1,488 거래일 (`2020-01-30 ~ 2025-12-30`, 약 6년).
- **시간순 분할 (7 : 1 : 2)**:
  - `Train`: 1,041일 (`2020-01-30 ~ 2024-03-19`)
  - `Validation`: 148일 (`2024-03-20 ~ 2024-10-18`)
  - `Test`: 299일 (`2024-10-21 ~ 2025-12-30`, 윈도우 20일 적용 후 최종 평가 구간 **279 거래일**)

| 모델 | 타깃 설계 | 학습 에폭 | 최종 Train Loss | 최저 Validation Loss | Test MAE | Test RMSE | Test MAPE | 진단 및 해석 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Vanilla LSTM (Direct Price)** | 정규화 종가 직접 예측 | 35 | 0.001448 | 0.002114 | \$10.09 | \$12.29 | 4.17% | **분포 이동(Non-stationarity) 실패**: Train 최댓값(\$198 부근)으로 `MinMaxScaler`를 맞춘 탓에, Test 구간의 신고가(\$250~\$285) 영역에서 예측값이 상한선에 막혀 크게 하향 이탈 |
| **Improved LSTM (Delta + Reg)** | 일일 변화량 $\Delta y$ 예측 | 9 (Early Stop) | 6.716021 | 10.557249 | **\$2.74** | **\$4.14** | **1.22%** | **High Variance 조기 차단 성공**: 변화량 타깃으로 비정상성을 제거하고, Dropout(0.2)·Weight Decay(`1e-4`)·Early Stopping으로 과적합 전 최적 가중치 복원 → Vanilla LSTM 대비 **RMSE -66.3% 개선** |
| **Improved GRU (Delta + Reg)** | 일일 변화량 $\Delta y$ 예측 | 9 (Early Stop) | 6.684740 | 10.585942 | **\$2.74** | **\$4.14** | **1.23%** | **경량 게이트 동등 성능**: LSTM보다 파라미터 수가 적은 GRU로도 동일한 수준(RMSE \$4.14)의 안정적 예측 달성 |

> **왜 Delta 모델의 Validation Loss(10.56)가 Train Loss(6.72)보다 큰가?**  
> 주가가 2020~2023년(`Train`, \$70~\$190) 대비 2024~2025년(`Validation/Test`, \$190~\$285)에 약 1.5~2배 상승하면서, 같은 1% 등락이라도 달러 단위 변동폭($\Delta y$)의 분산이 커졌기 때문입니다. 금융 시계열의 높은 노이즈로 인해 에폭을 오래 돌리면 `Validation Loss`가 서서히 상승(과적합)하므로, **Early Stopping(1에폭 최적 스냅샷 복원)**이 결정적인 방어 역할을 수행했습니다.

---

## 4. 시계열 Data Leakage(데이터 누수) 방지 근거 섹션

시계열 모델링에서 미래 정보가 학습 과정에 단 한 줄이라도 섞이면 Test 성능이 비현실적으로 부풀려져 실전에서 완전히 실패합니다. 본 프로젝트는 과제 명세서의 **4대 누수 방지 체크포인트**를 코드(`src/data_loader.py`)와 단위 테스트(`tests/test_pipeline.py`)로 강제 검증했습니다.

![시계열 Data Leakage 방지 4대 원칙](../diagrams/04_timeseries_leakage_prevention.png)

| No | 체크 항목 | 구현 위치 및 구체적 방지 근거 | 자동 검증 테스트 |
| :---: | :--- | :--- | :--- |
| **1** | **시간순 분할 (Shuffle 금지)** | `split_timeseries_chronological()`에서 `df["Date"].is_monotonic_increasing`을 검사하고, `iloc[:train_end]`, `iloc[train_end:val_end]`, `iloc[val_end:]`로 엄격히 시간순 7:1:2 분할. PyTorch `DataLoader`도 `shuffle=False` 고정. | `test_chronological_split_order_and_ratios` |
| **2** | **전처리 Fit 구간 제한** | `fit_transform_leak_free()`에서 `MinMaxScaler.fit_transform()`을 **오직 `train_df`에만 호출**. `val_df`와 `test_df`에는 `scaler.transform()`만 적용하여 미래 구간 최댓값/최솟값 유입 차단. | `test_leak_free_scaler_fits_train_only` |
| **3** | **윈도우 생성 규칙 (Look-ahead 차단)** | `create_sliding_windows()`에서 시점 `t` 예측 시 입력은 `scaled_features[t - 20 : t]`(즉 `t-20 ~ t-1`)만 포함하며 타깃은 `t` 시점의 종가 또는 변화량(`raw_close[t] - raw_close[t-1]`)으로 엄격 분리. | `test_sliding_window_no_lookahead` |
| **4** | **피쳐 생성 시점 (인과적 피쳐)** | `add_causal_timeseries_features()`의 `pct_change(1)`, `rolling(5)`, `rolling(20)`, `rolling(10).std()`는 모두 **과거 시점만 참조하는 후방(Backward-looking) 연산**이며, 분할 전 생성 시에도 미래 행 수정이 과거 피쳐에 0% 영향을 미침을 테스트로 증명. | `test_causal_features_no_future_leak` |

### 금융 시계열 데이터 증강(Augmentation) 적용 금지 근거
- 이미지(트랙 A)에서는 회전·크롭·색상 변형(Data Augmentation)이 일반화 성능을 크게 높이지만, **금융 시계열(트랙 B)에서는 Jittering(노이즈 추가)이나 Time-warping(시간축 왜곡)을 의도적으로 적용하지 않았습니다.**
- **이유**: 주가의 1일 등락폭과 변동성 군집(Volatility Clustering), 거래일 간격의 인과 구조가 왜곡되면 실제 시장에 존재하지 않는 가짜 추세를 학습하게 되어 오히려 Test 오차가 악화되기 때문입니다.

---

## 5. 일반 RNN 대비 LSTM의 구조적 차이 (긴 시퀀스 기억 & 게이트 구조)

트랙 B(20거래일 `AAPL` 시계열 예측)에서 기본적인 **일반 RNN(Vanilla RNN)** 대신 **LSTM(및 GRU)**을 채택한 이론적·실무적 근거는 **긴 시퀀스 기억(장기 의존성) 처리 능력**과 **게이트(Gate) 구조**의 차이에 있습니다.

### 5-1. 긴 시퀀스 기억(장기 의존성)과 기울기 소실 문제
- **일반 RNN (Vanilla RNN)**: 시점 $t$마다 단일 은닉 상태 $h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$ 하나에 이전 정보와 현재 입력을 반복 덮어씁니다. 시퀀스가 길어지면 시간 역전파(BPTT) 과정에서 1보다 작은 `tanh` 미분값과 가중치 행렬이 계속 곱해져 **기울기 소실(Vanishing Gradient)**이 발생하므로, 15~20거래일 전의 장기 추세 정보를 기억하지 못합니다.
- **LSTM (Long Short-Term Memory)**: 단기 기억인 은닉 상태($h_t$)와 분리된 **셀 상태(Cell State, $C_t$)**라는 장기 기억 전용 통로를 둡니다. 셀 상태는 $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$처럼 곱셈 대신 **덧셈(Additive Update)** 중심으로 갱신되어, 긴 시퀀스의 앞부분 정보도 기울기 소실 없이 끝까지 전달됩니다.

### 5-2. 게이트(Gate) 구조 비교 (일반 RNN vs LSTM vs GRU)

| 비교 항목 | 일반 RNN (Vanilla RNN) | LSTM | GRU |
| :--- | :--- | :--- | :--- |
| **기억 상태 구조** | 은닉 상태($h_t$) 1개 | **셀 상태($C_t$, 장기)** + **은닉 상태($h_t$, 단기)** 2개 | 은닉 상태($h_t$) 1개 (통합) |
| **게이트(Gate) 개수** | **0개 (게이트 없음)** | **3개** (망각 $f_t$ · 입력 $i_t$ · 출력 $o_t$ 게이트) | **2개** (리셋 $r_t$ · 업데이트 $z_t$ 게이트) |
| **긴 시퀀스 기억력** | 낮음 (기울기 소실로 장기 의존성 학습 실패) | **높음** (망각/입력 게이트로 중요 장기 패턴 보존) | **높음** (업데이트 게이트로 장기 보존, 경량화) |
| **정보 제어 방식** | 매 스텝 무조건 덮어쓰기 | 시그모이드(0~1) 밸브로 보존·유입·출력 비율 정밀 제어 | 리셋·업데이트 밸브로 간소화 제어 |

- **망각 게이트(Forget Gate, $f_t$)**: 과거 장기 기억($C_{t-1}$)에서 불필요한 단기 노이즈는 버리고(0에 가깝게), 유효한 추세 정보는 유지(1에 가깝게)합니다.
- **입력 게이트(Input Gate, $i_t$)**: 현재 시점의 새 정보($x_t$) 중 셀 상태에 반영할 중요 정보의 비중을 조절합니다.
- **출력 게이트(Output Gate, $o_t$)**: 갱신된 장기 기억($C_t$) 중 현재 시점 예측에 필요한 정보만 선별해 은닉 상태($h_t$)로 출력합니다.

### 5-3. 트랙 B 실험 적용 근거
- 본 프로젝트의 20거래일 입력 시퀀스에는 단기 수익률(`Return_1d`), 5일 이동평균(`MA_5`)뿐 아니라 **20일 이동평균(`MA_20`)과 10일 변동성(`Volatility_10`) 같은 긴 호흡의 패턴**이 함께 포함됩니다.
- 따라서 기울기 소실에 취약한 일반 RNN 대신 게이트 기반 장기 기억 구조를 갖춘 **LSTM**과 경량 대안 **GRU**를 적용했으며, Delta 타깃 + Gradient Clipping(`max_norm=1.0`) + Early Stopping을 결합해 `Improved LSTM` RMSE **\$4.1359** (`Improved GRU` **\$4.1373**)의 안정적 성능을 확보했습니다.

