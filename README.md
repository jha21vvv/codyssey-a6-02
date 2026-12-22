# 🚀 AI 모델 성능 진단 및 개선 파이프라인 (코디세이 A6-02)

> **Few-shot 이미지 전이 학습(트랙 A: CNN/ResNet18)**과 **시계열 주가 예측(트랙 B: 4대 베이스라인 vs LSTM/GRU)**을 통해, **① 베이스라인 설정 → ② 딥러닝 적용 → ③ 편향/분산 진단 및 오차 분석 → ④ 개선 적용 및 성과 정량화**의 4단계 성능 개선 사이클을 코드와 데이터로 증명한 프로젝트입니다.  
> *(※ 사용자 지침에 따라 섹션 5 보너스 과제는 제외하였으며, 모든 문서와 차트에서 `Train / Validation / Test` 용어를 통일했습니다.)*

---

## 📌 핵심 성과 요약

| 트랙 | 데이터셋 & 제약 준수 | 베이스라인 성능 | 개선 딥러닝 최종 성능 | 핵심 개선 폭 |
| :--- | :--- | :--- | :--- | :--- |
| **트랙 A (이미지 전이 학습)** | `Oxford Flowers 102` 8개 클래스 <br> **Train 30장/클래스 (< 50장 Few-shot)** <br> Validation 160 / Test 480장 | `Scratch CNN` <br> Test Acc **56.04%** <br> (High Bias) | `ResNet18 Improved Fine-tune` <br> Test Acc **95.63%** <br> (Balanced) | **+39.59%p (+70.65% 상대 향상)** <br> 오분류 49건 중 **38건(77.6%) 교정** |
| **트랙 B (시계열 예측)** | `yfinance` Apple (`AAPL`) 6년 일봉 <br> 1,488거래일 (`2020-01 ~ 2025-12`) <br> **7:1:2 시간순 분할 (누수 0%)** | `SMA (w=20)` RMSE **\$10.19** <br> `EMA (a=0.3)` RMSE **\$6.02** <br> `LinearReg` RMSE **\$4.17** <br> `Naive` RMSE **\$4.14** | `Improved LSTM (Delta + Reg)` <br> MAE **\$2.74** / RMSE **\$4.14** / MAPE **1.22%** <br> (`Improved GRU` 동등 \$4.14) | vs `Vanilla LSTM` **RMSE -66.34%** <br> vs `SMA (w=20)` **RMSE -59.41%** <br> vs `EMA (a=0.3)` **RMSE -31.28%** |

---

## 🏗️ 전체 아키텍처

![전체 파이프라인 아키텍처](diagrams/01_overall_pipeline.png)

---

## 🧠 핵심 이론: 일반 RNN vs LSTM 차이 (장기 의존성 & 기억 게이트)

트랙 B(20거래일 `AAPL` 시계열 예측)에서 일반 RNN(Vanilla RNN) 대신 **LSTM / GRU**를 채택한 이유는 **장기 의존성(Long-Term Dependency) 처리 능력**과 **기억 게이트(Gate) 메커니즘**의 구조적 차이 때문입니다.

### 1. 장기 의존성(Long-Term Dependency) 처리 차이
* **일반 RNN (Vanilla RNN)의 한계 — 기울기 소실(Vanishing Gradient)**:
  * 매 시점 단일 은닉 상태($h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$) 하나에 새 정보를 계속 덮어씁니다.
  * 시퀀스가 길어질수록(예: 20거래일 전 추세) 시간 역전파(BPTT) 과정에서 `tanh` 미분값(1 미만)이 반복 곱해져 **기울기가 0으로 급격히 사라지는 기울기 소실**이 발생하며, 결과적으로 오래된 과거 정보를 기억하지 못합니다.
* **LSTM의 해결책 — 셀 상태(Cell State, $C_t$) 고속도로**:
  * 단기 기억인 **은닉 상태($h_t$)**와 별도로, 장기 기억을 실어 나르는 **셀 상태($C_t$)** 통로를 분리했습니다.
  * $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$처럼 곱셈이 아닌 **덧셈 중심의 선형 경로**로 정보를 갱신하므로, 15~20거래일 전의 핵심 추세·변동성 신호도 기울기 소실 없이 현재 시점까지 안정적으로 전달됩니다.

### 2. 기억 게이트(Gate) 메커니즘 비교

| 구분 | 일반 RNN (Vanilla RNN) | LSTM (Long Short-Term Memory) | GRU (Gated Recurrent Unit) |
| :--- | :--- | :--- | :--- |
| **기억 통로** | 은닉 상태($h_t$) 1개 | **셀 상태($C_t$, 장기)** + **은닉 상태($h_t$, 단기)** 2개 | 은닉 상태($h_t$) 1개 (장·단기 통합) |
| **게이트(Gate) 수** | **없음 (0개)** | **3개** (망각 · 입력 · 출력 게이트) | **2개** (리셋 · 업데이트 게이트) |
| **장기 의존성 처리** | 취약 (기울기 소실로 과거 정보 망각) | **우수** (셀 상태 + 망각 게이트로 선택적 장기 보존) | **우수** (업데이트 게이트로 장기 보존, 경량화) |
| **파라미터 & 속도** | 가장 적고 빠름 | 가장 많음 (표현력 풍부) | LSTM 대비 약 25% 경량·빠름 |

* **LSTM의 3대 기억 게이트 역할 (3개월 차 주니어용 비유)**:
  1. **망각 게이트 (Forget Gate, $f_t$)**: 과거 장기 기억($C_{t-1}$) 중 "이제 필요 없는 오래된 노이즈는 지우고(0), 중요한 추세는 남기자(1)"를 결정하는 **지우개 밸브**입니다.
  2. **입력 게이트 (Input Gate, $i_t$)**: 오늘 들어온 새 정보($x_t$) 중 "장기 기억 수첩에 새로 적어둘 만큼 중요한 사건만 기록하자"를 고르는 **필기 밸브**입니다.
  3. **출력 게이트 (Output Gate, $o_t$)**: 장기 기억 수첩($C_t$) 전체를 다 꺼내지 않고, "당장 내일 등락폭($\Delta y$) 예측에 필요한 요약본($h_t$)만 꺼내자"를 조절하는 **발표 밸브**입니다.

### 3. 본 프로젝트(트랙 B) 적용 의의
* 본 실험의 입력 윈도우(`window_size=20`)에는 **단기 신호(`Return_1d`, `MA_5`)**와 **중·장기 추세/변동성(`MA_20`, `Volatility_10`)**이 함께 들어갑니다.
* LSTM의 기억 게이트 덕분에 20거래일 흐름 속에서 노이즈는 걸러내고 핵심 추세만 유지할 수 있었으며, **Delta(변화량) 타깃 + Gradient Clipping(`max_norm=1.0`) + Early Stopping**과 결합해 `Improved LSTM`(RMSE **\$4.1359**) 및 경량 대안 `Improved GRU`(RMSE **\$4.1373**) 모두 안정적인 최상위 성능을 달성했습니다.

---

## 📊 필수 실험 결과 시각화 4종

### 1. Train vs Validation Loss 곡선 (편향/분산 진단)
![Train vs Validation Loss Curves](outputs/train_val_loss_curves.png)

### 2. 시계열 예측 vs 실제 그래프 (AAPL Test 279거래일)
![트랙 B 예측 vs 실제 그래프](outputs/ts_pred_vs_actual.png)

### 3. 베이스라인 비교 막대그래프 (트랙 A 정확도 & 트랙 B RMSE)
![베이스라인 비교 막대그래프](outputs/baseline_comparison_bar.png)

### 4. 오분류 이미지 갤러리 (36건 실제 육안 검수)
![트랙 A 오분류 이미지 갤러리](outputs/misclassified_gallery.png)

---

## 📚 문서 및 학습 가이드 목차 (`study/` 폴더)

저장소 루트는 `README.md`만 유지하고, 모든 리포트·스터디·주니어 이론 해설서는 `study/` 폴더에 체계적으로 정리했습니다.

| 분류 | 문서 링크 | 핵심 내용 |
| :--- | :--- | :--- |
| **과제 필수 리포트** | [`study/DIAGNOSIS_REPORT.md`](study/DIAGNOSIS_REPORT.md) | 트랙 A/B 편향·분산 진단 결과 + **시계열 Data Leakage 방지 4대 원칙 근거** |
| **과제 필수 리포트** | [`study/ERROR_ANALYSIS.md`](study/ERROR_ANALYSIS.md) | 오분류 **36건** 실제 육안 검수 오차 분석표 + 5대 태그 통계 + 개선 교정 증명 |
| **과제 필수 리포트** | [`study/BASELINE_COMPARISON.md`](study/BASELINE_COMPARISON.md) | 트랙 A(4종) & 트랙 B(베이스라인 8종 vs RNN 3종) MAE/RMSE/MAPE 개선율 비교표 |
| **주니어 완전정복** | [`study/3개월차_주니어_완전정복_가이드.md`](study/3개월차_주니어_완전정복_가이드.md) | **전문용어 선(先)정의 · 차트 선(先)해독 · 수치 예시 · Q&A 6선** 기반 이론 완전해설서 |
| **웹 발표 PPT** | [`study/3개월차_주니어_완전정복_프레젠테이션.html`](study/3개월차_주니어_완전정복_프레젠테이션.html) | 브라우저에서 바로 열어 발표하는 14장 인터랙티브 슬라이드 (`←/→`, `M`, `F`, 이미지 확대) |
| **평가 질의응답** | [`study/질의응답.md`](study/질의응답.md) | **평가 항목 1~4 전체 20문항** 질문 + 30초 핵심 대답 + 3개월 차 주니어 상세 해설 |
| **보너스 이론** | [`study/보너스_이론.md`](study/보너스_이론.md) | **Hyperparameter Tuning(Grid/Random/Coarse-to-Fine)** & **Attention · Transformer** 주니어 완전해설 |
| **핵심 코드 학습** | [`study/핵심_코드_스터디.md`](study/핵심_코드_스터디.md) | 실무·면접 핵심 코드 8선 + 모든 줄 `[1차-단어분해]` & `[2차-예시/비유]` 2단 주석 |
| **요구사항 대조** | [`study/스터디.md`](study/스터디.md) | 원본 과제 전문 100% 수록 + 요구사항 1:1 매핑표 + 다이어그램 4종 주니어 해설 |
| **엔지니어링 리포트** | [`study/REPORT.md`](study/REPORT.md) | SRP 아키텍처, Windows SSL(curl 77) 트러블슈팅, 엣지 케이스 6종, 단위 테스트 통계 |
| **NotebookLM** | [`study/NOTEBOOKLM_GUIDE.md`](study/NOTEBOOKLM_GUIDE.md) | 업로드 소스 체크리스트 + `NOTEBOOKLM_FULL_SOURCE.txt` 활용 팟캐스트 기획서 |
| **계획서 & 원본** | [`study/PLAN.md`](study/PLAN.md) · [`study/코디세이_a6-02.md`](study/코디세이_a6-02.md) | 프로젝트 실행 계획서 및 원본 과제 명세서 |

---

## ⚙️ 실행 방법

```powershell
# 1. 가상환경 생성 및 패키지 설치 (CPU PyTorch + torchvision + yfinance)
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install yfinance

# 2. 트랙 A & B 전체 실험 실행 (필수 시각화 4종 + experiment_results.json 생성)
.\.venv\Scripts\python.exe -m src.run_pipeline

# 3. 아키텍처 및 이론 다이어그램 6종 생성
.\.venv\Scripts\python.exe scripts/generate_diagrams_matplotlib.py

# 4. NotebookLM용 순수 소스 코드 통합본(NOTEBOOKLM_FULL_SOURCE.txt) 갱신
.\.venv\Scripts\python.exe scripts/build_notebooklm_source.py
```

---

## ✅ 평가자 원클릭 검증 가이드 (`scripts/verify_requirements.py`)

평가자는 아래 명령어 한 줄로 **필수 산출물 30개 존재 여부, 문서 배치 규칙, 마크다운 상대경로 이미지 무결성, 정량 기준(Few-shot `< 50`, 시계열 `>= 3년`, 오차 분석 `>= 30건`), 단위 테스트 12건(Data Leakage 방지 포함)**을 즉시 검증할 수 있습니다.

```powershell
# 콘솔 시각적 리포트 실행
.\.venv\Scripts\python.exe scripts/verify_requirements.py

# JSON 포맷 출력 (자동 채점/파이프라인 연동용)
.\.venv\Scripts\python.exe scripts/verify_requirements.py --json
```

### 실제 검증 콘솔 출력 예시
```text
==============================================================================
  [평가자 검증 리포트] 코디세이 A6-02 AI 모델 성능 진단 및 개선 파이프라인
==============================================================================
 1. [PASS] 필수 산출물 및 4종 시각화 존재 여부
        -> 30/30 파일 확인
 2. [PASS] 문서 배치 규칙 (루트 README.md 단독 유지)
        -> 루트 .md 파일: ['README.md']
 3. [PASS] 마크다운 상대경로 이미지 무결성
        -> 절대경로 0건, 깨진 이미지 링크 0건
 4. [PASS] 실험 정량 지표 & 오차 분석 30건+ 검증
        -> Few-shot=30장/클래스(<50), 시계열=1488일(>=700), 베이스라인=8종, RNN=3종, 오차분석=36건(>=30)
 5. [PASS] 단위 테스트 자동화 (누수 방지 · 모델 · 지표)
        -> Ran 12 tests in 1.046s
------------------------------------------------------------------------------
 최종 판정: ALL REQUIREMENTS PASSED (100%) (5/5)
==============================================================================
```

### 실제 JSON 출력 예시 (`--json`)
```json
{
  "project": "codyssey-a6-02",
  "all_passed": true,
  "passed_count": 5,
  "total_checks": 5,
  "checks": [
    { "name": "필수 산출물 및 4종 시각화 존재 여부", "passed": true, "detail": "30/30 파일 확인" },
    { "name": "문서 배치 규칙 (루트 README.md 단독 유지)", "passed": true, "detail": "루트 .md 파일: ['README.md']" },
    { "name": "마크다운 상대경로 이미지 무결성", "passed": true, "detail": "절대경로 0건, 깨진 이미지 링크 0건" },
    { "name": "실험 정량 지표 & 오차 분석 30건+ 검증", "passed": true, "detail": "Few-shot=30장/클래스(<50), 시계열=1488일(>=700), 베이스라인=8종, RNN=3종, 오차분석=36건(>=30)" },
    { "name": "단위 테스트 자동화 (누수 방지 · 모델 · 지표)", "passed": true, "detail": "Ran 12 tests in 1.046s" }
  ]
}
```

---

## 🎬 실전 단계별 시연: CNN 4종 & RNN 3종 중간 과정 추적 (`scripts/demo_inference.py`)

실제 꽃 이미지와 `AAPL` 주가 데이터를 **구현된 모든 모델(트랙 A CNN 4종 · 트랙 B Vanilla LSTM / Improved LSTM / Improved GRU)**에 직접 입력해, **전처리 → 특징 추출/정규화 → 확률/등락폭 출력 → 최종 정답 대조**까지의 중간 단계를 한눈에 확인할 수 있는 시연 스크립트입니다. *(※ 보너스 과제인 Hyperparameter Tuning · Attention/Transformer만 미구현)*

```powershell
# 기본 시연: Test 꽃 사진 2장(CNN 4개 모델 비교) + AAPL 최근 신고가일(RNN 3개 모델 비교)
.\.venv\Scripts\python.exe scripts/demo_inference.py

# 원하는 꽃 사진 1장을 CNN 4개 모델로 직접 단계별 판별
.\.venv\Scripts\python.exe scripts/demo_inference.py --image data/raw/flowers-102/jpg/image_01307.jpg
```

### 실제 단계별 시연 출력 예시
```text
====================================================================================
  [시연 1] 트랙 A — CNN 4개 모델별 중간 단계 추적 및 품종 판정 비교
====================================================================================

▶ 테스트 이미지 #1: image_00323.jpg | 실제 정답: [Water Lily]
  [단계 1: 전처리] 원본 506x500 RGB -> 텐서 (1, 3, 160, 160) (ImageNet 정규화 범위: min=-2.12, max=2.03)
------------------------------------------------------------------------------------
  ● 1. Scratch CNN (Baseline)
     [단계 2: 특징 추출] 128차원 특징 벡터 (평균=0.362, 최대=1.138, 활성뉴런=100.0%)
     [단계 3: 분류 확률] Top-3: Rose 28.9% | Water Lily 16.3% | Hibiscus 12.8%
     [단계 4: 최종 판정] 예측=Rose (로짓=+0.66) -> [오답 MISS]
  ● 2. ResNet18 Linear Probing
     [단계 2: 특징 추출] 512차원 특징 벡터 (평균=1.183, 최대=6.720, 활성뉴런=96.9%)
     [단계 3: 분류 확률] Top-3: Water Lily 47.0% | Rose 16.7% | Lotus 15.6%
     [단계 4: 최종 판정] 예측=Water Lily (로짓=-0.33) -> [정답 MATCH]
  ● 3. ResNet18 Full Fine-tune (Basic)
     [단계 2: 특징 추출] 512차원 특징 벡터 (평균=0.736, 최대=3.443, 활성뉴런=96.5%)
     [단계 3: 분류 확률] Top-3: Water Lily 91.7% | Rose  6.9% | Lotus  0.7%
     [단계 4: 최종 판정] 예측=Water Lily (로짓=+5.20) -> [정답 MATCH]
  ● 4. ResNet18 Improved Fine-tune
     [단계 2: 특징 추출] 512차원 특징 벡터 (평균=0.878, 최대=5.365, 활성뉴런=96.9%)
     [단계 3: 분류 확률] Top-3: Water Lily 91.5% | Lotus  2.9% | Wallflower  2.1%
     [단계 4: 최종 판정] 예측=Water Lily (로짓=+3.09) -> [정답 MATCH]

▶ 테스트 이미지 #2: image_01307.jpg | 실제 정답: [Rose]
  [단계 1: 전처리] 원본 643x500 RGB -> 텐서 (1, 3, 160, 160) (ImageNet 정규화 범위: min=-2.12, max=2.50)
------------------------------------------------------------------------------------
  ● 1. Scratch CNN (Baseline)
     [단계 2: 특징 추출] 128차원 특징 벡터 (평균=0.417, 최대=1.354, 활성뉴런=100.0%)
     [단계 3: 분류 확률] Top-3: Hibiscus 27.2% | Petunia 18.9% | Lotus 17.9%
     [단계 4: 최종 판정] 예측=Hibiscus (로짓=+0.71) -> [오답 MISS]
  ● 2. ResNet18 Linear Probing
     [단계 2: 특징 추출] 512차원 특징 벡터 (평균=0.635, 최대=5.203, 활성뉴런=92.8%)
     [단계 3: 분류 확률] Top-3: Rose 26.0% | Petunia 20.0% | Hibiscus 20.0%
     [단계 4: 최종 판정] 예측=Rose (로짓=+0.11) -> [정답 MATCH]
  ● 3. ResNet18 Full Fine-tune (Basic)
     [단계 2: 특징 추출] 512차원 특징 벡터 (평균=0.588, 최대=2.920, 활성뉴런=97.7%)
     [단계 3: 분류 확률] Top-3: Rose 79.4% | Lotus 16.1% | Hibiscus  1.4%
     [단계 4: 최종 판정] 예측=Rose (로짓=+3.77) -> [정답 MATCH]
  ● 4. ResNet18 Improved Fine-tune
     [단계 2: 특징 추출] 512차원 특징 벡터 (평균=0.970, 최대=4.542, 활성뉴런=95.3%)
     [단계 3: 분류 확률] Top-3: Rose 94.6% | Lotus  4.7% | Water Lily  0.2%
     [단계 4: 최종 판정] 예측=Rose (로짓=+4.36) -> [정답 MATCH]

====================================================================================
  [시연 2] 트랙 B — RNN 3종(Vanilla LSTM / Improved LSTM / Improved GRU) 단계별 비교
====================================================================================
▶ 예측 대상일: 2025-12-30 | 전일(2025-12-29) 종가: $272.81 | 실제 당일 종가: $272.13
  [단계 1: 20일 윈도우 입력] 형상=(1, 20, 6) | 전일 원 지표: Close=$272.81, Return=+0.13%, MA_5=$271.91, MA_20=$275.73
  [단계 2: Train-Only 정규화] Train 최고가=$195.58 기준 -> 전일 Close_scaled = 1.546 (> 1.0 신고가 구간! 누수 없음 증명)
------------------------------------------------------------------------------------
  ● 1. Vanilla LSTM (Direct Price) (학습 35 epochs)
     [단계 3: 2층 LSTM -> Linear] 정규화 가격 직접 출력 = 1.4194 (천장 현상 발생)
     [단계 4: 달러 역변환] inverse_transform(1.4194) -> 예측 종가 $254.92
     [단계 5: 실제 대조] 실제=$272.13 | 오차=$17.22 (6.33%) | 전체 Test RMSE=$12.29
  ● 2. Improved LSTM (Delta + Reg) (학습 9 epochs)
     [단계 3: 2층 LSTM -> Linear] 일일 등락폭 Δy 출력 = +0.04 USD
     [단계 4: 달러 복원] 전일 종가($272.81) + (+0.04) -> 예측 종가 $272.85
     [단계 5: 실제 대조] 실제=$272.13 | 오차=$0.71 (0.26%) | 전체 Test RMSE=$4.14
  ● 3. Improved GRU (Delta + Reg) (학습 9 epochs)
     [단계 3: 2층 GRU -> Linear] 일일 등락폭 Δy 출력 = -0.07 USD
     [단계 4: 달러 복원] 전일 종가($272.81) + (-0.07) -> 예측 종가 $272.74
     [단계 5: 실제 대조] 실제=$272.13 | 오차=$0.61 (0.22%) | 전체 Test RMSE=$4.14
------------------------------------------------------------------------------------
  (참고 베이스라인) Naive Forecast: 예측=$272.81 | 실제=$272.13 | 오차=$0.68 (0.25%)
====================================================================================
```

