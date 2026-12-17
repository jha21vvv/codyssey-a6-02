# 🎙️ Google NotebookLM 학습 & 오디오 팟캐스트 가이드 (`NOTEBOOKLM_GUIDE.md`)

> ## 📦 [필수] NotebookLM 업로드 추천 소스 파일 체크리스트
> Google NotebookLM 새 노트북을 만들고 아래 **5개 파일**을 그대로 업로드하세요. (`.py` 파일은 NotebookLM이 직접 지원하지 않으므로, 순수 소스 코드 통합본인 `NOTEBOOKLM_FULL_SOURCE.txt`를 업로드합니다.)
>
> - [ ] **`NOTEBOOKLM_FULL_SOURCE.txt`** *(저장소 루트 — 순수 `src/*.py` 8개 파일 + 1·2차 2단 주석 통합본)*
> - [ ] **`study/3개월차_주니어_완전정복_가이드.md`** *(이론·원리·차트 해독·초보자 Q&A 완전해설서)*
> - [ ] **`study/DIAGNOSIS_REPORT.md`** *(편향/분산 진단 & 시계열 Data Leakage 방지 근거)*
> - [ ] **`study/ERROR_ANALYSIS.md`** *(오분류 36건 육안 검수표 & 개선 교정 성과)*
> - [ ] **`study/BASELINE_COMPARISON.md`** *(트랙 A & B 베이스라인 vs 딥러닝 정량 비교)*
> - [ ] *(선택)* **`study/REPORT.md`** *(Windows SSL 77 트러블슈팅 및 엔지니어링 의사결정)*

---

## 1. 팟캐스트 기획 배경 스토리 (호스트 2인 설정)

- **호스트 A (시니어 AI 아키텍트)**: "코드가 돌아가는 것"과 "실무에서 통하는 모델을 진단·개선하는 것"의 결정적 차이를 짚어주는 베테랑 멘토.
- **호스트 B (3개월 차 주니어 개발자)**: "딥러닝 LSTM을 돌렸는데 왜 어제 가격 그대로 찍는 Naive보다 훨씬 못 맞추죠?", "꽃 사진 30장으로 어떻게 95.6%가 나오죠?" 같은 실전 의문을 던지며 청취자를 대변하는 주니어.

### 핵심 대화 질문 리스트
1. 클래스당 30장뿐인 Few-shot 꽃 사진에서, 직접 만든 CNN(56.0%)은 왜 실패하고 사전학습 ResNet18(89.8% → 95.6%)은 왜 압도적인가?
2. `Full Fine-tuning`을 했는데 왜 2에폭 만에 `Train Acc 99.6%`로 과적합되었으며, `layer1~2 동결 + layer3~4 차등 학습률 + 4종 증강`은 어떻게 이를 해결했나?
3. 오분류 사진 36장을 직접 눈으로 봤을 때 가장 많이 틀린 원인 1위(`클래스 유사성` 44.4%: 수련 vs 연꽃, 페튜니아 vs 히비스커스)는 개선 모델에서 어떻게 38/49건이나 고쳐졌나?
4. 왜 `Vanilla LSTM(RMSE $12.29)`은 어제 주가를 그대로 베끼는 `Naive Forecast($4.14)`보다 3배나 처참하게 졌는가? (Train 최댓값 천장 & 비정상성!)
5. 시계열 데이터를 랜덤 셔플하거나 전체 구간에 `MinMaxScaler.fit()`을 하면 왜 치명적인 Data Leakage(미래 훔쳐보기)가 발생하는가?

---

## 2. 핵심 기술적 결정 3가지 & 일상 비유 모음

1. **부분 동결 + 차등 학습률 (`Improved Fine-tuning`)**
   - *비유*: 120만 장 사진을 본 베테랑 미술 감정사의 '선·색감 보는 기초 시력(하위층)'은 건드리지 않고, '연꽃과 수련 끝부분을 구분하는 전문 감각(상위층)'만 조심스럽게 재교육하는 전략.
2. **직접 가격(`Direct`) → 일일 변화량(`Delta`) 타깃 전환**
   - *비유*: \$100~\$190 구간에서 만든 줄자로 \$280 신고가를 재려 하면 눈금 밖으로 벗어나 고장 나지만, "어제 대비 몇 달러 올랐나($\Delta y$)"를 맞추면 주가가 \$100이든 \$300이든 늘 같은 눈금 안에서 안정적으로 예측할 수 있음.
3. **오차 분석(Human-in-the-loop) 기반 맞춤형 데이터 증강**
   - *비유*: 무작정 문제집을 10권 푸는 대신, 틀린 36문제를 오답 노트로 분류해 보니 '배경 잡음(25%)'과 '조명 품질(17%)'이 약점임을 발견하고 딱 거기에 맞는 `RandomResizedCrop`과 `ColorJitter`만 처방해 77.6%의 오답을 교정한 전략.

---

## 3. 3개월 차 주니어가 반드시 깨달아야 할 청취 포인트 3가지

1. **"베이스라인 없는 딥러닝은 눈 감고 달리기다."** — `Vanilla LSTM`의 MAPE 4.17%는 혼자 보면 좋아 보이지만, `Naive Forecast(1.23%)`와 비교하는 순간 실패 모델임이 드러납니다.
2. **"Loss 곡선 두 줄(`Train` vs `Validation`)만 읽어도 처방전이 보인다."** — 둘 다 높으면 모델이 약한 것(`High Bias`), 둘 사이가 크게 벌어지면 기출 암기병(`High Variance`)입니다.
3. **"시계열에서는 셔플 한 줄, `fit()` 위치 한 줄이 프로젝트 전체를 무효화한다."** — 시간순 분할, `Train-Only fit`, Look-ahead 차단이 시계열 엔지니어링의 생명선입니다.

---

## 4. NotebookLM Customize Audio Overview 전용 프롬프트

### 🇰🇷 한글 팟캐스트용 프롬프트 (복사해서 붙여넣기)
```text
코딩 3개월 차 주니어 개발자가 출퇴근길에 귀로 들으며 'AI 모델 성능 진단과 개선'의 핵심 원리를 완벽히 이해할 수 있도록 15분 내외의 한국어 딥다이브 팟캐스트를 진행해 주세요.

[반드시 다룰 흐름]
1. 트랙 A(Oxford Flowers 102 Few-shot 30장): Scratch CNN(56.0%)의 High Bias → ResNet18 Linear Probing(89.8%) → 오분류 36장 육안 분석(클래스 유사성 44.4%, 배경/잡음 25.0%) → 부분 동결+4종 증강+Dropout으로 95.6%(38/49건 교정) 달성 과정.
2. 트랙 B(AAPL 6년 일봉): 왜 Vanilla LSTM($12.29)이 어제 가격을 베끼는 Naive($4.14)보다 3배나 졌는지(비정상성·스케일 천장), 그리고 Delta(변화량) 타깃 전환으로 RMSE를 $4.14(-66.3%)까지 낮춘 원리.
3. 시계열 Data Leakage 방지 4대 원칙(시간순 7:1:2, Train-Only Scaler, Look-ahead 차단, 인과 피쳐)과 금융 시계열 증강 금지 이유.

[말투]
전문용어(Bias, Variance, Fine-tuning, Non-stationarity, Data Leakage)가 나올 때마다 반드시 쉬운 일상 비유로 먼저 풀어 설명하고, 두 호스트가 실제 실험 숫자를 인용하며 흥미롭게 대화를 이끌어 주세요.
```

### 🇺🇸 English Audio Overview Prompt (Copy & Paste)
```text
Create an engaging 15-minute deep-dive podcast tailored for a 3-month junior developer learning how to systematically diagnose and improve AI models across Computer Vision (Few-shot Transfer Learning) and Time Series Forecasting (RNN/LSTM/GRU).

[Key Storyline & Real Numbers to Highlight]
1. Track A (Oxford Flowers 102, only 30 train images/class): Contrast Scratch CNN (56.04%, High Bias) vs. ResNet18 Linear Probing (89.79%) vs. Basic Full Fine-tuning (92.50%, High Variance) vs. Improved Partial Unfreezing + 4 Augmentations + Dropout (95.63%, Balanced). Highlight the real human-in-the-loop error analysis of 36 misclassified images (44.4% class similarity like Water Lily vs. Lotus, 25.0% background noise) and how 38 of 49 errors were fixed.
2. Track B (AAPL 6-year daily stock prices): Explain why Vanilla LSTM predicting direct scaled prices failed catastrophically (RMSE $12.29 vs. Naive Forecast $4.14) due to non-stationarity and out-of-range all-time highs, and how switching to Delta (daily change) prediction + Early Stopping slashed RMSE by 66.3% down to $4.14 (beating SMA-20 by 59.4%).
3. Emphasize the 4 Data Leakage Prevention rules (chronological 7:1:2 split, Train-only Scaler.fit, zero look-ahead windows, causal features) and why image augmentation works while financial time-series warping hurts.

Define every technical term with an everyday analogy before using it.
```

---

## 5. 소스 코드 갱신 방법

`src/*.py` 코드를 수정한 뒤 아래 명령어를 실행하면 `NOTEBOOKLM_FULL_SOURCE.txt`가 즉시 최신화됩니다.

```powershell
.\.venv\Scripts\python.exe scripts/build_notebooklm_source.py
```
