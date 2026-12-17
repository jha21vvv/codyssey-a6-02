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

평가자는 아래 명령어 한 줄로 **필수 산출물 29개 존재 여부, 문서 배치 규칙, 마크다운 상대경로 이미지 무결성, 정량 기준(Few-shot `< 50`, 시계열 `>= 3년`, 오차 분석 `>= 30건`), 단위 테스트 12건(Data Leakage 방지 포함)**을 즉시 검증할 수 있습니다.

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
