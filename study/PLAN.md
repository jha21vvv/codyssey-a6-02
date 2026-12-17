# 📋 프로젝트 실행 계획서 (`PLAN.md`)

> **프로젝트명**: AI 모델 성능 진단 및 개선 파이프라인 — Few-shot 이미지 전이 학습(트랙 A) & 시계열 예측(트랙 B)  
> **대상 과제**: 코디세이 A6-02 (`study/코디세이_a6-02.md`)  
> **제외 범위**: 섹션 5 보너스 과제(Hyperparameter Tuning, Attention/Transformer)는 사용자 지침에 따라 명시적으로 제외합니다.  
> **용어 통일 원칙**: 본 프로젝트의 모든 코드, 그래프, 문서에서는 데이터 분할 명칭을 반드시 **`Train / Validation / Test`**로 통일합니다 (`Dev`, `Val` 혼용 금지).

---

## 1. 과제 목표 및 핵심 요구사항 분해

본 프로젝트는 두 가지 도메인(이미지 · 시계열)에서 동일한 **4단계 성능 개선 사이클**을 수행하고 정량적으로 증명하는 것을 목표로 합니다.

```text
(1) 베이스라인 설정 ➔ (2) 딥러닝 모델 적용 ➔ (3) 편향/분산 진단 및 오차 분석 ➔ (4) 개선 적용 및 성과 정량화
```

### 트랙 A: Few-shot 이미지 전이 학습 (CNN) 및 오차 분석
| 요구사항 항목 | 세부 구현 규격 |
| :--- | :--- |
| **데이터셋** | `Oxford Flowers 102` (`torchvision.datasets.Flowers102`)에서 시각적 유사성이 섞인 **8개 꽃 클래스** 선별 |
| **Few-shot 제약** | 클래스당 학습 데이터 **30장 (50장 미만 준수)**, Validation 15장/클래스, Test 40장/클래스 (총 Test 320장 → 오분류 30건 이상 확보) |
| **비교 실험 4종** | ① **Scratch CNN** (직접 학습 베이스라인) <br> ② **Linear Probing** (`ResNet18` 백본 동결 + 분류기만 학습) <br> ③ **Full Fine-tuning (기본)** (백본 전체 해제, 증강 없음 → High Variance 유도 및 진단) <br> ④ **Improved Fine-tuning (개선)** (차등 학습률 + `Layer4` 중심 부분 해제 + Data Augmentation + Dropout/Weight Decay 적용) |
| **편향/분산 진단** | Train Loss vs Validation Loss 곡선 격차 분석 → High Bias / High Variance 진단 및 개선 전후 성과 정량화 |
| **오차 분석 (30건+)** | Test 세트 오분류 이미지 **최소 30건 이상** 추출 → 오분류 이미지 갤러리 PNG 생성 → 실제 이미지 육안 확인 후 5대 태그(`데이터 품질`, `배경/잡음`, `클래스 유사성`, `라벨 오류`, `모델 한계`) 태깅 및 통계 작성 |

### 트랙 B: 시계열 예측 (RNN: LSTM / GRU) 및 베이스라인 비교
| 요구사항 항목 | 세부 구현 규격 |
| :--- | :--- |
| **데이터셋** | `yfinance` 기반 Apple (`AAPL`) 일봉 주가 데이터 (2020-01-01 ~ 2025-12-31, 약 6년 / 1,500+ 거래일 — 최소 3년 기준 충족) + 로컬 CSV 저장(`data/timeseries/aapl_daily.csv`) |
| **시간순 분할** | **Train / Validation / Test = 7 / 1 / 2** 비율 (`shuffle=False` 엄격 준수) |
| **누수 방지 4대 원칙** | ① 시간순 분할(Shuffle 금지) ② `Scaler.fit()`은 Train 구간에만 적용 ③ 입력 윈도우(`t-W .. t-1`)에 미래값(`t` 이상) 절대 미포함 ④ 지연값·이동평균 피쳐는 오직 과거 시점만 참조하도록 설계 및 경계 검증 |
| **베이스라인 4종 (선행 구현)** | ① **Naive Forecast** ($\hat{y}(t) = y(t-1)$) <br> ② **SMA** (Window = 5, 10, 20일 비교) <br> ③ **EMA** ($\alpha = 0.1, 0.3, 0.5$ 비교) <br> ④ **Linear Regression** (과거 지연값 Lag feature 기반) |
| **딥러닝 모델 (RNN)** | ① **Vanilla LSTM** (기본 2층 LSTM, 정규화 약함 → 과적합/편향 진단) <br> ② **Improved GRU / Residual LSTM** (변화량/잔차 예측 + Dropout + Weight Decay + Early Stopping 적용) |
| **공정 평가 지표** | 모든 모델은 **동일한 Test 구간**에서 원 스케일(USD) 기준 **MAE, RMSE, MAPE** 측정 및 베이스라인 대비 개선율(%) 정량화 |
| **시계열 증강 원칙** | 금융 시계열의 시간적 인과성과 변동성 패턴 훼손 방지를 위해 Jittering/Time-warping 미적용 근거 명시 |

---

## 2. 모듈 아키텍처 설계 (Single Responsibility Principle)

```text
codyssey-a6-02/
├── README.md                          # 프로젝트 개요, 핵심 결과, 시각화, 평가자 검증 가이드
├── NOTEBOOKLM_FULL_SOURCE.txt         # 순수 src/*.py 통합 텍스트 (Step 6)
├── data/
│   ├── flowers_fewshot/               # Few-shot 8개 클래스 Train/Validation/Test 분할 인덱스
│   └── timeseries/aapl_daily.csv      # AAPL 일봉 주가 CSV (오프라인 재현 보장)
├── src/
│   ├── __init__.py
│   ├── config.py                      # 전역 설정, 시드 고정, 경로/하이퍼파라미터 중앙 관리
│   ├── data_loader.py                 # 트랙 A(Flowers102 Few-shot) & 트랙 B(yfinance AAPL) 수집/분할/누수 방지 전처리
│   ├── track_a_vision.py              # Scratch CNN, ResNet18 Linear Probing, Fine-tuning, 오분류 추출
│   ├── track_b_timeseries.py          # 4대 베이스라인(Naive/SMA/EMA/LinearReg), LSTM, GRU, 평가 지표(MAE/RMSE/MAPE)
│   ├── diagnosis.py                   # 편향/분산 자동 진단 로직, 오차 분석 통계 집계, 베이스라인 대비 개선율 계산
│   ├── visualizer.py                  # 필수 시각화 4종 PNG 생성 (Loss곡선, 예측vs실제, 베이스라인 비교, 오분류 갤러리)
│   └── run_pipeline.py                # 트랙 A & B 전체 실험 통합 실행 CLI 엔트리포인트
├── tests/
│   └── test_pipeline.py               # 네트워크/다운로드 없는 초고속 Mock/합성 데이터 단위 테스트
├── scripts/
│   ├── generate_diagrams_matplotlib.py # 고해상도 아키텍처·이론 도해 PNG 생성 (diagrams/*.png)
│   ├── verify_requirements.py         # 평가자 원클릭 요구사항 검증 및 콘솔/JSON 시각적 리포트 러너
│   └── build_notebooklm_source.py     # src/*.py → NOTEBOOKLM_FULL_SOURCE.txt 자동 빌더
├── diagrams/                          # 아키텍처 및 3개월 차 주니어용 이론 다이어그램 (PNG)
├── outputs/                           # 필수 4종 실험 결과 차트 PNG, 실험 결과 JSON, 오차 분석 CSV
└── study/                             # README.md를 제외한 모든 마크다운 문서 집합
    ├── 코디세이_a6-02.md              # 원본 과제 명세서
    ├── PROJECT_WORKFLOW_PROMPT_TEMPLATE.md
    ├── PLAN.md                        # 본 실행 계획서
    ├── DIAGNOSIS_REPORT.md            # 편향/분산 진단 + 누수 방지 근거 리포트
    ├── ERROR_ANALYSIS.md              # 오분류 30건+ 태깅 표 및 통계·개선 전략
    ├── BASELINE_COMPARISON.md         # 트랙 A & B 베이스라인 vs 딥러닝 정량 비교 리포트
    ├── 스터디.md                      # 과제 전문 100% 수록 + 1:1 요구사항 대조 + 다이어그램 해설
    ├── REPORT.md                      # 종합 엔지니어링 리포트 (아키텍처, 트러블슈팅, 엣지케이스)
    ├── NOTEBOOKLM_GUIDE.md            # NotebookLM 업로드 체크리스트 + 팟캐스트 기획서
    ├── 핵심_코드_스터디.md            # 핵심 코드 8선 + 단어분해/비유 2단 주석 학습서
    └── 3개월차_주니어_완전정복_가이드.md # 4대 원칙 기반 이론·원리·차트 완전해설서
```

---

## 3. 예외 처리 및 엣지 케이스 방어 규격

1. **Windows UTF-8 한글 인코딩 방어**: 모든 파일 I/O에 `encoding="utf-8"` 명시, 콘솔 출력 시 `sys.stdout.reconfigure(encoding="utf-8")` 적용, Matplotlib 한글 폰트(`Malgun Gothic` 등) 자동 탐색 및 `axes.unicode_minus = False` 설정.
2. **시계열 Data Leakage 원천 차단**:
   - `split_timeseries_chronological()` 함수가 비율 합(1.0) 검증 및 시간 인덱스 단조 증가 여부를 Assertion으로 강제.
   - `MinMaxScaler` / `StandardScaler`는 오직 `train_df`에만 `.fit()` 호출.
   - 슬라이딩 윈도우 생성 시 `X[i] = data[i : i + window]`, `y[i] = data[i + window]`로 타깃 시점이 입력 윈도우의 마지막 시점보다 엄격히 미래(`t > t-1`)임을 단위 테스트로 증명.
3. **MAPE 0 나눗셈 방어**: 실제값 `y_true == 0`에 가까운 경우 `eps = 1e-8` 하한 적용.
4. **오프라인/네트워크 장애 방어**: `yfinance` 다운로드 실패 시 이미 저장된 `data/timeseries/aapl_daily.csv` 자동 폴백(fallback) 로드.
5. **재현성(Reproducibility) 보장**: `random`, `numpy`, `torch` 시드(42) 고정.
6. **이미지 경로 깨짐 방어**: 모든 마크다운 이미지 임베딩은 저장소 상대경로(`diagrams/*.png`, `outputs/*.png` 또는 `study/` 내부 `../diagrams/*.png`, `../outputs/*.png`)만 사용.

---

## 4. 단계별 마일스톤

1. **Step 1 (완료)**: 개발 환경 구축(`.venv`), 폴더 구조 생성, `study/PLAN.md` 수립.
2. **Step 2**: `src/` 7개 핵심 모듈 구현 및 실제 데이터(Flowers102 Few-shot, AAPL 6년치) 기반 실험 실행 → 필수 시각화 4종 및 결과 JSON/CSV 생성.
3. **Step 3**: `outputs/misclassified_gallery.png` 실제 이미지 검수(Human/Vision-in-the-loop) 후 30건+ 오차 분석표 작성 및 통계 반영.
4. **Step 4**: 초고속 단위 테스트(`tests/test_pipeline.py`) 작성 및 100% 통과 검증.
5. **Step 5**: 아키텍처 & 이론 다이어그램 생성(`scripts/generate_diagrams_matplotlib.py`) 및 `scripts/verify_requirements.py` 평가자 러너 구축.
6. **Step 6**: `src/*.py` 전 라인 `[1차 기술] + [2차 비유]` 2단 주석 추가 및 `scripts/build_notebooklm_source.py`로 `NOTEBOOKLM_FULL_SOURCE.txt` 생성.
7. **Step 7**: 필수 과제 리포트(`DIAGNOSIS_REPORT.md`, `ERROR_ANALYSIS.md`, `BASELINE_COMPARISON.md`) 및 워크플로우 마스터 문서(`스터디.md`, `REPORT.md`, `NOTEBOOKLM_GUIDE.md`, `핵심_코드_스터디.md`, `3개월차_주니어_완전정복_가이드.md`, `README.md`) 작성.
8. **Step 8**: 전체 단위 테스트, 평가자 검증 러너, 상대경로/용어 통일 최종 감사(Audit).
