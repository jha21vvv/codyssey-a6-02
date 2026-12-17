# 🛠️ 종합 엔지니어링 리포트 (`REPORT.md`)

> **프로젝트**: 코디세이 A6-02 — AI 모델 성능 진단 및 개선 파이프라인 (Few-shot 이미지 전이 학습 & 시계열 예측)  
> **작성 범위**: 아키텍처 의사결정, 트러블슈팅 및 엣지 케이스 방어, 단위 테스트 벤치마크, 재현성 검증 결과

---

## 1. 핵심 아키텍처 및 기술적 의사결정

### 1-1. 단일 책임 원칙(SRP) 기반 7개 모듈 분리
| 모듈 | 단일 책임 | 핵심 설계 포인트 |
| :--- | :--- | :--- |
| `src/config.py` | 설정 · 경로 · 시드 중앙 관리 | `dataclass` 기반 하이퍼파라미터 불변성 및 `set_global_seed(42)` 재현성 보장 |
| `src/data_loader.py` | 트랙 A/B 데이터 수집 · 누수 방지 전처리 | Few-shot `< 50` 강제 검증, 7:1:2 시간순 분할, `Train-Only Scaler.fit()`, 인과 피쳐 생성 |
| `src/track_a_vision.py` | 4종 비전 모델 학습 및 오분류 수집 | `ScratchCNN`, `ResNet18` 동결 모드 3종, 차등 학습률 `AdamW`, 최저 Validation 가중치 복원 |
| `src/track_b_timeseries.py` | 4대 베이스라인 선행 평가 및 LSTM/GRU 학습 | `Naive / SMA / EMA / LinearReg` + `RNNForecaster(LSTM/GRU)`, Gradient Clipping, Early Stopping |
| `src/diagnosis.py` | 편향/분산 자동 진단 및 정량 통계 | `diagnose_bias_variance()`, 개선율(%) 계산, 오차 태그 빈도 집계 |
| `src/visualizer.py` | 필수 결과 시각화 4종 PNG 생성 | `Agg` 헤드리스 백엔드, OS별 한글 폰트 자동 탐색, 150 DPI 고해상도 출력 |
| `src/run_pipeline.py` | 통합 CLI 실행 및 JSON 직렬화 | 트랙 A → 트랙 B → 시각화 4종 → `outputs/experiment_results.json` 일괄 생성 |

### 1-2. 핵심 알고리즘 선정 이유
1. **ResNet18 (트랙 A)**: 잔차 연결(Residual Skip Connection)로 기울기 소실 없이 깊은 특징을 추출하면서도 CPU 환경에서 추론·학습 속도가 빠르고, Few-shot(클래스당 30장)에서 파라미터 과잉(ResNet50 등)으로 인한 극심한 과적합을 줄일 수 있어 선정했습니다.
2. **Delta(변화량) 예측 + LSTM/GRU (트랙 B)**: 주가 원 시계열은 추세가 존재하는 비정상(Non-stationary) 시계열이므로 `MinMaxScaler` 기준 Train 최댓값을 넘어서는 Test 신고가 구간에서 Direct 예측이 실패합니다. 일일 변화량($\Delta y_t = y_t - y_{t-1}$)은 평균이 0 부근인 정상(Stationary) 분포에 가까워 Test RMSE를 **\$12.29 → \$4.14(-66.34%)**로 극적으로 개선했습니다.
3. **일반 RNN 대비 LSTM(및 GRU) 선정 이유 (긴 시퀀스 기억 & 게이트 구조)**:
   - **일반 RNN(Vanilla RNN)**은 게이트 없이 단일 은닉 상태($h_t$)를 매 스텝 덮어쓰기 때문에 시퀀스가 길어질수록 역전파(BPTT) 중 **기울기 소실(Vanishing Gradient)**이 발생해 장기 의존성(Long-Term Dependency)을 학습하지 못합니다.
   - **LSTM**은 단기 기억($h_t$)과 분리된 장기 기억 통로인 **셀 상태($C_t$)**와 **3개의 기억 게이트(망각 $f_t$ · 입력 $i_t$ · 출력 $o_t$)**를 통해 20거래일 윈도우 내의 노이즈는 버리고 핵심 추세·변동성만 선택적으로 보존합니다.
   - **GRU**는 셀 상태를 통합하고 **2개 게이트(리셋·업데이트)**로 경량화해 LSTM과 사실상 동등한 성능(RMSE \$4.1373 vs \$4.1359)을 더 적은 파라미터로 달성했습니다.

---

## 2. 발견된 엣지 케이스 및 트러블슈팅 해결 내역

실제 구현·실행·시각화 검수 과정에서 다음 6가지 실전 엣지 케이스를 발견하고 코드 레벨에서 완전히 방어했습니다.

| No | 발견된 문제 / 엣지 케이스 | 원인 분석 | 코드 레벨 해결 내역 |
| :---: | :--- | :--- | :--- |
| **1** | **Windows 한글 사용자 경로 `yfinance` SSL 오류 (`curl 77`)** | `yfinance` 내부 `curl_cffi`/`libcurl`이 한글이 포함된 `.venv\...\certifi\cacert.pem` 경로를 읽지 못함 | `src/data_loader.py`에 `_ensure_ascii_ca_bundle()` 구현 — 비ASCII 경로 감지 시 ASCII 전용 CA 인증서로 `CURL_CA_BUNDLE` / `SSL_CERT_FILE` 자동 보정 + 로컬 CSV 캐시 폴백 |
| **2** | **시계열 확대 차트 X축 찌그러짐** | `plt.subplots(2, 1, sharex=True)` 설정 시 상단(14개월) X축이 하단(최근 60거래일)에 공유되어 하단 그래프가 오른쪽 구석에 쏠림 | `src/visualizer.py`에서 `sharex` 제거 후 하단 확대 패널이 가로 전체 폭을 자연스럽게 채우도록 수정 및 재생성 |
| **3** | **고성능 모델의 편향/분산 오진 방어** | `Improved Fine-tune`의 `Train Loss=0.018`, `Val Loss=0.105`처럼 둘 다 매우 낮아도 비율(`gap/train`)만 보면 `High Variance`로 오진 가능 | `diagnose_bias_variance()`에 `min_abs_gap` 임계치(트랙 A `0.12`)를 도입해 실질적 과적합과 정상 수렴을 정확히 구분 |
| **4** | **Windows 콘솔 한글 인코딩(`cp949`) 깨짐** | Windows PowerShell 기본 인코딩에서 UTF-8 한글/특수문자 출력 시 예외 발생 가능 | 모든 실행 진입점에 `sys.stdout.reconfigure(encoding="utf-8")` 및 파일 I/O `encoding="utf-8"` 강제 |
| **5** | **MAPE 0 나눗셈(ZeroDivision) 위험** | `y_true`에 0이 포함될 경우 MAPE가 `inf` 또는 `nan`으로 발산 | `evaluate_regression_metrics()`에서 `np.maximum(np.abs(yt), 1e-8)` 분모 하한 적용 및 단위 테스트 검증 |
| **6** | **마크다운 이미지 절대경로 깨짐 방어** | 로컬 절대경로(`file:///...`) 사용 시 GitHub 웹 UI에서 이미지가 엑스박스로 깨짐 | 모든 문서를 저장소 상대경로(`diagrams/*.png`, `outputs/*.png`, `study/` 내부 `../diagrams/*.png`)로 강제하고 `verify_requirements.py`가 자동 감사 |

---

## 3. 단위 테스트 자동화 및 벤치마크 결과

외부 네트워크나 대용량 데이터 다운로드 없이 합성 데이터와 로컬 임시 파일로 핵심 무결성(누수 방지, Few-shot 제약, 베이스라인 수식, 동결 모드, 진단 로직)을 검증하는 **12개 단위 테스트**를 구축했습니다.

- **테스트 스위트**: `tests/test_pipeline.py`
- **실행 명령어**: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- **결과**: **12 / 12 PASS (통과율 100%, 소요 시간 ~1.6초)**

| 검증 영역 | 테스트 메서드 | 검증 내용 |
| :--- | :--- | :--- |
| Few-shot 제약 | `test_fewshot_limit_enforced` | `train_per_class >= 50` 입력 시 `ValueError` 발생 확인 |
| 시계열 누수 방지 | `test_chronological_split_order_and_ratios` | 7:1:2 비율, 날짜 단조 증가, 셔플 데이터 차단 확인 |
| Scaler 누수 방지 | `test_leak_free_scaler_fits_train_only` | Train 최댓값=1.0, Test 신고가 > 1.0 확인(Train-Only Fit 증명) |
| 윈도우 누수 방지 | `test_sliding_window_no_lookahead` | 입력 `[t-W..t-1]`, 타깃 `t` 분리(direct/delta 양 모드) |
| 인과 피쳐 무결성 | `test_causal_features_no_future_leak` | 미래 행 변조 시 과거 행 피쳐 0% 변동 확인 |
| 오프라인 폴백 | `test_offline_csv_fallback_no_network` | 로컬 CSV 존재 시 네트워크 없이 즉시 로드 확인 |
| 베이스라인·지표 | `test_baselines_exact_formulas`, `test_regression_metrics_and_zero_guard` | Naive/SMA/EMA/LinearReg 수식 정확성 및 MAPE 0 나눗셈 방어 |
| 모델·진단 로직 | `test_vision_transfer_modes_freezing`, `test_rnn_forecaster_forward_shapes`, `test_diagnosis_and_error_tags` | ResNet18 동결 파라미터 수, LSTM/GRU 출력 형상, 편향/분산·태그 집계 |

---

## 4. 평가자 원클릭 검증 러너 (`scripts/verify_requirements.py`)

평가자는 아래 명령어로 필수 산출물 29개 파일, 루트 문서 배치 규칙, 마크다운 상대경로 무결성, 정량 기준(Few-shot `< 50`, 시계열 `>= 3년`, 오차 분석 `>= 30건`), 그리고 단위 테스트 12건을 한 번에 검증할 수 있습니다.

```powershell
# 콘솔 테이블 리포트 출력
.\.venv\Scripts\python.exe scripts/verify_requirements.py

# JSON 포맷 출력
.\.venv\Scripts\python.exe scripts/verify_requirements.py --json
```
