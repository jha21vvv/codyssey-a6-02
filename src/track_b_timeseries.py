"""트랙 B: 시계열 4대 베이스라인(Naive, SMA, EMA, Linear Regression) 및 RNN(LSTM/GRU) 예측 모듈."""

# [1차]: 최적 가중치 백업용 deepcopy와 타입 힌트 도구를 임포트합니다.
# [2차]: 최고 성능 순간을 복사해 둘 사진기와 변수 라벨 도구를 불러옵니다.
from copy import deepcopy
from typing import Any, Dict, List, Tuple

import numpy as np
# [1차]: 지연값 기반 선형 회귀 베이스라인을 위한 scikit-learn LinearRegression을 임포트합니다.
# [2차]: 직선 추세로 주가를 예측하는 통계 베이스라인 선수를 불러옵니다.
from sklearn.linear_model import LinearRegression
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import TrackBConfig
from src.diagnosis import compute_improvement_pct, diagnose_bias_variance


# [1차]: 실제값(y_true)과 예측값(y_pred) 배열로 MAE, RMSE, MAPE(%) 3대 회귀 오차 지표를 계산합니다.
# [2차]: 예측이 실제 주가와 평균 몇 달러(MAE), 큰 실수 가중 몇 달러(RMSE), 몇 %(MAPE) 어긋났는지 채점합니다.
def evaluate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """시계열 예측 성능을 MAE, RMSE, MAPE(%) 지표로 계산합니다."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true{yt.shape}와 y_pred{yp.shape}의 크기가 일치하지 않습니다.")

    abs_err = np.abs(yt - yp)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    # [1차]: 실제값이 0에 가까울 때 0 나눗셈(ZeroDivision)이 발생하지 않도록 분모 하한 1e-8을 적용합니다.
    # [2차]: 혹시 가격이 0원인 날이 있어도 계산기가 폭발하지 않도록 아주 작은 안전 바닥(1e-8)을 깔아둡니다.
    mape = float(np.mean(abs_err / np.maximum(np.abs(yt), 1e-8)) * 100.0)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
    }


# [1차]: Naive Forecast — 시점 t의 예측값으로 직전 시점 t-1의 실제값을 그대로 슬라이싱해 반환합니다.
# [2차]: "내일 주가도 어제랑 똑같을 거야"라고 예측하는 가장 단순하지만 금융 시장에선 의외로 강력한 기준선입니다.
def predict_naive(close_series: np.ndarray, start_idx: int) -> np.ndarray:
    """Naive Forecast: 직전 시점 값 y(t-1)을 그대로 예측값으로 사용합니다."""
    return np.asarray(close_series[start_idx - 1 : len(close_series) - 1], dtype=np.float64)


# [1차]: 단순 이동평균(SMA) — 각 시점 t에 대해 직전 window일([t-window : t])의 산술 평균을 계산합니다.
# [2차]: 최근 5일/10일/20일 치 주가를 공평하게 더해 평균 낸 값으로 오늘 가격을 예측합니다.
def predict_sma(close_series: np.ndarray, start_idx: int, window: int) -> np.ndarray:
    """단순 이동평균(SMA): 최근 window일의 평균값으로 시점 t를 예측합니다."""
    if window > start_idx:
        raise ValueError(f"SMA window({window})는 start_idx({start_idx}) 이하이어야 합니다.")
    preds = [float(np.mean(close_series[t - window : t])) for t in range(start_idx, len(close_series))]
    return np.asarray(preds, dtype=np.float64)


# [1차]: 지수 이동평균(EMA) — 재귀식 ema[t] = alpha*y(t-1) + (1-alpha)*ema[t-1]로 최근 값에 높은 가중치를 둡니다.
# [2차]: 옛날 기억은 서서히 흐려지고 어제 가격(alpha 비중)을 더 민감하게 반영하는 '신선도 우선 평균'입니다.
def predict_ema(close_series: np.ndarray, start_idx: int, alpha: float) -> np.ndarray:
    """지수 이동평균(EMA): 최근 값에 가중치 alpha를 부여해 순차 갱신한 값으로 시점 t를 예측합니다."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"EMA alpha는 (0, 1] 범위여야 합니다. 현재: {alpha}")
    ema_vals = np.zeros(len(close_series), dtype=np.float64)
    ema_vals[0] = float(close_series[0])
    for t in range(1, len(close_series)):
        ema_vals[t] = alpha * float(close_series[t - 1]) + (1.0 - alpha) * ema_vals[t - 1]
    return ema_vals[start_idx:]


# [1차]: Train 구간의 직전 n_lags일 가격을 입력 피쳐로 선형 회귀를 학습하고, Test 구간을 누수 없이 예측합니다.
# [2차]: 과거 5일치 가격에 각각 가중치를 곱해 다음 날 가격을 맞추는 직선 공식을 Train에서만 배워 Test에 적용합니다.
def predict_linear_regression_lag(
    train_close: np.ndarray,
    test_close: np.ndarray,
    start_idx: int,
    n_lags: int = 5,
) -> np.ndarray:
    """Train 구간의 지연값(lag feature)만으로 LinearRegression을 학습하고 Test 구간을 예측합니다."""
    if n_lags > start_idx:
        raise ValueError(f"n_lags({n_lags})는 start_idx({start_idx}) 이하이어야 합니다.")

    x_train = np.array([train_close[t - n_lags : t] for t in range(n_lags, len(train_close))])
    y_train = np.array([train_close[t] for t in range(n_lags, len(train_close))])

    reg = LinearRegression()
    reg.fit(x_train, y_train)

    x_test = np.array([test_close[t - n_lags : t] for t in range(start_idx, len(test_close))])
    return np.asarray(reg.predict(x_test), dtype=np.float64)


# [1차]: 딥러닝 모델 학습 전 4대 베이스라인(총 8개 설정)을 동일한 Test 구간에서 선행 평가합니다.
# [2차]: 딥러닝 선수가 출전하기 전에 먼저 통계 베이스라인 8명의 기준 기록을 같은 운동장(Test)에서 측정합니다.
def run_all_baselines(
    train_close: np.ndarray,
    test_close: np.ndarray,
    config: TrackBConfig,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    """딥러닝 학습 전에 4대 베이스라인 모델(Naive, SMA, EMA, Linear Regression)을 먼저 평가합니다."""
    start_idx = config.window_size
    y_true = test_close[start_idx:]

    predictions: Dict[str, np.ndarray] = {}
    metrics: Dict[str, Dict[str, float]] = {}

    predictions["Naive Forecast"] = predict_naive(test_close, start_idx)
    for w in config.sma_windows:
        predictions[f"SMA (w={w})"] = predict_sma(test_close, start_idx, window=w)
    for a in config.ema_alphas:
        predictions[f"EMA (a={a})"] = predict_ema(test_close, start_idx, alpha=a)
    predictions[f"Linear Regression (lag={config.lr_lags})"] = predict_linear_regression_lag(
        train_close,
        test_close,
        start_idx=start_idx,
        n_lags=config.lr_lags,
    )

    for name, pred in predictions.items():
        metrics[name] = evaluate_regression_metrics(y_true, pred)

    return metrics, predictions


# [1차]: 시퀀스 입력 (batch, seq_len, input_size)을 받아 마지막 타임스텝 은닉 상태로 스칼라 예측값을 출력하는 RNN입니다.
# [2차]: 20일치 주가 흐름을 하루씩 읽어 기억 수첩에 요약한 뒤, 마지막 날 수첩 내용을 보고 내일 값을 예측하는 모델입니다.
class RNNForecaster(nn.Module):
    """시계열 예측용 LSTM 또는 GRU 회귀 모델."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        rnn_type: str = "LSTM",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.rnn_type = rnn_type.upper()
        # [1차]: PyTorch RNN은 num_layers > 1일 때만 내부 dropout을 허용하므로 조건부로 설정합니다.
        # [2차]: 2층 이상 쌓았을 때만 층 사이에 드롭아웃(휴식 장치)을 끼워 넣어 과적합을 줄입니다.
        rnn_dropout = dropout if num_layers > 1 else 0.0
        if self.rnn_type == "LSTM":
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        elif self.rnn_type == "GRU":
            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        else:
            raise ValueError(f"지원하지 않는 RNN 유형입니다: {rnn_type}")

        # [1차]: 최종 은닉 벡터(hidden_size)에 Dropout과 선형 회귀층을 적용해 단일 스칼라 예측값을 산출합니다.
        # [2차]: 기억 수첩의 64개 요약 숫자를 하나로 합쳐 최종 예측 금액(또는 등락폭)을 계산합니다.
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [1차]: RNN 전체 시퀀스 출력 중 마지막 시점(-1)의 은닉 상태만 슬라이싱해 회귀 헤드에 전달합니다.
        # [2차]: 20일치를 다 읽고 난 '20일째 최종 요약본'만 꺼내어 내일 예측값을 산출합니다.
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


# [1차]: MinMaxScaler로 0~1 정규화된 0번 컬럼(Close) 예측값을 원래 USD 가격 스케일로 역변환합니다.
# [2차]: 0~1 눈금으로 줄여둔 모델의 예측 숫자를 다시 실제 달러($) 가격표로 되돌려놓습니다.
def inverse_close_from_scaled(scaled_values: np.ndarray, scaler: Any) -> np.ndarray:
    """MinMaxScaler로 정규화된 첫 번째 열(Close)을 원 스케일(USD)로 역변환합니다."""
    n_features = scaler.n_features_in_
    dummy = np.zeros((len(scaled_values), n_features), dtype=np.float64)
    dummy[:, 0] = scaled_values
    return scaler.inverse_transform(dummy)[:, 0]


# [1차]: 단일 RNN 실험을 시간순 DataLoader(shuffle=False)로 학습하고, Early Stopping 및 원 스케일 Test 평가를 수행합니다.
# [2차]: 과거 순서 그대로 차트를 공부하며, 모의고사 오차가 더 이상 안 줄면 일찍 멈춘 뒤 실제 달러 기준으로 채점합니다.
def train_rnn_experiment(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test_raw_close: np.ndarray,
    prev_test_close: np.ndarray,
    scaler: Any,
    rnn_type: str,
    target_mode: str,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    early_stopping_patience: int,
    device: torch.device,
    experiment_name: str,
) -> Dict[str, Any]:
    """단일 RNN(LSTM/GRU) 실험을 학습하고 원 스케일 Test 지표와 편향/분산 진단을 반환합니다."""
    model = RNNForecaster(
        input_size=x_train.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
    ).to(device)

    # [1차]: 시계열 인과성 보존을 위해 shuffle=False로 고정한 배치 로더를 생성합니다.
    # [2차]: 날짜 순서를 절대 섞지 않고 과거부터 차례대로 묶어 학습시킵니다.
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=False,
    )
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    x_test_t = torch.from_numpy(x_test).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    history: Dict[str, List[float]] = {"train_loss": [], "validation_loss": []}
    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    no_improve = 0

    for _ in range(epochs):
        model.train()
        running = 0.0
        n_samples = 0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            # [1차]: RNN 학습 시 기울기 폭발(Exploding Gradient)을 막기 위해 L2 노름을 1.0으로 클리핑합니다.
            # [2차]: 역전파 충격이 너무 커져 가중치가 망가지지 않도록 속도 제한장치(최대 1.0)를 걸어둡니다.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += float(loss.item()) * len(bx)
            n_samples += len(bx)

        train_loss = running / max(n_samples, 1)
        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(x_val_t), y_val_t).item())

        history["train_loss"].append(round(train_loss, 6))
        history["validation_loss"].append(round(val_loss, 6))

        # [1차]: Validation Loss 개선 시 스냅샷을 저장하고, patience 연속 미개선 시 Early Stopping으로 중단합니다.
        # [2차]: 모의고사 점수가 계속 제자리걸음이면 과적합이 심해지기 전에 공부를 조기 종료합니다.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if early_stopping_patience > 0 and no_improve >= early_stopping_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        raw_preds = model(x_test_t).cpu().numpy().astype(np.float64)

    # [1차]: direct 모드는 스케일 역변환, delta 모드는 전일 실제 종가 + 예측 변화량으로 원 달러 가격을 복원합니다.
    # [2차]: '직접 가격'은 눈금을 달러로 되돌리고, '변화량'은 어제 주가에 예측 등락폭을 더해 최종 달러 가격을 만듭니다.
    if target_mode == "direct":
        y_pred_usd = inverse_close_from_scaled(raw_preds, scaler)
    else:
        y_pred_usd = prev_test_close + raw_preds

    test_metrics = evaluate_regression_metrics(y_test_raw_close, y_pred_usd)
    high_thresh = 0.05 if target_mode == "direct" else 25.0
    diagnosis = diagnose_bias_variance(
        history["train_loss"],
        history["validation_loss"],
        high_loss_threshold=high_thresh,
        gap_ratio_threshold=0.5,
    )

    return {
        "experiment_name": experiment_name,
        "rnn_type": rnn_type,
        "target_mode": target_mode,
        "epochs_ran": len(history["train_loss"]),
        "history": history,
        "best_validation_loss": round(best_val_loss, 6),
        "test_metrics": test_metrics,
        "predictions": y_pred_usd,
        "diagnosis": diagnosis,
    }


# [1차]: RMSE 기준 최우수 딥러닝 모델을 선정해 모든 베이스라인 대비 MAE/RMSE/MAPE 개선율(%) 표를 생성합니다.
# [2차]: 우리 팀 최고 에이스 딥러닝 선수가 각 베이스라인 선수보다 오차를 몇 %나 줄였는지 성적 비교표를 만듭니다.
def build_baseline_comparison_summary(
    baseline_metrics: Dict[str, Dict[str, float]],
    dl_metrics: Dict[str, Dict[str, float]],
) -> List[Dict[str, Any]]:
    """최우수 딥러닝 모델이 각 베이스라인 대비 몇 % 우수한지 MAE/RMSE/MAPE 개선율을 집계합니다."""
    best_dl_name = min(dl_metrics.keys(), key=lambda k: dl_metrics[k]["rmse"])
    best_dl = dl_metrics[best_dl_name]

    rows: List[Dict[str, Any]] = []
    for base_name, base_m in baseline_metrics.items():
        rows.append(
            {
                "baseline_model": base_name,
                "best_dl_model": best_dl_name,
                "baseline_mae": base_m["mae"],
                "dl_mae": best_dl["mae"],
                "mae_improvement_pct": compute_improvement_pct(base_m["mae"], best_dl["mae"]),
                "baseline_rmse": base_m["rmse"],
                "dl_rmse": best_dl["rmse"],
                "rmse_improvement_pct": compute_improvement_pct(base_m["rmse"], best_dl["rmse"]),
                "baseline_mape": base_m["mape"],
                "dl_mape": best_dl["mape"],
                "mape_improvement_pct": compute_improvement_pct(base_m["mape"], best_dl["mape"]),
            }
        )
    return rows
