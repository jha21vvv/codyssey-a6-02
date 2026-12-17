"""필수 실험 결과 시각화 4종 생성 모듈 (Loss 곡선, 예측 vs 실제, 베이스라인 비교, 오분류 갤러리)."""

# [1차]: 파일 경로(Path), 타입 힌트, 비대화형(Agg) Matplotlib 백엔드, NumPy, PIL Image를 임포트합니다.
# [2차]: 화면 창을 띄우지 않고 고해상도 그림 파일(.png)만 깔끔하게 저장하는 그래픽 화구를 준비합니다.
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# [1차]: 시스템에 설치된 한글 글꼴(Malgun Gothic 등)을 탐색해 rcParams에 적용하고 음수 기호 깨짐을 방지합니다.
# [2차]: 그래프 속 한글 제목이 네모(□□)로 깨지지 않도록 OS에 맞는 한글 폰트를 자동으로 찾아 장착합니다.
def configure_korean_font() -> None:
    """Windows/macOS/Linux 환경에서 깨짐 없이 한글과 음수 기호를 출력하도록 폰트를 설정합니다."""
    candidates = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for font_name in candidates:
        if font_name in available:
            plt.rcParams["font.family"] = font_name
            break
    plt.rcParams["axes.unicode_minus"] = False


# [1차]: 2x2 서브플롯에 트랙 A(4개 모델)와 트랙 B(3개 RNN 모델)의 Train/Validation Loss 곡선을 그려 저장합니다.
# [2차]: 연습(점선)과 모의고사(실선) 오차 곡선을 한눈에 비교해 편향·분산 상태를 진단하는 4분할 차트를 그립니다.
def plot_train_validation_loss_curves(
    track_a_results: List[Dict[str, Any]],
    track_b_results: List[Dict[str, Any]],
    save_path: Path,
) -> Path:
    """필수 시각화 ①: 트랙 A 및 트랙 B의 Train/Validation Loss 곡선 비교 차트를 저장합니다."""
    configure_korean_font()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=150)
    fig.suptitle(
        "Train vs Validation Loss Curves (Bias / Variance Diagnosis)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # [1차]: 좌상단 — 트랙 A의 Scratch CNN과 ResNet18 Linear Probing의 에폭별 Loss 추이를 그립니다.
    # [2차]: 백지 신입생(빨강)과 사전학습 베테랑(파랑)의 공부 효율 차이를 첫 번째 칸에 보여줍니다.
    ax_a1 = axes[0, 0]
    for res, color in zip(track_a_results[:2], ["#d9534f", "#0275d8"]):
        ep = range(1, len(res["history"]["train_loss"]) + 1)
        ax_a1.plot(ep, res["history"]["train_loss"], "--", color=color, alpha=0.8, label=f"{res['experiment_name']} (Train)")
        ax_a1.plot(ep, res["history"]["validation_loss"], "-", color=color, linewidth=2.2, label=f"{res['experiment_name']} (Validation)")
    ax_a1.set_title("트랙 A: Scratch CNN vs Linear Probing Loss")
    ax_a1.set_xlabel("Epoch")
    ax_a1.set_ylabel("Cross-Entropy Loss")
    ax_a1.grid(True, alpha=0.3)
    ax_a1.legend(fontsize=8)

    # [1차]: 우상단 — 트랙 A의 Full Fine-tune 기본형과 개선형(증강+정규화)의 Loss 격차 변화를 그립니다.
    # [2차]: 과적합이 심하던 기본 Fine-tuning(주황)이 증강·정규화 후(초록) 얼마나 안정되었는지 비교합니다.
    ax_a2 = axes[0, 1]
    for res, color in zip(track_a_results[2:], ["#f0ad4e", "#2ca02c"]):
        ep = range(1, len(res["history"]["train_loss"]) + 1)
        ax_a2.plot(ep, res["history"]["train_loss"], "--", color=color, alpha=0.8, label=f"{res['experiment_name']} (Train)")
        ax_a2.plot(ep, res["history"]["validation_loss"], "-", color=color, linewidth=2.2, label=f"{res['experiment_name']} (Validation)")
    ax_a2.set_title("트랙 A: Fine-tuning 기본 vs 개선(증강+정규화) Loss")
    ax_a2.set_xlabel("Epoch")
    ax_a2.set_ylabel("Cross-Entropy Loss")
    ax_a2.grid(True, alpha=0.3)
    ax_a2.legend(fontsize=8)

    # [1차]: 좌하단 — 트랙 B의 Vanilla LSTM(정규화 가격 직접 예측) MSE Loss 곡선을 그립니다.
    # [2차]: 주가를 직접 맞추려던 기본 LSTM의 학습 곡선을 세 번째 칸에 그립니다.
    ax_b1 = axes[1, 0]
    res_b0 = track_b_results[0]
    ep0 = range(1, len(res_b0["history"]["train_loss"]) + 1)
    ax_b1.plot(ep0, res_b0["history"]["train_loss"], "--", color="#d9534f", label=f"{res_b0['experiment_name']} (Train)")
    ax_b1.plot(ep0, res_b0["history"]["validation_loss"], "-", color="#d9534f", linewidth=2.2, label=f"{res_b0['experiment_name']} (Validation)")
    ax_b1.set_title("트랙 B: Vanilla LSTM (Direct Scaled Price) Loss")
    ax_b1.set_xlabel("Epoch")
    ax_b1.set_ylabel("MSE Loss (Scaled)")
    ax_b1.grid(True, alpha=0.3)
    ax_b1.legend(fontsize=8)

    # [1차]: 우하단 — 트랙 B의 Improved LSTM 및 GRU(변화량 Delta 예측 + Early Stopping)의 Loss 곡선을 그립니다.
    # [2차]: 일일 등락폭을 학습하며 조기 종료(Early Stopping)가 작동한 개선 모델들의 곡선을 그립니다.
    ax_b2 = axes[1, 1]
    for res, color in zip(track_b_results[1:], ["#0275d8", "#2ca02c"]):
        ep = range(1, len(res["history"]["train_loss"]) + 1)
        ax_b2.plot(ep, res["history"]["train_loss"], "--", color=color, alpha=0.8, label=f"{res['experiment_name']} (Train)")
        ax_b2.plot(ep, res["history"]["validation_loss"], "-", color=color, linewidth=2.2, label=f"{res['experiment_name']} (Validation)")
    ax_b2.set_title("트랙 B: Improved LSTM & GRU (Delta + Regularization) Loss")
    ax_b2.set_xlabel("Epoch")
    ax_b2.set_ylabel("MSE Loss (Delta USD^2)")
    ax_b2.grid(True, alpha=0.3)
    ax_b2.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


# [1차]: 상단에 전체 Test 구간 예측 vs 실제 곡선, 하단에 최근 60거래일 확대 곡선을 2단으로 저장합니다.
# [2차]: 실제 주가(검정선)를 베이스라인과 딥러닝 모델들이 얼마나 바짝 따라붙는지 전체·확대 뷰로 그려줍니다.
def plot_timeseries_pred_vs_actual(
    dates: List[Any],
    y_true: np.ndarray,
    baseline_preds: Dict[str, np.ndarray],
    dl_preds: Dict[str, np.ndarray],
    save_path: Path,
) -> Path:
    """필수 시각화 ②: 시계열 Test 구간의 실제 주가 vs 베이스라인 vs RNN 예측 곡선을 저장합니다."""
    configure_korean_font()
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), dpi=150)

    ax1 = axes[0]
    ax1.plot(dates, y_true, color="#111111", linewidth=2.2, label="Actual Close (Test)")
    if "SMA (w=20)" in baseline_preds:
        ax1.plot(dates, baseline_preds["SMA (w=20)"], "--", color="#9467bd", alpha=0.85, label="Baseline: SMA (w=20)")
    if "EMA (a=0.1)" in baseline_preds:
        ax1.plot(dates, baseline_preds["EMA (a=0.1)"], ":", color="#8c564b", alpha=0.85, label="Baseline: EMA (a=0.1)")
    for name, pred in dl_preds.items():
        if "Vanilla" in name:
            ax1.plot(dates, pred, "-", color="#d9534f", alpha=0.85, linewidth=1.6, label=name)
        elif "GRU" in name:
            ax1.plot(dates, pred, "-", color="#2ca02c", alpha=0.9, linewidth=1.8, label=name)
    ax1.set_title("트랙 B (AAPL Test 구간): 실제 주가 vs 베이스라인 vs 딥러닝(LSTM/GRU) 예측")
    ax1.set_ylabel("Close Price (USD)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)

    ax2 = axes[1]
    zoom = min(60, len(dates))
    z_dates = dates[-zoom:]
    ax2.plot(z_dates, y_true[-zoom:], color="#111111", linewidth=2.4, label="Actual Close")
    if "Naive Forecast" in baseline_preds:
        ax2.plot(z_dates, baseline_preds["Naive Forecast"][-zoom:], "--", color="#ff7f0e", alpha=0.85, label="Naive Forecast y(t-1)")
    for name, pred in dl_preds.items():
        if "Improved GRU" in name:
            ax2.plot(z_dates, pred[-zoom:], "-", color="#2ca02c", linewidth=2.0, label=name)
        elif "Improved LSTM" in name:
            ax2.plot(z_dates, pred[-zoom:], "-.", color="#0275d8", linewidth=1.8, label=name)
    ax2.set_title(f"최근 {zoom} 거래일 상세 확대 (실제값 추종력 비교)")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Close Price (USD)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)
    fig.autofmt_xdate(rotation=25)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


# [1차]: 좌측에 트랙 A 정확도 세로 막대, 우측에 트랙 B RMSE 가로 막대 비교 차트를 나란히 저장합니다.
# [2차]: 두 트랙에서 베이스라인 대비 딥러닝 개선 모델이 얼마나 압도적인지 막대 길이로 직관 비교합니다.
def plot_baseline_comparison_bars(
    track_a_results: List[Dict[str, Any]],
    baseline_metrics: Dict[str, Dict[str, float]],
    dl_metrics: Dict[str, Dict[str, float]],
    save_path: Path,
) -> Path:
    """필수 시각화 ③: 트랙 A(Test 정확도) 및 트랙 B(Test RMSE/MAE) 베이스라인 비교 막대그래프를 저장합니다."""
    configure_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=150)

    ax1 = axes[0]
    a_names = [r["experiment_name"] for r in track_a_results]
    a_accs = [r["test_acc"] * 100.0 for r in track_a_results]
    a_colors = ["#d9534f", "#0275d8", "#f0ad4e", "#2ca02c"][: len(a_names)]
    bars1 = ax1.bar(range(len(a_names)), a_accs, color=a_colors, edgecolor="#333333", width=0.58)
    ax1.set_xticks(range(len(a_names)))
    ax1.set_xticklabels(a_names, rotation=15, ha="right", fontsize=9)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("트랙 A: 직접 학습(Scratch) vs 전이 학습 전략별 Test 정확도")
    ax1.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars1, a_accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)

    ax2 = axes[1]
    all_b = {}
    all_b.update(baseline_metrics)
    all_b.update(dl_metrics)
    b_names = list(all_b.keys())
    b_rmses = [all_b[n]["rmse"] for n in b_names]
    b_colors = [
        "#2ca02c" if ("Improved" in n) else ("#d9534f" if "Vanilla" in n else "#6c757d")
        for n in b_names
    ]
    bars2 = ax2.barh(range(len(b_names)), b_rmses, color=b_colors, edgecolor="#333333")
    ax2.set_yticks(range(len(b_names)))
    ax2.set_yticklabels(b_names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Test RMSE (USD, 낮을수록 우수)")
    ax2.set_title("트랙 B: 4대 베이스라인 vs RNN(LSTM/GRU) Test RMSE 비교")
    ax2.grid(axis="x", alpha=0.3)
    max_rmse = max(b_rmses) if b_rmses else 1.0
    ax2.set_xlim(0, max_rmse * 1.18)
    for bar, val in zip(bars2, b_rmses):
        ax2.text(val + max_rmse * 0.015, bar.get_y() + bar.get_height() / 2, f"${val:.2f}", va="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


# [1차]: 오분류된 실제 이미지 최대 36장을 6열 격자판으로 배치하고 번호/정답/예측/신뢰도를 표기해 저장합니다.
# [2차]: 사람이 직접 눈으로 보고 오답 원인을 태깅할 수 있도록 틀린 사진 36장을 한 장의 '오답 앨범'으로 엮습니다.
def plot_misclassified_gallery(
    misclassified_samples: List[Dict[str, Any]],
    save_path: Path,
    max_items: int = 36,
    cols: int = 6,
) -> Path:
    """필수 시각화 ④: 오분류된 실제 이미지 30건 이상을 격자 갤러리로 저장합니다."""
    configure_korean_font()
    items = misclassified_samples[:max_items]
    n_items = len(items)
    rows = max(1, int(np.ceil(n_items / cols)))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.1), dpi=130)
    axes_flat = np.array(axes).reshape(-1)
    fig.suptitle(
        f"트랙 A 오분류 이미지 갤러리 (총 {n_items}건 — 번호별 오차 분석표 대조용)",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )

    for idx, ax in enumerate(axes_flat):
        if idx < n_items:
            rec = items[idx]
            with Image.open(rec["image_path"]) as img:
                ax.imshow(img.convert("RGB").resize((160, 160)))
            title = (
                f"#{idx + 1} T:{rec['true_name']}\n"
                f"P:{rec['pred_name']} ({rec['confidence']*100:.0f}%)"
            )
            ax.set_title(title, fontsize=8, color="#b30000", pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)
    return save_path
