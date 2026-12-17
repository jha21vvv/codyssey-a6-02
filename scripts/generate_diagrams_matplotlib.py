"""아키텍처 및 3개월 차 주니어 이론 이해용 고해상도 Matplotlib 다이어그램 생성 스크립트."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAGRAM_DIR = PROJECT_ROOT / "diagrams"


def configure_font() -> None:
    """한글 폰트 및 음수 기호 설정."""
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"):
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def draw_box(ax, x, y, w, h, text, fc="#eaf2f8", ec="#2e86c1", fontsize=9.5, bold=False):
    """둥근 모서리 박스와 중앙 텍스트를 그립니다."""
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#1b2631",
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#34495e"):
    """두 지점 사이에 화살표를 그립니다."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=color, lw=2.0),
    )


def create_01_overall_pipeline() -> Path:
    """다이어그램 1: 2-트랙 전체 아키텍처 및 4단계 성능 개선 사이클."""
    fig, ax = plt.subplots(figsize=(14, 7.5), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "전체 프로젝트 아키텍처 & 4단계 성능 개선 사이클", ha="center", fontsize=15, fontweight="bold")

    # 공통 4단계 사이클 (상단)
    steps = [
        ("1단계: 베이스라인 설정\n(Scratch CNN / 4대 통계모델)", "#fdebd0", "#d35400"),
        ("2단계: 딥러닝 모델 적용\n(ResNet18 / LSTM·GRU)", "#d6eaf8", "#2471a3"),
        ("3단계: 편향·분산 진단\n& 오차 분석 (30건+)", "#fadbd8", "#c0392b"),
        ("4단계: 개선 적용\n& 성과 정량화 (%)", "#d4efdf", "#1e8449"),
    ]
    xs = [0.04, 0.28, 0.52, 0.76]
    for i, (label, fc, ec) in enumerate(steps):
        draw_box(ax, xs[i], 0.74, 0.20, 0.14, label, fc=fc, ec=ec, fontsize=9, bold=True)
        if i < 3:
            draw_arrow(ax, xs[i] + 0.20, 0.81, xs[i + 1], 0.81)

    # 트랙 A 흐름 (중간)
    ax.text(0.04, 0.65, "트랙 A: Few-shot 이미지 전이 학습 (Oxford Flowers 102, 8클래스 x 30장)", fontsize=11, fontweight="bold", color="#1f618d")
    a_boxes = [
        ("Flowers102\nFew-shot 분할\n(30 / 20 / 60)", 0.04),
        ("Scratch CNN\nvs Linear Probing\nvs Full Fine-tune", 0.28),
        ("Loss 격차 진단\n+ 오분류 갤러리\n30건+ 육안 태깅", 0.52),
        ("Improved Fine-tune\n(부분해제+증강+정규화)\n정확도 개선 검증", 0.76),
    ]
    for i, (txt, bx) in enumerate(a_boxes):
        draw_box(ax, bx, 0.45, 0.20, 0.16, txt, fc="#ebf5fb", ec="#2980b9", fontsize=8.8)
        if i < 3:
            draw_arrow(ax, bx + 0.20, 0.53, a_boxes[i + 1][1], 0.53)

    # 트랙 B 흐름 (하단)
    ax.text(0.04, 0.35, "트랙 B: 시계열 주가 예측 (yfinance AAPL 6년 일봉, 7:1:2 시간순 분할)", fontsize=11, fontweight="bold", color="#196f3d")
    b_boxes = [
        ("AAPL 수집/캐싱\n+ 인과 피쳐 생성\n+ Train-Only Fit", 0.04),
        ("4대 베이스라인 선행\n(Naive/SMA/EMA/LR)\n동일 Test 평가", 0.28),
        ("Vanilla LSTM 진단\n(스케일 이탈·과적합)\nvs Delta 전략 도출", 0.52),
        ("Improved LSTM/GRU\n(Delta+Dropout+ES)\nMAE/RMSE/MAPE 비교", 0.76),
    ]
    for i, (txt, bx) in enumerate(b_boxes):
        draw_box(ax, bx, 0.14, 0.20, 0.16, txt, fc="#eafaf1", ec="#27ae60", fontsize=8.8)
        if i < 3:
            draw_arrow(ax, bx + 0.20, 0.22, b_boxes[i + 1][1], 0.22)

    out = DIAGRAM_DIR / "01_overall_pipeline.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_02_transfer_learning_freezing() -> Path:
    """다이어그램 2: ResNet18 전이 학습 Layer Freezing 전략 4종 비교."""
    fig, ax = plt.subplots(figsize=(14, 7), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "트랙 A: Layer Freezing (동결) 전략 4종 비교", ha="center", fontsize=15, fontweight="bold")
    ax.text(0.5, 0.89, "파랑(동결 Freeze: 가중치 고정)  |  주황(학습 Train: 작은 lr)  |  초록(분류기 Head: 큰 lr)", ha="center", fontsize=10, color="#555555")

    rows = [
        ("1. Scratch CNN\n(사전학습 없음)", [("Conv Block 1\n(처음 학습)", "#f5b7b1"), ("Conv Block 2\n(처음 학습)", "#f5b7b1"), ("Conv Block 3\n(처음 학습)", "#f5b7b1"), ("FC Classifier\n(처음 학습)", "#f5b7b1")]),
        ("2. Linear Probing\n(백본 전체 동결)", [("Conv1~Layer1\n[동결 Freeze]", "#aed6f1"), ("Layer2\n[동결 Freeze]", "#aed6f1"), ("Layer3~Layer4\n[동결 Freeze]", "#aed6f1"), ("FC (8클래스)\n[학습 lr=1e-3]", "#abebc6")]),
        ("3. Full Fine-tuning\n(전체 해제·증강X)", [("Conv1~Layer1\n[전체 학습]", "#fad7a0"), ("Layer2\n[전체 학습]", "#fad7a0"), ("Layer3~Layer4\n[전체 학습]", "#fad7a0"), ("FC (8클래스)\n[전체 학습]", "#fad7a0")]),
        ("4. Improved Fine-tune\n(부분 해제+증강+Dropout)", [("Conv1~Layer1\n[동결: 선/모서리]", "#aed6f1"), ("Layer2\n[동결: 질감/패턴]", "#aed6f1"), ("Layer3~Layer4\n[미세조정 1e-4]", "#f8c471"), ("Dropout+FC\n[학습 lr=1e-3]", "#82e0aa")]),
    ]

    ys = [0.70, 0.50, 0.30, 0.10]
    for row_idx, (title, blocks) in enumerate(rows):
        y = ys[row_idx]
        draw_box(ax, 0.03, y, 0.21, 0.14, title, fc="#f4f6f7", ec="#566573", fontsize=9.2, bold=True)
        bxs = [0.27, 0.45, 0.63, 0.81]
        for j, (btxt, bcol) in enumerate(blocks):
            draw_box(ax, bxs[j], y, 0.15, 0.14, btxt, fc=bcol, ec="#2c3e50", fontsize=8.5)
            if j < 3:
                draw_arrow(ax, bxs[j] + 0.15, y + 0.07, bxs[j + 1], y + 0.07)

    out = DIAGRAM_DIR / "02_transfer_learning_freezing.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_03_bias_variance_diagnosis() -> Path:
    """다이어그램 3: 편향(High Bias) vs 분산(High Variance) vs 균형(Good Fit) 원리 도해."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    epochs = np.arange(1, 16)

    # 1. High Bias
    tr1 = 1.9 * np.exp(-0.08 * epochs) + 1.05
    va1 = 1.95 * np.exp(-0.075 * epochs) + 1.15
    axes[0].plot(epochs, tr1, "--o", markersize=4, color="#2980b9", label="Train Loss")
    axes[0].plot(epochs, va1, "-s", markersize=4, color="#c0392b", label="Validation Loss")
    axes[0].set_title("High Bias (과소적합 / Underfitting)", fontweight="bold", color="#c0392b")
    axes[0].text(2.5, 2.35, "둘 다 높고 비슷함\n-> 모델이 너무 단순!\n해결: 사전학습/복잡도↑", fontsize=8.5, bbox=dict(fc="#fdebd0", ec="#e67e22"))

    # 2. High Variance
    tr2 = 1.5 * np.exp(-0.35 * epochs) + 0.04
    va2 = 1.4 * np.exp(-0.22 * epochs) + 0.45 + 0.03 * np.maximum(epochs - 5, 0)
    axes[1].plot(epochs, tr2, "--o", markersize=4, color="#2980b9", label="Train Loss")
    axes[1].plot(epochs, va2, "-s", markersize=4, color="#c0392b", label="Validation Loss")
    axes[1].fill_between(epochs, tr2, va2, color="#f5b7b1", alpha=0.35, label="Large Gap (과적합)")
    axes[1].set_title("High Variance (과적합 / Overfitting)", fontweight="bold", color="#d35400")
    axes[1].text(4.5, 1.35, "Train↓ Validation↑ (큰 격차)\n-> 기출문제만 통째 암기!\n해결: 증강/Dropout/부분동결", fontsize=8.5, bbox=dict(fc="#fadbd8", ec="#c0392b"))

    # 3. Good Fit
    tr3 = 1.5 * np.exp(-0.25 * epochs) + 0.18
    va3 = 1.55 * np.exp(-0.23 * epochs) + 0.24
    axes[2].plot(epochs, tr3, "--o", markersize=4, color="#2980b9", label="Train Loss")
    axes[2].plot(epochs, va3, "-s", markersize=4, color="#27ae60", label="Validation Loss")
    axes[2].set_title("Balanced (적정 적합 / Good Fit)", fontweight="bold", color="#1e8449")
    axes[2].text(4.5, 1.35, "둘 다 낮고 격차가 작음\n-> 실전(Test)에서도 고성능!\n(Improved Fine-tune 목표)", fontsize=8.5, bbox=dict(fc="#d4efdf", ec="#27ae60"))

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (낮을수록 좋음)")
        ax.set_ylim(0, 2.8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("편향(Bias) vs 분산(Variance) 진단 원리 가이드", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = DIAGRAM_DIR / "03_bias_variance_diagnosis.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def create_04_timeseries_leakage_prevention() -> Path:
    """다이어그램 4: 시계열 Data Leakage 방지 4대 체크포인트 도해."""
    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "트랙 B: 시계열 Data Leakage (데이터 누수) 방지 4대 원칙", ha="center", fontsize=15, fontweight="bold")

    # 1. 시간순 분할 바
    ax.text(0.05, 0.83, "① 시간순 분할 (Shuffle 절대 금지, 과거 -> 미래 순서 유지)", fontsize=10.5, fontweight="bold")
    draw_box(ax, 0.05, 0.70, 0.63, 0.10, "Train (70%): 모델 학습 & Scaler.fit() 전용 구간", fc="#d4efdf", ec="#1e8449", fontsize=9.5, bold=True)
    draw_box(ax, 0.68, 0.70, 0.09, 0.10, "Val\n(10%)", fc="#fcf3cf", ec="#b7950b", fontsize=9, bold=True)
    draw_box(ax, 0.77, 0.70, 0.18, 0.10, "Test (20%): 최종 평가", fc="#fadbd8", ec="#c0392b", fontsize=9.5, bold=True)

    # 2. Scaler Fit 제한
    ax.text(0.05, 0.59, "② 전처리 Fit 구간 제한 (미래의 최댓값/평균을 미리 훔쳐보지 않기)", fontsize=10.5, fontweight="bold")
    draw_box(ax, 0.05, 0.45, 0.40, 0.11, "Train 데이터만 사용\n-> scaler.fit_transform(Train)\n(최솟값/최댓값 통계 산출)", fc="#d6eaf8", ec="#2471a3", fontsize=9)
    draw_box(ax, 0.52, 0.45, 0.43, 0.11, "Validation & Test 데이터\n-> scaler.transform(Val / Test) 만 호출!\n(절대 fit() 금지 -> 통계 유입 차단)", fc="#fdebd0", ec="#ca6f1e", fontsize=9)
    draw_arrow(ax, 0.45, 0.505, 0.52, 0.505)

    # 3 & 4. 슬라이딩 윈도우 & 인과 피쳐
    ax.text(0.05, 0.34, "③ 슬라이딩 윈도우 Look-ahead 차단 & ④ 인과적(Causal) 피쳐 생성", fontsize=10.5, fontweight="bold")
    draw_box(ax, 0.05, 0.12, 0.55, 0.18, "입력 윈도우 X = [ t-20, t-19, ..., t-2, t-1 ]\n(오직 어제까지의 Close, Return_1d, MA_5, MA_20, Volatility_10)\n※ 미래 시점(t, t+1...) 정보 0% 포함", fc="#ebf5fb", ec="#1f618d", fontsize=9.2)
    draw_box(ax, 0.68, 0.12, 0.27, 0.18, "예측 타깃 y = 시점 t\n(오늘의 종가 또는 변화량 Δy)\n정답은 오직 미래 1스텝!", fc="#e8daef", ec="#7d3c98", fontsize=9.2, bold=True)
    draw_arrow(ax, 0.60, 0.21, 0.68, 0.21)

    out = DIAGRAM_DIR / "04_timeseries_leakage_prevention.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_05_cnn_vs_rnn_intuition() -> Path:
    """다이어그램 5: 3개월 차 주니어용 CNN vs RNN(LSTM/GRU) 구조적 차이 도해."""
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "CNN (이미지 공간 패턴) vs RNN/LSTM/GRU (시계열 시간 순서) 핵심 차이", ha="center", fontsize=14.5, fontweight="bold")

    # 좌측: CNN
    draw_box(ax, 0.03, 0.08, 0.44, 0.80, "", fc="#f4f9fd", ec="#2980b9")
    ax.text(0.25, 0.83, "CNN (트랙 A: 꽃 이미지 분류)", ha="center", fontsize=12, fontweight="bold", color="#1f618d")
    draw_box(ax, 0.07, 0.64, 0.36, 0.13, "입력: 2D 픽셀 격자 (160 x 160 x RGB)\n'위·아래·좌·우 이웃 픽셀'이 중요", fc="#d6eaf8", ec="#2980b9", fontsize=9)
    draw_box(ax, 0.07, 0.44, 0.36, 0.14, "핵심 무기: 3x3 합성곱 돋보기(Filter)\n하위층(선/색) -> 중위층(꽃잎) -> 상위층(품종)", fc="#aed6f1", ec="#1f618d", fontsize=9)
    draw_box(ax, 0.07, 0.24, 0.36, 0.14, "특징: 위치가 조금 바뀌어도 같은 꽃 인식\n(Translation Invariance)\n사전학습(ImageNet) 재활용 효과 극대화", fc="#ebf5fb", ec="#2980b9", fontsize=8.8)
    draw_arrow(ax, 0.25, 0.64, 0.25, 0.58)
    draw_arrow(ax, 0.25, 0.44, 0.25, 0.38)
    ax.text(0.25, 0.14, "비유: 돋보기로 사진 구석구석을 훑어\n'모양과 색깔 도장'을 찍어 판별하는 감정사", ha="center", fontsize=9, fontweight="bold", color="#1b4f72")

    # 우측: RNN / LSTM / GRU
    draw_box(ax, 0.53, 0.08, 0.44, 0.80, "", fc="#f4fdf7", ec="#27ae60")
    ax.text(0.75, 0.83, "RNN / LSTM / GRU (트랙 B: 주가 예측)", ha="center", fontsize=12, fontweight="bold", color="#196f3d")
    draw_box(ax, 0.57, 0.64, 0.36, 0.13, "입력: 1D 시간 시퀀스 (20일 x 6개 지표)\n'어제 -> 오늘 -> 내일'의 순서가 생명", fc="#d4efdf", ec="#27ae60", fontsize=9)
    draw_box(ax, 0.57, 0.44, 0.36, 0.14, "핵심 무기: 게이트(Gate) 달린 기억 수첩\nLSTM(장기+단기 기억) / GRU(경량 게이트)", fc="#a9dfbf", ec="#196f3d", fontsize=9)
    draw_box(ax, 0.57, 0.24, 0.36, 0.14, "특징: 순서를 섞으면(Shuffle) 의미 파괴!\n최근 추세와 변동성 흐름을 누적 요약해\n다음 시점(t)의 변화량을 예측", fc="#eafaf1", ec="#27ae60", fontsize=8.8)
    draw_arrow(ax, 0.75, 0.64, 0.75, 0.58)
    draw_arrow(ax, 0.75, 0.44, 0.75, 0.38)
    ax.text(0.75, 0.14, "비유: 매일 일기(기억 수첩)를 넘겨보며\n중요한 흐름만 남기고 내일을 예측하는 분석가", ha="center", fontsize=9, fontweight="bold", color="#145a32")

    out = DIAGRAM_DIR / "05_cnn_vs_rnn_intuition.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_06_delta_vs_direct_forecasting() -> Path:
    """다이어그램 6: 주가 직접 예측(Direct)의 스케일 이탈 문제 vs 변화량(Delta) 예측 원리."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=160)
    t = np.arange(0, 100)
    price = 100 + 1.1 * t + 4 * np.sin(t * 0.25)

    # 좌측: Direct Price (Out-of-Range)
    axes[0].plot(t[:70], price[:70], color="#2980b9", lw=2, label="Train 구간 ($100~$180)")
    axes[0].plot(t[70:], price[70:], color="#111111", lw=2, label="Test 구간 ($180~$215)")
    axes[0].axhline(price[:70].max(), color="#c0392b", linestyle="--", label="Train 최댓값 천장 (Scaler=1.0)")
    pred_direct = np.minimum(price[70:] - 12, price[:70].max() + 2)
    axes[0].plot(t[70:], pred_direct, color="#c0392b", lw=2, linestyle="-.", label="Vanilla LSTM (Direct 예측)")
    axes[0].set_title("문제: Direct Price 예측 (비정상성 & 스케일 이탈)", fontweight="bold", color="#c0392b")
    axes[0].set_xlabel("시간 (거래일)")
    axes[0].set_ylabel("주가 (USD)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # 우측: Delta Prediction (Stationary)
    delta = np.diff(price, prepend=price[0])
    axes[1].plot(t[:70], delta[:70], color="#2980b9", lw=1.6, label="Train 일일 변화량 Δy")
    axes[1].plot(t[70:], delta[70:], color="#27ae60", lw=1.8, label="Test 일일 변화량 Δy (동일 분포!)")
    axes[1].axhline(0, color="#555555", linestyle="--", lw=1)
    axes[1].set_title("해결: Delta(변화량) 예측 -> y(t) = y(t-1) + Δy", fontweight="bold", color="#1e8449")
    axes[1].set_xlabel("시간 (거래일)")
    axes[1].set_ylabel("일일 가격 변화량 Δy (USD)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("왜 Vanilla LSTM은 Test 신고가에서 흔들리고, Improved Delta GRU/LSTM은 안정적인가?", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = DIAGRAM_DIR / "06_delta_vs_direct_forecasting.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    DIAGRAM_DIR.mkdir(parents=True, exist_ok=True)
    configure_font()

    generated = [
        create_01_overall_pipeline(),
        create_02_transfer_learning_freezing(),
        create_03_bias_variance_diagnosis(),
        create_04_timeseries_leakage_prevention(),
        create_05_cnn_vs_rnn_intuition(),
        create_06_delta_vs_direct_forecasting(),
    ]
    for path in generated:
        print(f"다이어그램 생성 완료: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
