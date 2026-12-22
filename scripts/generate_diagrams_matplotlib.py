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


def create_07_tanh_and_vanishing_gradient() -> Path:
    """다이어그램 7: tanh(x) S자 곡선과 미분값(기울기 소실) 직관 이해 그래프."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)
    x = np.linspace(-5, 5, 400)
    y = np.tanh(x)
    dy = 1.0 - y ** 2

    # 좌측: tanh(x)
    ax0 = axes[0]
    ax0.plot(x, y, color="#2980b9", lw=2.8, label="y = tanh(x)")
    ax0.axhline(1.0, color="#c0392b", linestyle="--", lw=1.2, label="상한/하한 울타리 (+1, -1)")
    ax0.axhline(-1.0, color="#c0392b", linestyle="--", lw=1.2)
    ax0.axhline(0.0, color="#7f8c8d", lw=0.8)
    ax0.axvline(0.0, color="#7f8c8d", lw=0.8)
    ax0.axvspan(2.5, 5.0, color="#fadbd8", alpha=0.45, label="포화 구간 (평평해짐)")
    ax0.axvspan(-5.0, -2.5, color="#fadbd8", alpha=0.45)

    for px in (-3.0, 0.0, 3.0):
        py = float(np.tanh(px))
        ax0.scatter([px], [py], color="#e67e22", s=55, zorder=5)
        offset_y = -0.18 if px > 0 else (0.14 if px < 0 else 0.12)
        ax0.annotate(f"({px:+.0f}, {py:+.3f})", (px, py), xytext=(px - 0.8, py + offset_y), fontsize=8.8, fontweight="bold", color="#1b2631")

    ax0.set_title("① tanh(x) 그래프: 모든 숫자를 -1 ~ +1 사이로 압축", fontweight="bold", fontsize=11.5)
    ax0.set_xlabel("입력값 x (가중합 결과)")
    ax0.set_ylabel("출력값 tanh(x)")
    ax0.set_ylim(-1.35, 1.35)
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper left", fontsize=8.5)

    # 우측: tanh'(x) 미분(기울기)
    ax1 = axes[1]
    ax1.plot(x, dy, color="#27ae60", lw=2.8, label="미분(기울기) = 1 - tanh²(x)")
    ax1.fill_between(x, 0, dy, color="#d4efdf", alpha=0.45)
    ax1.scatter([0.0, 1.0, 3.0], [1.0, float(1 - np.tanh(1.0) ** 2), float(1 - np.tanh(3.0) ** 2)], color="#c0392b", s=55, zorder=5)
    ax1.annotate("최대 기울기 = 1.0\n(x=0일 때만)", (0.0, 1.0), xytext=(0.6, 0.92), fontsize=8.8, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#c0392b"))
    ax1.annotate("x=1 -> 기울기 0.42", (1.0, 0.42), xytext=(1.6, 0.50), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#34495e"))
    ax1.annotate("x=3 -> 기울기 0.01\n(거의 0! 소실)", (3.0, 0.01), xytext=(2.2, 0.22), fontsize=8.5, fontweight="bold", color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))
    ax1.text(-4.7, 0.72, "역전파 때 이 기울기(<1)를\n20일 동안 계속 곱하면:\n0.5^20 = 0.00000095\n-> 과거 기억 학습 불가!", fontsize=8.8, bbox=dict(fc="#fdebd0", ec="#e67e22"))

    ax1.set_title("② tanh'(x) 기울기 그래프: 왜 기울기 소실이 생기는가?", fontweight="bold", fontsize=11.5)
    ax1.set_xlabel("입력값 x")
    ax1.set_ylabel("기울기 (미분값, 항상 0 ~ 1)")
    ax1.set_ylim(-0.05, 1.15)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("tanh 함수의 구조와 일반 RNN 기울기 소실 원리", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = DIAGRAM_DIR / "07_tanh_and_vanishing_gradient.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def create_08_lstm_step_by_step_flow() -> Path:
    """다이어그램 8: LSTM 4단계 내부 연산 흐름도 (구체적 숫자 대입 버전)."""
    fig, ax = plt.subplots(figsize=(15, 7.6), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "LSTM 1스텝 내부 작동 흐름도 (실제 숫자 대입 예시)", ha="center", fontsize=15, fontweight="bold")
    ax.text(0.5, 0.905, "가정: 어제 장기 메모장 C(t-1)=2.0  |  어제 보고서 h(t-1)=0.4  |  오늘 주가 입력 x(t)=0.8", ha="center", fontsize=10, color="#34495e")

    # 상단 장기 메모장 고속도로
    draw_box(ax, 0.03, 0.72, 0.14, 0.11, "어제 장기 메모장\nC(t-1) = 2.0", fc="#d6eaf8", ec="#1f618d", fontsize=9.2, bold=True)
    draw_box(ax, 0.24, 0.73, 0.11, 0.09, "곱셈 (×)\n2.0 × 0.9\n= 1.80", fc="#fadbd8", ec="#c0392b", fontsize=8.8, bold=True)
    draw_box(ax, 0.54, 0.73, 0.12, 0.09, "덧셈 (+)\n1.80 + 0.42\n= 2.22", fc="#d4efdf", ec="#1e8449", fontsize=8.8, bold=True)
    draw_box(ax, 0.81, 0.72, 0.16, 0.11, "오늘 장기 메모장\nC(t) = 2.22\n(내일로 전달!)", fc="#d6eaf8", ec="#1f618d", fontsize=9.2, bold=True)

    draw_arrow(ax, 0.17, 0.775, 0.24, 0.775, color="#1f618d")
    draw_arrow(ax, 0.35, 0.775, 0.54, 0.775, color="#1f618d")
    draw_arrow(ax, 0.66, 0.775, 0.81, 0.775, color="#1f618d")
    ax.text(0.445, 0.80, "장기 기억 고속도로 (덧셈 경로)", ha="center", fontsize=8.5, fontweight="bold", color="#1f618d")

    # 좌하단 입력 묶음 (버스선 y=0.26)
    draw_box(ax, 0.03, 0.20, 0.14, 0.12, "입력 묶음\n[h(t-1), x(t)]\n= [0.4, 0.8]", fc="#fcf3cf", ec="#b7950b", fontsize=9.0, bold=True)

    # 4개 게이트 / 연산 블록 (여백 확보)
    draw_box(ax, 0.21, 0.40, 0.14, 0.13, "① 망각 게이트 (σ)\n지우개 비서\nf(t) = 0.9 (90% 유지)", fc="#fdedec", ec="#c0392b", fontsize=8.4, bold=True)
    draw_box(ax, 0.38, 0.40, 0.13, 0.13, "②-a 입력 게이트\n필기 비서 (σ)\ni(t) = 0.7 (70% 반영)", fc="#eafaf1", ec="#27ae60", fontsize=8.3, bold=True)
    draw_box(ax, 0.54, 0.40, 0.12, 0.13, "②-b 새 후보\n오늘 요약 (tanh)\nC_cand = 0.6", fc="#eafaf1", ec="#27ae60", fontsize=8.3, bold=True)
    draw_box(ax, 0.46, 0.58, 0.14, 0.08, "새 기억량 (×)\n0.7 × 0.6 = 0.42", fc="#d4efdf", ec="#1e8449", fontsize=8.3, bold=True)

    draw_box(ax, 0.69, 0.40, 0.12, 0.13, "④-a 출력 게이트\n발표 비서 (σ)\no(t) = 0.5", fc="#f5eef8", ec="#7d3c98", fontsize=8.3, bold=True)
    draw_box(ax, 0.70, 0.58, 0.13, 0.08, "tanh(C(t))\ntanh(2.22) = 0.977", fc="#ebf5fb", ec="#2980b9", fontsize=8.2)
    draw_box(ax, 0.85, 0.40, 0.12, 0.13, "④-b 오늘 보고서\nh(t) = 0.5×0.977\n= 0.488", fc="#e8daef", ec="#7d3c98", fontsize=8.3, bold=True)

    # 최종 예측 박스 (하단 분리 배치)
    draw_box(ax, 0.66, 0.06, 0.31, 0.12, "⑤ 최종 예측 (self.head Linear)\n20일째 h(20) -> 등락폭 Δy = +$0.35\n내일 주가 = $272.00 + $0.35 = $272.35", fc="#d5f5e3", ec="#196f3d", fontsize=8.5, bold=True)

    # 입력 -> 각 게이트 화살표 (하단 공통 버스선 y=0.26)
    ax.plot([0.19, 0.75], [0.26, 0.26], color="#b7950b", lw=2.0)
    for gx in (0.28, 0.445, 0.60, 0.75):
        draw_arrow(ax, gx, 0.26, gx, 0.38, color="#b7950b")

    # 게이트 -> 연산 연결 화살표
    draw_arrow(ax, 0.28, 0.55, 0.295, 0.71, color="#c0392b")
    draw_arrow(ax, 0.445, 0.55, 0.50, 0.57, color="#27ae60")
    draw_arrow(ax, 0.60, 0.55, 0.56, 0.57, color="#27ae60")
    draw_arrow(ax, 0.53, 0.68, 0.59, 0.71, color="#1e8449")
    draw_arrow(ax, 0.765, 0.775, 0.765, 0.68, color="#2980b9")
    draw_arrow(ax, 0.84, 0.61, 0.90, 0.55, color="#2980b9")
    draw_arrow(ax, 0.83, 0.465, 0.84, 0.465, color="#7d3c98")
    draw_arrow(ax, 0.91, 0.38, 0.86, 0.20, color="#196f3d")

    out = DIAGRAM_DIR / "08_lstm_step_by_step_flow.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_09_gru_step_by_step_flow() -> Path:
    """다이어그램 9: GRU 1스텝 내부 작동 흐름도 (실제 숫자 대입 버전)."""
    fig, ax = plt.subplots(figsize=(15, 7.2), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "GRU 1스텝 내부 작동 흐름도 (실제 숫자 대입 예시)", ha="center", fontsize=15, fontweight="bold")
    ax.text(0.5, 0.905, "가정: 어제 통합 기억 h(t-1)=1.5  |  오늘 주가 입력 x(t)=0.6  (장기/단기 수첩을 하나로 통합!)", ha="center", fontsize=10, color="#34495e")

    # 상단 통합 기억 고속도로
    draw_box(ax, 0.03, 0.72, 0.15, 0.11, "어제 통합 기억\nh(t-1) = 1.5", fc="#d6eaf8", ec="#1f618d", fontsize=9.2, bold=True)
    draw_box(ax, 0.30, 0.73, 0.14, 0.09, "과거 보존 (×)\n1.5 × 0.8 = 1.20", fc="#ebf5fb", ec="#2980b9", fontsize=8.8, bold=True)
    draw_box(ax, 0.56, 0.73, 0.15, 0.09, "덧셈 결합 (+)\n1.20 + 0.10 = 1.30", fc="#d4efdf", ec="#1e8449", fontsize=8.8, bold=True)
    draw_box(ax, 0.80, 0.72, 0.17, 0.11, "오늘 통합 기억\nh(t) = 1.30\n(내일 전달 & 예측!)", fc="#e8daef", ec="#7d3c98", fontsize=9.0, bold=True)

    draw_arrow(ax, 0.18, 0.775, 0.30, 0.775, color="#1f618d")
    draw_arrow(ax, 0.44, 0.775, 0.56, 0.775, color="#1f618d")
    draw_arrow(ax, 0.71, 0.775, 0.80, 0.775, color="#1f618d")
    ax.text(0.50, 0.865, "LSTM의 C(t)와 h(t)를 하나로 합친 통합 기억 고속도로 (덧셈 결합)", ha="center", fontsize=8.8, fontweight="bold", color="#1f618d")

    # 좌하단 입력 묶음
    draw_box(ax, 0.03, 0.22, 0.15, 0.12, "입력 묶음\n[h(t-1), x(t)]\n= [1.5, 0.6]", fc="#fcf3cf", ec="#b7950b", fontsize=9.0, bold=True)

    # 중간 게이트 2개 + 새 후보 (화살표 교차 없도록 업데이트 -> 리셋 -> 새 후보 순 배치)
    draw_box(ax, 0.22, 0.42, 0.16, 0.13, "② 업데이트 게이트 (σ)\n혼합 비율 비서\nz(t) = 0.8\n(과거 80% / 새 20%)", fc="#ebf5fb", ec="#2980b9", fontsize=8.4, bold=True)
    draw_box(ax, 0.42, 0.42, 0.15, 0.13, "① 리셋 게이트 (σ)\n초기화 비서\nr(t) = 0.4\n(과거 40%만 참고)", fc="#fdedec", ec="#c0392b", fontsize=8.4, bold=True)
    draw_box(ax, 0.61, 0.42, 0.16, 0.13, "③ 새 후보 기억 (tanh)\n오늘 요약본\n[0.4×1.5, 0.6] -> 0.5", fc="#eafaf1", ec="#27ae60", fontsize=8.4, bold=True)
    draw_box(ax, 0.57, 0.59, 0.16, 0.08, "새 기억량 (×)\n(1-0.8) × 0.5 = 0.10", fc="#d4efdf", ec="#1e8449", fontsize=8.3, bold=True)

    # 최종 예측 박스
    draw_box(ax, 0.66, 0.07, 0.31, 0.12, "④ 최종 예측 (self.head Linear)\n20일째 h(20) -> 등락폭 Δy = +$0.42\n내일 주가 = $271.50 + $0.42 = $271.92", fc="#d5f5e3", ec="#196f3d", fontsize=8.5, bold=True)

    # 입력 버스선
    ax.plot([0.20, 0.69], [0.28, 0.28], color="#b7950b", lw=2.0)
    for gx in (0.30, 0.495, 0.69):
        draw_arrow(ax, gx, 0.28, gx, 0.40, color="#b7950b")

    # 게이트 -> 연산 연결 (교차 0개!)
    draw_arrow(ax, 0.30, 0.57, 0.36, 0.71, color="#2980b9")
    draw_arrow(ax, 0.35, 0.57, 0.56, 0.62, color="#2980b9")
    draw_arrow(ax, 0.59, 0.485, 0.60, 0.485, color="#c0392b")
    draw_arrow(ax, 0.69, 0.57, 0.67, 0.58, color="#27ae60")
    draw_arrow(ax, 0.65, 0.69, 0.64, 0.71, color="#1e8449")
    draw_arrow(ax, 0.885, 0.70, 0.86, 0.21, color="#196f3d")

    out = DIAGRAM_DIR / "09_gru_step_by_step_flow.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_10_cnn_conv_maxpool_example() -> Path:
    """다이어그램 10: CNN 3x3 합성곱(경계선 검출) 및 2x2 MaxPool 실제 숫자 계산 도해."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=160)

    # 좌측: 3x3 합성곱
    ax0 = axes[0]
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")
    ax0.text(0.5, 0.94, "① 합성곱 (Convolution): 3x3 돋보기 곱하고 더하기", ha="center", fontsize=12, fontweight="bold", color="#1f618d")

    img_patch = [[10, 10, 200], [10, 10, 200], [10, 10, 200]]
    flt = [[-1, 0, +1], [-1, 0, +1], [-1, 0, +1]]

    ax0.text(0.18, 0.80, "이미지 3x3 픽셀\n(배경 10 | 꽃잎 200)", ha="center", fontsize=9, fontweight="bold")
    ax0.text(0.52, 0.80, "3x3 세로 경계 필터\n(학습되는 가중치)", ha="center", fontsize=9, fontweight="bold")
    ax0.text(0.84, 0.80, "합성곱 출력값", ha="center", fontsize=9, fontweight="bold")

    for r in range(3):
        for c in range(3):
            val = img_patch[r][c]
            fc = "#d6eaf8" if val == 10 else "#fadbd8"
            draw_box(ax0, 0.05 + c * 0.085, 0.60 - r * 0.13, 0.075, 0.10, str(val), fc=fc, ec="#2c3e50", fontsize=9.5, bold=True)
            fval = flt[r][c]
            ffc = "#fcf3cf" if fval != 0 else "#f4f6f7"
            draw_box(ax0, 0.39 + c * 0.085, 0.60 - r * 0.13, 0.075, 0.10, f"{fval:+d}" if fval != 0 else "0", fc=ffc, ec="#b7950b", fontsize=9.5, bold=True)

    ax0.text(0.34, 0.52, "×", ha="center", va="center", fontsize=18, fontweight="bold")
    ax0.text(0.69, 0.52, "=", ha="center", va="center", fontsize=18, fontweight="bold")
    draw_box(ax0, 0.75, 0.45, 0.19, 0.16, "+570\n(경계선 발견!)", fc="#d4efdf", ec="#1e8449", fontsize=11, bold=True)

    draw_box(ax0, 0.05, 0.08, 0.90, 0.20, "계산식: (-1×10 + 0×10 + 1×200) × 3줄 = +570 (큰 양수 -> 경계선!)\n※ 만약 평평한 배경(전부 10)이면: (-10 + 0 + 10) × 3 = 0 (경계선 없음!)", fc="#ebf5fb", ec="#2980b9", fontsize=9)

    # 우측: 2x2 MaxPool
    ax1 = axes[1]
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.text(0.5, 0.94, "② MaxPool (최대 풀링): PCA가 아니라 최댓값 1개 뽑기!", ha="center", fontsize=12, fontweight="bold", color="#196f3d")

    grid4 = [[1, 8, 2, 4], [3, 2, 9, 1], [5, 0, 1, 3], [2, 6, 4, 7]]
    colors4 = [["#fadbd8", "#fadbd8", "#d6eaf8", "#d6eaf8"], ["#fadbd8", "#fadbd8", "#d6eaf8", "#d6eaf8"], ["#fcf3cf", "#fcf3cf", "#d4efdf", "#d4efdf"], ["#fcf3cf", "#fcf3cf", "#d4efdf", "#d4efdf"]]
    ax1.text(0.24, 0.80, "4x4 특징맵 (예: 160x160)", ha="center", fontsize=9, fontweight="bold")
    ax1.text(0.78, 0.80, "2x2 압축 결과 (80x80)", ha="center", fontsize=9, fontweight="bold")

    for r in range(4):
        for c in range(4):
            draw_box(ax1, 0.06 + c * 0.09, 0.64 - r * 0.11, 0.075, 0.085, str(grid4[r][c]), fc=colors4[r][c], ec="#34495e", fontsize=9.5, bold=(grid4[r][c] in (8, 9, 6, 7)))

    draw_arrow(ax1, 0.45, 0.51, 0.62, 0.51, color="#196f3d")
    ax1.text(0.535, 0.56, "2x2별 최댓값", ha="center", fontsize=8.8, fontweight="bold", color="#196f3d")

    pooled = [[8, 9], [6, 7]]
    pcols = [["#fadbd8", "#d6eaf8"], ["#fcf3cf", "#d4efdf"]]
    for r in range(2):
        for c in range(2):
            draw_box(ax1, 0.66 + c * 0.13, 0.54 - r * 0.16, 0.11, 0.12, str(pooled[r][c]), fc=pcols[r][c], ec="#1e8449", fontsize=12, bold=True)

    draw_box(ax1, 0.05, 0.08, 0.90, 0.18, "핵심: 가로 2칸->1칸, 세로 2칸->1칸으로 줄어 크기 절반(160->80->40)!\n가장 강하게 반응한 핵심 특징(8, 9, 6, 7)만 남겨 위치 변화에도 강해집니다.", fc="#eafaf1", ec="#27ae60", fontsize=9)

    plt.tight_layout()
    out = DIAGRAM_DIR / "10_cnn_conv_maxpool_example.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_11_error_to_4actions() -> Path:
    """다이어그램 11: 오차 분석 36건 원인 -> 4가지 코드 처방 -> 38/49건 교정 흐름도."""
    fig, ax = plt.subplots(figsize=(14.5, 6.2), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "Improved Fine-tune 설계 근거: 오차 분석(36건) -> 4가지 맞춤 처방 -> 38/49건 교정", ha="center", fontsize=13.5, fontweight="bold")

    rows = [
        ("1위: 클래스 유사성 (44.4%, 16건)\n수련 vs 연꽃, 페튜니아 vs 히비스커스", "#fadbd8", "#c0392b", "처방 ①: layer3~4 동결 해제\n+ 차등 학습률 (백본 1e-4 / 헤드 1e-3)", "#d6eaf8", "#1f618d"),
        ("2위: 배경/잡음 (25.0%, 9건)\n주황 배경 동화, 뒤쪽 타 꽃 혼입", "#fdebd0", "#d35400", "처방 ②: 기하학적 증강 3종\nRandomResizedCrop + Flip + Rotation(20°)", "#d6eaf8", "#1f618d"),
        ("3위: 데이터 품질 (16.7%, 6건)\n어두운 저조도, 직사광선 과노출", "#fcf3cf", "#b7950b", "처방 ③: 조명/색상 증강\nColorJitter (밝기·대비·채도 변형)", "#d6eaf8", "#1f618d"),
        ("4위: 모델 한계/과신 (13.9%, 5건)\n붉은 수련을 94.2% 확신으로 장미 오답", "#ebdef0", "#7d3c98", "처방 ④: 정규화 2인방\nDropout(0.4) + AdamW(weight_decay=1e-3)", "#d6eaf8", "#1f618d"),
    ]

    ys = [0.70, 0.50, 0.30, 0.10]
    for (left_t, lfc, lec, mid_t, mfc, mec), y in zip(rows, ys):
        draw_box(ax, 0.03, y, 0.30, 0.14, left_t, fc=lfc, ec=lec, fontsize=8.8, bold=True)
        draw_box(ax, 0.39, y, 0.33, 0.14, mid_t, fc=mfc, ec=mec, fontsize=8.8, bold=True)
        draw_arrow(ax, 0.33, y + 0.07, 0.39, y + 0.07, color="#34495e")
        draw_arrow(ax, 0.72, y + 0.07, 0.78, 0.47, color="#1e8449")

    draw_box(
        ax, 0.78, 0.25, 0.19, 0.44,
        "최종 개선 성과\n(Improved Fine-tune)\n\nTest 정확도\n89.79% -> 95.63%\n\nVal Loss\n0.4449 -> 0.1044\n\n기존 오분류 49건 중\n38건(77.6%) 교정!",
        fc="#d4efdf", ec="#1e8449", fontsize=9.2, bold=True
    )

    out = DIAGRAM_DIR / "11_error_to_4actions.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_12_stacked_2layer_rnn() -> Path:
    """다이어그램 12: 왜 LSTM/GRU를 2층으로 쌓았는가 + h19/h20 시점 구분 도해."""
    fig, ax = plt.subplots(figsize=(14.5, 6.2), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "Stacked 2-Layer LSTM/GRU 구조: 1층(대리) -> Dropout -> 2층(팀장) -> 미래 1스텝 예측", ha="center", fontsize=13.5, fontweight="bold")

    # 하단 입력 시퀀스
    xs = [0.08, 0.25, 0.44, 0.62]
    labels_x = ["1일차 실제\nx(1)", "2일차 실제\nx(2)", "19일차 실제\nx(19)", "20일차(어제)\nx(20)"]
    for x, lbl in zip(xs, labels_x):
        draw_box(ax, x, 0.08, 0.12, 0.12, lbl, fc="#fcf3cf", ec="#b7950b", fontsize=8.8, bold=True)
    ax.text(0.395, 0.14, "...", fontsize=18, fontweight="bold", ha="center")

    # 1층 LSTM/GRU
    for i, x in enumerate(xs):
        tag = f"1층 Cell\nh1({[1,2,19,20][i]})"
        draw_box(ax, x, 0.32, 0.12, 0.13, tag, fc="#d6eaf8", ec="#2471a3", fontsize=8.8, bold=True)
        draw_arrow(ax, x + 0.06, 0.20, x + 0.06, 0.32, color="#b7950b")
    draw_arrow(ax, 0.20, 0.385, 0.25, 0.385, color="#2471a3")
    ax.text(0.395, 0.385, "...", fontsize=18, fontweight="bold", ha="center", color="#2471a3")
    draw_arrow(ax, 0.56, 0.385, 0.62, 0.385, color="#2471a3")
    ax.text(0.02, 0.385, "1층\n(대리)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1f618d")

    # 층간 Dropout 띠
    draw_box(ax, 0.08, 0.50, 0.66, 0.07, "층간 Dropout (p = 0.2) — 2층 이상일 때만 PyTorch 내부 Dropout 활성화!", fc="#fadbd8", ec="#c0392b", fontsize=8.8, bold=True)

    # 2층 LSTM/GRU
    for i, x in enumerate(xs):
        tag = f"2층 Cell\nh2({[1,2,19,20][i]})"
        fc = "#d4efdf" if i == 3 else "#eafaf1"
        draw_box(ax, x, 0.64, 0.12, 0.14, tag, fc=fc, ec="#1e8449", fontsize=8.8, bold=True)
        draw_arrow(ax, x + 0.06, 0.45, x + 0.06, 0.50, color="#555555")
        draw_arrow(ax, x + 0.06, 0.57, x + 0.06, 0.64, color="#1e8449")
    draw_arrow(ax, 0.20, 0.71, 0.25, 0.71, color="#1e8449")
    ax.text(0.395, 0.71, "...", fontsize=18, fontweight="bold", ha="center", color="#1e8449")
    draw_arrow(ax, 0.56, 0.71, 0.62, 0.71, color="#1e8449")
    ax.text(0.02, 0.71, "2층\n(팀장)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#196f3d")

    # 우측 최종 예측 박스 + h19/h20 안내
    draw_box(ax, 0.79, 0.61, 0.19, 0.20, "Linear(64 -> 1)\n20일째 최종 h2(20)만 사용\n\n-> 21일차(미래)\n등락폭 Δy 예측!", fc="#e8daef", ec="#7d3c98", fontsize=9.0, bold=True)
    draw_arrow(ax, 0.74, 0.71, 0.79, 0.71, color="#7d3c98")

    draw_box(ax, 0.79, 0.16, 0.19, 0.36, "핵심 시점 정리\n\n• h19, h20은 미래가 아님!\n• 어제까지 실제 과거 20일\n  데이터를 새로 읽으며\n  실시간 만든 요약본\n• 미래 예측은 맨 끝\n  h2(20)에서 딱 1회!", fc="#f4f6f7", ec="#566573", fontsize=8.3)

    out = DIAGRAM_DIR / "12_stacked_2layer_rnn.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def create_13_minmax_scaler_ceiling() -> Path:
    """다이어그램 13: 실제 AAPL Train-Only MinMaxScaler에서 발생한 Test 신고가 이탈 시각화."""
    import pandas as pd

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    csv_path = PROJECT_ROOT / "data" / "timeseries" / "aapl_daily.csv"
    df = pd.read_csv(csv_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    n = len(df)
    tr_end = int(n * 0.7)
    va_end = tr_end + int(n * 0.1)

    tr_min, tr_max = df["Close"].iloc[:tr_end].min(), df["Close"].iloc[:tr_end].max()
    scaled = (df["Close"] - tr_min) / (tr_max - tr_min)

    # 좌측: 원 달러 주가
    ax0 = axes[0]
    ax0.plot(df["Date"].iloc[:tr_end], df["Close"].iloc[:tr_end], color="#2980b9", lw=1.6, label=f"Train (최고 ${tr_max:.2f})")
    ax0.plot(df["Date"].iloc[tr_end:va_end], df["Close"].iloc[tr_end:va_end], color="#f39c12", lw=1.6, label="Validation")
    ax0.plot(df["Date"].iloc[va_end:], df["Close"].iloc[va_end:], color="#c0392b", lw=1.8, label=f"Test (최고 ${df['Close'].iloc[va_end:].max():.2f})")
    ax0.axhline(tr_max, color="#2980b9", linestyle="--", lw=1.2)
    ax0.set_title("① 실제 AAPL 주가 (Train vs Validation vs Test)", fontweight="bold")
    ax0.set_ylabel("Close Price (USD)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8.5)

    # 우측: Train-Only MinMaxScaler 변환 결과
    ax1 = axes[1]
    ax1.plot(df["Date"].iloc[:tr_end], scaled.iloc[:tr_end], color="#2980b9", lw=1.6, label="Train (0.0 ~ 1.0)")
    ax1.plot(df["Date"].iloc[tr_end:va_end], scaled.iloc[tr_end:va_end], color="#f39c12", lw=1.6, label="Validation (1.0 초과 시작)")
    ax1.plot(df["Date"].iloc[va_end:], scaled.iloc[va_end:], color="#c0392b", lw=1.8, label=f"Test (최대 {scaled.iloc[va_end:].max():.2f}!)")
    ax1.axhline(1.0, color="#c0392b", linestyle="--", lw=1.6, label="Train 최댓값 천장 (1.0)")
    ax1.axhspan(1.0, scaled.max() + 0.1, color="#fadbd8", alpha=0.35)
    ax1.text(df["Date"].iloc[int(n * 0.08)], 1.28, "누수 방지(Train-Only Fit)의 필연적 결과!\nTest 신고가가 1.0 바깥(최대 1.63)으로 이탈\n-> Direct LSTM 천장 붕괴($12.29)\n-> Delta(변화량) 전환으로 완벽 해결($4.14)!", fontsize=8.5, fontweight="bold", bbox=dict(fc="#ffffff", ec="#c0392b"))
    ax1.set_title("② Train-Only MinMaxScaler 변환값 (누수 0% 증명 & 문제 원인)", fontweight="bold")
    ax1.set_ylabel("Scaled Close (Train min=0, max=1)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.2)

    for ax in axes:
        ax.tick_params(axis="x", rotation=25)

    fig.suptitle("MinMaxScaler를 Train에만 fit()했을 때 생기는 현상과 Delta 해결 원리", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = DIAGRAM_DIR / "13_minmax_scaler_ceiling.png"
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
        create_07_tanh_and_vanishing_gradient(),
        create_08_lstm_step_by_step_flow(),
        create_09_gru_step_by_step_flow(),
        create_10_cnn_conv_maxpool_example(),
        create_11_error_to_4actions(),
        create_12_stacked_2layer_rnn(),
        create_13_minmax_scaler_ceiling(),
    ]
    for path in generated:
        print(f"다이어그램 생성 완료: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
