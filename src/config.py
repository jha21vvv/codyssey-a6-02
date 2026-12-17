"""전역 설정, 경로, 하이퍼파라미터 및 난수 시드 고정 모듈."""

# [1차]: dataclass 데코레이터와 가변 기본값(field) 생성 도구를 표준 라이브러리에서 임포트합니다.
# [2차]: 설정값들을 깔끔하게 정리해 담을 '규격화된 서류 양식' 제작 도구를 꺼내옵니다.
from dataclasses import dataclass, field
# [1차]: 운영체제에 독립적인 경로 객체(Path)를 제공하는 pathlib 모듈을 임포트합니다.
# [2차]: 윈도우(\)와 맥(/) 주소 표기 차이를 자동으로 맞춰주는 스마트 내비게이션을 불러옵니다.
from pathlib import Path
# [1차]: 파이썬 기본 난수 생성기(random) 모듈을 임포트합니다.
# [2차]: 주사위를 굴리는 파이썬 기본 도구를 가져옵니다.
import random
# [1차]: 정적 타입 힌트(Dict, List, Tuple)를 위해 typing 모듈을 임포트합니다.
# [2차]: 변수 안에 어떤 자료가 들어갈지 미리 붙여두는 '내용물 라벨 스티커'를 가져옵니다.
from typing import Dict, List, Tuple

# [1차]: 수치 배열 연산 라이브러리 NumPy를 np 별칭으로 임포트합니다.
# [2차]: 엑셀 표처럼 숫자를 초고속으로 계산해 주는 공학용 계산기를 불러옵니다.
import numpy as np
# [1차]: 딥러닝 프레임워크 PyTorch를 임포트합니다.
# [2차]: 인공신경망(CNN, LSTM, GRU)을 조립하고 학습시키는 핵심 엔진을 불러옵니다.
import torch


# [1차]: 현재 파일의 절대경로를 기준으로 두 단계 상위 디렉터리(저장소 루트)를 계산합니다.
# [2차]: 내 방(src/config.py)에서 현관문(프로젝트 루트 폴더) 주소를 자동으로 찾아 기록합니다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# [1차]: 데이터, 실험 결과, 다이어그램, 스터디 문서가 저장될 하위 디렉터리 경로를 정의합니다.
# [2차]: 집 안의 각 방(데이터 창고, 결과 전시실, 그림 작업실, 공부방) 문패를 달아둡니다.
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DIAGRAM_DIR = PROJECT_ROOT / "diagrams"
STUDY_DIR = PROJECT_ROOT / "study"


# [1차]: Oxford Flowers 102 원본 클래스 ID(0~101) 중 시각적 변별력 실험용 8개 클래스를 매핑합니다.
# [2차]: 102종의 꽃 도감 중에서 서로 닮아 헷갈리기 좋은 연꽃·수련·장미 등 8종을 골라 이름표를 붙입니다.
SELECTED_FLOWER_CLASSES: Dict[int, str] = {
    40: "Barbeton Daisy",
    45: "Wallflower",
    50: "Petunia",
    72: "Water Lily",
    73: "Rose",
    77: "Lotus",
    82: "Hibiscus",
    87: "Cyclamen",
}


# [1차]: 과제 명세서의 권장 오차 분석 5대 태그 카테고리를 리스트 상수로 정의합니다.
# [2차]: 모델이 틀린 이유를 분류해 붙일 5가지 종류의 포스트잇(원인 스티커) 목록을 미리 준비합니다.
ERROR_TAG_CATEGORIES: List[str] = [
    "데이터 품질",
    "배경/잡음",
    "클래스 유사성",
    "라벨 오류",
    "모델 한계",
]


# [1차]: 트랙 A(이미지 전이 학습)의 하이퍼파라미터를 한곳에 모으는 dataclass를 선언합니다.
# [2차]: 요리 시작 전 재료 분량(사진 크기, 클래스당 장수, 학습 횟수 등)을 적어둔 레시피 카드입니다.
@dataclass
class TrackAConfig:
    """트랙 A (Few-shot 이미지 전이 학습) 설정."""

    # [1차]: 재현성 보장을 위한 난수 시드와 입력 이미지 리사이즈 크기(160x160)를 지정합니다.
    # [2차]: 매번 같은 결과를 얻기 위한 주사위 번호(42)와 사진 규격(가로세로 160칸)입니다.
    seed: int = 42
    image_size: int = 160
    # [1차]: Few-shot 제약(클래스당 50장 미만)을 준수하여 Train 30, Validation 20, Test 60장을 할당합니다.
    # [2차]: 꽃 종류당 교과서(Train) 30장, 모의고사(Validation) 20장, 수능(Test) 60장으로 나눕니다.
    train_per_class: int = 30
    val_per_class: int = 20
    test_per_class: int = 60
    # [1차]: 미니배치 크기와 4가지 비교 모델별 학습 에폭(Epoch) 수를 지정합니다.
    # [2차]: 한 번에 묶어 공부할 사진 수(32장)와 각 모델이 교과서를 몇 회독할지 정합니다.
    batch_size: int = 32
    epochs_scratch: int = 12
    epochs_linear: int = 12
    epochs_finetune_basic: int = 10
    epochs_finetune_improved: int = 14
    # [1차]: 각 학습 전략별 학습률(Learning Rate)과 차등 학습률(백본 1e-4, 분류기 1e-3)을 설정합니다.
    # [2차]: 모델이 정답을 향해 걷는 보폭 크기입니다. 이미 똑똑한 백본은 조심조심(1e-4), 새 분류기는 큼직하게(1e-3) 걷습니다.
    lr_scratch: float = 1e-3
    lr_linear: float = 1e-3
    lr_finetune_basic: float = 5e-4
    lr_finetune_backbone: float = 1e-4
    lr_finetune_head: float = 1e-3
    # [1차]: 과적합 억제를 위한 L2 가중치 감쇠(Weight Decay)와 드롭아웃(Dropout) 비율을 지정합니다.
    # [2차]: 기출문제 통째 암기를 막기 위해 가중치에 벌금을 매기고(1e-3), 학습 때 뉴런 40%를 랜덤 휴식시킵니다.
    weight_decay_improved: float = 1e-3
    dropout_improved: float = 0.4
    # [1차]: 인스턴스 간 딕셔너리 공유를 막기 위해 default_factory로 클래스 매핑 복사본을 생성합니다.
    # [2차]: 설정 카드를 복사할 때 원본 꽃 목록이 훼손되지 않도록 새 사본을 만들어 넣어줍니다.
    selected_classes: Dict[int, str] = field(
        default_factory=lambda: dict(SELECTED_FLOWER_CLASSES)
    )


# [1차]: 트랙 B(시계열 주가 예측)의 기간, 분할 비율, 베이스라인·RNN 하이퍼파라미터를 정의합니다.
# [2차]: 주식 예측 실험에 필요한 기간, 시험 분할 비율, 예측 모델 세팅을 모아둔 설정판입니다.
@dataclass
class TrackBConfig:
    """트랙 B (시계열 예측 및 베이스라인 비교) 설정."""

    # [1차]: 시드(42), 대상 종목(AAPL), 최소 3년 이상 기준을 충족하는 6년 수집 기간을 설정합니다.
    # [2차]: 애플(AAPL) 주식의 6년치 일기장을 불러와 재현 가능하게 분석하도록 지정합니다.
    seed: int = 42
    ticker: str = "AAPL"
    start_date: str = "2020-01-01"
    end_date: str = "2025-12-31"
    # [1차]: 시간순 Train/Validation/Test 분할 비율(7:1:2)과 입력 시퀀스 윈도우 길이(20거래일)를 설정합니다.
    # [2차]: 과거 70%로 공부하고, 중간 10%로 점검한 뒤, 최근 20%로 실전 평가하며, 매번 직전 20일치 흐름을 보고 내일을 맞춥니다.
    split_ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2)
    window_size: int = 20
    # [1차]: 베이스라인 파라미터 가이드에 따라 SMA(5/10/20일), EMA(0.1/0.3/0.5), 선형회귀 지연값(5일)을 정의합니다.
    # [2차]: 딥러닝과 공정하게 겨룰 통계 베이스라인 선수들의 스펙(평균 기간, 가중치 등)을 적어둡니다.
    sma_windows: Tuple[int, ...] = (5, 10, 20)
    ema_alphas: Tuple[float, ...] = (0.1, 0.3, 0.5)
    lr_lags: int = 5
    # [1차]: RNN(LSTM/GRU)의 은닉 상태 크기(64), 레이어 깊이(2층), 배치 크기, 최대 에폭, 학습률을 설정합니다.
    # [2차]: 기억 수첩의 칸 수(64칸), 수첩 층수(2층), 공부 횟수(최대 35회독)를 정합니다.
    hidden_size: int = 64
    num_layers: int = 2
    batch_size: int = 32
    epochs_rnn: int = 35
    learning_rate: float = 1e-3
    # [1차]: 개선 모델의 정규화(Dropout 0.2, Weight Decay 1e-4) 및 조기 종료 인내 횟수(8회)를 설정합니다.
    # [2차]: 모의고사 점수가 8번 연속 안 오르면 과적합 전에 공부를 멈추는(Early Stopping) 안전장치입니다.
    dropout_improved: float = 0.2
    weight_decay_improved: float = 1e-4
    early_stopping_patience: int = 8


# [1차]: Python random, NumPy, PyTorch(CPU/CUDA)의 난수 생성 시드를 일괄 고정하는 함수입니다.
# [2차]: 누가 언제 실행해도 똑같은 주사위 눈금이 나오도록 모든 난수 기계의 태엽을 42번 위치에 맞춰둡니다.
def set_global_seed(seed: int = 42) -> None:
    """실험 재현성을 위해 Python, NumPy, PyTorch 난수 시드를 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# [1차]: 프로젝트 실행에 필요한 data, outputs, diagrams, study 폴더가 없으면 생성합니다.
# [2차]: 결과물을 저장할 서랍장이 아직 없다면 미리 4개의 서랍을 조립해 둡니다.
def ensure_directories() -> None:
    """프로젝트 실행에 필요한 출력/데이터 디렉터리를 생성합니다."""
    for directory in (DATA_DIR, OUTPUT_DIR, DIAGRAM_DIR, STUDY_DIR):
        directory.mkdir(parents=True, exist_ok=True)
