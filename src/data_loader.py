"""트랙 A(Oxford Flowers 102 Few-shot) 및 트랙 B(yfinance 시계열) 데이터 로더 및 누수 방지 전처리 모듈."""

# [1차]: 파일 경로 처리(Path), 환경변수 설정(os), 파일 복사(shutil), 타입 힌트를 임포트합니다.
# [2차]: 파일 정리, 인증서 경로 보정, 변수 라벨링에 필요한 표준 도구들을 꺼내옵니다.
from pathlib import Path
import os
import shutil
from typing import Dict, List, Tuple

# [1차]: 배열 연산(numpy), 테이블 데이터(pandas), 이미지 로딩(PIL), 정규화(MinMaxScaler)를 임포트합니다.
# [2차]: 숫자 배열, 엑셀 표, 사진 파일, 0~1 눈금 맞추기 도구를 불러옵니다.
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import MinMaxScaler
# [1차]: PyTorch 텐서, 커스텀 Dataset 기반 클래스, torchvision 데이터셋/전처리 변환기를 임포트합니다.
# [2차]: 딥러닝 모델에 사진을 먹이기 좋은 규격으로 다듬어 주는 주방 도구들을 가져옵니다.
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from src.config import DATA_DIR, TrackAConfig, TrackBConfig


# [1차]: ImageNet 사전학습 모델(ResNet18)이 학습될 때 사용된 RGB 채널별 평균과 표준편차 상수입니다.
# [2차]: ResNet18이 원래 쓰던 '색감 안경'의 도수입니다. 새 사진도 이 기준에 맞춰야 모델이 색을 정확히 읽습니다.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# [1차]: (이미지 경로, 정수 라벨) 리스트를 PyTorch DataLoader가 순회할 수 있도록 감싸는 커스텀 Dataset입니다.
# [2차]: 사진 파일 주소록을 받아 요청한 번호의 사진을 꺼내 전처리한 뒤 모델에게 건네주는 '사진 배달부'입니다.
class FlowerSubsetDataset(Dataset):
    """선별된 꽃 이미지 경로와 리매핑된 클래스 라벨을 로드하는 PyTorch Dataset."""

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        transform: transforms.Compose | None = None,
    ) -> None:
        # [1차]: 샘플 목록과 이미지 변환 파이프라인을 인스턴스 속성에 저장합니다.
        # [2차]: 배달할 사진 명단과 사진 보정 필터를 배달부 가방에 챙겨둡니다.
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        # [1차]: 데이터셋에 포함된 전체 이미지 개수를 반환합니다.
        # [2차]: 가방 안에 사진이 총 몇 장 들어있는지 알려줍니다.
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        # [1차]: idx 위치의 이미지를 RGB 3채널로 열고 지정된 transform을 적용해 (텐서, 라벨, 경로)를 반환합니다.
        # [2차]: 요청한 번호의 사진을 열어 흑백/투명 채널이 섞이지 않게 RGB로 통일한 뒤 숫자 행렬로 바꿔 건넵니다.
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb_img)
        else:
            tensor = transforms.ToTensor()(rgb_img)
        return tensor, label, img_path


# [1차]: 기본 전처리(크기 통일+정규화)와 과적합 방지용 데이터 증강 파이프라인을 딕셔너리로 반환합니다.
# [2차]: 똑같은 꽃 사진 30장을 돌리고 뒤집고 밝기를 살짝 바꿔 '수백 장처럼 보이게 만드는 사진 변신 필터'를 조립합니다.
def get_vision_transforms(image_size: int = 160) -> Dict[str, transforms.Compose]:
    """학습용(기본/증강) 및 검증·테스트용 이미지 전처리 파이프라인을 반환합니다."""
    # [1차]: Resize -> Tensor(0~1) -> ImageNet 평균/표준편차 정규화로 구성된 기본 변환입니다.
    # [2차]: 사진 크기를 규격대로 맞추고 모델이 좋아하는 숫자 범위로 깔끔하게 정돈합니다.
    basic_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    # [1차]: 무작위 크롭(75~100%), 좌우 반전(50%), 회전(±20도), 밝기/대비/채도 변형을 결합한 증강 파이프라인입니다.
    # [2차]: 꽃을 살짝 확대하거나 좌우로 뒤집고 조명 밝기를 바꿔, 모델이 배경을 외우지 못하게 훈련시키는 장치입니다.
    augmented_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return {
        "train_basic": basic_transform,
        "train_augmented": augmented_transform,
        "eval": basic_transform,
    }


# [1차]: Oxford Flowers 102를 다운로드하고, 선택된 8개 클래스에 대해 시드 고정 Few-shot 분할을 생성합니다.
# [2차]: 거대한 꽃 도감에서 우리가 고른 8종만 추려 교과서(30장)·모의고사(20장)·수능(60장)으로 공정하게 나눕니다.
def prepare_flowers_fewshot_splits(
    config: TrackAConfig,
    data_root: Path | None = None,
) -> Tuple[Dict[str, List[Tuple[str, int]]], List[str]]:
    """Oxford Flowers 102에서 선택된 클래스의 Few-shot Train/Validation/Test 분할을 생성합니다.

    클래스당 Train 샘플 수는 반드시 50장 미만(기본 30장)으로 제한합니다.
    """
    # [1차]: 과제 제약조건(클래스당 50장 미만)을 코드 레벨에서 강제 검증합니다.
    # [2차]: 실수로 50장 이상 학습시켜 Few-shot 규칙을 어기지 않도록 입구에서 막아주는 안전바입니다.
    if config.train_per_class >= 50:
        raise ValueError("Few-shot 요구사항 위반: 클래스당 Train 이미지는 50장 미만이어야 합니다.")

    root = data_root or (DATA_DIR / "raw")
    root.mkdir(parents=True, exist_ok=True)

    # [1차]: Flowers102 공식 train/val/test 세 분할의 파일 경로를 선택한 클래스별로 모두 수집합니다.
    # [2차]: 흩어져 있는 3개의 꽃 사진 앨범에서 우리가 고른 8종의 사진 경로를 한 바구니에 모읍니다.
    class_to_paths: Dict[int, List[str]] = {cls_id: [] for cls_id in config.selected_classes}
    for split_name in ("train", "val", "test"):
        ds = datasets.Flowers102(root=str(root), split=split_name, download=True)
        for img_path, raw_label in zip(ds._image_files, ds._labels):
            label_int = int(raw_label)
            if label_int in class_to_paths:
                class_to_paths[label_int].append(str(img_path))

    # [1차]: 고정 시드 난수 생성기를 만들고, 원본 클래스 ID를 0~7 연속 정수로 리매핑합니다.
    # [2차]: 40번, 45번처럼 들쭉날쭉한 도감 번호를 모델이 다루기 쉽게 0번~7번 새 출석번호로 정리합니다.
    rng = np.random.default_rng(config.seed)
    sorted_orig_ids = sorted(config.selected_classes.keys())
    class_names = [config.selected_classes[cid] for cid in sorted_orig_ids]

    splits: Dict[str, List[Tuple[str, int]]] = {"train": [], "validation": [], "test": []}
    needed = config.train_per_class + config.val_per_class + config.test_per_class

    # [1차]: 각 클래스의 중복 제거된 경로를 무작위 셔플한 뒤 겹치지 않게 Train/Validation/Test로 슬라이싱합니다.
    # [2차]: 같은 사진이 공부용과 시험용에 중복으로 들어가지 않도록 카드를 잘 섞어 순서대로 딱 나눠 담습니다.
    for new_label, orig_id in enumerate(sorted_orig_ids):
        paths = sorted(set(class_to_paths[orig_id]))
        if len(paths) < needed:
            raise ValueError(
                f"클래스 {orig_id}({config.selected_classes[orig_id]}) 이미지 부족: "
                f"{len(paths)} < {needed}"
            )
        perm = rng.permutation(len(paths))
        shuffled = [paths[i] for i in perm]

        t_end = config.train_per_class
        v_end = t_end + config.val_per_class
        te_end = v_end + config.test_per_class

        splits["train"].extend((p, new_label) for p in shuffled[:t_end])
        splits["validation"].extend((p, new_label) for p in shuffled[t_end:v_end])
        splits["test"].extend((p, new_label) for p in shuffled[v_end:te_end])

    return splits, class_names


# [1차]: Windows 한글 사용자명 경로에서 libcurl(yfinance 내부)이 cacert.pem을 못 읽는 curl(77) 오류를 우회합니다.
# [2차]: 한글이 섞인 폴더 주소를 못 읽는 외국 배달부(libcurl)를 위해 보안 인증서를 영문 전용 주소로 안내해 줍니다.
def _ensure_ascii_ca_bundle() -> None:
    """Windows 비ASCII(한글) 사용자 경로에서 libcurl/yfinance SSL 오류(curl 77)를 방어합니다."""
    try:
        import certifi

        src_ca = Path(certifi.where())
        if str(src_ca).isascii():
            return
        for candidate in (
            Path("C:/anaconda/Lib/site-packages/certifi/cacert.pem"),
            Path("C:/anaconda/Library/ssl/cacert.pem"),
        ):
            if candidate.exists() and str(candidate).isascii():
                os.environ["CURL_CA_BUNDLE"] = str(candidate)
                os.environ["SSL_CERT_FILE"] = str(candidate)
                return
        fallback = Path("C:/Windows/Temp/codyssey_cacert.pem")
        shutil.copy2(src_ca, fallback)
        os.environ["CURL_CA_BUNDLE"] = str(fallback)
        os.environ["SSL_CERT_FILE"] = str(fallback)
    except Exception:
        pass


# [1차]: 로컬 CSV 캐시가 있으면 즉시 로드하고, 없으면 yfinance API에서 주가를 다운로드해 CSV로 저장합니다.
# [2차]: 이미 다운받아 둔 주식 엑셀 파일이 있으면 바로 열고, 없으면 야후 파이낸스에서 받아 서랍에 보관해 둡니다.
def fetch_or_load_stock_data(
    config: TrackBConfig,
    csv_path: Path | None = None,
) -> pd.DataFrame:
    """yfinance로 주가 일봉 데이터를 수집하고 로컬 CSV로 캐싱합니다. 오프라인 시 CSV 폴백."""
    target_csv = csv_path or (DATA_DIR / "timeseries" / f"{config.ticker.lower()}_daily.csv")
    target_csv.parent.mkdir(parents=True, exist_ok=True)

    df: pd.DataFrame | None = None
    if target_csv.exists():
        df = pd.read_csv(target_csv, parse_dates=["Date"])
    else:
        try:
            _ensure_ascii_ca_bundle()
            import yfinance as yf

            # [1차]: 지정 종목과 기간의 수정주가(auto_adjust=True) 일봉 데이터를 다운로드합니다.
            # [2차]: 액면분할이나 배당까지 깔끔히 반영된 수정 주가 데이터를 인터넷에서 받아옵니다.
            raw = yf.download(
                config.ticker,
                start=config.start_date,
                end=config.end_date,
                progress=False,
                auto_adjust=True,
            )
            if raw is None or raw.empty:
                raise RuntimeError(f"yfinance에서 {config.ticker} 데이터를 가져오지 못했습니다.")
            # [1차]: yfinance 최신 버전의 MultiIndex 컬럼 구조를 단일 컬럼명으로 평탄화합니다.
            # [2차]: 2단으로 복잡하게 쌓인 엑셀 표 제목줄을 깔끔한 1줄짜리 제목으로 펴줍니다.
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [col[0] for col in raw.columns]
            raw = raw.reset_index()
            raw = raw[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna()
            raw.to_csv(target_csv, index=False, encoding="utf-8")
            df = raw
        except Exception as exc:
            raise RuntimeError(
                f"주가 데이터 수집 실패({exc}). 네트워크 연결 또는 로컬 CSV({target_csv})를 확인하세요."
            ) from exc

    # [1차]: 날짜 오름차순 정렬, 중복 날짜 제거, 결측치 제거 후 인덱스를 초기화합니다.
    # [2차]: 일기장이 날짜 순서대로 빠짐없이 정렬되도록 정리 정돈을 마칩니다.
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).dropna().reset_index(drop=True)
    return df


# [1차]: 과거 시점 정보만 사용하는 인과적(Causal) 기술적 지표 5종을 파생 피쳐로 추가합니다.
# [2차]: 내일 주가를 절대 훔쳐보지 않고, 오직 '어제까지의 기록'으로만 수익률·이동평균·변동성 지표를 계산합니다.
def add_causal_timeseries_features(df: pd.DataFrame) -> pd.DataFrame:
    """미래 정보 누수 없이 과거 시점만 참조하는 인과적(Causal) 시계열 피쳐를 생성합니다.

    생성 피쳐:
    - Return_1d: 직전 거래일 대비 종가 수익률
    - MA_5: 최근 5일 단순 이동평균 (현재 시점 포함 과거 5일)
    - MA_20: 최근 20일 단순 이동평균 (현재 시점 포함 과거 20일)
    - Volatility_10: 최근 10일 수익률 표준편차
    - Volume_Log: 거래량 로그 변환
    """
    feat_df = df.copy()
    feat_df["Return_1d"] = feat_df["Close"].pct_change(1)
    feat_df["MA_5"] = feat_df["Close"].rolling(window=5, min_periods=5).mean()
    feat_df["MA_20"] = feat_df["Close"].rolling(window=20, min_periods=20).mean()
    feat_df["Volatility_10"] = feat_df["Return_1d"].rolling(window=10, min_periods=10).std()
    feat_df["Volume_Log"] = np.log1p(feat_df["Volume"].clip(lower=0.0))
    # [1차]: 초기 19일간 이동평균 계산 불가로 발생하는 NaN 행을 제거합니다.
    # [2차]: 20일 평균을 계산할 수 없는 맨 앞 빈칸 날짜들은 깔끔하게 잘라냅니다.
    feat_df = feat_df.dropna().reset_index(drop=True)
    return feat_df


# [1차]: 시계열 DataFrame을 셔플 없이 시간 순서대로 Train / Validation / Test로 분할합니다.
# [2차]: 과거 70% -> 중간 10% -> 최근 20% 순서대로 시간의 흐름을 칼같이 지켜 자릅니다(절대 섞지 않음!).
def split_timeseries_chronological(
    df: pd.DataFrame,
    ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """시계열 데이터를 셔플 없이 시간순으로 Train / Validation / Test 분할합니다."""
    if not np.isclose(sum(ratios), 1.0, atol=1e-6):
        raise ValueError(f"분할 비율 합은 1.0이어야 합니다. 현재: {ratios}")
    if "Date" in df.columns and not df["Date"].is_monotonic_increasing:
        raise ValueError("Data Leakage 방지 위반: 시계열 데이터가 시간순으로 정렬되어 있지 않습니다.")

    n_total = len(df)
    if n_total < 50:
        raise ValueError(f"시계열 샘플 수가 너무 적습니다: {n_total}")

    train_end = int(n_total * ratios[0])
    val_end = train_end + int(n_total * ratios[1])

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)
    return train_df, val_df, test_df


# [1차]: MinMaxScaler.fit()을 오직 Train 구간에만 수행하고, Validation/Test에는 transform()만 적용합니다.
# [2차]: '줄자 눈금(최솟값~최댓값)'은 오직 과거 학습 구간에서만 만들고, 미래 구간은 그 줄자로 재기만 해서 미래 정보 누수를 막습니다.
def fit_transform_leak_free(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]:
    """Scaler.fit()을 오직 Train 구간에만 수행하여 Data Leakage를 원천 차단합니다."""
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=np.float64))
    val_scaled = scaler.transform(val_df[feature_cols].to_numpy(dtype=np.float64))
    test_scaled = scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float64))
    return train_scaled, val_scaled, test_scaled, scaler


# [1차]: 과거 [t-W .. t-1] 구간을 입력 X로, 시점 t의 가격(direct) 또는 가격 변화량(delta)을 정답 y로 묶습니다.
# [2차]: 직전 20일치 차트를 한 장의 문제 카드로 만들고, 바로 다음 날 주가(또는 등락폭)를 뒷면 정답으로 적습니다.
def create_sliding_windows(
    scaled_features: np.ndarray,
    raw_close: np.ndarray,
    window_size: int,
    target_mode: str = "direct",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Look-ahead Bias 없이 과거 [t-W .. t-1] 입력으로 시점 t를 예측하는 윈도우를 생성합니다.

    Returns:
        X: (N, window_size, n_features)
        y: (N,) - direct 모드면 scaled_features[t, 0], delta 모드면 raw_close[t] - raw_close[t-1]
        prev_close: (N,) - 시점 t-1의 실제 원 스케일 종가 (delta 역변환 및 기준점 확인용)
    """
    if len(scaled_features) <= window_size:
        raise ValueError(
            f"데이터 길이({len(scaled_features)})가 window_size({window_size})보다 커야 합니다."
        )
    if target_mode not in ("direct", "delta"):
        raise ValueError(f"지원하지 않는 target_mode입니다: {target_mode}")

    x_list: List[np.ndarray] = []
    y_list: List[float] = []
    prev_list: List[float] = []

    # [1차]: 시점 t를 window_size부터 끝까지 한 칸씩 밀며 [t-W : t] 슬라이싱으로 미래값 혼입을 원천 차단합니다.
    # [2차]: 20칸짜리 창틀을 하루씩 오른쪽으로 밀면서, 창틀 안에는 반드시 '어제까지'의 데이터만 들어가게 합니다.
    for t in range(window_size, len(scaled_features)):
        x_list.append(scaled_features[t - window_size : t])
        prev_list.append(float(raw_close[t - 1]))
        if target_mode == "direct":
            y_list.append(float(scaled_features[t, 0]))
        else:
            y_list.append(float(raw_close[t] - raw_close[t - 1]))

    return (
        np.asarray(x_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(prev_list, dtype=np.float64),
    )
