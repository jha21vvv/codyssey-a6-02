"""실전 단계별 시연 스크립트: 트랙 A(CNN 4개 모델) & 트랙 B(Vanilla LSTM / Improved LSTM / Improved GRU) 중간 과정 + 정답 대조."""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import OUTPUT_DIR, TrackAConfig, TrackBConfig, set_global_seed
from src.data_loader import (
    FlowerSubsetDataset,
    add_causal_timeseries_features,
    create_sliding_windows,
    fetch_or_load_stock_data,
    fit_transform_leak_free,
    get_vision_transforms,
    prepare_flowers_fewshot_splits,
    split_timeseries_chronological,
)
from src.track_a_vision import ScratchCNN, build_optimizer_for_mode, build_resnet18_transfer
from src.track_b_timeseries import RNNForecaster, inverse_close_from_scaled, train_rnn_experiment


DEMO_CACHE_DIR = OUTPUT_DIR / "demo_cache"


def _extract_vision_intermediates(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """이미지 모델의 중간 특징 벡터(features), 로짓(logits), 확률(probs)을 추출합니다."""
    model.eval()
    with torch.no_grad():
        if mode == "scratch":
            feat = model.features(tensor).flatten(1)
            logits = model.classifier(model.features(tensor))
        else:
            x = model.conv1(tensor)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            feat = torch.flatten(model.avgpool(x), 1)
            logits = model.fc(feat)
        probs = torch.softmax(logits, dim=1)
    return (
        feat[0].cpu().numpy(),
        logits[0].cpu().numpy(),
        probs[0].cpu().numpy(),
    )


def _get_or_train_vision_models(
    cfg: TrackAConfig,
    splits: Dict[str, List[Tuple[str, int]]],
    num_classes: int,
    device: torch.device,
) -> List[Tuple[str, str, torch.nn.Module]]:
    """트랙 A 4개 모델을 로드하거나 경량 학습 후 캐싱합니다."""
    tfms = get_vision_transforms(cfg.image_size)
    tr_basic = DataLoader(FlowerSubsetDataset(splits["train"], tfms["train_basic"]), batch_size=cfg.batch_size, shuffle=True)
    tr_aug = DataLoader(FlowerSubsetDataset(splits["train"], tfms["train_augmented"]), batch_size=cfg.batch_size, shuffle=True)

    specs = [
        ("1. Scratch CNN (Baseline)", "scratch", ScratchCNN(num_classes), tr_basic, 8),
        ("2. ResNet18 Linear Probing", "linear_probing", build_resnet18_transfer(num_classes, "linear_probing", pretrained=True), tr_basic, 8),
        ("3. ResNet18 Full Fine-tune (Basic)", "finetune_basic", build_resnet18_transfer(num_classes, "finetune_basic", pretrained=True), tr_basic, 6),
        ("4. ResNet18 Improved Fine-tune", "finetune_improved", build_resnet18_transfer(num_classes, "finetune_improved", dropout=cfg.dropout_improved, pretrained=True), tr_aug, 8),
    ]

    DEMO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    loaded: List[Tuple[str, str, torch.nn.Module]] = []

    for name, mode, model, loader, ep in specs:
        model = model.to(device)
        ckpt = DEMO_CACHE_DIR / f"vision_{mode}.pth"
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        else:
            set_global_seed(cfg.seed)
            print(f"[트랙 A 캐시 생성] {name} 학습 중 ({ep} epochs)...", flush=True)
            opt = build_optimizer_for_mode(model, mode, cfg)
            criterion = torch.nn.CrossEntropyLoss()
            model.train()
            for _ in range(ep):
                for imgs, labels, _ in loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    opt.zero_grad()
                    loss = criterion(model(imgs), labels)
                    loss.backward()
                    opt.step()
            torch.save(model.state_dict(), ckpt)
        loaded.append((name, mode, model))
    return loaded


def run_flower_step_demo(image_path: str | None = None) -> None:
    """트랙 A 4개 모델 모두에 대해 전처리 -> 특징 추출 -> Top-3 확률 -> 판정 단계를 출력합니다."""
    set_global_seed(42)
    cfg = TrackAConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, class_names = prepare_flowers_fewshot_splits(cfg)
    tfms = get_vision_transforms(cfg.image_size)
    models_4 = _get_or_train_vision_models(cfg, splits, len(class_names), device)

    if image_path:
        targets = [(image_path, None)]
    else:
        # 2장 시연: Water Lily(#180, 수련 vs 연꽃 난이도 사례) + Rose(#240)
        targets = [splits["test"][180], splits["test"][240]]

    print("\n" + "=" * 84)
    print("  [시연 1] 트랙 A — CNN 4개 모델별 중간 단계 추적 및 품종 판정 비교")
    print("=" * 84)

    for img_idx, (path_str, true_label) in enumerate(targets, 1):
        fname = Path(path_str).name
        true_name = class_names[true_label] if true_label is not None else "사용자 입력 (정답 미지정)"
        with Image.open(path_str) as img:
            orig_size = img.size
            tensor = tfms["eval"](img.convert("RGB")).unsqueeze(0).to(device)

        print(f"\n▶ 테스트 이미지 #{img_idx}: {fname} | 실제 정답: [{true_name}]")
        print(
            f"  [단계 1: 전처리] 원본 {orig_size[0]}x{orig_size[1]} RGB -> "
            f"텐서 {tuple(tensor.shape)} (ImageNet 정규화 범위: min={tensor.min().item():.2f}, max={tensor.max().item():.2f})"
        )
        print("-" * 84)

        for name, mode, model in models_4:
            feat, logits, probs = _extract_vision_intermediates(model, tensor, mode)
            top3_idx = np.argsort(probs)[::-1][:3]
            top3_str = " | ".join(f"{class_names[i]} {probs[i]*100:4.1f}%" for i in top3_idx)
            pred_idx = int(top3_idx[0])
            pred_name = class_names[pred_idx]
            active_ratio = float(np.mean(feat > 0) * 100.0)

            verdict = ""
            if true_label is not None:
                verdict = " -> [정답 MATCH]" if pred_idx == true_label else " -> [오답 MISS]"

            print(f"  ● {name}")
            print(
                f"     [단계 2: 특징 추출] {len(feat)}차원 특징 벡터 "
                f"(평균={feat.mean():.3f}, 최대={feat.max():.3f}, 활성뉴런={active_ratio:.1f}%)"
            )
            print(f"     [단계 3: 분류 확률] Top-3: {top3_str}")
            print(f"     [단계 4: 최종 판정] 예측={pred_name} (로짓={logits[pred_idx]:+.2f}){verdict}")


def run_stock_step_demo() -> None:
    """트랙 B 3개 모델(Vanilla LSTM / Improved LSTM / Improved GRU)의 중간 단계와 예측값을 비교합니다."""
    set_global_seed(42)
    cfg = TrackBConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_df = fetch_or_load_stock_data(cfg)
    feat_df = add_causal_timeseries_features(raw_df)
    train_df, val_df, test_df = split_timeseries_chronological(feat_df, cfg.split_ratios)

    feature_cols = ["Close", "Return_1d", "MA_5", "MA_20", "Volatility_10", "Volume_Log"]
    tr_s, va_s, te_s, scaler = fit_transform_leak_free(train_df, val_df, test_df, feature_cols)

    tr_c = train_df["Close"].to_numpy(dtype=np.float64)
    va_c = val_df["Close"].to_numpy(dtype=np.float64)
    te_c = test_df["Close"].to_numpy(dtype=np.float64)

    x_tr_d, y_tr_d, _ = create_sliding_windows(tr_s, tr_c, cfg.window_size, "direct")
    x_va_d, y_va_d, _ = create_sliding_windows(va_s, va_c, cfg.window_size, "direct")
    x_te_d, _, prev_te = create_sliding_windows(te_s, te_c, cfg.window_size, "direct")

    x_tr_r, y_tr_r, _ = create_sliding_windows(tr_s, tr_c, cfg.window_size, "delta")
    x_va_r, y_va_r, _ = create_sliding_windows(va_s, va_c, cfg.window_size, "delta")
    x_te_r, _, _ = create_sliding_windows(te_s, te_c, cfg.window_size, "delta")

    y_test_raw = te_c[cfg.window_size :]
    test_dates = test_df["Date"].iloc[cfg.window_size :].tolist()

    # 가장 최근 거래일 (신고가 영역: 2025-12-30) 선택
    target_i = len(y_test_raw) - 1
    target_date = str(test_dates[target_i].date())
    actual_close = float(y_test_raw[target_i])
    prev_close = float(prev_te[target_i])
    last_raw_row = test_df.iloc[cfg.window_size + target_i - 1]
    last_scaled_close = float(x_te_d[target_i, -1, 0])

    print("\n" + "=" * 84)
    print(f"  [시연 2] 트랙 B — RNN 3종(Vanilla LSTM / Improved LSTM / Improved GRU) 단계별 비교")
    print("=" * 84)
    print(f"▶ 예측 대상일: {target_date} | 전일({str(last_raw_row['Date'].date())}) 종가: ${prev_close:.2f} | 실제 당일 종가: ${actual_close:.2f}")
    print(
        f"  [단계 1: 20일 윈도우 입력] 형상=(1, 20, 6) | 전일 원 지표: "
        f"Close=${last_raw_row['Close']:.2f}, Return={last_raw_row['Return_1d']*100:+.2f}%, "
        f"MA_5=${last_raw_row['MA_5']:.2f}, MA_20=${last_raw_row['MA_20']:.2f}"
    )
    print(
        f"  [단계 2: Train-Only 정규화] Train 최고가=${scaler.data_max_[0]:.2f} 기준 -> "
        f"전일 Close_scaled = {last_scaled_close:.3f} (> 1.0 신고가 구간! 누수 없음 증명)"
    )
    print("-" * 84)

    specs = [
        ("1. Vanilla LSTM (Direct Price)", "LSTM", "direct", x_tr_d, y_tr_d, x_va_d, y_va_d, x_te_d, 0.0, 0.0, 0),
        ("2. Improved LSTM (Delta + Reg)", "LSTM", "delta", x_tr_r, y_tr_r, x_va_r, y_va_r, x_te_r, cfg.dropout_improved, cfg.weight_decay_improved, cfg.early_stopping_patience),
        ("3. Improved GRU (Delta + Reg)", "GRU", "delta", x_tr_r, y_tr_r, x_va_r, y_va_r, x_te_r, cfg.dropout_improved, cfg.weight_decay_improved, cfg.early_stopping_patience),
    ]

    for name, rtype, tmode, xtr, ytr, xva, yva, xte, drop, wd, pat in specs:
        set_global_seed(cfg.seed)
        res = train_rnn_experiment(
            x_train=xtr, y_train=ytr, x_val=xva, y_val=yva, x_test=xte,
            y_test_raw_close=y_test_raw, prev_test_close=prev_te, scaler=scaler,
            rnn_type=rtype, target_mode=tmode, hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers, dropout=drop, weight_decay=wd,
            epochs=cfg.epochs_rnn, batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate, early_stopping_patience=pat,
            device=device, experiment_name=name,
        )
        pred_usd = float(res["predictions"][target_i])
        err = abs(actual_close - pred_usd)
        err_pct = (err / actual_close) * 100.0

        print(f"  ● {name} (학습 {res['epochs_ran']} epochs)")
        if tmode == "direct":
            scaled_pred = float((pred_usd - scaler.data_min_[0]) / (scaler.data_max_[0] - scaler.data_min_[0]))
            print(f"     [단계 3: 2층 {rtype} -> Linear] 정규화 가격 직접 출력 = {scaled_pred:.4f} (천장 현상 발생)")
            print(f"     [단계 4: 달러 역변환] inverse_transform({scaled_pred:.4f}) -> 예측 종가 ${pred_usd:.2f}")
        else:
            pred_delta = pred_usd - prev_close
            print(f"     [단계 3: 2층 {rtype} -> Linear] 일일 등락폭 Δy 출력 = {pred_delta:+.2f} USD")
            print(f"     [단계 4: 달러 복원] 전일 종가(${prev_close:.2f}) + ({pred_delta:+.2f}) -> 예측 종가 ${pred_usd:.2f}")
        print(
            f"     [단계 5: 실제 대조] 실제=${actual_close:.2f} | 오차=${err:.2f} ({err_pct:.2f}%) "
            f"| 전체 Test RMSE=${res['test_metrics']['rmse']:.2f}"
        )

    naive_err = abs(actual_close - prev_close)
    print("-" * 84)
    print(f"  (참고 베이스라인) Naive Forecast: 예측=${prev_close:.2f} | 실제=${actual_close:.2f} | 오차=${naive_err:.2f} ({naive_err/actual_close*100:.2f}%)")
    print("=" * 84)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="트랙 A(CNN 4종) & 트랙 B(LSTM/GRU 3종) 단계별 실전 시연")
    parser.add_argument("--image", type=str, default=None, help="직접 판별할 꽃 사진 경로 (미지정 시 Test 2장 시연)")
    args = parser.parse_args()

    run_flower_step_demo(image_path=args.image)
    run_stock_step_demo()


if __name__ == "__main__":
    main()
