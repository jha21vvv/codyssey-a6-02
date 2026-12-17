"""트랙 A(Few-shot 전이 학습) & 트랙 B(시계열 예측) 통합 실험 실행 파이프라인."""

# [1차]: 결과 직렬화(json), 경로(Path), 표준출력 인코딩 설정(sys), 타입 힌트를 임포트합니다.
# [2차]: 최종 성적표를 JSON 파일로 저장하고 한글 로그를 깔끔하게 출력하기 위한 기본 도구를 불러옵니다.
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import OUTPUT_DIR, TrackAConfig, TrackBConfig, ensure_directories, set_global_seed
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
from src.diagnosis import compute_accuracy_gain_pct
from src.track_a_vision import (
    ScratchCNN,
    build_optimizer_for_mode,
    build_resnet18_transfer,
    train_vision_experiment,
)
from src.track_b_timeseries import (
    build_baseline_comparison_summary,
    run_all_baselines,
    train_rnn_experiment,
)
from src.visualizer import (
    plot_baseline_comparison_bars,
    plot_misclassified_gallery,
    plot_timeseries_pred_vs_actual,
    plot_train_validation_loss_curves,
)


# [1차]: 트랙 A의 데이터 분할 -> 4개 모델 순차 학습 -> 개선율 및 오분류 교정 건수 집계를 수행합니다.
# [2차]: 꽃 분류 4단계(직접 학습 -> 동결 전이 -> 기본 미세조정 -> 개선 미세조정) 전체 대회를 지휘하는 감독 함수입니다.
def run_track_a(config: TrackAConfig, device: torch.device) -> Dict[str, Any]:
    """트랙 A 전체 4단계 실험(Scratch -> Linear Probing -> Fine-tune Basic -> Improved)을 실행합니다."""
    splits, class_names = prepare_flowers_fewshot_splits(config)
    tfms = get_vision_transforms(config.image_size)
    num_classes = len(class_names)

    # [1차]: 기본 학습, 증강 학습, Validation, Test용 DataLoader 4종을 구성합니다.
    # [2차]: 연습용(원본/증강), 모의고사용, 수능용 사진 배달부 4명을 각각 배치합니다.
    train_basic_loader = DataLoader(
        FlowerSubsetDataset(splits["train"], tfms["train_basic"]),
        batch_size=config.batch_size,
        shuffle=True,
    )
    train_aug_loader = DataLoader(
        FlowerSubsetDataset(splits["train"], tfms["train_augmented"]),
        batch_size=config.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        FlowerSubsetDataset(splits["validation"], tfms["eval"]),
        batch_size=config.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        FlowerSubsetDataset(splits["test"], tfms["eval"]),
        batch_size=config.batch_size,
        shuffle=False,
    )

    # [1차]: 4가지 비교 실험의 (이름, 모드, 모델, 학습 로더, 에폭 수) 명세를 리스트로 정의합니다.
    # [2차]: 대회에 출전할 4명의 선수 명단과 각자 사용할 교과서·훈련 기간을 적어둡니다.
    experiments = [
        (
            "1. Scratch CNN (Baseline)",
            "scratch",
            ScratchCNN(num_classes),
            train_basic_loader,
            config.epochs_scratch,
        ),
        (
            "2. ResNet18 Linear Probing",
            "linear_probing",
            build_resnet18_transfer(num_classes, mode="linear_probing", pretrained=True),
            train_basic_loader,
            config.epochs_linear,
        ),
        (
            "3. ResNet18 Full Fine-tune (Basic)",
            "finetune_basic",
            build_resnet18_transfer(num_classes, mode="finetune_basic", pretrained=True),
            train_basic_loader,
            config.epochs_finetune_basic,
        ),
        (
            "4. ResNet18 Improved Fine-tune",
            "finetune_improved",
            build_resnet18_transfer(
                num_classes,
                mode="finetune_improved",
                dropout=config.dropout_improved,
                pretrained=True,
            ),
            train_aug_loader,
            config.epochs_finetune_improved,
        ),
    ]

    results: List[Dict[str, Any]] = []
    for name, mode, model, tr_loader, epochs in experiments:
        # [1차]: 각 실험 시작 전 시드를 동일하게 초기화해 공정한 비교 조건을 보장합니다.
        # [2차]: 선수마다 공정하게 같은 출발선에서 뛰도록 주사위를 매번 리셋합니다.
        set_global_seed(config.seed)
        print(f"[Track A] 실행 중: {name} (epochs={epochs})...", flush=True)
        optimizer = build_optimizer_for_mode(model, mode, config)
        res = train_vision_experiment(
            model=model,
            train_loader=tr_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            class_names=class_names,
            epochs=epochs,
            optimizer=optimizer,
            device=device,
            experiment_name=name,
        )
        print(
            f"  -> Test Acc: {res['test_acc']*100:.2f}% | Test Loss: {res['test_loss']:.4f} "
            f"| Misclassified: {res['misclassified_count']} | {res['diagnosis']['diagnosis']}",
            flush=True,
        )
        results.append(res)

    scratch_acc = results[0]["test_acc"]
    best_acc = results[-1]["test_acc"]
    gain_pct = compute_accuracy_gain_pct(scratch_acc, best_acc)

    # [1차]: 최소 30건 이상 오분류가 확보된 Linear Probing 결과를 오차 분석 대상으로 선정합니다.
    # [2차]: 오답 노트를 30건 이상 충분히 분석할 수 있는 개선 전 모델(Linear Probing)을 검수 대상으로 고릅니다.
    error_source = results[1] if results[1]["misclassified_count"] >= 30 else results[0]
    if results[2]["misclassified_count"] >= 30 and results[1]["misclassified_count"] < 30:
        error_source = results[2]

    # [1차]: 기존 오분류 이미지 중 최종 개선 모델이 정답으로 교정한 건수를 집합 차집합으로 계산합니다.
    # [2차]: 예전에 틀렸던 오답들 중, 증강·정규화 개선 모델이 몇 개나 맞히도록 고쳐냈는지 세어봅니다.
    improved_wrong_paths = {s["image_path"] for s in results[-1]["misclassified_samples"]}
    fixed_count = sum(
        1 for s in error_source["misclassified_samples"] if s["image_path"] not in improved_wrong_paths
    )

    return {
        "class_names": class_names,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "train_per_class": config.train_per_class,
        "results": results,
        "scratch_vs_improved_gain_pct": gain_pct,
        "error_analysis_source_model": error_source["experiment_name"],
        "error_analysis_samples": error_source["misclassified_samples"],
        "fixed_by_improved_model_count": fixed_count,
    }


# [1차]: 트랙 B의 데이터 수집 -> 인과 피쳐 생성 -> 7:1:2 분할 -> 베이스라인 선행 평가 -> RNN 3종 학습을 실행합니다.
# [2차]: 주가 예측 대회 전체를 누수 없이 진행하고 통계 모델 vs LSTM/GRU 성적을 공정하게 비교하는 감독 함수입니다.
def run_track_b(config: TrackBConfig, device: torch.device) -> Dict[str, Any]:
    """트랙 B 전체 실험(누수 방지 분할 -> 4대 베이스라인 -> Vanilla LSTM -> Improved LSTM/GRU)을 실행합니다."""
    raw_df = fetch_or_load_stock_data(config)
    feat_df = add_causal_timeseries_features(raw_df)
    train_df, val_df, test_df = split_timeseries_chronological(feat_df, config.split_ratios)

    feature_cols = ["Close", "Return_1d", "MA_5", "MA_20", "Volatility_10", "Volume_Log"]
    train_scaled, val_scaled, test_scaled, scaler = fit_transform_leak_free(
        train_df, val_df, test_df, feature_cols
    )

    train_close = train_df["Close"].to_numpy(dtype=np.float64)
    val_close = val_df["Close"].to_numpy(dtype=np.float64)
    test_close = test_df["Close"].to_numpy(dtype=np.float64)

    # [1차]: 과제 제약사항에 따라 딥러닝 학습 전에 4대 베이스라인 성능을 먼저 측정합니다.
    # [2차]: 딥러닝보다 먼저 통계 베이스라인 4종(8개 설정)의 점수를 기록해 기준선을 세웁니다.
    print("[Track B] 1단계: 4대 베이스라인 선행 평가...", flush=True)
    baseline_metrics, baseline_preds = run_all_baselines(train_close, test_close, config)
    for b_name, b_m in baseline_metrics.items():
        print(f"  -> {b_name:28s} | MAE=${b_m['mae']:.2f} | RMSE=${b_m['rmse']:.2f} | MAPE={b_m['mape']:.2f}%", flush=True)

    # [1차]: Direct 모드(정규화 가격 직접 예측)와 Delta 모드(일일 가격 변화량 예측)용 슬라이딩 윈도우를 생성합니다.
    # [2차]: '절대 가격 맞추기' 문제지와 '등락폭 맞추기' 문제지 두 세트를 미래 누수 없이 각각 만들어 둡니다.
    x_tr_d, y_tr_d, _ = create_sliding_windows(train_scaled, train_close, config.window_size, "direct")
    x_va_d, y_va_d, _ = create_sliding_windows(val_scaled, val_close, config.window_size, "direct")
    x_te_d, _, prev_te_d = create_sliding_windows(test_scaled, test_close, config.window_size, "direct")

    x_tr_r, y_tr_r, _ = create_sliding_windows(train_scaled, train_close, config.window_size, "delta")
    x_va_r, y_va_r, _ = create_sliding_windows(val_scaled, val_close, config.window_size, "delta")
    x_te_r, _, prev_te_r = create_sliding_windows(test_scaled, test_close, config.window_size, "delta")

    y_test_raw = test_close[config.window_size :]
    test_dates = test_df["Date"].iloc[config.window_size :].tolist()

    rnn_specs = [
        ("Vanilla LSTM (Direct Price)", "LSTM", "direct", x_tr_d, y_tr_d, x_va_d, y_va_d, x_te_d, prev_te_d, 0.0, 0.0, 0),
        ("Improved LSTM (Delta + Reg)", "LSTM", "delta", x_tr_r, y_tr_r, x_va_r, y_va_r, x_te_r, prev_te_r, config.dropout_improved, config.weight_decay_improved, config.early_stopping_patience),
        ("Improved GRU (Delta + Reg)", "GRU", "delta", x_tr_r, y_tr_r, x_va_r, y_va_r, x_te_r, prev_te_r, config.dropout_improved, config.weight_decay_improved, config.early_stopping_patience),
    ]

    dl_results: List[Dict[str, Any]] = []
    dl_metrics: Dict[str, Dict[str, float]] = {}
    dl_preds: Dict[str, np.ndarray] = {}

    for name, rtype, tmode, xtr, ytr, xva, yva, xte, prev_te, drop, wd, pat in rnn_specs:
        set_global_seed(config.seed)
        print(f"[Track B] 2단계: {name} 학습 중...", flush=True)
        res = train_rnn_experiment(
            x_train=xtr,
            y_train=ytr,
            x_val=xva,
            y_val=yva,
            x_test=xte,
            y_test_raw_close=y_test_raw,
            prev_test_close=prev_te,
            scaler=scaler,
            rnn_type=rtype,
            target_mode=tmode,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=drop,
            weight_decay=wd,
            epochs=config.epochs_rnn,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            early_stopping_patience=pat,
            device=device,
            experiment_name=name,
        )
        tm = res["test_metrics"]
        print(
            f"  -> {name:28s} | MAE=${tm['mae']:.2f} | RMSE=${tm['rmse']:.2f} "
            f"| MAPE={tm['mape']:.2f}% | {res['diagnosis']['diagnosis']}",
            flush=True,
        )
        dl_results.append(res)
        dl_metrics[name] = tm
        dl_preds[name] = res["predictions"]

    comparison_rows = build_baseline_comparison_summary(baseline_metrics, dl_metrics)

    return {
        "ticker": config.ticker,
        "date_range": {
            "start": str(feat_df["Date"].iloc[0].date()),
            "end": str(feat_df["Date"].iloc[-1].date()),
            "total_days": len(feat_df),
        },
        "split_info": {
            "train_days": len(train_df),
            "validation_days": len(val_df),
            "test_days": len(test_df),
            "test_evaluated_days": len(y_test_raw),
            "train_period": f"{train_df['Date'].iloc[0].date()} ~ {train_df['Date'].iloc[-1].date()}",
            "validation_period": f"{val_df['Date'].iloc[0].date()} ~ {val_df['Date'].iloc[-1].date()}",
            "test_period": f"{test_df['Date'].iloc[0].date()} ~ {test_df['Date'].iloc[-1].date()}",
        },
        "baseline_metrics": baseline_metrics,
        "dl_metrics": dl_metrics,
        "dl_results": dl_results,
        "comparison_rows": comparison_rows,
        "test_dates": test_dates,
        "y_test_raw": y_test_raw,
        "baseline_preds": baseline_preds,
        "dl_preds": dl_preds,
    }


# [1차]: 전체 파이프라인의 CLI 진입점으로 트랙 A/B 실행, 필수 시각화 4종 생성, 결과 JSON 저장을 총괄합니다.
# [2차]: 버튼 하나만 누르면 데이터 준비부터 학습·차트 저장·성적표 기록까지 한 번에 끝내는 메인 스위치입니다.
def main() -> None:
    """트랙 A 및 트랙 B 실험을 실행하고 필수 시각화 4종과 결과 JSON을 저장합니다."""
    # [1차]: Windows 터미널에서 한글 로그 출력 시 cp949 인코딩 오류를 방지하기 위해 UTF-8로 재설정합니다.
    # [2차]: 윈도우 콘솔에서도 한글이 외계어로 깨지지 않도록 출력 통로를 UTF-8로 맞춥니다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ensure_directories()
    set_global_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"실행 디바이스: {device}", flush=True)

    cfg_a = TrackAConfig()
    cfg_b = TrackBConfig()

    track_a = run_track_a(cfg_a, device)
    track_b = run_track_b(cfg_b, device)

    # [1차]: 과제 필수 시각화 4종(Loss 곡선, 예측 vs 실제, 베이스라인 막대그래프, 오분류 갤러리)을 저장합니다.
    # [2차]: 리포트에 들어갈 4장의 핵심 결과 차트 이미지를 outputs/ 전시실에 걸어둡니다.
    plot_train_validation_loss_curves(
        track_a["results"],
        track_b["dl_results"],
        OUTPUT_DIR / "train_val_loss_curves.png",
    )
    plot_timeseries_pred_vs_actual(
        track_b["test_dates"],
        track_b["y_test_raw"],
        track_b["baseline_preds"],
        track_b["dl_preds"],
        OUTPUT_DIR / "ts_pred_vs_actual.png",
    )
    plot_baseline_comparison_bars(
        track_a["results"],
        track_b["baseline_metrics"],
        track_b["dl_metrics"],
        OUTPUT_DIR / "baseline_comparison_bar.png",
    )
    plot_misclassified_gallery(
        track_a["error_analysis_samples"],
        OUTPUT_DIR / "misclassified_gallery.png",
        max_items=36,
        cols=6,
    )

    # [1차]: NumPy 배열을 제외한 모든 정량 지표를 JSON 파일로 직렬화하여 리포트 및 검증 스크립트와 공유합니다.
    # [2차]: 모든 실험 점수와 진단을 나중에 다시 확인하고 검증할 수 있게 깔끔한 JSON 성적표로 저장합니다.
    summary: Dict[str, Any] = {
        "device": str(device),
        "track_a": {
            "class_names": track_a["class_names"],
            "split_sizes": track_a["split_sizes"],
            "train_per_class": track_a["train_per_class"],
            "scratch_vs_improved_gain_pct": track_a["scratch_vs_improved_gain_pct"],
            "error_analysis_source_model": track_a["error_analysis_source_model"],
            "fixed_by_improved_model_count": track_a["fixed_by_improved_model_count"],
            "experiments": [
                {k: v for k, v in r.items() if k != "misclassified_samples"}
                for r in track_a["results"]
            ],
            "error_analysis_samples_top36": track_a["error_analysis_samples"][:36],
        },
        "track_b": {
            "ticker": track_b["ticker"],
            "date_range": track_b["date_range"],
            "split_info": track_b["split_info"],
            "baseline_metrics": track_b["baseline_metrics"],
            "dl_metrics": track_b["dl_metrics"],
            "dl_experiments": [
                {k: v for k, v in r.items() if k != "predictions"}
                for r in track_b["dl_results"]
            ],
            "comparison_rows": track_b["comparison_rows"],
        },
    }

    summary_path = OUTPUT_DIR / "experiment_results.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n전체 파이프라인 완료! 결과 저장: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
