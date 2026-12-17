"""네트워크/대용량 다운로드 없이 로컬에서 초고속 실행되는 파이프라인 단위 테스트."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.config import TrackAConfig, TrackBConfig
from src.data_loader import (
    add_causal_timeseries_features,
    create_sliding_windows,
    fetch_or_load_stock_data,
    fit_transform_leak_free,
    prepare_flowers_fewshot_splits,
    split_timeseries_chronological,
)
from src.diagnosis import (
    compute_accuracy_gain_pct,
    compute_improvement_pct,
    diagnose_bias_variance,
    summarize_error_tags,
)
from src.track_a_vision import (
    ScratchCNN,
    build_resnet18_transfer,
    count_trainable_parameters,
)
from src.track_b_timeseries import (
    RNNForecaster,
    evaluate_regression_metrics,
    predict_ema,
    predict_linear_regression_lag,
    predict_naive,
    predict_sma,
    run_all_baselines,
)


class TestDataLeakageAndSplits(unittest.TestCase):
    """데이터 분할 및 Data Leakage 방지 원칙 검증 테스트."""

    def _make_synthetic_df(self, n: int = 120) -> pd.DataFrame:
        dates = pd.date_range("2022-01-01", periods=n, freq="D")
        close = np.linspace(100.0, 220.0, n) + np.sin(np.arange(n) * 0.2) * 3.0
        return pd.DataFrame(
            {
                "Date": dates,
                "Open": close - 0.5,
                "High": close + 1.0,
                "Low": close - 1.0,
                "Close": close,
                "Volume": np.full(n, 1_000_000.0),
            }
        )

    def test_fewshot_limit_enforced(self) -> None:
        cfg = TrackAConfig(train_per_class=50)
        with self.assertRaises(ValueError):
            prepare_flowers_fewshot_splits(cfg)

    def test_chronological_split_order_and_ratios(self) -> None:
        df = self._make_synthetic_df(100)
        tr, va, te = split_timeseries_chronological(df, (0.7, 0.1, 0.2))
        self.assertEqual(len(tr), 70)
        self.assertEqual(len(va), 10)
        self.assertEqual(len(te), 20)
        self.assertLess(tr["Date"].iloc[-1], va["Date"].iloc[0])
        self.assertLess(va["Date"].iloc[-1], te["Date"].iloc[0])

        with self.assertRaises(ValueError):
            split_timeseries_chronological(df, (0.6, 0.2, 0.3))

        shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        with self.assertRaises(ValueError):
            split_timeseries_chronological(shuffled, (0.7, 0.1, 0.2))

    def test_leak_free_scaler_fits_train_only(self) -> None:
        df = self._make_synthetic_df(100)
        tr, va, te = split_timeseries_chronological(df, (0.7, 0.1, 0.2))
        tr_s, va_s, te_s, scaler = fit_transform_leak_free(tr, va, te, ["Close"])
        # Train 최대값은 1.0, Test에는 Train보다 큰 주가가 있으므로 Test scaled 최대값이 1.0 초과해야 누수 없음
        self.assertAlmostEqual(float(np.max(tr_s)), 1.0, places=5)
        self.assertGreater(float(np.max(te_s)), 1.0)
        self.assertAlmostEqual(float(scaler.data_max_[0]), float(tr["Close"].max()), places=5)

    def test_sliding_window_no_lookahead(self) -> None:
        arr = np.arange(30, dtype=np.float32).reshape(30, 1)
        raw = np.arange(100, 130, dtype=np.float64)
        x_d, y_d, prev_d = create_sliding_windows(arr, raw, window_size=5, target_mode="direct")
        self.assertEqual(x_d.shape, (25, 5, 1))
        np.testing.assert_array_equal(x_d[0, :, 0], np.array([0, 1, 2, 3, 4], dtype=np.float32))
        self.assertEqual(float(y_d[0]), 5.0)
        self.assertEqual(float(prev_d[0]), 104.0)

        x_r, y_r, _ = create_sliding_windows(arr, raw, window_size=5, target_mode="delta")
        self.assertEqual(x_r.shape, (25, 5, 1))
        self.assertAlmostEqual(float(y_r[0]), 1.0, places=5)

    def test_causal_features_no_future_leak(self) -> None:
        df1 = self._make_synthetic_df(60)
        df2 = df1.copy()
        df2.loc[50:, "Close"] = 9999.0
        f1 = add_causal_timeseries_features(df1)
        f2 = add_causal_timeseries_features(df2)
        # 인덱스 50 이전 시점의 피쳐는 미래 값 변경에 전혀 영향을 받지 않아야 함
        cutoff = 50 - 19  # rolling(20) dropna offset
        pd.testing.assert_frame_equal(f1.iloc[:cutoff], f2.iloc[:cutoff])

    def test_offline_csv_fallback_no_network(self) -> None:
        df = self._make_synthetic_df(60)
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "mock_aapl.csv"
            df.to_csv(csv_path, index=False, encoding="utf-8")
            cfg = TrackBConfig(ticker="MOCK")
            loaded = fetch_or_load_stock_data(cfg, csv_path=csv_path)
            self.assertEqual(len(loaded), 60)


class TestModelsAndMetrics(unittest.TestCase):
    """트랙 A/B 모델 구조, 베이스라인 수식 및 진단 로직 테스트."""

    def test_regression_metrics_and_zero_guard(self) -> None:
        y_true = np.array([100.0, 200.0, 0.0])
        y_pred = np.array([110.0, 190.0, 0.0])
        m = evaluate_regression_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["mae"], 20.0 / 3.0, places=3)
        self.assertFalse(np.isnan(m["mape"]))
        self.assertFalse(np.isinf(m["mape"]))

    def test_baselines_exact_formulas(self) -> None:
        series = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        naive = predict_naive(series, start_idx=3)
        np.testing.assert_array_equal(naive, np.array([30.0, 40.0, 50.0]))

        sma = predict_sma(series, start_idx=3, window=3)
        np.testing.assert_array_equal(sma, np.array([20.0, 30.0, 40.0]))

        ema = predict_ema(series, start_idx=3, alpha=0.5)
        self.assertEqual(len(ema), 3)

        lr_pred = predict_linear_regression_lag(series, series, start_idx=3, n_lags=2)
        np.testing.assert_allclose(lr_pred, np.array([40.0, 50.0, 60.0]), atol=1e-4)

    def test_run_all_baselines_structure(self) -> None:
        cfg = TrackBConfig(window_size=20)
        train_c = np.linspace(100.0, 150.0, 80)
        test_c = np.linspace(150.0, 180.0, 50)
        metrics, preds = run_all_baselines(train_c, test_c, cfg)
        self.assertIn("Naive Forecast", metrics)
        self.assertIn("SMA (w=5)", metrics)
        self.assertIn("EMA (a=0.3)", metrics)
        self.assertIn("Linear Regression (lag=5)", metrics)
        for p in preds.values():
            self.assertEqual(len(p), 30)

    def test_vision_transfer_modes_freezing(self) -> None:
        scratch = ScratchCNN(num_classes=8)
        out = scratch(torch.randn(2, 3, 64, 64))
        self.assertEqual(tuple(out.shape), (2, 8))

        lp = build_resnet18_transfer(8, mode="linear_probing", pretrained=False)
        lp_train, lp_total = count_trainable_parameters(lp)
        self.assertEqual(lp_train, 512 * 8 + 8)
        self.assertGreater(lp_total, lp_train)

        fb = build_resnet18_transfer(8, mode="finetune_basic", pretrained=False)
        fb_train, fb_total = count_trainable_parameters(fb)
        self.assertEqual(fb_train, fb_total)

        fi = build_resnet18_transfer(8, mode="finetune_improved", pretrained=False)
        fi_train, fi_total = count_trainable_parameters(fi)
        self.assertGreater(fi_train, lp_train)
        self.assertLess(fi_train, fb_total)

    def test_rnn_forecaster_forward_shapes(self) -> None:
        for rtype in ("LSTM", "GRU"):
            model = RNNForecaster(input_size=6, hidden_size=16, num_layers=2, rnn_type=rtype, dropout=0.2)
            out = model(torch.randn(4, 20, 6))
            self.assertEqual(tuple(out.shape), (4,))

    def test_diagnosis_and_error_tags(self) -> None:
        hb = diagnose_bias_variance([1.5, 1.4], [1.6, 1.5], high_loss_threshold=1.0)
        self.assertIn("High Bias", hb["diagnosis"])

        hv = diagnose_bias_variance([0.5, 0.05], [0.8, 0.9], high_loss_threshold=1.0, gap_ratio_threshold=0.4)
        self.assertIn("High Variance", hv["diagnosis"])

        gf = diagnose_bias_variance([0.6, 0.25], [0.65, 0.30], high_loss_threshold=1.0, gap_ratio_threshold=0.4)
        self.assertIn("Balanced", gf["diagnosis"])

        self.assertAlmostEqual(compute_improvement_pct(10.0, 4.0), 60.0)
        self.assertAlmostEqual(compute_accuracy_gain_pct(0.5, 0.9), 80.0)

        summary = summarize_error_tags([{"tag": "클래스 유사성"}, {"tag": "클래스 유사성"}, {"tag": "배경/잡음"}])
        self.assertEqual(summary["total_misclassified_analyzed"], 3)
        self.assertEqual(summary["tag_breakdown"][0]["tag"], "클래스 유사성")
        self.assertEqual(summary["tag_breakdown"][0]["count"], 2)


if __name__ == "__main__":
    unittest.main()
