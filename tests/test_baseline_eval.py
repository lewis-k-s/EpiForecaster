from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from evaluation.baseline_eval import (
    _resolve_baseline_models,
    compare_model_metrics_against_baselines,
    run_same_slice_baseline_evaluation,
)
from evaluation.baseline_models import (
    predict_with_exponential_smoothing_fallback,
    predict_with_last_observed_fallback,
    predict_with_sarima_fallback,
    predict_with_sarimax_fallback,
    predict_with_var_fallback,
    predict_with_varmax_fallback,
)
from evaluation.metrics import compute_masked_metrics_numpy


def _read_baseline_granular(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "region_id" in df.columns:
        df["region_id"] = df["region_id"].fillna("").astype(str)
    return df


class _DummyDataConfig:
    def __init__(
        self,
        *,
        history_fraction: float = 1.0,
        horizon_fraction: float = 1.0,
    ) -> None:
        self.run_id = "real"
        self.min_history_observed_fraction = history_fraction
        self.min_horizon_observed_fraction = horizon_fraction

    @staticmethod
    def _resolve(window_length: int, fraction: float) -> dict[str, int]:
        return {
            "cases": int(np.ceil(window_length * fraction)),
            "hospitalizations": int(np.ceil(np.ceil(window_length / 7) * fraction)),
            "deaths": int(np.ceil(window_length * fraction)),
            "wastewater": int(np.ceil(np.ceil(window_length / 7) * fraction)),
        }

    def resolve_min_history_observed_map(
        self, input_window_length: int
    ) -> dict[str, int]:
        return self._resolve(
            input_window_length,
            self.min_history_observed_fraction,
        )

    def resolve_min_horizon_observed_map(self, forecast_horizon: int) -> dict[str, int]:
        return self._resolve(
            forecast_horizon,
            self.min_horizon_observed_fraction,
        )


class _DummyModelConfig:
    def __init__(
        self, *, input_window_length: int = 4, forecast_horizon: int = 3
    ) -> None:
        self.input_window_length = input_window_length
        self.forecast_horizon = forecast_horizon
        self.observation_heads = SimpleNamespace(
            distribution_scale_floor=1.0e-3, censored_location=False
        )


class _DummyTrainingConfig:
    def __init__(self) -> None:
        self.loss = None
        self.crossval_manifest_path = None


class _DummyConfig:
    def __init__(
        self,
        *,
        history_fraction: float = 1.0,
        horizon_fraction: float = 1.0,
        input_window_length: int = 4,
        forecast_horizon: int = 3,
    ) -> None:
        self.data = _DummyDataConfig(
            history_fraction=history_fraction,
            horizon_fraction=horizon_fraction,
        )
        self.model = _DummyModelConfig(
            input_window_length=input_window_length,
            forecast_horizon=forecast_horizon,
        )
        self.training = _DummyTrainingConfig()


class _DummyDataset:
    def __init__(
        self,
        *,
        T: int = 40,
        N: int = 2,
        config: _DummyConfig | None = None,
        masks: dict[str, np.ndarray] | None = None,
    ):
        self.config = config or _DummyConfig()
        self.time_range = (0, T)
        self.mobility_lags: list[int] = []
        self._temporal_coords = list(range(T))
        self.target_nodes = list(range(N))
        self.temporal_covariates = torch.arange(T * 3, dtype=torch.float32).reshape(
            T, 3
        )
        self._dataset = None

        values = np.linspace(0.1, 2.0, T * N, dtype=np.float64).reshape(T, N)
        default_mask = np.ones((T, N), dtype=np.float64)
        masks = masks or {}
        hosp_mask = masks.get("hospitalizations", default_mask)
        ww_mask = masks.get("wastewater", default_mask)
        cases_mask = masks.get("cases", default_mask)
        deaths_mask = masks.get("deaths", default_mask)

        self.precomputed_hosp = torch.tensor(values, dtype=torch.float32)
        self.precomputed_hosp_mask = torch.tensor(hosp_mask, dtype=torch.float32)
        self.precomputed_ww = torch.tensor(values + 0.2, dtype=torch.float32)
        self.precomputed_ww_mask = torch.tensor(ww_mask, dtype=torch.float32)
        self.precomputed_cases_target = torch.tensor(values + 0.4, dtype=torch.float32)
        self.precomputed_cases_mask = torch.tensor(cases_mask, dtype=torch.float32)
        self.precomputed_deaths = torch.tensor(values + 0.6, dtype=torch.float32)
        self.precomputed_deaths_mask = torch.tensor(deaths_mask, dtype=torch.float32)


def _weekly_mask(T: int, N: int, *, offset: int = 0) -> np.ndarray:
    mask = np.zeros((T, N), dtype=np.float64)
    mask[offset::7, :] = 1.0
    return mask


class _SameSliceLoader:
    def __init__(self, batches: list[object]) -> None:
        self._batches = batches
        self.dataset = _DummyDataset(T=8, N=2)

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def _make_same_slice_batch() -> SimpleNamespace:
    batch = SimpleNamespace(
        target_node=torch.tensor([0, 1], dtype=torch.long),
        window_start=torch.tensor([0, 1], dtype=torch.long),
        hosp_hist=torch.tensor(
            [
                [[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0]],
                [[2.0, 1.0, 0.0], [3.0, 1.0, 0.0], [4.0, 1.0, 0.0]],
            ],
            dtype=torch.float32,
        ),
        cases_hist=torch.tensor(
            [
                [[1.0, 1.0, 0.0], [1.5, 1.0, 0.0], [2.0, 1.0, 0.0]],
                [[2.0, 1.0, 0.0], [2.5, 1.0, 0.0], [3.0, 1.0, 0.0]],
            ],
            dtype=torch.float32,
        ),
        deaths_hist=torch.tensor(
            [
                [[0.5, 1.0, 0.0], [0.8, 1.0, 0.0], [1.0, 1.0, 0.0]],
                [[1.0, 1.0, 0.0], [1.2, 1.0, 0.0], [1.4, 1.0, 0.0]],
            ],
            dtype=torch.float32,
        ),
        ww_hist=torch.tensor(
            [[0.5, 0.7, 1.0], [1.0, 1.2, 1.4]],
            dtype=torch.float32,
        ),
        ww_hist_mask=torch.ones((2, 3), dtype=torch.float32),
        temporal_covariates=torch.tensor(
            [
                [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
                [[3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]],
            ],
            dtype=torch.float32,
        ),
        hosp_target=torch.tensor([[3.5, 4.0], [4.5, 5.0]], dtype=torch.float32),
        hosp_target_mask=torch.ones((2, 2), dtype=torch.float32),
        cases_target=torch.tensor([[2.5, 3.0], [3.5, 4.0]], dtype=torch.float32),
        cases_target_mask=torch.ones((2, 2), dtype=torch.float32),
        deaths_target=torch.tensor([[1.1, 1.2], [1.5, 1.6]], dtype=torch.float32),
        deaths_target_mask=torch.ones((2, 2), dtype=torch.float32),
        ww_target=torch.tensor([[1.1, 1.2], [1.5, 1.6]], dtype=torch.float32),
        ww_target_mask=torch.ones((2, 2), dtype=torch.float32),
    )
    batch.to = lambda device, **_: batch
    return batch


@pytest.mark.parametrize(
    ("predictor", "fit_attribute", "fallback_reason"),
    [
        (
            predict_with_exponential_smoothing_fallback,
            "_fit_best_exponential_smoothing",
            "exp_smoothing_unavailable",
        ),
        (predict_with_sarima_fallback, None, "sarima_unavailable"),
    ],
    ids=["exp-smoothing", "sarima"],
)
def test_univariate_baseline_reports_failure_when_sparse(
    monkeypatch, predictor, fit_attribute, fallback_reason
):
    if fit_attribute:
        import evaluation.baseline_models as baseline_models

        monkeypatch.setattr(baseline_models, fit_attribute, lambda **kwargs: None)
    train_values = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    train_mask = np.zeros(3, dtype=np.float64)
    result = predictor(
        train_values=train_values,
        train_mask=train_mask,
        horizon=2,
        global_train_median=2.5,
        seasonal_period=7,
    )
    assert result.model_name == "global_median"
    assert result.fit_status == "fallback_global_median"
    assert result.fallback_reason == fallback_reason
    assert np.allclose(result.predictions, np.array([2.5, 2.5], dtype=np.float64))


def test_exp_smoothing_fits_on_simple_seasonal_series():
    train_values = np.array(
        [10, 12, 15, 13, 11, 9, 8, 10, 12, 16, 14, 12, 10, 9, 8, 10, 12, 15, 13, 11],
        dtype=np.float64,
    )
    train_mask = np.ones_like(train_values, dtype=np.float64)
    result = predict_with_exponential_smoothing_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=4,
        global_train_median=float(np.median(train_values)),
        seasonal_period=7,
    )
    assert result.model_name == "exp_smoothing"
    assert result.fit_status == "fit_success"
    assert result.predictions.shape == (4,)
    assert np.all(np.isfinite(result.predictions))


def test_last_observed_baseline_uses_latest_observed_value() -> None:
    train_values = np.array([1.0, 5.0, 3.0, 7.0], dtype=np.float64)
    train_mask = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    result = predict_with_last_observed_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=3,
        global_train_median=2.5,
    )
    assert result.model_name == "last_observed"
    assert result.fit_status == "fit_success"
    assert np.allclose(result.predictions, np.array([3.0, 3.0, 3.0], dtype=np.float64))


def test_sarima_reports_failure_when_fit_returns_huge_finite_forecast(
    monkeypatch,
) -> None:
    import evaluation.baseline_models as baseline_models

    monkeypatch.setattr(
        baseline_models,
        "_fit_best_sarimax",
        lambda **kwargs: (
            np.array([1.0e200, 1.0e200], dtype=np.float64),
            "order=(1, 1, 1);seasonal_order=(0, 0, 0, 7)",
        ),
    )

    train_values = np.array([1.0, 2.0, 3.0, 4.0, 3.5, 3.0, 2.5], dtype=np.float64)
    train_mask = np.ones_like(train_values, dtype=np.float64)
    result = predict_with_sarima_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=2,
        global_train_median=2.5,
        seasonal_period=7,
    )
    # Huge forecast fails the stability guard -> falls back to last observed.
    assert result.model_name == "last_observed"
    assert result.fit_status == "fallback_last_observed"
    assert result.fallback_reason == "sarima_unavailable"
    assert np.allclose(result.predictions, np.array([2.5, 2.5], dtype=np.float64))


def test_var_predicts_jointly():
    rng = np.random.default_rng(42)
    train_values = np.zeros((48, 4), dtype=np.float64)
    train_values[0] = np.array([0.4, 0.2, 0.3, 0.1], dtype=np.float64)
    for step in range(1, train_values.shape[0]):
        prev = train_values[step - 1]
        noise = rng.normal(loc=0.0, scale=0.05, size=4)
        train_values[step, 0] = 0.65 * prev[0] + 0.20 * prev[1] + 0.05 + noise[0]
        train_values[step, 1] = 0.30 * prev[0] + 0.55 * prev[1] + 0.04 + noise[1]
        train_values[step, 2] = 0.35 * prev[0] + 0.45 * prev[2] + 0.06 + noise[2]
        train_values[step, 3] = 0.25 * prev[1] + 0.50 * prev[3] + 0.03 + noise[3]
    train_mask = np.ones_like(train_values, dtype=np.float64)
    target_names = ["hospitalizations", "wastewater", "cases", "deaths"]
    result = predict_with_var_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=3,
        target_names=target_names,
        global_train_medians=np.median(train_values, axis=0),
        seasonal_period=7,
        maxlags=6,
    )
    assert set(result.keys()) == set(target_names)
    for target in target_names:
        pred = result[target]
        assert pred.model_name == "var"
        assert pred.fit_status == "fit_success"
        assert "trend=c" in pred.model_order
        assert pred.predictions.shape == (3,)
        assert np.all(np.isfinite(pred.predictions))


def test_predict_with_var_fallback_matches_canonical_target_order():
    train_values = np.arange(48, dtype=np.float64).reshape(12, 4)
    train_mask = np.ones_like(train_values, dtype=np.float64)
    target_names = ["hospitalizations", "wastewater", "cases", "deaths"]
    result = predict_with_var_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=2,
        target_names=target_names,
        global_train_medians=np.median(train_values, axis=0),
        seasonal_period=7,
        maxlags=4,
    )
    assert list(result) == target_names


def test_var_accepts_fully_missing_target_column_as_zero_history(monkeypatch):
    import evaluation.baseline_models as baseline_models

    captured: dict[str, np.ndarray] = {}

    def _fit_var(train_values, train_mask, horizon, maxlags):
        y = baseline_models._impute_multivariate_for_fit(
            train_values=train_values,
            train_mask=train_mask,
        )
        assert y is not None
        captured["fit_values"] = y
        return np.ones((horizon, train_values.shape[1]), dtype=np.float64), "k_ar=1"

    monkeypatch.setattr(baseline_models, "_fit_var_joint", _fit_var)

    train_values = np.column_stack(
        [
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            np.array([9.0, 9.0, 9.0, 9.0], dtype=np.float64),
            np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float64),
            np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float64),
        ]
    )
    train_mask = np.ones_like(train_values, dtype=np.float64)
    train_mask[:, 1] = 0.0
    target_names = ["hospitalizations", "wastewater", "cases", "deaths"]
    result = predict_with_var_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=2,
        target_names=target_names,
        global_train_medians=np.median(train_values, axis=0),
    )

    assert np.allclose(captured["fit_values"][:, 1], 0.0)
    assert all(pred.fit_status == "fit_success" for pred in result.values())


def test_varmax_passes_mask_calendar_exog(monkeypatch):
    import evaluation.baseline_models as baseline_models

    captured: dict[str, np.ndarray] = {}

    def _fit_varmax(train_values, train_mask, horizon, exog_train, exog_future):
        captured["train_values"] = train_values
        captured["train_mask"] = train_mask
        captured["exog_train"] = exog_train
        captured["exog_future"] = exog_future
        return np.ones(
            (horizon, train_values.shape[1]), dtype=np.float64
        ), "order=(1,0)"

    monkeypatch.setattr(baseline_models, "_fit_varmax_cross_target", _fit_varmax)

    train_values = np.arange(48, dtype=np.float64).reshape(12, 4)
    train_mask = np.ones_like(train_values, dtype=np.float64)
    exog_train = np.ones((12, 7), dtype=np.float64)
    exog_future = np.ones((2, 7), dtype=np.float64) * 2.0
    target_names = ["hospitalizations", "wastewater", "cases", "deaths"]
    result = predict_with_varmax_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=2,
        target_names=target_names,
        global_train_medians=np.median(train_values, axis=0),
        exog_train=exog_train,
        exog_future=exog_future,
    )

    assert np.array_equal(captured["exog_train"], exog_train)
    assert np.array_equal(captured["exog_future"], exog_future)
    assert list(result) == target_names
    assert all(pred.model_name == "varmax" for pred in result.values())
    assert all(pred.fit_status == "fit_success" for pred in result.values())


def test_sarimax_passes_temporal_covariates_and_falls_back(monkeypatch):
    import evaluation.baseline_models as baseline_models

    captured: dict[str, np.ndarray] = {}

    def _fit_sarimax(
        train_values,
        train_mask,
        horizon,
        *,
        exog_train=None,
        exog_future=None,
        **kwargs,
    ):
        captured["exog_train"] = exog_train
        captured["exog_future"] = exog_future
        return (
            np.full(horizon, 0.5, dtype=np.float64),
            "order=(1,0,0);seasonal_order=(0,0,0,7)",
        )

    monkeypatch.setattr(baseline_models, "_fit_best_sarimax", _fit_sarimax)

    train_values = np.arange(20, dtype=np.float64)
    train_mask = np.ones_like(train_values, dtype=np.float64)
    exog_train = np.ones((20, 4), dtype=np.float64)
    exog_future = np.ones((3, 4), dtype=np.float64) * 2.0
    result = predict_with_sarimax_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=3,
        global_train_median=2.5,
        seasonal_period=7,
        exog_train=exog_train,
        exog_future=exog_future,
    )
    assert result.model_name == "sarimax"
    assert result.fit_status == "fit_success"
    np.testing.assert_array_equal(captured["exog_train"], exog_train)
    np.testing.assert_array_equal(captured["exog_future"], exog_future)

    # When the primary SARIMAX fit fails, it falls back to last-observed.
    monkeypatch.setattr(baseline_models, "_fit_best_sarimax", lambda **kwargs: None)
    fallback = predict_with_sarimax_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=3,
        global_train_median=2.5,
        seasonal_period=7,
        exog_train=exog_train,
        exog_future=exog_future,
    )
    assert fallback.model_name == "last_observed"
    assert fallback.fit_status == "fallback_last_observed"
    assert fallback.fallback_reason == "sarimax_unavailable"
    assert np.allclose(fallback.predictions, np.full(3, train_values[-1]))


def test_varmax_all_missing_history_defers_to_fallback() -> None:
    import evaluation.baseline_models as baseline_models

    train_values = np.ones((8, 4), dtype=np.float64)
    train_mask = np.zeros_like(train_values, dtype=np.float64)
    # With no observed target history, the fit cannot proceed and defers to the
    # per-target fallback (which then uses the global median backstop).
    out = baseline_models._fit_varmax_cross_target(
        train_values=train_values,
        train_mask=train_mask,
        horizon=2,
        exog_train=np.zeros((8, 4), dtype=np.float64),
        exog_future=np.zeros((2, 4), dtype=np.float64),
    )
    assert out is None

    target_names = ["hospitalizations", "wastewater", "cases", "deaths"]
    result = predict_with_varmax_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=2,
        target_names=target_names,
        global_train_medians=np.array([1.1, 2.1, 3.1, 4.1], dtype=np.float64),
        exog_train=np.zeros((8, 4), dtype=np.float64),
        exog_future=np.zeros((2, 4), dtype=np.float64),
    )
    for idx, target in enumerate(target_names):
        pred = result[target]
        assert pred.model_name == "global_median"
        assert pred.fit_status == "fallback_global_median"
        assert pred.fallback_reason == "varmax_unavailable"
        assert np.allclose(pred.predictions, np.full(2, [1.1, 2.1, 3.1, 4.1][idx]))


def test_var_reports_failures_when_var_unavailable(monkeypatch):
    import evaluation.baseline_models as baseline_models

    monkeypatch.setattr(baseline_models, "_fit_var_joint", lambda **kwargs: None)

    train_values = np.column_stack(
        [
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64),
            np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float64),
            np.array([4.0, 5.0, 6.0, 7.0], dtype=np.float64),
        ]
    )
    train_mask = np.zeros_like(train_values, dtype=np.float64)
    target_names = ["hospitalizations", "wastewater", "cases", "deaths"]
    result = predict_with_var_fallback(
        train_values=train_values,
        train_mask=train_mask,
        horizon=2,
        target_names=target_names,
        global_train_medians=np.array([1.1, 2.1, 3.1, 4.1], dtype=np.float64),
        seasonal_period=7,
        maxlags=4,
    )
    for target in target_names:
        pred = result[target]
        assert pred.model_name == "global_median"
        assert pred.fit_status == "fallback_global_median"
        assert pred.fallback_reason == "var_unavailable"
        assert np.all(np.isfinite(pred.predictions))


def test_resolve_baseline_model_matrix() -> None:
    cases = [
        (None, ["sarima"]),
        (["last_observed"], ["last_observed"]),
        (["var"], ["var"]),
        (["sarimax"], ["sarimax"]),
        (["sarimax_normal"], ["sarimax_normal"]),
        (
            ["all"],
            [
                "exp_smoothing",
                "last_observed",
                "sarima",
                "sarimax",
                "sarimax_normal",
                "varmax",
            ],
        ),
        (["varmax"], ["varmax"]),
    ]
    for requested, expected in cases:
        assert _resolve_baseline_models(requested) == expected


def test_resolve_baseline_models_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unsupported baseline model"):
        _resolve_baseline_models(["nope"])


def test_masked_metrics_ignore_unobserved_points():
    pred = np.array([[10.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    target = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    mask = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    metrics = compute_masked_metrics_numpy(pred, target, mask)
    assert metrics.observed_count == 1
    assert metrics.effective_count == 1.0
    assert metrics.mae == 0.0
    assert metrics.rmse == 0.0


def test_run_same_slice_baseline_evaluation_writes_eval_aligned_artifacts(
    tmp_path: Path,
    monkeypatch,
):
    loader = _SameSliceLoader([_make_same_slice_batch()])

    import evaluation.baseline_eval as baseline_eval

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (loader, None),
    )

    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path / "same_slice",
        models=["exp_smoothing", "sarima"],
        split="test",
    )

    granular_df = _read_baseline_granular(artifacts["baseline_granular"])
    failures_df = pd.read_csv(artifacts["baseline_failures"])
    assert set(
        [
            "model",
            "selected_model",
            "split",
            "target",
            "node_id",
            "window_start",
            "horizon",
            "target_index",
            "target_date",
        ]
    ).issubset(granular_df.columns)
    assert set(granular_df["model"].unique()) == {"exp_smoothing", "sarima"}
    # SARIMA cannot fit on a 3-point history, so it falls back to last-observed
    # while still being scored as the "sarima" composite method.
    sarima_rows = granular_df[granular_df["model"] == "sarima"]
    assert set(sarima_rows["selected_model"].unique()) == {"last_observed"}
    assert set(failures_df["model"].unique()) == {"sarima"}

    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    assert {"model", "target", "mae_mean", "rmse_mean", "r2_mean"}.issubset(
        aggregate_df.columns
    )
    assert set(aggregate_df["model"].astype(str)) == {"exp_smoothing", "sarima"}
    assert "primary_success_rate_mean" in aggregate_df.columns

    metadata = json.loads(artifacts["baseline_metadata"].read_text(encoding="utf-8"))
    assert metadata["comparison_scope"] == "same_eval_slice"


def test_run_same_slice_baseline_evaluation_supports_last_observed(
    tmp_path: Path,
    monkeypatch,
):
    loader = _SameSliceLoader([_make_same_slice_batch()])

    import evaluation.baseline_eval as baseline_eval

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (loader, None),
    )

    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path / "same_slice_lo",
        models=["last_observed"],
        split="test",
    )

    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    assert set(aggregate_df["model"].astype(str)) == {"last_observed"}


def test_run_same_slice_baseline_evaluation_writes_var_artifacts(
    tmp_path: Path,
    monkeypatch,
):
    loader = _SameSliceLoader([_make_same_slice_batch()])

    import evaluation.baseline_eval as baseline_eval
    import evaluation.baseline_models as baseline_models

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (loader, None),
    )
    monkeypatch.setattr(
        baseline_models,
        "_fit_var_joint",
        lambda train_values, horizon, **kwargs: (
            np.ones((horizon, train_values.shape[1]), dtype=np.float64),
            "k_ar=1",
        ),
    )

    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path / "same_slice_var",
        models=["var"],
        split="test",
    )

    granular_df = _read_baseline_granular(artifacts["baseline_granular"])
    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    usage_df = pd.read_csv(artifacts["baseline_model_usage"])
    metadata = json.loads(artifacts["baseline_metadata"].read_text(encoding="utf-8"))

    assert set(granular_df["model"].unique()) == {"var"}
    assert "selected_model" in granular_df.columns
    assert set(aggregate_df["model"].unique()) == {"var"}
    assert set(aggregate_df["target"].unique()) == {
        "hospitalizations",
        "wastewater",
        "cases",
        "deaths",
    }
    assert set(usage_df["model"].unique()) == {"var"}
    assert metadata["models"] == ["var"]


def test_run_same_slice_baseline_evaluation_writes_varmax_artifacts(
    tmp_path: Path,
    monkeypatch,
):
    batch = _make_same_slice_batch()
    batch.hosp_target_mask = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    batch.ww_target_mask = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32)
    batch.cases_target_mask = torch.tensor(
        [[1.0, 1.0], [0.0, 1.0]], dtype=torch.float32
    )
    batch.deaths_target_mask = torch.tensor(
        [[0.0, 1.0], [1.0, 1.0]], dtype=torch.float32
    )
    loader = _SameSliceLoader([batch])

    import evaluation.baseline_eval as baseline_eval
    import evaluation.baseline_models as baseline_models

    captured: dict[str, np.ndarray] = {}

    def _fit_varmax(train_values, train_mask, horizon, exog_train, exog_future):
        captured.setdefault("exog_train", exog_train.copy())
        captured.setdefault("exog_future", exog_future.copy())
        return (
            np.ones((horizon, train_values.shape[1]), dtype=np.float64),
            "order=(1,0);trend=n",
        )

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (loader, None),
    )
    monkeypatch.setattr(baseline_models, "_fit_varmax_cross_target", _fit_varmax)

    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path / "same_slice_varmax",
        models=["varmax"],
        split="test",
    )

    granular_df = _read_baseline_granular(artifacts["baseline_granular"])
    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    usage_df = pd.read_csv(artifacts["baseline_model_usage"])
    metadata = json.loads(artifacts["baseline_metadata"].read_text(encoding="utf-8"))

    assert set(granular_df["model"].unique()) == {"varmax"}
    assert set(aggregate_df["model"].unique()) == {"varmax"}
    assert set(usage_df["model"].unique()) == {"varmax"}
    assert metadata["models"] == ["varmax"]
    assert captured["exog_train"].shape == (3, 3)
    assert captured["exog_future"].shape == (2, 3)
    np.testing.assert_array_equal(
        captured["exog_train"],
        np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]),
    )
    np.testing.assert_array_equal(
        captured["exog_future"],
        np.array([[9.0, 10.0, 11.0], [12.0, 13.0, 14.0]]),
    )


def test_run_same_slice_baseline_evaluation_var_usage_counts_failures(
    tmp_path: Path,
    monkeypatch,
):
    loader = _SameSliceLoader([_make_same_slice_batch()])

    import evaluation.baseline_eval as baseline_eval
    import evaluation.baseline_models as baseline_models

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (loader, None),
    )
    monkeypatch.setattr(baseline_models, "_fit_var_joint", lambda **kwargs: None)

    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path / "same_slice_var_failure",
        models=["var"],
        split="test",
    )

    usage_df = pd.read_csv(artifacts["baseline_model_usage"])
    failures_df = pd.read_csv(artifacts["baseline_failures"])
    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    assert set(usage_df["model"].unique()) == {"var"}
    # VAR cannot fit, so every cell falls back to last-observed.
    assert set(usage_df["selected_model"].unique()) == {"last_observed"}
    assert set(failures_df["model"].unique()) == {"var"}
    assert set(failures_df["error_reason"].unique()) == {"var_unavailable"}
    # Fallback predictions keep the comparison on common support.
    assert not aggregate_df.empty


def test_run_same_slice_baseline_evaluation_writes_sarimax_artifacts(
    tmp_path: Path,
    monkeypatch,
):
    loader = _SameSliceLoader([_make_same_slice_batch()])

    import evaluation.baseline_eval as baseline_eval
    import evaluation.baseline_models as baseline_models

    captured: dict[str, np.ndarray] = {}

    def _fit_sarimax(horizon, exog_train=None, exog_future=None, **kwargs):
        captured.setdefault("exog_train", exog_train.copy())
        captured.setdefault("exog_future", exog_future.copy())
        return np.ones(
            horizon, dtype=np.float64
        ), "order=(1,0,0);seasonal_order=(0,0,0,7)"

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (loader, None),
    )
    monkeypatch.setattr(baseline_models, "_fit_best_sarimax", _fit_sarimax)

    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path / "same_slice_sarimax",
        models=["sarimax"],
        split="test",
    )

    granular_df = _read_baseline_granular(artifacts["baseline_granular"])
    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    usage_df = pd.read_csv(artifacts["baseline_model_usage"])
    metadata = json.loads(artifacts["baseline_metadata"].read_text(encoding="utf-8"))

    assert set(granular_df["model"].unique()) == {"sarimax"}
    assert set(granular_df["selected_model"].unique()) == {"sarimax"}
    assert set(aggregate_df["model"].unique()) == {"sarimax"}
    assert set(usage_df["model"].unique()) == {"sarimax"}
    assert metadata["models"] == ["sarimax"]
    # SARIMAX exog is temporal covariates only (cov_dim=3 in the test batch).
    assert captured["exog_train"].shape == (3, 3)
    assert captured["exog_future"].shape == (2, 3)


def test_run_same_slice_baseline_evaluation_writes_sarimax_normal_metrics(
    tmp_path: Path,
    monkeypatch,
):
    loader = _SameSliceLoader([_make_same_slice_batch()])

    import evaluation.baseline_eval as baseline_eval
    import evaluation.baseline_models as baseline_models

    def _fit_sarimax_normal(horizon, exog_train=None, exog_future=None, **kwargs):
        return (
            np.ones(horizon, dtype=np.float64),
            np.full(horizon, 0.5, dtype=np.float64),
            "order=(1,0,0);seasonal_order=(0,0,0,7)",
        )

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (loader, None),
    )
    monkeypatch.setattr(
        baseline_models,
        "_fit_best_sarimax_normal",
        _fit_sarimax_normal,
    )

    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path / "same_slice_sarimax_normal",
        models=["sarimax_normal"],
        split="test",
    )

    granular_df = _read_baseline_granular(artifacts["baseline_granular"])
    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    metadata = json.loads(artifacts["baseline_metadata"].read_text(encoding="utf-8"))

    assert set(granular_df["model"].unique()) == {"sarimax_normal"}
    assert {"distribution_scale", "nll", "crps", "wis", "covered_80"}.issubset(
        granular_df.columns
    )
    for column in ("distribution_scale", "nll", "crps", "wis"):
        assert granular_df[column].notna().all()
    assert set(granular_df["distribution_family"]) == {"normal"}
    probabilistic_columns = ["crps_mean", "nll_mean", "wis_mean", "coverage_80_mean"]
    assert aggregate_df[probabilistic_columns].notna().all().all()
    assert metadata["schema_version"] == "3"


def test_run_same_slice_baseline_evaluation_skips_unstable_granular_rows(
    tmp_path: Path,
    monkeypatch,
):
    loader = _SameSliceLoader([_make_same_slice_batch()])

    import evaluation.baseline_eval as baseline_eval

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (loader, None),
    )

    def _huge_pred(*, train_values, horizon, **kwargs):
        return SimpleNamespace(
            model_name="sarima",
            predictions=np.full(horizon, 1.0e200, dtype=np.float64),
            fit_status="fit_success",
            fallback_reason="",
            model_order="order=(1, 1, 1)",
            prediction_scale=None,
        )

    monkeypatch.setattr(baseline_eval, "_predict_univariate_baseline", _huge_pred)

    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path / "same_slice_unstable",
        models=["sarima"],
        split="test",
    )

    granular_df = _read_baseline_granular(artifacts["baseline_granular"])
    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    assert granular_df.empty
    assert aggregate_df.empty


def test_run_same_slice_baseline_evaluation_weekly_heads_use_observed_cadence(
    tmp_path: Path,
    monkeypatch,
):
    config = _DummyConfig(
        history_fraction=0.5,
        horizon_fraction=0.5,
        input_window_length=28,
        forecast_horizon=28,
    )
    dataset = _DummyDataset(
        T=140,
        N=3,
        config=config,
        masks={
            "hospitalizations": _weekly_mask(140, 3),
            "wastewater": _weekly_mask(140, 3, offset=2),
        },
    )
    dummy_loader = _SameSliceLoader([_make_same_slice_batch()])
    dummy_loader.dataset = dataset

    import evaluation.baseline_eval as baseline_eval
    import evaluation.baseline_models as baseline_models

    monkeypatch.setattr(
        baseline_eval,
        "build_loader_from_config",
        lambda **kwargs: (dummy_loader, None),
    )
    monkeypatch.setattr(
        baseline_models,
        "_fit_best_sarimax",
        lambda horizon, **kwargs: (np.ones(horizon, dtype=np.float64), "order=(1,0,0)"),
    )

    out_dir = tmp_path / "baseline_weekly"
    artifacts = run_same_slice_baseline_evaluation(
        config=config,
        output_dir=out_dir,
        models=["sarima"],
        split="test",
    )

    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    metadata = json.loads(artifacts["baseline_metadata"].read_text(encoding="utf-8"))
    hosp_row = aggregate_df[
        (aggregate_df["model"] == "sarima")
        & (aggregate_df["target"] == "hospitalizations")
    ].iloc[0]
    ww_row = aggregate_df[
        (aggregate_df["model"] == "sarima") & (aggregate_df["target"] == "wastewater")
    ].iloc[0]
    assert hosp_row["observed_count_mean"] > 0
    assert ww_row["observed_count_mean"] > 0
    assert metadata["comparison_scope"] == "same_eval_slice"
    assert metadata["models"] == ["sarima"]


def test_compare_model_metrics_against_baselines(tmp_path: Path):
    baseline_csv = tmp_path / "baseline_aggregate_metrics.csv"
    pd.DataFrame(
        [
            {
                "model": "sarima",
                "target": "hospitalizations",
                "mae_mean": 1.0,
                "rmse_mean": 2.0,
                "r2_mean": 0.1,
            },
            {
                "model": "sarima",
                "target": "cases",
                "mae_mean": 1.5,
                "rmse_mean": 2.5,
                "r2_mean": 0.2,
            },
            {
                "model": "exp_smoothing",
                "target": "hospitalizations",
                "mae_mean": 0.8,
                "rmse_mean": 1.8,
                "r2_mean": 0.3,
            },
            {
                "model": "last_observed",
                "target": "hospitalizations",
                "mae_mean": 1.2,
                "rmse_mean": 2.4,
                "r2_mean": 0.0,
            },
        ]
    ).to_csv(baseline_csv, index=False)

    output_csv = tmp_path / "deltas.csv"
    eval_metrics = {
        "mae_hosp_log1p_per_100k": 0.9,
        "rmse_hosp_log1p_per_100k": 1.9,
        "r2_hosp_log1p_per_100k": 0.2,
        "mae_ww_log1p_per_100k": 0.0,
        "rmse_ww_log1p_per_100k": 0.0,
        "r2_ww_log1p_per_100k": 0.0,
        "mae_cases_log1p_per_100k": 1.0,
        "rmse_cases_log1p_per_100k": 2.0,
        "r2_cases_log1p_per_100k": 0.3,
        "mae_deaths_log1p_per_100k": 0.0,
        "rmse_deaths_log1p_per_100k": 0.0,
        "r2_deaths_log1p_per_100k": 0.0,
    }
    compare_model_metrics_against_baselines(
        eval_metrics=eval_metrics,
        baseline_results_csv=baseline_csv,
        output_csv=output_csv,
    )
    deltas = pd.read_csv(output_csv)
    assert not deltas.empty
    hosp_mae = deltas[
        (deltas["target"] == "hospitalizations")
        & (deltas["metric"] == "mae")
        & (deltas["baseline_model"] == "sarima")
    ]["delta_model_minus_baseline"].iloc[0]
    assert hosp_mae == pytest.approx(-0.1)
    hosp_skill = deltas[
        (deltas["target"] == "hospitalizations")
        & (deltas["metric"] == "skill_mae")
        & (deltas["baseline_model"] == "last_observed")
    ]["model_value"].iloc[0]
    assert hosp_skill == pytest.approx(0.9 / 1.2)
    assert eval_metrics["skill_mae_hosp_log1p_per_100k_vs_lo"] == pytest.approx(
        0.9 / 1.2
    )
    assert eval_metrics["skill_rmse_hosp_log1p_per_100k_vs_lo"] == pytest.approx(
        1.9 / 2.4
    )


def test_compare_model_metrics_against_same_slice_baselines_uses_direct_aggregate(
    tmp_path: Path,
):
    baseline_dir = tmp_path / "baseline_same_slice"
    baseline_dir.mkdir()
    baseline_csv = baseline_dir / "baseline_aggregate_metrics.csv"
    pd.DataFrame(
        [
            {
                "model": "sarima",
                "target": "cases",
                "mae_mean": 0.8,
                "rmse_mean": 1.2,
                "r2_mean": 0.4,
            }
        ]
    ).to_csv(baseline_csv, index=False)
    (baseline_dir / "baseline_metadata.json").write_text(
        json.dumps({"comparison_scope": "same_eval_slice"}),
        encoding="utf-8",
    )

    output_csv = tmp_path / "same_slice_deltas.csv"
    compare_model_metrics_against_baselines(
        eval_metrics={
            "mae_cases_log1p_per_100k": 0.5,
            "rmse_cases_log1p_per_100k": 0.9,
            "r2_cases_log1p_per_100k": 0.6,
        },
        baseline_results_csv=baseline_csv,
        output_csv=output_csv,
    )

    deltas = pd.read_csv(output_csv)
    cases_r2 = deltas[
        (deltas["target"] == "cases")
        & (deltas["baseline_model"] == "sarima")
        & (deltas["metric"] == "r2")
    ]["delta_model_minus_baseline"].iloc[0]
    assert cases_r2 == pytest.approx(0.2)


def _patch_characterization_fits(monkeypatch) -> None:
    import evaluation.baseline_models as baseline_models

    monkeypatch.setattr(
        baseline_models,
        "_fit_var_joint",
        lambda train_values, horizon, **kwargs: (
            np.arange(horizon * train_values.shape[1], dtype=np.float64).reshape(
                horizon, -1
            )
            * 0.25
            + 0.5,
            "k_ar=1",
        ),
    )
    monkeypatch.setattr(
        baseline_models,
        "_fit_best_sarimax_normal",
        lambda train_values, horizon, **kwargs: (
            np.nanmean(train_values) + 0.1 * np.arange(horizon),
            0.3 + 0.2 * np.arange(horizon),
            "order=(1,0,0)",
        ),
    )


# Baseline forecasts on the same-slice fixture: (location rows per window,
# scale per horizon or None). Recorded before baselines used the TargetScorer.
_CHARACTERIZED_FORECASTS = {
    "last_observed": {
        "hospitalizations": ([[3.0, 3.0], [4.0, 4.0]], None),
        "wastewater": ([[1.0, 1.0], [1.4, 1.4]], None),
        "cases": ([[2.0, 2.0], [3.0, 3.0]], None),
        "deaths": ([[1.0, 1.0], [1.4, 1.4]], None),
    },
    "sarima": {
        "hospitalizations": ([[3.0, 3.0], [4.0, 4.0]], None),
        "wastewater": ([[1.0, 1.0], [1.4, 1.4]], None),
        "cases": ([[2.0, 2.0], [3.0, 3.0]], None),
        "deaths": ([[1.0, 1.0], [1.4, 1.4]], None),
    },
    "var": {
        "hospitalizations": ([[0.5, 1.5], [0.5, 1.5]], None),
        "wastewater": ([[0.75, 1.75], [0.75, 1.75]], None),
        "cases": ([[1.0, 2.0], [1.0, 2.0]], None),
        "deaths": ([[1.25, 2.25], [1.25, 2.25]], None),
    },
    "sarimax_normal": {
        "hospitalizations": ([[2.0, 2.1], [3.0, 3.1]], [0.3, 0.5]),
        "wastewater": ([[0.7 + 1 / 30, 0.8 + 1 / 30], [1.2, 1.3]], [0.3, 0.5]),
        "cases": ([[1.5, 1.6], [2.5, 2.6]], [0.3, 0.5]),
        "deaths": ([[0.7 + 2 / 30, 0.8 + 2 / 30], [1.2, 1.3]], [0.3, 0.5]),
    },
}
# Uncensored Normal scores of the fixture, recorded before baselines used the
# TargetScorer: model -> target -> (mae, rmse, r2, crps, nll, coverage_80,
# interval_width_80). Point baselines have no predictive distribution.
_NAN = float("nan")
_CHARACTERIZED_SCORES = {
    "last_observed": {
        "cases": (0.75, 0.790569, -1.0, _NAN, _NAN, _NAN, _NAN),
        "deaths": (0.15, 0.158114, 0.411764, _NAN, _NAN, _NAN, _NAN),
        "hospitalizations": (0.75, 0.790569, -1.0, _NAN, _NAN, _NAN, _NAN),
        "wastewater": (0.15, 0.158114, 0.411764, _NAN, _NAN, _NAN, _NAN),
    },
    "var": {
        "cases": (1.75, 1.837117, -9.8, _NAN, _NAN, _NAN, _NAN),
        "deaths": (0.525, 0.634429, -8.470588, _NAN, _NAN, _NAN, _NAN),
        "hospitalizations": (3.25, 3.297726, -33.8, _NAN, _NAN, _NAN, _NAN),
        "wastewater": (0.45, 0.502494, -4.941177, _NAN, _NAN, _NAN, _NAN),
    },
    "sarimax_normal": {
        "cases": (1.2, 1.216553, -3.736, 0.974738, 4.708156, 0.0, 1.025241),
        "deaths": (0.316667, 0.317105, -1.366014, 0.193505, 0.350255, 1.0, 1.025241),
        "hospitalizations": (1.7, 1.711724, -8.376, 1.474333, 9.830379, 0.0, 1.025241),
        "wastewater": (
            0.333333,
            0.334996,
            -1.640523,
            0.204108,
            0.394329,
            1.0,
            1.025241,
        ),
    },
}


def test_baseline_forecasts_match_characterization(monkeypatch) -> None:
    import evaluation.baseline_eval as baseline_eval

    _patch_characterization_fits(monkeypatch)
    batch = _make_same_slice_batch()
    global_medians = dict.fromkeys(_CHARACTERIZED_FORECASTS["var"], 0.0)
    for model_name, by_target in _CHARACTERIZED_FORECASTS.items():
        results = baseline_eval._collect_per_target_results(
            model_name=model_name,
            batch_data=batch,
            horizon=2,
            global_medians=global_medians,
            seasonal_period=7,
            temporal_covariates=np.arange(24, dtype=np.float64).reshape(8, 3),
        )
        for target_name, (locations, scale) in by_target.items():
            forecasts = results[target_name]
            np.testing.assert_allclose(
                np.stack([forecast.predictions for forecast in forecasts]),
                np.asarray(locations),
                rtol=0,
                atol=1e-6,
            )
            for forecast in forecasts:
                if scale is None:
                    assert forecast.prediction_scale is None
                else:
                    np.testing.assert_allclose(
                        forecast.prediction_scale, scale, rtol=0, atol=1e-6
                    )


def test_baseline_scores_match_characterization(tmp_path: Path, monkeypatch) -> None:
    import evaluation.baseline_eval as baseline_eval

    _patch_characterization_fits(monkeypatch)
    loader = _SameSliceLoader([_make_same_slice_batch()])
    monkeypatch.setattr(
        baseline_eval, "build_loader_from_config", lambda **kwargs: (loader, None)
    )
    artifacts = run_same_slice_baseline_evaluation(
        config=_DummyConfig(input_window_length=3, forecast_horizon=2),
        output_dir=tmp_path,
        models=list(_CHARACTERIZED_SCORES),
        split="test",
    )
    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    columns = [
        "mae_mean",
        "rmse_mean",
        "r2_mean",
        "crps_mean",
        "nll_mean",
        "coverage_80_mean",
        "interval_width_80_mean",
    ]
    for model_name, by_target in _CHARACTERIZED_SCORES.items():
        for target_name, expected in by_target.items():
            row = aggregate_df[
                (aggregate_df["model"] == model_name)
                & (aggregate_df["target"] == target_name)
            ].iloc[0]
            np.testing.assert_allclose(
                row[columns].to_numpy(dtype=np.float64),
                np.asarray(expected),
                rtol=1e-5,
                atol=1e-6,
                equal_nan=True,
            )
            assert row["observed_count_mean"] == 4.0


def _run_fixed_normal_baseline(
    tmp_path: Path, monkeypatch, *, censored: bool
) -> tuple[dict[str, Path], SimpleNamespace, _DummyConfig]:
    """Run sarimax_normal with a fixed location and scale on the fixture."""
    import evaluation.baseline_eval as baseline_eval
    import evaluation.baseline_models as baseline_models

    batch = _make_same_slice_batch()
    batch.cases_target = torch.tensor([[0.0, 3.0], [3.5, 0.0]], dtype=torch.float32)
    loader = _SameSliceLoader([batch])
    loader.dataset._region_ids = ["r0", "r1"]
    config = _DummyConfig(input_window_length=3, forecast_horizon=2)
    config.model.observation_heads.censored_location = censored
    config.training.crossval_manifest_path = "manifest.json"
    monkeypatch.setattr(
        baseline_eval, "build_loader_from_config", lambda **kwargs: (loader, None)
    )
    monkeypatch.setattr(
        baseline_eval,
        "load_manifest_region_sets",
        lambda path: {"first": frozenset({"r0"})},
    )
    monkeypatch.setattr(
        baseline_models,
        "_fit_best_sarimax_normal",
        lambda horizon, **kwargs: (
            np.array([-0.2, 2.5]),
            np.array([0.4, 0.7]),
            "order=(1,0,0)",
        ),
    )
    artifacts = run_same_slice_baseline_evaluation(
        config=config,
        output_dir=tmp_path,
        models=["sarimax_normal", "last_observed"],
        split="test",
    )
    return artifacts, batch, config


@pytest.mark.parametrize("censored", [True, False])
def test_baseline_and_model_rows_get_identical_scores(
    tmp_path: Path, monkeypatch, censored: bool
) -> None:
    from evaluation.granular_export import GranularEvalWriter
    from evaluation.losses import get_loss_from_config
    from evaluation.target_scoring import TargetForecast, TargetScorer
    from models.observation_heads import _split_distribution_location

    artifacts, batch, config = _run_fixed_normal_baseline(
        tmp_path / "baseline", monkeypatch, censored=censored
    )
    criterion = get_loss_from_config(
        config.training.loss,
        data_config=config.data,
        observation_heads_config=config.model.observation_heads,
        input_window_length=config.model.input_window_length,
        forecast_horizon=config.model.forecast_horizon,
    )
    targets = {
        "cases": batch.cases_target,
        "cases_mask": batch.cases_target_mask,
    }
    supervision = criterion.compute_observation_supervision(
        targets, device=torch.device("cpu"), batch_data=batch
    )["cases"]
    # The observation head of the model gives the point prediction and the
    # location of its predictive distribution.
    location = torch.tensor([[-0.2, 2.5], [-0.2, 2.5]], dtype=torch.float64)
    components = {"loc": location, "mechanistic_loc": location}
    _split_distribution_location(components, censored)
    prediction = components["loc"]
    loc = components["distribution_loc"]
    granular_path = tmp_path / "model_granular.csv"
    writer = GranularEvalWriter(path=granular_path, split_name="test")
    scorer = TargetScorer(
        "cases",
        criterion=criterion,
        device=torch.device("cpu"),
        horizon=2,
        granular_writer=writer,
        region_ids=["r0", "r1"],
    )
    scorer.update(
        TargetForecast(
            head="cases",
            prediction=prediction,
            loc=loc,
            scale=torch.tensor([[0.4, 0.7], [0.4, 0.7]], dtype=torch.float64),
            observed=supervision["target"],
            observed_mask=batch.cases_target_mask,
            weights=supervision["weights"],
            mechanistic=None,
            residual=None,
            latent_source="",
            latent=None,
            true_latent=None,
        ),
        batch_data=batch,
    )
    writer.close()
    model_metrics = scorer.finalize().metrics
    model_rows = pd.read_csv(granular_path)

    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"])
    baseline_row = aggregate_df[
        (aggregate_df["model"] == "sarimax_normal")
        & (aggregate_df["target"] == "cases")
    ].iloc[0]
    for column, key in {
        "mae_mean": "mae_cases_log1p_per_100k",
        "rmse_mean": "rmse_cases_log1p_per_100k",
        "r2_mean": "r2_cases_log1p_per_100k",
        "nll_mean": "nll_cases_log1p_per_100k",
        "crps_mean": "crps_cases_log1p_per_100k",
        "wis_mean": "wis_cases_log1p_per_100k",
        "coverage_80_mean": "coverage_80_cases",
        "interval_width_80_mean": "interval_width_80_cases_log1p_per_100k",
    }.items():
        assert baseline_row[column] == pytest.approx(model_metrics[key], abs=1e-6)

    granular_df = _read_baseline_granular(artifacts["baseline_granular"])
    baseline_rows = granular_df[
        (granular_df["model"] == "sarimax_normal") & (granular_df["target"] == "cases")
    ]
    columns = [
        "prediction",
        "abs_error",
        "distribution_loc",
        "nll",
        "crps",
        "wis",
        "interval_low_80",
        "interval_high_80",
    ]
    np.testing.assert_allclose(
        baseline_rows[columns].to_numpy(dtype=np.float64),
        model_rows[columns].to_numpy(dtype=np.float64),
        rtol=0,
        atol=1e-6,
    )


def test_baseline_scores_follow_censoring(tmp_path: Path, monkeypatch) -> None:
    from evaluation.distribution_scores import censored_normal_crps, normal_crps

    loc = torch.tensor(-0.2)
    scale = torch.tensor(0.4)
    zero = torch.tensor(0.0)
    for censored, crps in (
        (False, normal_crps(loc, scale, zero)),
        (True, censored_normal_crps(loc, scale, zero)),
    ):
        artifacts, _, _ = _run_fixed_normal_baseline(
            tmp_path / str(censored), monkeypatch, censored=censored
        )
        granular_df = _read_baseline_granular(artifacts["baseline_granular"])
        zero_row = granular_df[
            (granular_df["model"] == "sarimax_normal")
            & (granular_df["target"] == "cases")
            & (granular_df["node_id"] == 0)
            & (granular_df["horizon"] == 1)
        ].iloc[0]
        assert zero_row["observed"] == 0.0
        assert zero_row["crps"] == pytest.approx(float(crps), abs=1e-6)
    assert float(censored_normal_crps(loc, scale, zero)) != pytest.approx(
        float(normal_crps(loc, scale, zero)), abs=1e-3
    )


def test_baseline_scoring_rejects_a_non_normal_family(
    tmp_path: Path, monkeypatch
) -> None:
    import evaluation.baseline_eval as baseline_eval
    from models.configs import JointLossConfig, LossConfig

    loader = _SameSliceLoader([_make_same_slice_batch()])
    config = _DummyConfig(input_window_length=3, forecast_horizon=2)
    config.training.loss = LossConfig(
        joint=JointLossConfig(distribution_family="student_t")
    )
    monkeypatch.setattr(
        baseline_eval, "build_loader_from_config", lambda **kwargs: (loader, None)
    )
    with pytest.raises(
        ValueError, match="Baseline predictive distributions are Normal"
    ):
        run_same_slice_baseline_evaluation(
            config=config,
            output_dir=tmp_path,
            models=["sarimax_normal"],
            split="test",
        )


def test_baseline_region_set_scores(tmp_path: Path, monkeypatch) -> None:
    artifacts, _, _ = _run_fixed_normal_baseline(tmp_path, monkeypatch, censored=True)
    aggregate_df = pd.read_csv(artifacts["baseline_aggregate_metrics"]).set_index(
        ["model", "target"]
    )
    columns = [f"region_set_first_{name}_mean" for name in ("nll", "crps", "wis")]
    assert aggregate_df.loc[("sarimax_normal", "cases"), columns].notna().all()
    # A point baseline has no predictive distribution, so no probabilistic score.
    point_row = aggregate_df.loc[("last_observed", "cases")]
    assert point_row[[*columns, "wis_mean", "crps_mean"]].isna().all()
    assert point_row["mae_mean"] >= 0.0
    granular_df = _read_baseline_granular(artifacts["baseline_granular"])
    point_rows = granular_df[granular_df["model"] == "last_observed"]
    assert point_rows[["distribution_scale", "wis"]].isna().all().all()
