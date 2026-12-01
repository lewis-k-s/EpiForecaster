from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from data.crossval_manifest import load_manifest_region_sets
from data.epi_dataset import EpiDataset
from evaluation.baseline_models import (
    BaselinePredictionResult,
    predict_with_exponential_smoothing_fallback,
    predict_with_last_observed_fallback,
    predict_with_sarima_fallback,
    predict_with_sarimax_fallback,
    predict_with_sarimax_normal_fallback,
    predict_with_var_fallback,
    predict_with_varmax_fallback,
)
from evaluation.losses import JointInferenceLoss, get_loss_from_config
from evaluation.epiforecaster_eval import (
    build_loader_from_config,
)
from evaluation.granular_export import (
    GRANULAR_FIELDNAMES,
    _format_temporal_coord,
    _granular_columns_from_batch,
    _granular_kept_cells,
    write_granular_metadata_sidecar,
)
from evaluation.metrics import interval_level_name
from evaluation.target_scoring import TargetForecast, TargetScorer, region_set_members
from models.configs import EpiForecasterConfig
from models.observation_heads import point_prediction

logger = logging.getLogger(__name__)

_BASELINE_PROGRESS_LOG_BATCH_INTERVAL = 10
_BASELINE_PROGRESS_LOG_TIME_INTERVAL_SEC = 30.0


@dataclass(frozen=True)
class BaselineTargetSpec:
    target_name: str
    value_attr: str
    mask_attr: str
    cadence_mode: str
    joint_alias: str


_TARGET_SPECS = {
    "wastewater": BaselineTargetSpec(
        target_name="wastewater",
        value_attr="precomputed_ww",
        mask_attr="precomputed_ww_mask",
        cadence_mode="weekly_observed_dates",
        joint_alias="ww",
    ),
    "hospitalizations": BaselineTargetSpec(
        target_name="hospitalizations",
        value_attr="precomputed_hosp",
        mask_attr="precomputed_hosp_mask",
        cadence_mode="weekly_observed_dates",
        joint_alias="hosp",
    ),
    "cases": BaselineTargetSpec(
        target_name="cases",
        value_attr="precomputed_cases_target",
        mask_attr="precomputed_cases_mask",
        cadence_mode="daily",
        joint_alias="cases",
    ),
    "deaths": BaselineTargetSpec(
        target_name="deaths",
        value_attr="precomputed_deaths",
        mask_attr="precomputed_deaths_mask",
        cadence_mode="daily",
        joint_alias="deaths",
    ),
}
_SUPPORTED_BASELINE_MODELS = [
    "exp_smoothing",
    "last_observed",
    "sarima",
    "sarimax",
    "sarimax_normal",
    "var",
    "varmax",
]
# The reported/default comparison keeps the stable univariate references and
# covariate-aware SARIMAX/VARMAX. Covariate-free VAR remains explicitly
# supported for diagnostics, but is excluded from "all" because it is unstable
# on the sparse same-slice benchmark support.
_DEFAULT_ALL_BASELINE_MODELS = [
    "exp_smoothing",
    "last_observed",
    "sarima",
    "sarimax",
    "sarimax_normal",
    "varmax",
]
_SAME_SLICE_BASELINE_SCHEMA_VERSION = "3"
_SAME_SLICE_COMPARISON_SCOPE = "same_eval_slice"
_MAX_SAFE_ABS_ERROR = float(np.sqrt(np.finfo(np.float64).max) / 4.0)
_BASELINE_GRANULAR_FIELDNAMES = [
    "model",
    "selected_model",
    "fit_status",
    "fallback_reason",
    *GRANULAR_FIELDNAMES,
]
_BASELINE_FAILURE_FIELDNAMES = [
    "model",
    "selected_model",
    "target",
    "node_id",
    "region_id",
    "region_label",
    "window_start",
    "window_start_date",
    "fit_status",
    "error_reason",
]


@dataclass
class TargetSeriesView:
    spec: BaselineTargetSpec
    values: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class SameSliceTargetSpec:
    canonical_name: str
    history_attr: str
    target_attr: str
    target_mask_attr: str
    prediction_key: str


_SAME_SLICE_TARGET_SPECS = {
    "hospitalizations": SameSliceTargetSpec(
        canonical_name="hospitalizations",
        history_attr="hosp_hist",
        target_attr="hosp_target",
        target_mask_attr="hosp_target_mask",
        prediction_key="pred_hosp",
    ),
    "wastewater": SameSliceTargetSpec(
        canonical_name="wastewater",
        history_attr="ww_hist",
        target_attr="ww_target",
        target_mask_attr="ww_target_mask",
        prediction_key="pred_ww",
    ),
    "cases": SameSliceTargetSpec(
        canonical_name="cases",
        history_attr="cases_hist",
        target_attr="cases_target",
        target_mask_attr="cases_target_mask",
        prediction_key="pred_cases",
    ),
    "deaths": SameSliceTargetSpec(
        canonical_name="deaths",
        history_attr="deaths_hist",
        target_attr="deaths_target",
        target_mask_attr="deaths_target_mask",
        prediction_key="pred_deaths",
    ),
}
_SAME_SLICE_TARGET_ORDER = list(_SAME_SLICE_TARGET_SPECS)


def _torch_to_numpy_2d(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        # Upcast float16/bfloat16 to float32 before numpy conversion to prevent overflow
        if value.dtype in (torch.float16, torch.bfloat16):
            value = value.float()
        return value.detach().cpu().numpy().astype(np.float64)
    return np.asarray(value, dtype=np.float64)


def _resolve_split_bounds(dataset: EpiDataset) -> tuple[int, int]:
    if dataset.time_range is not None:
        return int(dataset.time_range[0]), int(dataset.time_range[1])
    max_lag = max(dataset.mobility_lags, default=0) if dataset.mobility_lags else 0
    return int(max_lag), int(len(dataset._temporal_coords))


def _resolve_baseline_models(models: list[str] | None) -> list[str]:
    if not models:
        return ["sarima"]

    resolved: list[str] = []
    for model in models:
        key = model.lower()
        if key == "all":
            for baseline in _DEFAULT_ALL_BASELINE_MODELS:
                if baseline not in resolved:
                    resolved.append(baseline)
            continue
        if key not in _SUPPORTED_BASELINE_MODELS:
            raise ValueError(
                f"Unsupported baseline model '{model}'. Supported: "
                f"{_SUPPORTED_BASELINE_MODELS + ['all']}"
            )
        if key not in resolved:
            resolved.append(key)
    return resolved


def _prepare_target_views(dataset: EpiDataset) -> dict[str, TargetSeriesView]:
    out: dict[str, TargetSeriesView] = {}
    for target_name, spec in _TARGET_SPECS.items():
        values = _torch_to_numpy_2d(getattr(dataset, spec.value_attr))
        mask = _torch_to_numpy_2d(getattr(dataset, spec.mask_attr))
        mask = (mask > 0).astype(np.float64)
        out[target_name] = TargetSeriesView(spec=spec, values=values, mask=mask)
    return out


def _global_median_for_target(
    *,
    values: np.ndarray,
    mask: np.ndarray,
    train_start: int,
    train_end: int,
) -> float:
    train_view = values[train_start:train_end]
    train_mask_view = mask[train_start:train_end]
    global_obs = train_view[train_mask_view > 0]
    return float(np.nanmedian(global_obs)) if global_obs.size > 0 else 0.0


def _predict_univariate_baseline(
    *,
    baseline_model: str,
    train_values: np.ndarray,
    train_mask: np.ndarray,
    horizon: int,
    global_train_median: float,
    seasonal_period: int,
) -> BaselinePredictionResult:
    """Dispatch a covariate-free univariate baseline by family.

    SARIMAX (the covariate-aware counterpart to SARIMA) is handled separately in
    :func:`_predict_sarimax_baseline` because it needs per-series exog plumbing.
    """
    if baseline_model == "last_observed":
        return predict_with_last_observed_fallback(
            train_values=train_values,
            train_mask=train_mask,
            horizon=horizon,
            global_train_median=global_train_median,
        )
    if baseline_model == "sarima":
        return predict_with_sarima_fallback(
            train_values=train_values,
            train_mask=train_mask,
            horizon=horizon,
            global_train_median=global_train_median,
            seasonal_period=seasonal_period,
        )
    if baseline_model == "exp_smoothing":
        return predict_with_exponential_smoothing_fallback(
            train_values=train_values,
            train_mask=train_mask,
            horizon=horizon,
            global_train_median=global_train_median,
            seasonal_period=seasonal_period,
        )
    raise ValueError(f"Unsupported univariate baseline model: {baseline_model}")


def _predict_var_baseline(
    *,
    batch_data: Any,
    horizon: int,
    global_medians: dict[str, float],
    seasonal_period: int,
) -> dict[str, list[BaselinePredictionResult]]:
    history_values_by_target: dict[str, np.ndarray] = {}
    history_masks_by_target: dict[str, np.ndarray] = {}
    for target_name in _SAME_SLICE_TARGET_ORDER:
        spec = _SAME_SLICE_TARGET_SPECS[target_name]
        history_values, history_mask = _extract_same_slice_history(
            batch_data,
            spec=spec,
        )
        history_values_by_target[target_name] = history_values
        history_masks_by_target[target_name] = history_mask

    batch_size = history_values_by_target[_SAME_SLICE_TARGET_ORDER[0]].shape[0]
    results = {target_name: [] for target_name in _SAME_SLICE_TARGET_ORDER}
    global_train_medians = np.asarray(
        [global_medians[target_name] for target_name in _SAME_SLICE_TARGET_ORDER],
        dtype=np.float64,
    )

    for batch_index in range(batch_size):
        train_values = np.column_stack(
            [
                history_values_by_target[target_name][batch_index]
                for target_name in _SAME_SLICE_TARGET_ORDER
            ]
        ).astype(np.float64)
        train_mask = np.column_stack(
            [
                history_masks_by_target[target_name][batch_index]
                for target_name in _SAME_SLICE_TARGET_ORDER
            ]
        ).astype(np.float64)
        per_target_result = predict_with_var_fallback(
            train_values=train_values,
            train_mask=train_mask,
            horizon=horizon,
            target_names=list(_SAME_SLICE_TARGET_ORDER),
            global_train_medians=global_train_medians,
            seasonal_period=seasonal_period,
        )
        for target_name in _SAME_SLICE_TARGET_ORDER:
            results[target_name].append(per_target_result[target_name])
    return results


def _future_temporal_covariates_from_batch(
    *,
    batch_data: Any,
    temporal_covariates: np.ndarray,
    horizon: int,
) -> np.ndarray:
    window_starts = batch_data.window_start.detach().cpu().tolist()
    history_length = int(getattr(batch_data, "hosp_hist").shape[1])
    covariates = np.asarray(temporal_covariates, dtype=np.float64)
    if covariates.ndim != 2:
        raise ValueError(
            f"Expected temporal covariates to be 2D, got {covariates.shape}"
        )
    future = np.zeros(
        (len(window_starts), horizon, covariates.shape[1]), dtype=np.float64
    )
    for batch_index, window_start in enumerate(window_starts):
        start = int(window_start) + history_length
        end = start + horizon
        if end > covariates.shape[0]:
            raise ValueError(
                "Temporal covariates do not cover the full forecast horizon: "
                f"end={end}, available={covariates.shape[0]}"
            )
        future[batch_index] = covariates[start:end]
    return future


def _predict_varmax_baseline(
    *,
    batch_data: Any,
    horizon: int,
    global_medians: dict[str, float],
    temporal_covariates: np.ndarray,
) -> dict[str, list[BaselinePredictionResult]]:
    history_values_by_target: dict[str, np.ndarray] = {}
    history_masks_by_target: dict[str, np.ndarray] = {}
    for target_name in _SAME_SLICE_TARGET_ORDER:
        spec = _SAME_SLICE_TARGET_SPECS[target_name]
        history_values, history_mask = _extract_same_slice_history(
            batch_data,
            spec=spec,
        )
        history_values_by_target[target_name] = history_values
        history_masks_by_target[target_name] = history_mask

    history_temporal_covariates = _torch_to_numpy_2d(
        getattr(batch_data, "temporal_covariates")
    )
    future_temporal_covariates = _future_temporal_covariates_from_batch(
        batch_data=batch_data,
        temporal_covariates=temporal_covariates,
        horizon=horizon,
    )

    batch_size = history_values_by_target[_SAME_SLICE_TARGET_ORDER[0]].shape[0]
    results = {target_name: [] for target_name in _SAME_SLICE_TARGET_ORDER}
    global_train_medians = np.asarray(
        [global_medians[target_name] for target_name in _SAME_SLICE_TARGET_ORDER],
        dtype=np.float64,
    )

    for batch_index in range(batch_size):
        train_values = np.column_stack(
            [
                history_values_by_target[target_name][batch_index]
                for target_name in _SAME_SLICE_TARGET_ORDER
            ]
        ).astype(np.float64)
        train_mask = np.column_stack(
            [
                history_masks_by_target[target_name][batch_index]
                for target_name in _SAME_SLICE_TARGET_ORDER
            ]
        ).astype(np.float64)
        # Exogenous inputs are the temporal (calendar/holiday/lockdown)
        # covariates only. The own-target availability mask was previously
        # prepended, but it is all-zeros in the forecast period (future
        # availability is unknown) and redundant after imputation; dropping it
        # keeps SARIMAX and VARMAX comparable on identical exogenous inputs.
        exog_train = history_temporal_covariates[batch_index]
        exog_future = future_temporal_covariates[batch_index]
        per_target_result = predict_with_varmax_fallback(
            train_values=train_values,
            train_mask=train_mask,
            horizon=horizon,
            target_names=list(_SAME_SLICE_TARGET_ORDER),
            global_train_medians=global_train_medians,
            exog_train=exog_train,
            exog_future=exog_future,
        )
        for target_name in _SAME_SLICE_TARGET_ORDER:
            results[target_name].append(per_target_result[target_name])
    return results


def _predict_sarimax_baseline(
    *,
    batch_data: Any,
    horizon: int,
    global_medians: dict[str, float],
    seasonal_period: int,
    temporal_covariates: np.ndarray,
) -> dict[str, list[BaselinePredictionResult]]:
    """Per-target SARIMAX with temporal covariates as exogenous regressors.

    Mirrors :func:`_predict_varmax_baseline` exog assembly (temporal covariates
    only) so the univariate-vs-multivariate contrast is isolated to the AR
    structure, not to the covariate inputs.
    """
    history_values_by_target: dict[str, np.ndarray] = {}
    history_masks_by_target: dict[str, np.ndarray] = {}
    for target_name in _SAME_SLICE_TARGET_ORDER:
        spec = _SAME_SLICE_TARGET_SPECS[target_name]
        history_values, history_mask = _extract_same_slice_history(
            batch_data,
            spec=spec,
        )
        history_values_by_target[target_name] = history_values
        history_masks_by_target[target_name] = history_mask

    history_temporal_covariates = _torch_to_numpy_2d(
        getattr(batch_data, "temporal_covariates")
    )
    future_temporal_covariates = _future_temporal_covariates_from_batch(
        batch_data=batch_data,
        temporal_covariates=temporal_covariates,
        horizon=horizon,
    )

    batch_size = history_values_by_target[_SAME_SLICE_TARGET_ORDER[0]].shape[0]
    results = {target_name: [] for target_name in _SAME_SLICE_TARGET_ORDER}

    for batch_index in range(batch_size):
        exog_train = history_temporal_covariates[batch_index]
        exog_future = future_temporal_covariates[batch_index]
        for target_name in _SAME_SLICE_TARGET_ORDER:
            pred = predict_with_sarimax_fallback(
                train_values=history_values_by_target[target_name][batch_index],
                train_mask=history_masks_by_target[target_name][batch_index],
                horizon=horizon,
                global_train_median=global_medians[target_name],
                seasonal_period=seasonal_period,
                exog_train=exog_train,
                exog_future=exog_future,
            )
            results[target_name].append(pred)
    return results


def _predict_sarimax_normal_baseline(
    *,
    batch_data: Any,
    horizon: int,
    global_medians: dict[str, float],
    temporal_covariates: np.ndarray,
) -> dict[str, list[BaselinePredictionResult]]:
    """Per-target probabilistic SARIMAX with temporal covariates."""
    history_values_by_target: dict[str, np.ndarray] = {}
    history_masks_by_target: dict[str, np.ndarray] = {}
    for target_name in _SAME_SLICE_TARGET_ORDER:
        spec = _SAME_SLICE_TARGET_SPECS[target_name]
        history_values, history_mask = _extract_same_slice_history(
            batch_data,
            spec=spec,
        )
        history_values_by_target[target_name] = history_values
        history_masks_by_target[target_name] = history_mask

    history_temporal_covariates = _torch_to_numpy_2d(
        getattr(batch_data, "temporal_covariates")
    )
    future_temporal_covariates = _future_temporal_covariates_from_batch(
        batch_data=batch_data,
        temporal_covariates=temporal_covariates,
        horizon=horizon,
    )

    batch_size = history_values_by_target[_SAME_SLICE_TARGET_ORDER[0]].shape[0]
    results = {target_name: [] for target_name in _SAME_SLICE_TARGET_ORDER}

    for batch_index in range(batch_size):
        exog_train = history_temporal_covariates[batch_index]
        exog_future = future_temporal_covariates[batch_index]
        for target_name in _SAME_SLICE_TARGET_ORDER:
            pred = predict_with_sarimax_normal_fallback(
                train_values=history_values_by_target[target_name][batch_index],
                train_mask=history_masks_by_target[target_name][batch_index],
                horizon=horizon,
                global_train_median=global_medians[target_name],
                exog_train=exog_train,
                exog_future=exog_future,
            )
            results[target_name].append(pred)
    return results


_SUPERVISION_KEY_BY_TARGET = {
    "hospitalizations": "hosp",
    "wastewater": "ww",
    "cases": "cases",
    "deaths": "deaths",
}
_UNIVARIATE_BASELINE_MODELS = {"exp_smoothing", "last_observed", "sarima"}


def _predict_univariate_batch_baseline(
    *,
    baseline_model: str,
    batch_data: Any,
    horizon: int,
    global_medians: dict[str, float],
    seasonal_period: int,
) -> dict[str, list[BaselinePredictionResult]]:
    """Run a covariate-free univariate baseline across all targets/batches."""
    results: dict[str, list[BaselinePredictionResult]] = {
        target_name: [] for target_name in _SAME_SLICE_TARGET_ORDER
    }
    for target_name in _SAME_SLICE_TARGET_ORDER:
        spec = _SAME_SLICE_TARGET_SPECS[target_name]
        history_values, history_mask = _extract_same_slice_history(
            batch_data, spec=spec
        )
        batch_size = history_values.shape[0]
        for batch_index in range(batch_size):
            results[target_name].append(
                _predict_univariate_baseline(
                    baseline_model=baseline_model,
                    train_values=history_values[batch_index],
                    train_mask=history_mask[batch_index],
                    horizon=horizon,
                    global_train_median=global_medians[target_name],
                    seasonal_period=seasonal_period,
                )
            )
    return results


def _collect_per_target_results(
    *,
    model_name: str,
    batch_data: Any,
    horizon: int,
    global_medians: dict[str, float],
    seasonal_period: int,
    temporal_covariates: np.ndarray,
) -> dict[str, list[BaselinePredictionResult]]:
    """Dispatch a single baseline family to its batch-level predictor."""
    if model_name == "var":
        return _predict_var_baseline(
            batch_data=batch_data,
            horizon=horizon,
            global_medians=global_medians,
            seasonal_period=seasonal_period,
        )
    if model_name == "varmax":
        return _predict_varmax_baseline(
            batch_data=batch_data,
            horizon=horizon,
            global_medians=global_medians,
            temporal_covariates=temporal_covariates,
        )
    if model_name == "sarimax":
        return _predict_sarimax_baseline(
            batch_data=batch_data,
            horizon=horizon,
            global_medians=global_medians,
            seasonal_period=seasonal_period,
            temporal_covariates=temporal_covariates,
        )
    if model_name == "sarimax_normal":
        return _predict_sarimax_normal_baseline(
            batch_data=batch_data,
            horizon=horizon,
            global_medians=global_medians,
            temporal_covariates=temporal_covariates,
        )
    if model_name in _UNIVARIATE_BASELINE_MODELS:
        return _predict_univariate_batch_baseline(
            baseline_model=model_name,
            batch_data=batch_data,
            horizon=horizon,
            global_medians=global_medians,
            seasonal_period=seasonal_period,
        )
    raise ValueError(f"Unsupported baseline model: {model_name}")


class _BaselineGranularRows:
    """Granular row writer of the baselines at the TargetScorer seam.

    It writes the model's granular columns and puts the fit identity of each
    window in front of them. Set ``identity`` before each scorer update.
    """

    def __init__(self, split: str) -> None:
        self._split = split
        self._columns: dict[str, list[np.ndarray]] = {
            name: [] for name in _BASELINE_GRANULAR_FIELDNAMES
        }
        self.identity: dict[str, list[str]] = {}

    def write_rows(
        self,
        *,
        batch_data: Any,
        target_name: str,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        temporal_coords: Sequence[Any] | None,
        region_ids: Sequence[str] | None,
        region_labels: Sequence[str] | None,
        nll: torch.Tensor | None = None,
        crps: torch.Tensor | None = None,
        wis: torch.Tensor | None = None,
        distribution_loc: torch.Tensor | None = None,
        distribution_scale: torch.Tensor | None = None,
        distribution_family: str | None = None,
        distribution_df: float | None = None,
        intervals: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        mechanistic_predictions: torch.Tensor | None = None,
        residual_contributions: torch.Tensor | None = None,
        relevant_latent_name: str | None = None,
        relevant_latent_values: torch.Tensor | None = None,
    ) -> None:
        columns = _granular_columns_from_batch(
            split_name=self._split,
            observed_only=True,
            batch_data=batch_data,
            target_name=target_name,
            predictions=predictions,
            targets=targets,
            weights=weights,
            temporal_coords=temporal_coords,
            region_ids=region_ids,
            region_labels=region_labels,
            nll=nll,
            crps=crps,
            wis=wis,
            distribution_loc=distribution_loc,
            distribution_scale=distribution_scale,
            distribution_family=distribution_family,
            distribution_df=distribution_df,
            intervals=intervals,
            mechanistic_predictions=mechanistic_predictions,
            residual_contributions=residual_contributions,
            relevant_latent_name=relevant_latent_name,
            relevant_latent_values=relevant_latent_values,
        )
        # The identity columns use the row filter of the granular columns.
        _, kept_cells = _granular_kept_cells(weights, observed_only=True)
        batch_size, horizon = weights.shape
        sample_index = np.repeat(np.arange(batch_size), horizon)[kept_cells]
        for name, values in self.identity.items():
            self._columns[name].append(np.asarray(values, dtype=object)[sample_index])
        for name, values in columns.items():
            self._columns[name].append(np.asarray(values))

    def frame(self) -> pd.DataFrame:
        if not self._columns["split"]:
            return pd.DataFrame(columns=_BASELINE_GRANULAR_FIELDNAMES)
        return pd.DataFrame(
            {name: np.concatenate(parts) for name, parts in self._columns.items()}
        )


def _baseline_target_forecast(
    *,
    head: str,
    results: list[BaselinePredictionResult],
    observed: torch.Tensor,
    observed_mask: torch.Tensor | None,
    weights: torch.Tensor,
    censored: bool,
) -> TargetForecast:
    """Adapt one target's baseline forecasts of a batch to a ``TargetForecast``.

    Point baselines have no scale. A window gets a scale only when every window
    of the batch has one. The point prediction follows the rule of the model's
    observation heads: when ``censored``, it is the censored median
    ``max(location, 0)``. Cells with a non-finite or unsafe forecast get zero
    weight, so they are not scored.
    """
    loc = torch.as_tensor(
        np.stack([np.asarray(result.predictions) for result in results]),
        dtype=torch.float64,
    )
    scale = None
    if all(result.prediction_scale is not None for result in results):
        scale = torch.as_tensor(
            np.stack([np.asarray(result.prediction_scale) for result in results]),
            dtype=torch.float64,
        )
    error = (loc - observed.to(torch.float64)).abs()
    stable = torch.isfinite(loc) & torch.isfinite(error)
    stable &= error <= _MAX_SAFE_ABS_ERROR
    return TargetForecast(
        head=head,
        prediction=point_prediction(loc, censored),
        loc=loc,
        scale=scale,
        observed=observed,
        observed_mask=observed_mask,
        weights=weights * stable.to(weights.dtype),
        mechanistic=None,
        residual=None,
        latent_source="",
        latent=None,
        true_latent=None,
    )


_REGION_SET_METRICS = ("nll", "crps", "wis")


def _probabilistic_keys(head: str, level_names: list[str]) -> dict[str, str]:
    """Aggregate column name to canonical probabilistic metric key of a target."""
    keys = {
        "nll_mean": f"nll_{head}_log1p_per_100k",
        "crps_mean": f"crps_{head}_log1p_per_100k",
        "wis_mean": f"wis_{head}_log1p_per_100k",
    }
    for level in level_names:
        keys[f"coverage_{level}_mean"] = f"coverage_{level}_{head}"
        keys[f"interval_width_{level}_mean"] = (
            f"interval_width_{level}_{head}_log1p_per_100k"
        )
    keys["invalid_prediction_count"] = f"invalid_prediction_count_{head}"
    keys["scale_floor_count"] = f"scale_floor_count_{head}"
    return keys


class _BaselineScoring:
    """Scores every baseline model and target with its own ``TargetScorer``."""

    def __init__(
        self,
        *,
        criterion: JointInferenceLoss,
        split: str,
        region_sets: dict[str, frozenset[str]] | None,
        temporal_coords: list[Any] | None,
        region_ids: list[str] | None,
        region_labels: list[str] | None,
    ) -> None:
        if criterion.distribution_family != "normal":
            raise ValueError(
                "Baseline predictive distributions are Normal; scoring them needs "
                "training.loss.joint.distribution_family='normal', got "
                f"{criterion.distribution_family!r}"
            )
        self._criterion = criterion
        self._device = torch.device("cpu")
        self._members = (
            region_set_members(region_sets, region_ids, self._device)
            if region_sets
            else {}
        )
        self._temporal_coords = temporal_coords
        self._region_ids = region_ids
        self._region_labels = region_labels
        self._scorers: dict[tuple[str, str], TargetScorer] = {}
        # Scored cells and scored cells of a primary fit, per model and target.
        self._cell_counts: dict[tuple[str, str], list[int]] = {}
        self.granular_rows = _BaselineGranularRows(split)

    def update(
        self,
        *,
        model_name: str,
        target_name: str,
        results: list[BaselinePredictionResult],
        observed: torch.Tensor,
        observed_mask: torch.Tensor | None,
        weights: torch.Tensor,
        batch_data: Any,
    ) -> None:
        head = _SUPERVISION_KEY_BY_TARGET[target_name]
        forecast = _baseline_target_forecast(
            head=head,
            results=results,
            observed=observed,
            observed_mask=observed_mask,
            weights=weights,
            censored=self._criterion.censored,
        )
        key = (model_name, target_name)
        if key not in self._scorers:
            self._scorers[key] = TargetScorer(
                head,
                criterion=self._criterion,
                device=self._device,
                horizon=int(observed.shape[1]),
                region_set_members=self._members,
                granular_writer=self.granular_rows,
                temporal_coords=self._temporal_coords,
                region_ids=self._region_ids,
                region_labels=self._region_labels,
            )
            self._cell_counts[key] = [0, 0]
        self.granular_rows.identity = {
            "model": [model_name] * len(results),
            "selected_model": [result.model_name for result in results],
            "fit_status": [result.fit_status for result in results],
            "fallback_reason": [result.fallback_reason for result in results],
        }
        self._scorers[key].update(forecast, batch_data=batch_data)
        scored_cells = (forecast.weights > 0).sum(dim=1).tolist()
        counts = self._cell_counts[key]
        for result, cells in zip(results, scored_cells, strict=True):
            counts[0] += int(cells)
            if result.fit_status == "fit_success":
                counts[1] += int(cells)

    def aggregate_frame(self) -> pd.DataFrame:
        """One row of canonical scores per model and target with scored cells."""
        level_names = [
            interval_level_name(level) for level in self._criterion.interval_levels
        ]
        rows: list[dict[str, Any]] = []
        for key in sorted(self._scorers):
            model_name, target_name = key
            scored_cells, primary_cells = self._cell_counts[key]
            if scored_cells == 0:
                continue
            head = _SUPERVISION_KEY_BY_TARGET[target_name]
            score = self._scorers[key].finalize()
            metrics = score.metrics
            row: dict[str, Any] = {
                "model": model_name,
                "target": target_name,
                "mae_mean": metrics[f"mae_{head}_log1p_per_100k"],
                "rmse_mean": metrics[f"rmse_{head}_log1p_per_100k"],
                "r2_mean": metrics[f"r2_{head}_log1p_per_100k"],
                **{
                    column: metrics[metric_key]
                    for column, metric_key in _probabilistic_keys(
                        head, level_names
                    ).items()
                },
            }
            for name, region_metrics in sorted(score.region_set_metrics.items()):
                for metric_name in _REGION_SET_METRICS:
                    row[f"region_set_{name}_{metric_name}_mean"] = region_metrics[
                        f"{metric_name}_{head}_log1p_per_100k"
                    ]
            row["observed_count_mean"] = float(metrics[f"observed_count_{head}"])
            row["primary_success_rate_mean"] = primary_cells / scored_cells
            rows.append(row)
        if rows:
            return pd.DataFrame(rows)
        return pd.DataFrame(
            columns=[
                "model",
                "target",
                "mae_mean",
                "rmse_mean",
                "r2_mean",
                *_probabilistic_keys("", level_names),
                "observed_count_mean",
                "primary_success_rate_mean",
            ]
        )


def _score_baseline_targets(
    *,
    model_name: str,
    per_target_results: dict[str, list[BaselinePredictionResult]],
    obs_supervision: dict[str, Any],
    targets_dict: dict[str, torch.Tensor | None],
    batch_data: Any,
    scoring: _BaselineScoring,
    failure_rows: list[dict[str, Any]],
    temporal_coords: list[Any] | None,
    region_ids: list[str] | None,
    region_labels: list[str] | None,
) -> tuple[int, str]:
    """Score every supervised target of one baseline model and batch.

    Returns ``(completed_series, last_target_name)`` for progress logging.
    """
    completed = 0
    last_target = ""
    for target_name, spec in _SAME_SLICE_TARGET_SPECS.items():
        last_target = target_name
        head = _SUPERVISION_KEY_BY_TARGET[target_name]
        observed = obs_supervision[head]["target"]
        weights = obs_supervision[head]["weights"]
        if observed is None or weights is None:
            continue
        target_results = per_target_results[target_name]
        completed += len(target_results)
        failure_rows.extend(
            _build_baseline_failure_rows(
                batch_data=batch_data,
                spec=spec,
                results=target_results,
                temporal_coords=temporal_coords,
                region_ids=region_ids,
                region_labels=region_labels,
                model_name=model_name,
            )
        )
        scoring.update(
            model_name=model_name,
            target_name=target_name,
            results=target_results,
            observed=observed,
            observed_mask=targets_dict[f"{head}_mask"],
            weights=weights,
            batch_data=batch_data,
        )
    return completed, last_target


def compare_model_metrics_against_baselines(
    *,
    eval_metrics: dict[str, Any],
    baseline_results_csv: Path,
    output_csv: Path,
) -> Path:
    baseline_df = _normalize_baseline_target_metrics_csv(baseline_results_csv)

    model_target_metrics = {
        "hospitalizations": {
            "mae": eval_metrics.get("mae_hosp_log1p_per_100k"),
            "rmse": eval_metrics.get("rmse_hosp_log1p_per_100k"),
            "r2": eval_metrics.get("r2_hosp_log1p_per_100k"),
            "crps": eval_metrics.get("crps_hosp_log1p_per_100k"),
            "nll": eval_metrics.get("nll_hosp_log1p_per_100k"),
            "wis": eval_metrics.get("wis_hosp_log1p_per_100k"),
        },
        "wastewater": {
            "mae": eval_metrics.get("mae_ww_log1p_per_100k"),
            "rmse": eval_metrics.get("rmse_ww_log1p_per_100k"),
            "r2": eval_metrics.get("r2_ww_log1p_per_100k"),
            "crps": eval_metrics.get("crps_ww_log1p_per_100k"),
            "nll": eval_metrics.get("nll_ww_log1p_per_100k"),
            "wis": eval_metrics.get("wis_ww_log1p_per_100k"),
        },
        "cases": {
            "mae": eval_metrics.get("mae_cases_log1p_per_100k"),
            "rmse": eval_metrics.get("rmse_cases_log1p_per_100k"),
            "r2": eval_metrics.get("r2_cases_log1p_per_100k"),
            "crps": eval_metrics.get("crps_cases_log1p_per_100k"),
            "nll": eval_metrics.get("nll_cases_log1p_per_100k"),
            "wis": eval_metrics.get("wis_cases_log1p_per_100k"),
        },
        "deaths": {
            "mae": eval_metrics.get("mae_deaths_log1p_per_100k"),
            "rmse": eval_metrics.get("rmse_deaths_log1p_per_100k"),
            "r2": eval_metrics.get("r2_deaths_log1p_per_100k"),
            "crps": eval_metrics.get("crps_deaths_log1p_per_100k"),
            "nll": eval_metrics.get("nll_deaths_log1p_per_100k"),
            "wis": eval_metrics.get("wis_deaths_log1p_per_100k"),
        },
    }
    lo_baseline_by_target_metric: dict[tuple[str, str], float] = {}
    for baseline_row in baseline_df.to_dict(orient="records"):
        if str(baseline_row.get("model")) != "last_observed":
            continue
        target = str(baseline_row.get("target"))
        for metric_name in ("mae", "rmse"):
            baseline_value = baseline_row.get(f"{metric_name}_mean")
            if baseline_value is None:
                continue
            baseline_float = float(baseline_value)
            if np.isfinite(baseline_float):
                lo_baseline_by_target_metric[(target, metric_name)] = baseline_float

    rows: list[dict[str, Any]] = []
    for baseline_row in baseline_df.to_dict(orient="records"):
        target = str(baseline_row.get("target"))
        model_name = str(baseline_row["model"])
        if target in model_target_metrics:
            for metric_name in ["mae", "rmse", "r2", "crps", "nll", "wis"]:
                baseline_value = baseline_row.get(f"{metric_name}_mean")
                model_value = model_target_metrics[target].get(metric_name)
                if baseline_value is None or model_value is None:
                    continue
                if not np.isfinite(float(baseline_value)) or not np.isfinite(
                    float(model_value)
                ):
                    continue
                rows.append(
                    {
                        "target": target,
                        "baseline_model": model_name,
                        "metric": metric_name,
                        "model_value": float(model_value),
                        "baseline_value": float(baseline_value),
                        "delta_model_minus_baseline": float(model_value)
                        - float(baseline_value),
                    }
                )
            for metric_name in ("mae", "rmse"):
                lo_baseline_value = lo_baseline_by_target_metric.get(
                    (target, metric_name)
                )
                model_value = model_target_metrics[target].get(metric_name)
                if lo_baseline_value is None or model_value is None:
                    continue
                skill_value = _safe_skill_ratio(
                    numerator=float(model_value),
                    denominator=lo_baseline_value,
                )
                if skill_value is None:
                    continue
                eval_metrics[
                    _build_skill_metric_key(target=target, metric_name=metric_name)
                ] = skill_value
                if model_name == "last_observed":
                    rows.append(
                        {
                            "target": target,
                            "baseline_model": model_name,
                            "metric": f"skill_{metric_name}",
                            "model_value": float(skill_value),
                            "baseline_value": 1.0,
                            "delta_model_minus_baseline": float(skill_value) - 1.0,
                        }
                    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    return output_csv


def _build_skill_metric_key(*, target: str, metric_name: str) -> str:
    target_alias = {
        "hospitalizations": "hosp",
        "wastewater": "ww",
        "cases": "cases",
        "deaths": "deaths",
    }[target]
    return f"skill_{metric_name}_{target_alias}_log1p_per_100k_vs_lo"


def _safe_skill_ratio(*, numerator: float, denominator: float) -> float | None:
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return None
    if denominator == 0.0:
        return None
    return float(numerator / denominator)


def _normalize_baseline_target_metrics_csv(
    baseline_results_csv: Path,
) -> pd.DataFrame:
    baseline_df = pd.read_csv(baseline_results_csv)
    has_aggregate_target_metrics = {
        "target",
        "mae_mean",
        "rmse_mean",
        "r2_mean",
    }.issubset(set(baseline_df.columns))

    if has_aggregate_target_metrics:
        return baseline_df

    return pd.DataFrame(columns=["model", "target", "mae_mean", "rmse_mean", "r2_mean"])


def _extract_same_slice_history(
    batch_data: Any,
    *,
    spec: SameSliceTargetSpec,
) -> tuple[np.ndarray, np.ndarray]:
    history = getattr(batch_data, spec.history_attr, None)
    if history is None:
        raise ValueError(f"Missing history tensor for target {spec.canonical_name}")

    if spec.canonical_name == "wastewater":
        history_values = _torch_to_numpy_2d(history)
        history_mask_tensor = getattr(batch_data, "ww_hist_mask", None)
        if history_mask_tensor is None:
            raise ValueError("Missing ww_hist_mask for wastewater same-slice baseline")
        history_mask = _torch_to_numpy_2d(history_mask_tensor)
        return history_values, (history_mask > 0).astype(np.float64)

    history_np = np.asarray(history.detach().cpu().numpy(), dtype=np.float64)
    if history_np.ndim != 3 or history_np.shape[2] < 2:
        raise ValueError(
            f"Unexpected history shape for {spec.canonical_name}: {history_np.shape}"
        )
    history_values = history_np[:, :, 0]
    history_mask = (history_np[:, :, 1] > 0).astype(np.float64)
    return history_values, history_mask


def _targets_dict_from_batch(batch_data: Any) -> dict[str, torch.Tensor | None]:
    return {
        "ww": getattr(batch_data, "ww_target", None),
        "hosp": getattr(batch_data, "hosp_target", None),
        "cases": getattr(batch_data, "cases_target", None),
        "deaths": getattr(batch_data, "deaths_target", None),
        "S_target": getattr(batch_data, "S_target", None),
        "I_target": getattr(batch_data, "I_target", None),
        "H_target": getattr(batch_data, "H_target", None),
        "R_target": getattr(batch_data, "R_target", None),
        "D_target": getattr(batch_data, "D_target", None),
        "death_flow_target": getattr(batch_data, "death_flow_target", None),
        "ww_mask": getattr(batch_data, "ww_target_mask", None),
        "hosp_mask": getattr(batch_data, "hosp_target_mask", None),
        "cases_mask": getattr(batch_data, "cases_target_mask", None),
        "deaths_mask": getattr(batch_data, "deaths_target_mask", None),
    }


def _build_baseline_failure_rows(
    *,
    batch_data: Any,
    spec: SameSliceTargetSpec,
    results: list[BaselinePredictionResult],
    temporal_coords: list[Any] | None,
    region_ids: list[str] | None,
    region_labels: list[str] | None,
    model_name: str,
) -> list[dict[str, Any]]:
    target_nodes = batch_data.target_node.detach().cpu().tolist()
    window_starts = batch_data.window_start.detach().cpu().tolist()

    rows: list[dict[str, Any]] = []
    for batch_index, result in enumerate(results):
        if result.fit_status == "fit_success":
            continue
        node_id = int(target_nodes[batch_index])
        window_start = int(window_starts[batch_index])
        region_id = ""
        region_label = ""
        if region_ids is not None and 0 <= node_id < len(region_ids):
            region_id = str(region_ids[node_id])
        if region_labels is not None and 0 <= node_id < len(region_labels):
            region_label = str(region_labels[node_id])
        if not region_label:
            region_label = region_id
        rows.append(
            {
                "model": model_name,
                "selected_model": result.model_name,
                "target": spec.canonical_name,
                "node_id": node_id,
                "region_id": region_id,
                "region_label": region_label,
                "window_start": window_start,
                "window_start_date": _format_temporal_coord(
                    temporal_coords, window_start
                ),
                "fit_status": result.fit_status,
                "error_reason": result.fallback_reason,
            }
        )
    return rows


def _safe_len(obj: Any) -> int | None:
    try:
        return int(len(obj))
    except (TypeError, ValueError):
        return None


def run_same_slice_baseline_evaluation(
    *,
    config: EpiForecasterConfig,
    output_dir: Path,
    models: list[str] | None = None,
    config_path: str | None = None,
    split: str = "test",
    seasonal_period: int = 7,
) -> dict[str, Path]:
    eval_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_models = _resolve_baseline_models(models)
    logger.info(
        "[baseline_eval] Starting same-slice baseline evaluation: split=%s models=%s output_dir=%s",
        split.lower(),
        ",".join(resolved_models),
        output_dir,
    )

    loader_build_start = time.perf_counter()
    loader, _region_embeddings = build_loader_from_config(
        config=config,
        split=split,
        batch_size=1,
        device="cpu",
    )
    logger.info(
        "[baseline_eval] Loader ready in %.2fs",
        time.perf_counter() - loader_build_start,
    )
    dataset = loader.dataset
    split_start, split_end = _resolve_split_bounds(dataset)
    target_nodes = list(dataset.target_nodes)
    total_batches = _safe_len(loader)
    logger.info(
        "[baseline_eval] Dataset summary: split_bounds=(%d,%d) target_nodes=%d loader_batches=%s forecast_horizon=%d",
        split_start,
        split_end,
        len(target_nodes),
        total_batches if total_batches is not None else "unknown",
        int(config.model.forecast_horizon),
    )
    criterion = get_loss_from_config(
        config.training.loss,
        data_config=config.data,
        observation_heads_config=config.model.observation_heads,
        input_window_length=config.model.input_window_length,
        forecast_horizon=config.model.forecast_horizon,
    )
    temporal_coords = list(getattr(dataset, "_temporal_coords", []))
    dataset_temporal_covariates = _torch_to_numpy_2d(
        getattr(
            dataset,
            "temporal_covariates",
            torch.zeros((len(temporal_coords), 0), dtype=torch.float32),
        )
    )
    region_ids = list(getattr(dataset, "_region_ids", []) or [])
    region_labels = list(getattr(dataset, "_region_labels", []) or [])
    target_views = _prepare_target_views(dataset)
    global_medians = {
        target_name: _global_median_for_target(
            values=target_view.values,
            mask=target_view.mask,
            train_start=split_start,
            train_end=split_end,
        )
        for target_name, target_view in target_views.items()
    }
    logger.info(
        "[baseline_eval] Prepared target views and global medians in %.2fs",
        time.perf_counter() - eval_start,
    )

    scoring = _BaselineScoring(
        criterion=criterion,
        split=split.lower(),
        region_sets=(
            load_manifest_region_sets(Path(config.training.crossval_manifest_path))
            if split.lower() == "test" and config.training.crossval_manifest_path
            else None
        ),
        temporal_coords=temporal_coords,
        region_ids=region_ids,
        region_labels=region_labels,
    )
    failure_rows: list[dict[str, Any]] = []
    processed_batches = 0
    completed_series = 0
    last_progress_log = time.perf_counter()
    current_model_name = ""
    current_target_name = ""
    for batch_data in loader:
        batch_start = time.perf_counter()
        if hasattr(batch_data, "to"):
            batch_data = batch_data.to(torch.device("cpu"))
        targets_dict = _targets_dict_from_batch(batch_data)
        obs_supervision = criterion.compute_observation_supervision(
            targets_dict,
            device=torch.device("cpu"),
            batch_data=batch_data,
        )
        # The forecast horizon is dictated by the supervision target tensor
        # (the true eval slice length); config.model.forecast_horizon is only a
        # fallback. This keeps predictions aligned with the target mask shape.
        horizon = int(config.model.forecast_horizon)
        for _supervision in obs_supervision.values():
            _target_tensor = _supervision["target"]
            if _target_tensor is not None and _target_tensor.ndim >= 2:
                horizon = int(_target_tensor.shape[1])
                break

        for model_name in resolved_models:
            current_model_name = model_name
            per_target_results = _collect_per_target_results(
                model_name=model_name,
                batch_data=batch_data,
                horizon=horizon,
                global_medians=global_medians,
                seasonal_period=seasonal_period,
                temporal_covariates=dataset_temporal_covariates,
            )
            completed_delta, current_target_name = _score_baseline_targets(
                model_name=model_name,
                per_target_results=per_target_results,
                obs_supervision=obs_supervision,
                targets_dict=targets_dict,
                batch_data=batch_data,
                scoring=scoring,
                failure_rows=failure_rows,
                temporal_coords=temporal_coords,
                region_ids=region_ids,
                region_labels=region_labels,
            )
            completed_series += completed_delta
        processed_batches += 1
        now = time.perf_counter()
        should_log_progress = (
            processed_batches == 1
            or processed_batches % _BASELINE_PROGRESS_LOG_BATCH_INTERVAL == 0
            or (now - last_progress_log) >= _BASELINE_PROGRESS_LOG_TIME_INTERVAL_SEC
        )
        if should_log_progress:
            batch_suffix = f"/{total_batches}" if total_batches is not None else ""
            logger.info(
                "[baseline_eval] Progress: batches=%d%s series=%d current_model=%s current_target=%s elapsed=%.2fs last_batch=%.2fs",
                processed_batches,
                batch_suffix,
                completed_series,
                current_model_name or "unknown",
                current_target_name or "unknown",
                now - eval_start,
                now - batch_start,
            )
            last_progress_log = now

    aggregate_start = time.perf_counter()
    granular_df = scoring.granular_rows.frame()
    failure_df = pd.DataFrame(failure_rows, columns=_BASELINE_FAILURE_FIELDNAMES)
    aggregate_df = scoring.aggregate_frame()
    logger.info(
        "[baseline_eval] Aggregated granular rows in %.2fs: rows=%d failures=%d aggregate_rows=%d",
        time.perf_counter() - aggregate_start,
        len(granular_df),
        len(failure_df),
        len(aggregate_df),
    )
    if not failure_df.empty:
        failure_summary = (
            failure_df.groupby(["model", "target", "error_reason"], dropna=False)
            .size()
            .reset_index(name="count")
        )
        for row in failure_summary.itertuples(index=False):
            logger.warning(
                "[baseline_eval] Baseline failures: model=%s target=%s reason=%s count=%d",
                row.model,
                row.target,
                row.error_reason,
                int(row.count),
            )

    baseline_granular = output_dir / "baseline_granular.parquet"
    baseline_aggregate_metrics = output_dir / "baseline_aggregate_metrics.csv"
    baseline_metadata = output_dir / "baseline_metadata.json"
    baseline_model_usage = output_dir / "baseline_model_usage.csv"
    baseline_failures = output_dir / "baseline_failures.csv"

    granular_df.to_parquet(baseline_granular, index=False, compression="zstd")
    failure_df.to_csv(baseline_failures, index=False)
    aggregate_df.to_csv(baseline_aggregate_metrics, index=False)
    usage_source = pd.concat(
        [
            granular_df[["model", "selected_model"]],
            failure_df[["model", "selected_model"]],
        ],
        ignore_index=True,
    )
    usage_df = (
        usage_source.groupby(["model", "selected_model"], dropna=False)
        .size()
        .reset_index(name="count")
        if not usage_source.empty
        else pd.DataFrame(columns=["model", "selected_model", "count"])
    )
    usage_df.to_csv(baseline_model_usage, index=False)
    logger.info(
        "[baseline_eval] Wrote artifacts in %.2fs: granular=%s aggregate=%s usage=%s failures=%s total_elapsed=%.2fs",
        time.perf_counter() - aggregate_start,
        baseline_granular,
        baseline_aggregate_metrics,
        baseline_model_usage,
        baseline_failures,
        time.perf_counter() - eval_start,
    )

    write_granular_metadata_sidecar(
        baseline_granular,
        {
            "comparison_scope": _SAME_SLICE_COMPARISON_SCOPE,
            "split": split.lower(),
            "config_path": config_path,
        },
    )
    baseline_metadata.write_text(
        json.dumps(
            {
                "comparison_scope": _SAME_SLICE_COMPARISON_SCOPE,
                "schema_version": _SAME_SLICE_BASELINE_SCHEMA_VERSION,
                "split": split.lower(),
                "models": resolved_models,
                "config_path": config_path,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "baseline_granular": baseline_granular,
        "baseline_aggregate_metrics": baseline_aggregate_metrics,
        "baseline_model_usage": baseline_model_usage,
        "baseline_failures": baseline_failures,
        "baseline_metadata": baseline_metadata,
    }
