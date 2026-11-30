from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from evaluation.aggregate_export import (
    build_main_model_joint_observation_aggregate,
    build_main_model_target_aggregate,
    write_evaluation_summary,
    write_main_model_aggregate_csvs,
)
from models.configs import OutputConfig, TrainingParams
from tests.dataset_test_helpers import (
    make_epi_config,
    make_tiny_epi_dataset,
    write_zarr_dataset,
)
from training.epiforecaster_trainer import EpiForecasterTrainer


def test_build_main_model_target_aggregate_schema_and_mapping() -> None:
    eval_metrics = {
        "mae_hosp_log1p_per_100k": 1.0,
        "rmse_hosp_log1p_per_100k": 2.0,
        "r2_hosp_log1p_per_100k": 0.2,
        "observed_count_hosp": 11,
        "mae_ww_log1p_per_100k": 1.1,
        "rmse_ww_log1p_per_100k": 2.1,
        "r2_ww_log1p_per_100k": 0.21,
        "observed_count_ww": 12,
        "mae_cases_log1p_per_100k": 1.2,
        "rmse_cases_log1p_per_100k": 2.2,
        "r2_cases_log1p_per_100k": 0.22,
        "observed_count_cases": 13,
        "mae_deaths_log1p_per_100k": 1.3,
        "rmse_deaths_log1p_per_100k": 2.3,
        "r2_deaths_log1p_per_100k": 0.23,
        "observed_count_deaths": 14,
    }

    df = build_main_model_target_aggregate(eval_metrics=eval_metrics)
    expected_columns = [
        "model",
        "target",
        "folds",
        "mae_median",
        "mae_iqr",
        "rmse_median",
        "rmse_iqr",
        "r2_median",
        "r2_iqr",
        "observed_count_median",
        "observed_count_iqr",
    ]
    expected_columns += [
        f"{metric}_{suffix}"
        for metric in (
            "wis",
            "crps",
            "nll",
            "probabilistic_effective_count",
            "invalid_prediction_count",
            "scale_floor_count",
            "coverage_50",
            "coverage_80",
            "coverage_95",
            "interval_width_50",
            "interval_width_80",
            "interval_width_95",
        )
        for suffix in ("median", "iqr")
    ]
    expected_columns.append("mean_target_wis")
    assert list(df.columns) == expected_columns
    assert list(df["target"]) == ["hospitalizations", "wastewater", "cases", "deaths"]
    assert (df["model"] == "epiforecaster").all()
    assert (df["folds"] == 1).all()
    assert (df["mae_iqr"] == 0.0).all()
    assert (df["observed_count_iqr"] == 0.0).all()

    ww_row = df[df["target"] == "wastewater"].iloc[0]
    assert ww_row["mae_median"] == pytest.approx(1.1)
    assert ww_row["observed_count_median"] == pytest.approx(12.0)


def test_mean_target_wis_is_equal_head_mean_and_fails_closed() -> None:
    metrics = {
        f"wis_{head}_log1p_per_100k": value
        for head, value in zip(("ww", "hosp", "cases", "deaths"), (1.0, 2.0, 3.0, 6.0))
    }
    df = build_main_model_target_aggregate(eval_metrics=metrics)
    assert df["mean_target_wis"].eq(3.0).all()

    invalid = {**metrics, "invalid_prediction_count_cases": 1}
    assert build_main_model_target_aggregate(invalid)["mean_target_wis"].isna().all()
    missing = {k: v for k, v in metrics.items() if "deaths" not in k}
    assert build_main_model_target_aggregate(missing)["mean_target_wis"].isna().all()


def test_build_main_model_target_aggregate_missing_metrics_are_nan() -> None:
    df = build_main_model_target_aggregate(eval_metrics={})
    assert df["mae_median"].isna().all()
    assert df["mae_iqr"].isna().all()
    assert df["observed_count_median"].isna().all()
    assert df["observed_count_iqr"].isna().all()


def test_build_main_model_joint_observation_aggregate_excludes_sird_supervision() -> (
    None
):
    eval_metrics = {
        "loss_ww": 1.0,
        "loss_hosp": 2.0,
        "loss_cases": 3.0,
        "loss_deaths": 4.0,
        "loss_ww_weighted": 10.0,
        "loss_hosp_weighted": 20.0,
        "loss_cases_weighted": 30.0,
        "loss_deaths_weighted": 40.0,
        "loss_sird_supervision_weighted": 99999.0,
        "observed_count_ww": 7,
        "observed_count_hosp": 8,
        "observed_count_cases": 9,
        "observed_count_deaths": 10,
    }
    df = build_main_model_joint_observation_aggregate(eval_metrics=eval_metrics)

    expected_columns = [
        "model",
        "folds",
        "joint_obs_loss_total_median",
        "joint_obs_loss_total_iqr",
        "joint_loss_ww_median",
        "joint_loss_ww_iqr",
        "joint_loss_hosp_median",
        "joint_loss_hosp_iqr",
        "joint_loss_cases_median",
        "joint_loss_cases_iqr",
        "joint_loss_deaths_median",
        "joint_loss_deaths_iqr",
        "joint_loss_ww_weighted_median",
        "joint_loss_ww_weighted_iqr",
        "joint_loss_hosp_weighted_median",
        "joint_loss_hosp_weighted_iqr",
        "joint_loss_cases_weighted_median",
        "joint_loss_cases_weighted_iqr",
        "joint_loss_deaths_weighted_median",
        "joint_loss_deaths_weighted_iqr",
        "joint_observed_count_ww_median",
        "joint_observed_count_ww_iqr",
        "joint_observed_count_hosp_median",
        "joint_observed_count_hosp_iqr",
        "joint_observed_count_cases_median",
        "joint_observed_count_cases_iqr",
        "joint_observed_count_deaths_median",
        "joint_observed_count_deaths_iqr",
    ]
    assert list(df.columns) == expected_columns
    row = df.iloc[0]
    assert row["joint_obs_loss_total_median"] == pytest.approx(100.0)
    assert row["joint_loss_hosp_weighted_median"] == pytest.approx(20.0)
    assert row["joint_loss_hosp_weighted_iqr"] == pytest.approx(0.0)
    assert row["joint_observed_count_cases_median"] == pytest.approx(9.0)


def test_write_main_model_aggregate_csvs_writes_expected_paths(tmp_path: Path) -> None:
    eval_metrics = {
        "mae_hosp_log1p_per_100k": 1.0,
        "rmse_hosp_log1p_per_100k": 2.0,
        "r2_hosp_log1p_per_100k": 0.2,
        "observed_count_hosp": 1,
        "mae_ww_log1p_per_100k": 1.0,
        "rmse_ww_log1p_per_100k": 2.0,
        "r2_ww_log1p_per_100k": 0.2,
        "observed_count_ww": 1,
        "mae_cases_log1p_per_100k": 1.0,
        "rmse_cases_log1p_per_100k": 2.0,
        "r2_cases_log1p_per_100k": 0.2,
        "observed_count_cases": 1,
        "mae_deaths_log1p_per_100k": 1.0,
        "rmse_deaths_log1p_per_100k": 2.0,
        "r2_deaths_log1p_per_100k": 0.2,
        "observed_count_deaths": 1,
        "loss_ww": 1.0,
        "loss_hosp": 2.0,
        "loss_cases": 3.0,
        "loss_deaths": 4.0,
        "loss_ww_weighted": 1.0,
        "loss_hosp_weighted": 2.0,
        "loss_cases_weighted": 3.0,
        "loss_deaths_weighted": 4.0,
    }

    artifacts = write_main_model_aggregate_csvs(
        run_dir=tmp_path,
        split="val",
        eval_metrics=eval_metrics,
    )
    assert "val_main_model_aggregate_metrics" in artifacts
    assert "val_main_model_joint_loss_aggregate" in artifacts
    for path in artifacts.values():
        assert path.exists()

    target_df = pd.read_csv(artifacts["val_main_model_aggregate_metrics"])
    joint_df = pd.read_csv(artifacts["val_main_model_joint_loss_aggregate"])
    assert not target_df.empty
    assert not joint_df.empty


@pytest.mark.epiforecaster
def test_run_writes_aggregates_and_summary_for_val_and_test(tmp_path: Path) -> None:
    dataset_path = tmp_path / "tiny.zarr"
    write_zarr_dataset(make_tiny_epi_dataset(periods=16, num_nodes=8), dataset_path)
    config = make_epi_config(dataset_path)
    config.training = TrainingParams(
        epochs=1,
        batch_size=8,
        device="cpu",
        enable_mixed_precision=False,
        num_workers=0,
        val_workers=0,
        test_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        plot_forecasts=False,
        early_stopping_patience=None,
        run_final_evaluation=True,
    )
    config.output = OutputConfig(
        log_dir=str(tmp_path / "training"),
        experiment_name="exp",
        wandb_mode="disabled",
    )

    results = EpiForecasterTrainer(config, model_id="model").run()

    run_dir = tmp_path / "training/exp/model"
    artifacts = results["metric_artifacts"]
    assert set(artifacts) == {
        "val_main_model_aggregate_metrics",
        "val_main_model_joint_loss_aggregate",
        "test_main_model_aggregate_metrics",
        "test_main_model_joint_loss_aggregate",
        "test_summary",
    }
    assert all(Path(path).is_file() for path in artifacts.values())
    # Run-level indicators reach disk only through the test summary.
    summary = json.loads((run_dir / "test_summary.json").read_text())
    assert summary["split"] == "test"
    assert summary["checkpoint"] == str(
        (run_dir / "checkpoints/best_model.pt").resolve()
    )
    assert "latent_plausibility_i_collapse_fraction" in summary["metrics"]


def test_write_evaluation_summary_converts_tensor_and_non_finite_metrics(
    tmp_path: Path,
) -> None:
    path = write_evaluation_summary(
        tmp_path / "nested/test_summary.json",
        checkpoint=tmp_path / "best_model.pt",
        split="test",
        eval_loss=float("inf"),
        metrics={
            "count": torch.tensor(3),
            "per_horizon": torch.tensor([0.5, float("nan")]),
            "nested": {"value": 1.5},
        },
    )

    summary = json.loads(path.read_text())
    assert summary["schema_version"] == 1
    assert summary["eval_loss"] is None
    assert summary["metrics"] == {
        "count": 3,
        "per_horizon": [0.5, None],
        "nested": {"value": 1.5},
    }
    with pytest.raises(TypeError, match="Unsupported evaluation metric value"):
        write_evaluation_summary(
            tmp_path / "bad.json",
            checkpoint=tmp_path / "best_model.pt",
            split="test",
            eval_loss=0.0,
            metrics={"bad": object()},
        )
