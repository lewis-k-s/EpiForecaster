from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import dataviz.granular_comparison as granular_comparison_module
import evaluation.eval_loop as eval_loop_module
from data.epi_dataset import WindowCoordinates
from dataviz.granular_comparison import compare_granular_csvs
from evaluation.eval_loop import eval_checkpoint, evaluate_loader, evaluate_split
from evaluation.losses import JointInferenceLoss
from models.configs import ObservationHeadConfig, OutputConfig, TrainingParams
from models.observation_heads import ClinicalObservationHead, WastewaterObservationHead
from tests.dataset_test_helpers import make_epi_config
from tests.eval_test_helpers import make_granular_row, write_granular_fixture


class _DummyDataset:
    def __init__(self) -> None:
        self.window_coordinates = WindowCoordinates(
            dates=list(pd.date_range("2024-01-01", periods=8, freq="D")),
            region_ids=["08001", "08002"],
            region_labels=["Region A", "08002"],
            region_name_source=Path("/tmp/regions.geojson"),
            run_id="real",
        )
        self.aligned_data_path = Path("/tmp/dummy-dataset.zarr")
        self.run_id = "real"
        self.node_static_covariates = {"Pop": torch.tensor([1000.0, 10000.0])}

    def __len__(self) -> int:
        return 2


class _DummyLoader:
    def __init__(self, batches: list[object]) -> None:
        self._batches = batches
        self.dataset = _DummyDataset()

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


class _DummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward_batch(self, batch_data, region_embeddings=None, **kwargs):  # noqa: ANN001
        return batch_data.model_outputs, batch_data.targets_dict

    def forward_inputs(self, batch_data, region_embeddings=None, **kwargs):  # noqa: ANN001
        return {"batch_data": batch_data}

    def forward(self, batch_data):  # noqa: ANN001
        return batch_data.model_outputs

    @staticmethod
    def batch_targets(batch_data):  # noqa: ANN001
        return batch_data.targets_dict


def _make_batch() -> SimpleNamespace:
    batch = SimpleNamespace(
        target_node=torch.tensor([0, 1], dtype=torch.long),
        window_start=torch.tensor([0, 1], dtype=torch.long),
        node_labels=["region-a", "region-b"],
        hosp_hist=torch.zeros((2, 3, 3), dtype=torch.float32),
        model_outputs={
            "pred_hosp": torch.tensor(
                [[0.0, 1.0, 2.5], [0.0, 1.5, 3.0]],
                dtype=torch.float32,
            ),
            "pred_ww": torch.tensor(
                [[0.0, 0.4, 0.4], [0.0, 0.5, 0.5]],
                dtype=torch.float32,
            ),
            "pred_cases": torch.tensor(
                [[0.0, 3.0, 4.0], [0.0, 5.0, 6.0]],
                dtype=torch.float32,
            ),
            "pred_deaths": torch.tensor(
                [[1.0, 0.0], [1.0, 0.0]],
                dtype=torch.float32,
            ),
            "mechanistic_hosp": torch.tensor(
                [[0.0, 0.75, 2.0], [0.0, 1.0, 2.5]],
                dtype=torch.float32,
            ),
            "residual_hosp": torch.tensor(
                [[0.0, 0.25, 0.5], [0.0, 0.5, 0.5]],
                dtype=torch.float32,
            ),
            "mechanistic_ww": torch.tensor(
                [[0.0, 0.3, 0.25], [0.0, 0.4, 0.45]],
                dtype=torch.float32,
            ),
            "residual_ww": torch.tensor(
                [[0.0, 0.1, 0.15], [0.0, 0.1, 0.05]],
                dtype=torch.float32,
            ),
            "mechanistic_cases": torch.tensor(
                [[0.0, 2.5, 3.5], [0.0, 4.0, 5.0]],
                dtype=torch.float32,
            ),
            "residual_cases": torch.tensor(
                [[0.0, 0.5, 0.5], [0.0, 1.0, 1.0]],
                dtype=torch.float32,
            ),
            "mechanistic_deaths": torch.tensor(
                [[0.75, 0.25], [0.8, 0.2]],
                dtype=torch.float32,
            ),
            "residual_deaths": torch.tensor(
                [[0.25, -0.25], [0.2, -0.2]],
                dtype=torch.float32,
            ),
            "S_trajectory": torch.full((2, 3), 0.7, dtype=torch.float32),
            "I_trajectory": torch.full((2, 3), 0.1, dtype=torch.float32),
            "H_trajectory": torch.full((2, 3), 0.05, dtype=torch.float32),
            "R_trajectory": torch.full((2, 3), 0.1, dtype=torch.float32),
            "D_trajectory": torch.full((2, 3), 0.05, dtype=torch.float32),
            "hospitalization_flow": torch.tensor(
                [[0.02, 0.03], [0.04, 0.05]],
                dtype=torch.float32,
            ),
            "death_flow": torch.zeros((2, 2), dtype=torch.float32),
            "infection_flow": torch.tensor(
                [[0.001, 0.002], [0.003, 0.004]],
                dtype=torch.float32,
            ),
            "beta_t": torch.full((2, 2), 0.3, dtype=torch.float32),
            "gamma_t": torch.full((2, 2), 0.1, dtype=torch.float32),
            "mortality_t": torch.full((2, 2), 0.01, dtype=torch.float32),
            "hospitalization_rate_t": torch.full((2, 2), 0.05, dtype=torch.float32),
            "observation_source_hosp": torch.tensor(
                [[0.0, 0.02, 0.03], [0.0, 0.04, 0.05]],
                dtype=torch.float32,
            ),
            "observation_source_ww": torch.full((2, 3), 0.1, dtype=torch.float32),
            "observation_source_cases": torch.full((2, 3), 0.1, dtype=torch.float32),
            "observation_source_deaths": torch.zeros((2, 2), dtype=torch.float32),
            "physics_residual": torch.zeros((2, 2), dtype=torch.float32),
        },
        targets_dict={
            "hosp": torch.tensor([[1.0, 2.0], [2.0, 3.0]], dtype=torch.float32),
            "ww": torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float32),
            "cases": torch.tensor([[2.0, 4.0], [8.0, 6.0]], dtype=torch.float32),
            "deaths": torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32),
            "hosp_mask": torch.ones((2, 2), dtype=torch.float32),
            "ww_mask": torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float32),
            "cases_mask": torch.tensor([[1.0, 0.0], [1.0, 1.0]], dtype=torch.float32),
            "deaths_mask": torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
        },
        mob_batch=None,
    )
    batch.to = lambda device, **_: batch
    return batch


def _assert_metric_dicts_match(
    left: dict[str, float | list[float]],
    right: dict[str, float | list[float]],
) -> None:
    assert left.keys() == right.keys()
    for key in left:
        left_value = left[key]
        right_value = right[key]
        if isinstance(left_value, list):
            assert left_value == pytest.approx(right_value)
            continue
        if isinstance(left_value, float) and isinstance(right_value, float):
            if math.isnan(left_value) and math.isnan(right_value):
                continue
        assert left_value == pytest.approx(right_value)


def _assert_nested_node_mae_match(
    left: dict[str, dict[int, float]],
    right: dict[str, dict[int, float]],
) -> None:
    assert left.keys() == right.keys()
    for target in left:
        assert left[target] == pytest.approx(right[target])


def test_evaluate_loader_writes_granular_parquet_without_changing_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _DummyModel()
    batch = _make_batch()
    loader = _DummyLoader([batch])
    criterion = JointInferenceLoss(obs_weight_sum=4.0, latent_total_weight=0.0)

    baseline_loss, baseline_metrics, baseline_node_mae = evaluate_loader(
        model=model,
        loader=loader,
        criterion=criterion,
        horizon=2,
        device=torch.device("cpu"),
    )
    assert baseline_metrics["observation_latent_hosp_observed_count"] == 4
    for pathway in ("full", "mechanistic_only"):
        prefix = f"observation_latent_hosp_{pathway}"
        assert baseline_metrics[f"{prefix}_mean_window_spearman"] == pytest.approx(1.0)
        assert baseline_metrics[f"{prefix}_window_spearman_total_count"] == 2
        assert baseline_metrics[f"{prefix}_window_spearman_candidate_count"] == 2
        assert baseline_metrics[f"{prefix}_window_spearman_eligible_count"] == 2
        assert baseline_metrics[f"{prefix}_window_spearman_candidate_fraction"] == (
            pytest.approx(1.0)
        )
        assert baseline_metrics[f"{prefix}_window_spearman_eligible_fraction"] == (
            pytest.approx(1.0)
        )
        assert baseline_metrics[
            f"{prefix}_window_spearman_eligible_given_candidate_fraction"
        ] == pytest.approx(1.0)
    assert "observation_latent_hosp_mean_window_spearman" not in baseline_metrics
    assert (
        "observation_latent_hosp_mean_window_mechanistic_spearman"
        not in baseline_metrics
    )
    zero_eligible_prefix = "observation_latent_ww_full"
    assert math.isnan(baseline_metrics[f"{zero_eligible_prefix}_mean_window_spearman"])
    assert baseline_metrics[f"{zero_eligible_prefix}_window_spearman_total_count"] == 2
    assert (
        baseline_metrics[f"{zero_eligible_prefix}_window_spearman_candidate_count"] == 1
    )
    assert (
        baseline_metrics[f"{zero_eligible_prefix}_window_spearman_eligible_count"] == 0
    )
    assert baseline_metrics[
        f"{zero_eligible_prefix}_window_spearman_candidate_fraction"
    ] == pytest.approx(0.5)
    assert baseline_metrics[
        f"{zero_eligible_prefix}_window_spearman_eligible_fraction"
    ] == pytest.approx(0.0)
    assert baseline_metrics[
        f"{zero_eligible_prefix}_window_spearman_eligible_given_candidate_fraction"
    ] == pytest.approx(0.0)

    granular_output = tmp_path / "eval_granular.parquet"
    per_head_csv = tmp_path / "eval_node_metrics_per_head.csv"
    with caplog.at_level(logging.INFO):
        granular_loss, granular_metrics, granular_node_mae = evaluate_loader(
            model=model,
            loader=loader,
            criterion=criterion,
            horizon=2,
            device=torch.device("cpu"),
            granular_output_path=granular_output,
            granular_eval_format="parquet",
            per_head_node_metrics_csv_path=per_head_csv,
            granular_metadata={"max_batches": 50},
            log_every=1,
        )

    assert granular_loss == pytest.approx(baseline_loss)
    _assert_metric_dicts_match(granular_metrics, baseline_metrics)
    _assert_nested_node_mae_match(granular_node_mae, baseline_node_mae)
    assert any("stage=batch_fetched" in record.message for record in caplog.records)
    assert any(
        "stage=granular_write_complete" in record.message for record in caplog.records
    )

    df = pd.read_parquet(granular_output)
    df["region_id"] = df["region_id"].fillna("").astype(str)
    assert list(df.columns) == [
        "split",
        "target",
        "node_id",
        "region_id",
        "region_label",
        "window_start",
        "window_start_date",
        "horizon",
        "target_index",
        "target_date",
        "observed",
        "prediction",
        "mechanistic_prediction",
        "residual_contribution",
        "relevant_latent_name",
        "relevant_latent_value",
        "abs_error",
        "sq_error",
        "nll",
        "crps",
        "wis",
        "distribution_loc",
        "distribution_scale",
        "distribution_family",
        "distribution_df",
        "observed_mask",
        "observation_weight",
        "interval_low_50",
        "interval_high_50",
        "covered_50",
        "interval_low_80",
        "interval_high_80",
        "covered_80",
        "interval_low_95",
        "interval_high_95",
        "covered_95",
    ]
    assert len(df) == (
        granular_metrics["observed_count_hosp"]
        + granular_metrics["observed_count_ww"]
        + granular_metrics["observed_count_cases"]
        + granular_metrics["observed_count_deaths"]
    )
    assert not (
        (df["target"] == "cases") & (df["node_id"] == 0) & (df["horizon"] == 2)
    ).any()
    assert not (
        (df["target"] == "wastewater") & (df["node_id"] == 1) & (df["horizon"] == 1)
    ).any()

    hosp_row = df[
        (df["target"] == "hospitalizations")
        & (df["node_id"] == 0)
        & (df["horizon"] == 1)
    ].iloc[0]
    assert hosp_row["window_start"] == 0
    assert hosp_row["region_id"] == "08001"
    assert hosp_row["region_label"] == "Region A"
    assert hosp_row["window_start_date"] == "2024-01-01T00:00:00"
    assert hosp_row["target_index"] == 3
    assert hosp_row["target_date"] == "2024-01-04T00:00:00"
    assert hosp_row["observed"] == pytest.approx(1.0)
    assert hosp_row["prediction"] == pytest.approx(1.0)
    assert hosp_row["mechanistic_prediction"] == pytest.approx(0.75)
    assert hosp_row["residual_contribution"] == pytest.approx(0.25)
    assert hosp_row["relevant_latent_name"] == "hospitalization_flow"
    assert hosp_row["relevant_latent_value"] == pytest.approx(0.02)
    assert hosp_row["abs_error"] == pytest.approx(0.0)
    assert math.isfinite(hosp_row["nll"])
    assert math.isfinite(hosp_row["crps"])
    assert hosp_row["covered_80"] == pytest.approx(1.0)

    fallback_row = df[
        (df["target"] == "hospitalizations")
        & (df["node_id"] == 1)
        & (df["horizon"] == 1)
    ].iloc[0]
    assert fallback_row["region_id"] == "08002"
    assert fallback_row["region_label"] == "08002"

    meta = pd.read_json(granular_output.with_suffix(".parquet.meta.json"), typ="series")
    assert meta["schema_version"] == "5"
    assert meta["granular_eval_format"] == "parquet"
    assert bool(meta["observed_only"]) is True
    assert meta["max_batches"] == 50
    assert meta["region_name_source"] == "/tmp/regions.geojson"
    assert meta["run_id"] == "real"
    assert meta["relevant_source_mapping"] == {
        "hosp": "hospitalization_flow",
        "ww": "I",
        "cases": "I",
        "deaths": "death_flow",
    }

    per_head_df = pd.read_csv(per_head_csv, dtype={"region_id": str})
    assert list(per_head_df.columns) == [
        "target",
        "node_id",
        "region_id",
        "region_label",
        "population",
        "observed_count",
        "mae",
        "rmse",
    ]
    assert len(per_head_df) == 8

    hosp_row = per_head_df[
        (per_head_df["target"] == "hospitalizations") & (per_head_df["node_id"] == 0)
    ].iloc[0]
    assert hosp_row["region_id"] == "08001"
    assert hosp_row["region_label"] == "Region A"
    assert hosp_row["population"] == pytest.approx(1000.0)
    assert hosp_row["observed_count"] == 2
    assert hosp_row["mae"] == pytest.approx(0.25)
    assert hosp_row["rmse"] == pytest.approx(math.sqrt(0.125))

    deaths_row = per_head_df[
        (per_head_df["target"] == "deaths") & (per_head_df["node_id"] == 1)
    ].iloc[0]
    assert deaths_row["observed_count"] == 1
    assert deaths_row["mae"] == pytest.approx(1.0)

    per_head_meta = json.loads(
        per_head_csv.with_suffix(".csv.meta.json").read_text(encoding="utf-8")
    )
    assert per_head_meta["schema_version"] == "1"
    assert per_head_meta["dataset_path"] == "/tmp/dummy-dataset.zarr"
    assert per_head_meta["run_id"] == "real"
    assert per_head_meta["split"] == "eval"
    assert per_head_meta["relevant_source_mapping"] == {
        "hosp": "hospitalization_flow",
        "ww": "I",
        "cases": "I",
        "deaths": "death_flow",
    }


def test_evaluate_loader_uses_configured_compartment_plot_sources(
    tmp_path: Path,
) -> None:
    granular_csv = tmp_path / "configured_sources.csv"
    evaluate_loader(
        model=_DummyModel(),
        loader=_DummyLoader([_make_batch()]),
        criterion=JointInferenceLoss(obs_weight_sum=4.0, latent_total_weight=0.0),
        horizon=2,
        device=torch.device("cpu"),
        granular_output_path=granular_csv,
        granular_eval_format="csv",
        relevant_source_mapping={
            "hosp": "H",
            "ww": "I",
            "cases": "I",
            "deaths": "D",
        },
    )

    rows = pd.read_csv(granular_csv)
    hosp_row = rows[
        (rows["target"] == "hospitalizations") & (rows["horizon"] == 1)
    ].iloc[0]
    assert hosp_row["relevant_latent_name"] == "H"
    assert hosp_row["relevant_latent_value"] == pytest.approx(0.05)

    deaths_row = rows[(rows["target"] == "deaths") & (rows["horizon"] == 1)].iloc[0]
    assert deaths_row["relevant_latent_name"] == "D"
    assert deaths_row["relevant_latent_value"] == pytest.approx(0.05)

    metadata = json.loads(
        granular_csv.with_suffix(".csv.meta.json").read_text(encoding="utf-8")
    )
    assert metadata["relevant_source_mapping"] == {
        "hosp": "H",
        "ww": "I",
        "cases": "I",
        "deaths": "D",
    }


def test_evaluate_loader_csv_opt_in_writes_legacy_granular_csv(
    tmp_path: Path,
) -> None:
    model = _DummyModel()
    batch = _make_batch()
    loader = _DummyLoader([batch])
    criterion = JointInferenceLoss(obs_weight_sum=4.0, latent_total_weight=0.0)
    granular_csv = tmp_path / "eval_granular.csv"

    evaluate_loader(
        model=model,
        loader=loader,
        criterion=criterion,
        horizon=2,
        device=torch.device("cpu"),
        granular_output_path=granular_csv,
        granular_eval_format="csv",
    )

    df = pd.read_csv(granular_csv, dtype={"region_id": str})
    assert list(df.columns) == [
        "split",
        "target",
        "node_id",
        "region_id",
        "region_label",
        "window_start",
        "window_start_date",
        "horizon",
        "target_index",
        "target_date",
        "observed",
        "prediction",
        "mechanistic_prediction",
        "residual_contribution",
        "relevant_latent_name",
        "relevant_latent_value",
        "abs_error",
        "sq_error",
        "nll",
        "crps",
        "wis",
        "distribution_loc",
        "distribution_scale",
        "distribution_family",
        "distribution_df",
        "observed_mask",
        "observation_weight",
        "interval_low_50",
        "interval_high_50",
        "covered_50",
        "interval_low_80",
        "interval_high_80",
        "covered_80",
        "interval_low_95",
        "interval_high_95",
        "covered_95",
    ]
    meta = pd.read_json(granular_csv.with_suffix(".csv.meta.json"), typ="series")
    assert meta["granular_eval_format"] == "csv"


class _ExplodingModel(_DummyModel):
    def forward_batch(self, batch_data, region_embeddings=None, **kwargs):  # noqa: ANN001
        raise RuntimeError("boom")

    def forward(self, batch_data):  # noqa: ANN001
        raise RuntimeError("boom")


def test_evaluate_loader_logs_batch_context_on_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _ExplodingModel()
    batch = _make_batch()
    loader = _DummyLoader([batch])
    criterion = JointInferenceLoss(obs_weight_sum=4.0, latent_total_weight=0.0)

    with caplog.at_level(logging.INFO):
        with pytest.raises(RuntimeError, match="boom"):
            evaluate_loader(
                model=model,
                loader=loader,
                criterion=criterion,
                horizon=2,
                device=torch.device("cpu"),
                split_name="Eval",
                log_every=1,
            )

    assert any(
        "[eval] Evaluation failed: split=Eval batch=0 stage=forward_batch"
        in record.message
        for record in caplog.records
    )


_FOLD_KEYS = {
    "crossval_fold_index",
    "crossval_num_folds",
    "crossval_holdout_role",
    "crossval_region_set",
    "crossval_manifest_path",
    "crossval_manifest_sha256",
}


def _evaluate_split_kwargs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    training: TrainingParams,
    *,
    split: str = "Test",
) -> dict[str, object]:
    config = make_epi_config(tmp_path / "dataset.zarr")
    config.training = training
    config.output = OutputConfig(
        log_dir=str(tmp_path), experiment_name="folds", write_granular_eval=True
    )
    captured: dict[str, object] = {}

    def _fake_evaluate_loader(**kwargs):  # noqa: ANN001
        captured.update(kwargs)
        return 0.0, {}, {}

    monkeypatch.setattr(eval_loop_module, "evaluate_loader", _fake_evaluate_loader)
    run_dir = tmp_path / "run"
    loader = SimpleNamespace(
        dataset=_DummyDataset(),
        batch_size=4,
        num_workers=0,
        prefetch_factor=None,
        pin_memory=False,
    )
    evaluate_split(
        config,
        _DummyModel(),
        loader,  # type: ignore[arg-type]
        split=split,
        criterion=JointInferenceLoss(obs_weight_sum=4.0, latent_total_weight=0.0),
        region_embeddings=None,
        checkpoint=run_dir / "checkpoints" / "best_model.pt",
        run_dir=run_dir,
    )
    return captured


def test_evaluate_split_records_fold_and_manifest_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "region_sets": {"base": ["08001"]},
                "folds": [{"fold_index": 0, "region_ids": ["08001", "08002"]}],
            }
        ),
        encoding="utf-8",
    )
    kwargs = _evaluate_split_kwargs(
        monkeypatch,
        tmp_path,
        TrainingParams(
            node_split_strategy="crossval",
            crossval_enabled=True,
            crossval_num_folds=5,
            crossval_fold_index=2,
            crossval_manifest_path=str(manifest),
        ),
    )

    assert kwargs["split_name"] == "Test"
    assert kwargs["granular_output_path"] == tmp_path / "run" / "test_granular.parquet"
    assert kwargs["granular_eval_format"] == "parquet"
    assert kwargs["region_sets"] == {"base": frozenset({"08001"})}
    metadata = kwargs["granular_metadata"]
    assert isinstance(metadata, dict)
    assert {key: metadata[key] for key in _FOLD_KEYS} == {
        "crossval_fold_index": 2,
        "crossval_num_folds": 5,
        "crossval_holdout_role": "test",
        "crossval_region_set": None,
        "crossval_manifest_path": str(manifest),
        "crossval_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    assert metadata["config_path"] == tmp_path / "run" / "config.yaml"
    assert metadata["split"] == "test"


@pytest.mark.parametrize(
    "training",
    [
        TrainingParams(),
        TrainingParams(node_split_strategy="stratified", crossval_enabled=True),
        TrainingParams(
            split_strategy="time",
            crossval_enabled=True,
            train_end_date="2020-01-02",
            val_end_date="2020-01-03",
        ),
    ],
    ids=["random", "stratified", "time"],
)
def test_evaluate_split_omits_fold_without_cross_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    training: TrainingParams,
) -> None:
    kwargs = _evaluate_split_kwargs(monkeypatch, tmp_path, training)

    metadata = kwargs["granular_metadata"]
    assert isinstance(metadata, dict)
    assert not _FOLD_KEYS & metadata.keys()
    assert kwargs["region_sets"] is None


def test_eval_checkpoint_threads_eval_overrides_to_loader_and_evaluator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model = _DummyModel()
    config = SimpleNamespace(
        data=SimpleNamespace(
            dataset_path=Path("/tmp/dummy-dataset.zarr"), window_stride=7
        ),
        model=SimpleNamespace(
            forecast_horizon=2,
            input_window_length=3,
            observation_heads=ObservationHeadConfig(),
        ),
        output=SimpleNamespace(
            write_granular_eval=True,
            granular_eval_format="parquet",
            resolve_granular_eval_filename=lambda *, split: f"{split}_granular.parquet",
            experiment_name="crossval-test",
        ),
        training=SimpleNamespace(
            loss=SimpleNamespace(),
            node_split_population_bins=5,
            node_split_strategy="random",
            test_split=0.2,
            val_split=0.1,
            seed=42,
            batch_size=32,
            prefetch_factor=4,
            pin_memory=True,
            crossval_manifest_path=None,
            split_strategy="node",
            crossval_enabled=False,
        ),
    )
    dataset = _DummyDataset()
    loader = SimpleNamespace(
        dataset=dataset,
        batch_size=8,
        num_workers=0,
        prefetch_factor=None,
        pin_memory=False,
    )
    captured: dict[str, object] = {}

    def _fake_load_model_from_checkpoint(checkpoint_path, *, device, overrides):  # noqa: ANN001
        captured["load_device"] = device
        captured["load_overrides"] = overrides
        return model, config, {"checkpoint_path": checkpoint_path}

    def _fake_build_loader_from_config(  # noqa: ANN001
        cfg,
        *,
        split,
        batch_size,
        device,
        num_workers,
        pin_memory,
        prefetch_factor,
    ):
        captured["loader_args"] = {
            "cfg": cfg,
            "split": split,
            "batch_size": batch_size,
            "device": device,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "prefetch_factor": prefetch_factor,
        }
        return loader, None

    def _fake_build_criterion(*args, **kwargs):  # noqa: ANN001
        return SimpleNamespace()

    def _fake_evaluate_loader(**kwargs):  # noqa: ANN001
        captured["evaluate_kwargs"] = kwargs
        return 1.25, {"mae": 2.5}, {"hospitalizations": {1: 0.5}}

    monkeypatch.setattr(
        eval_loop_module,
        "load_model_from_checkpoint",
        _fake_load_model_from_checkpoint,
    )
    monkeypatch.setattr(
        eval_loop_module,
        "build_loader_from_config",
        _fake_build_loader_from_config,
    )
    monkeypatch.setattr(
        eval_loop_module,
        "build_criterion",
        _fake_build_criterion,
    )
    monkeypatch.setattr(eval_loop_module, "evaluate_loader", _fake_evaluate_loader)

    checkpoint_path = tmp_path / "run" / "checkpoints" / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text("stub", encoding="utf-8")

    result = eval_checkpoint(
        checkpoint_path=checkpoint_path,
        split="test",
        device="cpu",
        overrides=["training.device=cpu", "training.prefetch_factor=2"],
        per_head_node_metrics_csv_path=tmp_path / "test_node_metrics_per_head.csv",
        batch_size=8,
        num_workers=0,
        pin_memory=False,
        prefetch_factor=0,
        log_every=3,
    )

    assert result["eval_loss"] == pytest.approx(1.25)
    assert result["eval_metrics"]["mae"] == pytest.approx(2.5)
    assert captured["loader_args"] == {
        "cfg": config,
        "split": "test",
        "batch_size": 8,
        "device": "cpu",
        "num_workers": 0,
        "pin_memory": False,
        "prefetch_factor": 0,
    }
    assert captured["evaluate_kwargs"]["log_every"] == 3
    assert (
        captured["evaluate_kwargs"]["per_head_node_metrics_csv_path"]
        == tmp_path / "test_node_metrics_per_head.csv"
    )
    assert (
        captured["evaluate_kwargs"]["granular_output_path"]
        == checkpoint_path.parent.parent / "test_granular.parquet"
    )
    assert captured["evaluate_kwargs"]["granular_eval_format"] == "parquet"
    assert captured["evaluate_kwargs"]["granular_metadata"]["eval_num_workers"] == 0
    assert (
        captured["evaluate_kwargs"]["granular_metadata"]["eval_prefetch_factor"] is None
    )
    assert captured["evaluate_kwargs"]["granular_metadata"]["eval_pin_memory"] is False
    assert captured["evaluate_kwargs"]["node_metrics_target"] == "hospitalizations"
    assert captured["evaluate_kwargs"]["relevant_source_mapping"] == {
        "hosp": "hospitalization_flow",
        "ww": "I",
        "cases": "I",
        "deaths": "death_flow",
    }


def test_compare_granular_csvs_strict_join_and_aggregates(tmp_path: Path) -> None:
    baseline_csv = tmp_path / "baseline.csv"
    candidate_csv = tmp_path / "candidate.csv"

    base_rows = [
        make_granular_row(),
        make_granular_row(
            horizon=2,
            target_index=4,
            target_date="2024-01-05",
            observed=12.0,
            abs_error=1.0,
            sq_error=1.0,
        ),
    ]
    cand_rows = [
        {
            **base_rows[0],
            "abs_error": 1.0,
            "sq_error": 1.0,
        },
        {
            **base_rows[1],
            "abs_error": 3.0,
            "sq_error": 9.0,
        },
    ]

    write_granular_fixture(baseline_csv, base_rows)
    write_granular_fixture(candidate_csv, cand_rows)

    output_dir = tmp_path / "compare"
    artifacts = compare_granular_csvs(
        baseline_csv=baseline_csv,
        candidate_csv=candidate_csv,
        output_dir=output_dir,
    )

    assert artifacts["matched_rows"] == 2

    paired_df = pd.read_csv(output_dir / "paired_row_deltas.csv")
    assert paired_df["abs_error_uplift"].tolist() == pytest.approx([1.0, -2.0])

    horizon_df = pd.read_csv(output_dir / "horizon_aggregates.csv")
    horizon_one = horizon_df[horizon_df["horizon"] == 1].iloc[0]
    assert horizon_one["baseline_mae"] == pytest.approx(2.0)
    assert horizon_one["candidate_mae"] == pytest.approx(1.0)
    assert horizon_one["abs_error_uplift_mean"] == pytest.approx(1.0)

    region_df = pd.read_csv(output_dir / "region_aggregates.csv")
    region_row = region_df.iloc[0]
    assert region_row["baseline_mae"] == pytest.approx(1.5)
    assert region_row["candidate_mae"] == pytest.approx(2.0)
    assert region_row["abs_error_uplift_mean"] == pytest.approx(-0.5)
    assert region_row["baseline_rmse"] == pytest.approx((2.5) ** 0.5)
    assert region_row["candidate_rmse"] == pytest.approx((5.0) ** 0.5)

    expected_plots = [
        "region_time_heatmap_cases.png",
        "rolling_time_uplift.png",
        "horizon_uplift_curve.png",
        "region_gain_loss_bars.png",
        "target_summary.png",
        "target_choropleths.png",
    ]
    for plot_name in expected_plots:
        assert (output_dir / plot_name).exists()


def test_compare_granular_csvs_excludes_missing_targets(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    baseline_csv = tmp_path / "baseline.csv"
    candidate_csv = tmp_path / "candidate.csv"

    baseline_rows = [
        make_granular_row(),
        make_granular_row(target="deaths", observed=3.0, abs_error=1.0, sq_error=1.0),
    ]
    candidate_rows = [
        {
            **baseline_rows[0],
            "abs_error": 1.0,
            "sq_error": 1.0,
        }
    ]

    write_granular_fixture(baseline_csv, baseline_rows)
    write_granular_fixture(candidate_csv, candidate_rows)

    caplog.set_level(logging.WARNING, logger="granular_comparison")
    artifacts = compare_granular_csvs(
        baseline_csv=baseline_csv,
        candidate_csv=candidate_csv,
        output_dir=tmp_path / "compare",
    )

    assert artifacts["matched_rows"] == 1
    assert artifacts["filtered_baseline_rows"] == 1
    assert artifacts["filtered_candidate_rows"] == 1
    assert artifacts["excluded_targets"] == {
        "deaths": {"baseline_rows": 1, "candidate_rows": 0}
    }
    assert "Excluding targets not present in both datasets" in caplog.text
    assert "deaths (baseline=1, candidate=0)" in caplog.text

    paired_df = pd.read_csv(tmp_path / "compare" / "paired_row_deltas.csv")
    assert paired_df["target"].tolist() == ["cases"]

    target_df = pd.read_csv(tmp_path / "compare" / "target_aggregates.csv")
    assert target_df["target"].tolist() == ["cases"]


def test_compare_granular_csvs_excludes_unmatched_seeds(
    tmp_path: Path,
) -> None:
    baseline_csv = tmp_path / "baseline.csv"
    candidate_csv = tmp_path / "candidate.csv"

    baseline_rows = [
        make_granular_row(seed=1),
        make_granular_row(abs_error=3.0, sq_error=9.0, seed=2),
    ]
    candidate_rows = [
        {
            **baseline_rows[0],
            "abs_error": 1.0,
            "sq_error": 1.0,
        }
    ]

    write_granular_fixture(baseline_csv, baseline_rows)
    write_granular_fixture(candidate_csv, candidate_rows)

    artifacts = compare_granular_csvs(
        baseline_csv=baseline_csv,
        candidate_csv=candidate_csv,
        output_dir=tmp_path / "compare",
    )

    assert artifacts["matched_rows"] == 1
    assert artifacts["excluded_seeds"] == {2: {"baseline_rows": 1, "candidate_rows": 0}}

    paired_df = pd.read_csv(tmp_path / "compare" / "paired_row_deltas.csv")
    assert paired_df["seed"].tolist() == [1]


def test_filter_top_regions_by_count_aligns_region_views() -> None:
    region_df = pd.DataFrame(
        [
            {
                "target": "cases",
                "region_label": "region-a",
                "count": 10,
                "mae_pct_change": 5.0,
            },
            {
                "target": "cases",
                "region_label": "region-b",
                "count": 9,
                "mae_pct_change": -4.0,
            },
            {
                "target": "cases",
                "region_label": "region-c",
                "count": 2,
                "mae_pct_change": -30.0,
            },
            {
                "target": "deaths",
                "region_label": "region-x",
                "count": 7,
                "mae_pct_change": 8.0,
            },
            {
                "target": "deaths",
                "region_label": "region-y",
                "count": 5,
                "mae_pct_change": -6.0,
            },
            {
                "target": "deaths",
                "region_label": "region-z",
                "count": 1,
                "mae_pct_change": 20.0,
            },
        ]
    )
    region_time_df = pd.DataFrame(
        [
            {
                "target": "cases",
                "region_label": "region-a",
                "target_date": "2024-01-01",
                "count": 6,
                "mae_pct_change": 1.0,
            },
            {
                "target": "cases",
                "region_label": "region-a",
                "target_date": "2024-01-02",
                "count": 4,
                "mae_pct_change": 2.0,
            },
            {
                "target": "cases",
                "region_label": "region-b",
                "target_date": "2024-01-01",
                "count": 4,
                "mae_pct_change": -1.0,
            },
            {
                "target": "cases",
                "region_label": "region-b",
                "target_date": "2024-01-02",
                "count": 5,
                "mae_pct_change": -2.0,
            },
            {
                "target": "cases",
                "region_label": "region-c",
                "target_date": "2024-01-01",
                "count": 2,
                "mae_pct_change": -10.0,
            },
            {
                "target": "deaths",
                "region_label": "region-x",
                "target_date": "2024-01-01",
                "count": 3,
                "mae_pct_change": 6.0,
            },
            {
                "target": "deaths",
                "region_label": "region-x",
                "target_date": "2024-01-02",
                "count": 4,
                "mae_pct_change": 7.0,
            },
            {
                "target": "deaths",
                "region_label": "region-y",
                "target_date": "2024-01-01",
                "count": 2,
                "mae_pct_change": -4.0,
            },
            {
                "target": "deaths",
                "region_label": "region-y",
                "target_date": "2024-01-02",
                "count": 3,
                "mae_pct_change": -5.0,
            },
            {
                "target": "deaths",
                "region_label": "region-z",
                "target_date": "2024-01-01",
                "count": 1,
                "mae_pct_change": 12.0,
            },
        ]
    )

    filtered_regions = granular_comparison_module._filter_top_regions_by_count(
        region_df,
        top_regions=2,
    )
    filtered_region_time = granular_comparison_module._filter_top_regions_by_count(
        region_time_df,
        top_regions=2,
    )

    assert set(
        filtered_regions[filtered_regions["target"] == "cases"]["region_label"]
    ) == {"region-a", "region-b"}
    assert set(
        filtered_region_time[filtered_region_time["target"] == "cases"]["region_label"]
    ) == {"region-a", "region-b"}
    assert set(
        filtered_regions[filtered_regions["target"] == "deaths"]["region_label"]
    ) == {"region-x", "region-y"}
    assert set(
        filtered_region_time[filtered_region_time["target"] == "deaths"]["region_label"]
    ) == {"region-x", "region-y"}


def test_compare_granular_csvs_fails_on_poor_join_coverage(tmp_path: Path) -> None:
    baseline_csv = tmp_path / "baseline.csv"
    candidate_csv = tmp_path / "candidate.csv"

    write_granular_fixture(
        baseline_csv,
        [
            make_granular_row(),
            make_granular_row(
                horizon=2,
                target_index=4,
                target_date="2024-01-05",
                observed=12.0,
                abs_error=1.0,
                sq_error=1.0,
            ),
        ],
    )
    write_granular_fixture(
        candidate_csv,
        [make_granular_row(abs_error=1.0, sq_error=1.0)],
    )

    with pytest.raises(ValueError, match="Granular join coverage below threshold"):
        compare_granular_csvs(
            baseline_csv=baseline_csv,
            candidate_csv=candidate_csv,
            output_dir=tmp_path / "compare",
        )


def test_compare_granular_csvs_fails_when_no_common_targets(tmp_path: Path) -> None:
    baseline_csv = tmp_path / "baseline.csv"
    candidate_csv = tmp_path / "candidate.csv"

    write_granular_fixture(
        baseline_csv,
        [make_granular_row()],
    )
    write_granular_fixture(
        candidate_csv,
        [make_granular_row(target="deaths", observed=1.0, abs_error=1.0, sq_error=1.0)],
    )

    with pytest.raises(ValueError, match="requires at least one common target"):
        compare_granular_csvs(
            baseline_csv=baseline_csv,
            candidate_csv=candidate_csv,
            output_dir=tmp_path / "compare",
        )


class _KernelMetricModel(torch.nn.Module):
    """Dummy model carrying real observation heads for kernel diagnostics."""

    def __init__(self, heads: dict[str, torch.nn.Module]) -> None:
        super().__init__()
        for name, head in heads.items():
            setattr(self, f"{name}_head", head)
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward_batch(self, batch_data, region_embeddings=None, **kwargs):  # noqa: ANN001
        return batch_data.model_outputs, batch_data.targets_dict

    def forward_inputs(self, batch_data, region_embeddings=None, **kwargs):  # noqa: ANN001
        return {"batch_data": batch_data}

    def forward(self, batch_data):  # noqa: ANN001
        return batch_data.model_outputs

    @staticmethod
    def batch_targets(batch_data):  # noqa: ANN001
        return batch_data.targets_dict


class _CompiledWrapper(torch.nn.Module):
    """Stand-in for torch.compile's OptimizedModule (_orig_mod attribute)."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self._orig_mod = model

    def forward_batch(self, batch_data, region_embeddings=None, **kwargs):  # noqa: ANN001
        return self._orig_mod.forward_batch(
            batch_data, region_embeddings=region_embeddings, **kwargs
        )

    def forward(self, **kwargs):  # noqa: ANN003
        return self._orig_mod(**kwargs)


def _campaign_heads() -> dict[str, ClinicalObservationHead]:
    return {
        "hosp": ClinicalObservationHead(
            kernel_length=21,
            gamma_shape=5.0,
            gamma_scale=2.0,
            learnable_kernel=False,
            kernel_parameterization="gamma",
        ),
        "cases": ClinicalObservationHead(
            kernel_length=14,
            learnable_kernel=True,
            kernel_parameterization="simplex",
        ),
        "deaths": ClinicalObservationHead(
            kernel_length=21,
            gamma_shape=12.25,
            gamma_scale=4.0 / 7.0,
            learnable_kernel=True,
            kernel_parameterization="gamma",
        ),
    }


def test_add_delay_kernel_metrics_fixed_simplex_and_gamma() -> None:
    from evaluation.eval_loop import _add_delay_kernel_metrics

    metrics: dict[str, object] = {}
    _add_delay_kernel_metrics(
        metrics=metrics, model=_KernelMetricModel(_campaign_heads())
    )

    # Frozen Gamma hospitalization kernel: zero kernel DOF plus Gamma state.
    assert metrics["kernel_hosp_trainable_parameter_count"] == 0
    assert metrics["kernel_hosp_mean_delay_days"] == pytest.approx(10.0, abs=1.0)
    assert metrics["kernel_hosp_delay_std_days"] > 0.0
    assert metrics["kernel_hosp_gamma_shape"] == pytest.approx(5.0)
    assert metrics["kernel_hosp_gamma_scale"] == pytest.approx(2.0)
    for bound in (
        "shape_lower",
        "shape_upper",
        "scale_lower",
        "scale_upper",
    ):
        assert metrics[f"kernel_hosp_gamma_{bound}_bound_hit"] == 0

    # Learnable simplex cases kernel: one DOF per lag, no Gamma keys.
    assert metrics["kernel_cases_trainable_parameter_count"] == 14
    assert metrics["kernel_cases_mean_delay_days"] > 0.0
    assert metrics["kernel_cases_delay_std_days"] >= 0.0
    assert not any(key.startswith("kernel_cases_gamma") for key in metrics)

    # Learnable Gamma deaths kernel: two raw coordinates and finite summary
    # diagnostics under the open-interior bounded transform.
    assert metrics["kernel_deaths_trainable_parameter_count"] == 2
    assert math.isfinite(metrics["kernel_deaths_gamma_shape"])
    assert math.isfinite(metrics["kernel_deaths_gamma_scale"])
    assert math.isfinite(metrics["kernel_deaths_mean_delay_days"])
    assert math.isfinite(metrics["kernel_deaths_delay_std_days"])
    assert metrics["kernel_deaths_gamma_shape"] == pytest.approx(12.25)
    assert metrics["kernel_deaths_gamma_scale"] == pytest.approx(4.0 / 7.0)
    assert not any(
        metrics[f"kernel_deaths_gamma_{bound}_bound_hit"]
        for bound in ("shape_lower", "shape_upper", "scale_lower", "scale_upper")
    )

    # No wastewater kernel metrics: the WW head was absent from this model.
    assert not any(key.startswith("kernel_ww") for key in metrics)


def test_add_delay_kernel_metrics_reports_wastewater_gamma() -> None:
    from evaluation.eval_loop import _add_delay_kernel_metrics

    ww_head = WastewaterObservationHead(
        kernel_length=35,
        learnable_kernel=True,
        kernel_parameterization="gamma",
        gamma_shape=2.0,
        gamma_scale=6.0,
        residual_dim=0,
    )
    metrics: dict[str, object] = {}
    _add_delay_kernel_metrics(
        metrics=metrics, model=_KernelMetricModel({"ww": ww_head})
    )

    assert metrics["kernel_ww_trainable_parameter_count"] == 2
    assert metrics["kernel_ww_gamma_shape"] == pytest.approx(2.0)
    assert metrics["kernel_ww_gamma_scale"] == pytest.approx(6.0)
    # Literature-anchored prior: mean 12 d, CV 0.7 → std 8.4 d.
    assert metrics["kernel_ww_mean_delay_days"] == pytest.approx(12.0, abs=1.5)
    assert metrics["kernel_ww_delay_std_days"] == pytest.approx(8.4, abs=2.0)
    assert not any(
        metrics[f"kernel_ww_gamma_{bound}_bound_hit"]
        for bound in ("shape_lower", "shape_upper", "scale_lower", "scale_upper")
    )


def test_add_delay_kernel_metrics_unwraps_compiled_models() -> None:
    from evaluation.eval_loop import _add_delay_kernel_metrics

    metrics: dict[str, object] = {}
    _add_delay_kernel_metrics(
        metrics=metrics,
        model=_CompiledWrapper(
            _KernelMetricModel({"cases": _campaign_heads()["cases"]})
        ),
    )
    assert metrics["kernel_cases_trainable_parameter_count"] == 14
    assert not any(key.startswith("kernel_hosp") for key in metrics)


def test_evaluate_loader_emits_delay_kernel_metrics(tmp_path: Path) -> None:
    model = _KernelMetricModel(_campaign_heads())
    loader = _DummyLoader([_make_batch()])
    criterion = JointInferenceLoss(obs_weight_sum=4.0, latent_total_weight=0.0)

    _, metrics, _ = evaluate_loader(
        model=model,
        loader=loader,
        criterion=criterion,
        horizon=2,
        device=torch.device("cpu"),
    )
    assert metrics["kernel_hosp_gamma_shape"] == pytest.approx(5.0)
    assert metrics["kernel_hosp_trainable_parameter_count"] == 0
    assert metrics["kernel_cases_trainable_parameter_count"] == 14
    assert metrics["kernel_deaths_gamma_shape"] == pytest.approx(12.25)
