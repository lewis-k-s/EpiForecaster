"""One-off characterization of the per-target names before the target table.

The test records, on small synthetic inputs, the loss components, the scorer
and export outputs and the log keys, and compares them with a golden file.
Set ``UPDATE_TARGET_GOLDEN=1`` to write the golden file.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from data.epi_batch import collate_epiforecaster_batch
from evaluation.aggregate_export import build_main_model_target_aggregate
from evaluation.baseline_eval import (
    _SAME_SLICE_TARGET_SPECS,
    _SUPERVISION_KEY_BY_TARGET,
)
from evaluation.eval_loop import _resolve_relevant_source_mapping
from evaluation.latent_information import LATENT_INFORMATION_HEADS, STEP_DAYS
from evaluation.losses import get_loss_from_config
from evaluation.selection_scores import compute_validation_selection_score
from models.configs import (
    DataConfig,
    JointLossConfig,
    LatentSupervisionConfig,
    LossConfig,
    ObservationHeadConfig,
    OutputConfig,
    TrainingParams,
)
from models.epiforecaster import EpiForecaster
from scripts.workflow.run_support import evaluate_best
from tests.dataset_test_helpers import (
    make_epi_config,
    make_tiny_epi_dataset,
    write_zarr_dataset,
)
from training.epiforecaster_trainer import EpiForecasterTrainer
from training.gradnorm import GradNormController
from training.progress import PER_SERIES_METRIC_KEYS
from utils.log_keys import (
    JOINT_LOSS_COMPONENTS,
    build_grad_snapshot_head_key,
    infer_observation_head_from_name,
    parse_grad_snapshot_head_key,
)

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "target_table_golden.json"
_HEADS = ("ww", "hosp", "cases", "deaths")
_L = 6
_H = 4
_B = 3


def _plain(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _plain(value.detach().cpu().double().tolist())
    if isinstance(value, float):
        return "nan" if math.isnan(value) else value
    if isinstance(value, dict):
        return [[str(k), _plain(v)] for k, v in value.items()]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _item(generator: torch.Generator, index: int) -> dict[str, Any]:
    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator)

    def mask(*shape: int) -> torch.Tensor:
        return (rand(*shape) > 0.3).float()

    def clinical() -> torch.Tensor:
        return torch.stack([rand(_L) * 3, mask(_L), rand(_L)], dim=-1)

    return {
        "node_label": f"n{index}",
        "region_id": str(index),
        "target_node": index,
        "window_start": 2 * index,
        "bio_node": rand(_L, 2),
        "hosp_hist": clinical(),
        "deaths_hist": clinical(),
        "cases_hist": clinical(),
        "population": torch.tensor(1000.0 + index),
        "run_id": "real",
        "target_region_index": None,
        "temporal_covariates": rand(_L, 2),
        "vaccination_hist": rand(_L, 3),
        "ww_hist": rand(_L) * 4,
        "ww_hist_mask": mask(_L),
        "hosp_target": rand(_H) * 3,
        "ww_target": rand(_H) * 4,
        "cases_target": rand(_H) * 3,
        "deaths_target": rand(_H),
        "hosp_target_mask": mask(_H),
        "ww_target_mask": mask(_H),
        "cases_target_mask": mask(_H),
        "deaths_target_mask": mask(_H),
        "S_target": rand(_H + 1),
        "I_target": rand(_H + 1) * 0.01,
        "H_target": rand(_H + 1) * 0.001,
        "R_target": rand(_H + 1) * 0.1,
        "D_target": rand(_H + 1) * 0.001,
        "death_flow_target": rand(_H) * 0.0001,
    }


def _model_outputs(generator: torch.Generator) -> dict[str, torch.Tensor]:
    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator)

    outputs: dict[str, torch.Tensor] = {}
    for head in _HEADS:
        steps = _H if head == "deaths" else _H + 1
        outputs[f"pred_{head}"] = rand(_B, steps) * 3
        outputs[f"dist_{head}_loc"] = rand(_B, steps) * 3
        outputs[f"dist_{head}_scale"] = rand(_B, steps) + 0.1
        outputs[f"mechanistic_{head}"] = rand(_B, steps)
        outputs[f"residual_{head}"] = rand(_B, steps) - 0.5
        outputs[f"mechanistic_history_{head}"] = rand(_B, 3) * 2
    for name in ("S", "I", "H", "R", "D"):
        outputs[f"{name}_trajectory"] = rand(_B, _H + 1) * 0.1
    for name in ("death_flow", "infection_flow", "hospitalization_flow"):
        outputs[name] = rand(_B, _H) * 0.001
    outputs["beta_rollforward"] = rand(_B, _H) + 0.1
    return outputs


def _loss_record() -> dict[str, Any]:
    generator = torch.Generator().manual_seed(7)
    batch = collate_epiforecaster_batch(
        [_item(generator, index) for index in range(_B)],
        require_region_index=False,
    )
    targets = EpiForecaster.batch_targets(batch)
    outputs = _model_outputs(generator)
    record: dict[str, Any] = {
        "batch_targets_keys": list(targets),
        "batch_targets": {k: _plain(v) for k, v in targets.items()},
        "batch_fields": {
            name: _plain(getattr(batch, name))
            for name in batch.__dataclass_fields__
            if isinstance(getattr(batch, name), torch.Tensor)
        },
    }
    variants = {
        "wis_all": JointLossConfig(observation_loss="wis"),
        "crps_regularized": JointLossConfig(
            observation_loss="crps",
            disable_hosp=True,
            history_reconstruction_weight=0.3,
            residual_penalty_weight=0.2,
            beta_smoothness_weight=0.1,
            latent=LatentSupervisionConfig(total_weight=0.5),
        ),
        "nll_deaths_off": JointLossConfig(
            observation_loss="nll", disable_deaths=True, disable_ww=True
        ),
        "mae": JointLossConfig(observation_loss="mae"),
    }
    data_config = DataConfig(
        min_history_observed_fraction=0.3, min_horizon_observed_fraction=0.25
    )
    # Sorted: the target table changes the key order of these maps.
    record["min_history_map"] = sorted(
        data_config.resolve_min_history_observed_map(input_window_length=_L).items()
    )
    record["min_horizon_map"] = sorted(
        data_config.resolve_min_horizon_observed_map(forecast_horizon=_H).items()
    )
    for name, joint in variants.items():
        criterion = get_loss_from_config(
            LossConfig(joint=joint),
            observation_heads_config=ObservationHeadConfig(),
            data_config=data_config,
            input_window_length=_L,
            forecast_horizon=_H,
        )
        supervision = criterion.compute_observation_supervision(
            targets, device=torch.device("cpu"), batch_data=batch
        )
        components = criterion.compute_components(outputs, targets, batch)
        weighted = criterion.compose_total_loss(
            components=components,
            obs_active_mask=components["obs_active_mask"],
            obs_weights=torch.tensor([0.1, 0.2, 0.3, 0.35]),
        )
        record[f"loss_{name}"] = {
            "keys": list(components),
            "values": {k: _plain(v) for k, v in components.items()},
            "supervision": {
                head: {k: _plain(v) for k, v in entry.items()}
                for head, entry in supervision.items()
            },
            "compose_keys": list(weighted),
            "compose": {k: _plain(v) for k, v in weighted.items()},
            "distribution": {
                head: _plain(
                    criterion.head_distribution(outputs, head_name=head, horizon=_H)
                )
                for head in _HEADS
            },
            "mask_input": [
                criterion.mask_input_ww,
                criterion.mask_input_hosp,
                criterion.mask_input_cases,
                criterion.mask_input_deaths,
            ],
        }
    return record


def _static_record() -> dict[str, Any]:
    return {
        "per_series_metric_keys": list(PER_SERIES_METRIC_KEYS),
        "gradnorm_task_names": list(GradNormController.task_names),
        "joint_loss_components": list(JOINT_LOSS_COMPONENTS),
        "grad_snapshot_keys": [
            parse_grad_snapshot_head_key(build_grad_snapshot_head_key(head, "n_eff"))
            for head in _HEADS
        ],
        "infer_head": [
            infer_observation_head_from_name(name)
            for name in (
                "ww_head.scale",
                "model.hosp_head.kernel",
                "cases_head.x",
                "deaths_head.y",
                "other",
            )
        ],
        "latent_information_heads": list(LATENT_INFORMATION_HEADS),
        "latent_information_step_days": STEP_DAYS,
        "default_relevant_sources": _resolve_relevant_source_mapping(None),
        "baseline_same_slice": {
            name: repr(spec) for name, spec in _SAME_SLICE_TARGET_SPECS.items()
        },
        "baseline_supervision_keys": _SUPERVISION_KEY_BY_TARGET,
    }


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _pipeline_record(tmp_path: Path) -> dict[str, Any]:
    torch.manual_seed(0)
    dataset_path = tmp_path / "tiny.zarr"
    write_zarr_dataset(make_tiny_epi_dataset(periods=20, num_nodes=8), dataset_path)
    config = make_epi_config(dataset_path)
    config.training = TrainingParams(
        epochs=1,
        max_batches=1,
        batch_size=2,
        device="cpu",
        enable_mixed_precision=False,
        num_workers=0,
        val_workers=0,
        test_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        plot_forecasts=False,
        early_stopping_patience=None,
        run_final_evaluation=False,
    )
    config.output = OutputConfig(
        log_dir=str(tmp_path / "training"),
        experiment_name="golden",
        checkpoint_frequency=1,
        wandb_mode="disabled",
    )
    EpiForecasterTrainer(config, model_id="model").run()
    model_dir = tmp_path / "training/golden/model"
    checkpoint_path = model_dir / "checkpoints/best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    evaluation_dir = tmp_path / "evaluation"
    evaluate_best(checkpoint_path, evaluation_dir, "test", [], True)
    summary = json.loads((evaluation_dir / "test_summary.json").read_text())
    metrics = summary["metrics"]
    granular = pd.read_parquet(evaluation_dir / "test_granular.parquet")
    aggregate = build_main_model_target_aggregate(metrics)
    return {
        "history": _plain(checkpoint["training_history"]),
        "eval_loss": summary["eval_loss"],
        "metric_keys": sorted(metrics),
        "metrics": {key: _plain(metrics[key]) for key in sorted(metrics)},
        "per_head_rows": _csv_rows(evaluation_dir / "test_node_metrics_per_head.csv"),
        "node_rows": _csv_rows(evaluation_dir / "test_node_metrics.csv"),
        "granular_columns": list(granular.columns),
        "granular_targets": granular["target"].tolist(),
        "granular_wis": _plain(granular["wis"].tolist()),
        "aggregate_columns": list(aggregate.columns),
        "aggregate": _plain(aggregate.astype(str).values.tolist()),
        "selection": _plain(
            compute_validation_selection_score(metrics, observation_loss="wis")
        ),
    }


def _assert_same(actual: Any, expected: Any, path: str = "") -> None:
    if isinstance(expected, float) and isinstance(actual, float):
        assert math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9), path
        return
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_same(a, e, f"{path}[{index}]")
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert list(actual) == list(expected), path
        for key in expected:
            _assert_same(actual[key], expected[key], f"{path}.{key}")
        return
    assert actual == expected, path


@pytest.mark.integration
@pytest.mark.epiforecaster
def test_target_names_match_golden(tmp_path: Path) -> None:
    record = json.loads(
        json.dumps(
            {
                "loss": _loss_record(),
                "static": _static_record(),
                "pipeline": _pipeline_record(tmp_path),
            }
        )
    )
    if os.environ.get("UPDATE_TARGET_GOLDEN") == "1":
        GOLDEN_PATH.write_text(json.dumps(record, indent=1))
    expected = json.loads(GOLDEN_PATH.read_text())
    _assert_same(record, expected)
