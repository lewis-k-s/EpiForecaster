"""Contract of the target table: one record names each target everywhere."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest
import torch

from data.epi_batch import collate_epiforecaster_batch
from evaluation.granular_export import GranularEvalWriter
from evaluation.eval_loop import _resolve_relevant_source_mapping
from evaluation.losses import JointInferenceLoss, get_loss_from_config
from evaluation.target_scoring import TargetScorer, build_target_forecast
from models.configs import (
    DataConfig,
    JointLossConfig,
    LossConfig,
    ModelVariant,
    ObservationHeadConfig,
    SIRPhysicsConfig,
)
from models.epiforecaster import EpiForecaster
from training.gradnorm import GradNormController
from utils.targets import (
    EVALUATION_TARGETS,
    TARGET_NAMES,
    TARGETS,
    TARGETS_BY_CANONICAL_NAME,
    TARGETS_BY_NAME,
)

pytestmark = pytest.mark.epiforecaster

_L = 4
_H = 3
_B = 2


def _item(index: int) -> dict[str, Any]:
    item: dict[str, Any] = {
        "node_label": f"n{index}",
        "region_id": str(index),
        "target_node": index,
        "window_start": index,
        "bio_node": torch.zeros(_L, 1),
        "population": torch.tensor(1000.0),
        "run_id": "real",
        "target_region_index": None,
        "temporal_covariates": torch.zeros(_L, 2),
        "vaccination_hist": torch.zeros(_L, 3),
        "ww_hist_mask": torch.ones(_L),
        "S_target": None,
        "I_target": None,
        "H_target": None,
        "R_target": None,
        "D_target": None,
        "death_flow_target": None,
    }
    for offset, target in enumerate(TARGETS):
        value = float(offset + 1)
        if target.name == "ww":
            item[target.history_field] = torch.full((_L,), value)
        else:
            item[target.history_field] = torch.stack(
                [torch.full((_L,), value), torch.ones(_L), torch.zeros(_L)], dim=-1
            )
        item[target.target_field] = torch.full((_H,), value)
        item[target.target_mask_field] = torch.ones(_H)
    return item


def _model_outputs() -> dict[str, torch.Tensor]:
    outputs = {
        "I_trajectory": torch.full((_B, _H + 1), 0.01),
        "infection_flow": torch.full((_B, _H), 0.001),
        "hospitalization_flow": torch.full((_B, _H), 0.001),
        "death_flow": torch.full((_B, _H), 0.001),
    }
    for target in TARGETS:
        steps = _H + 1 if target.has_nowcast else _H
        outputs[target.prediction_key] = torch.zeros(_B, steps)
    return outputs


def test_table_names_are_unique_and_orders_agree() -> None:
    assert TARGET_NAMES == ("ww", "hosp", "cases", "deaths")
    assert len({target.canonical_name for target in TARGETS}) == len(TARGETS)
    assert sorted(EVALUATION_TARGETS, key=TARGETS.index) == list(TARGETS)
    # GradNorm task order is saved in checkpoints.
    assert GradNormController.task_names == TARGET_NAMES
    for target in TARGETS:
        assert target.anchorable <= target.has_nowcast


def test_config_reads_cadence_and_latent_sources_from_table() -> None:
    history = DataConfig(min_history_observed_fraction=1.0)
    counts = history.resolve_min_history_observed_map(input_window_length=14)
    for target in TARGETS:
        assert counts[target.canonical_name] == 14 // target.cadence_days
    defaults = ObservationHeadConfig().relevant_source_mapping()
    assert list(defaults) == [target.name for target in EVALUATION_TARGETS]
    for name, source in defaults.items():
        assert source in TARGETS_BY_NAME[name].latent_sources
    # Evaluation without a model config uses the config defaults.
    assert _resolve_relevant_source_mapping(None) == defaults
    with pytest.raises(ValueError, match="relevant_source_deaths"):
        ObservationHeadConfig(relevant_source_deaths="I")


def test_item_to_scored_row_uses_table_names(tmp_path: Path) -> None:
    batch = collate_epiforecaster_batch(
        [_item(index) for index in range(_B)], require_region_index=False
    )
    targets = EpiForecaster.batch_targets(batch)
    for target in TARGETS:
        assert torch.equal(targets[target.name], getattr(batch, target.target_field))
        assert targets[target.mask_key] is getattr(batch, target.target_mask_field)

    criterion = JointInferenceLoss(observation_loss="mae")
    supervision = criterion.compute_observation_supervision(
        targets, device=torch.device("cpu"), batch_data=batch
    )
    assert list(supervision) == list(TARGET_NAMES)
    outputs = _model_outputs()
    components = criterion.compute_components(outputs, targets, batch)
    assert bool(components["obs_active_mask"].all())

    path = tmp_path / "granular.csv"
    writer = GranularEvalWriter(path=path, split_name="test", output_format="csv")
    for offset, target in enumerate(TARGETS):
        # The forecast is zero, so the loss is the observed value.
        assert components[target.name].item() == pytest.approx(offset + 1.0)
        forecast = build_target_forecast(
            target.name,
            model_outputs=outputs,
            targets=targets,
            supervision=supervision[target.name],
            criterion=criterion,
            latent_source=ObservationHeadConfig().relevant_source_mapping()[
                target.name
            ],
            horizon=_H,
        )
        assert forecast is not None
        scorer = TargetScorer(
            target.name,
            criterion=criterion,
            device=torch.device("cpu"),
            horizon=_H,
            granular_writer=writer,
            region_ids=["0", "1"],
        )
        scorer.update(forecast, batch_data=batch)
        metrics = scorer.finalize().metrics
        assert metrics[f"mae_{target.name}_log1p_per_100k"] == pytest.approx(
            offset + 1.0
        )
        assert metrics[f"observed_count_{target.name}"] == _B * _H
    writer.close()

    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(TARGETS) * _B * _H
    for row in rows:
        target = TARGETS_BY_CANONICAL_NAME[row["target"]]
        assert float(row["observed"]) == TARGETS.index(target) + 1.0


def test_loss_rejects_unknown_target_names() -> None:
    with pytest.raises(ValueError, match="disabled_targets"):
        JointInferenceLoss(disabled_targets=("hospitalizations",))
    with pytest.raises(ValueError, match="min_horizon_observed"):
        JointInferenceLoss(min_horizon_observed={"wastewater": 2})


@pytest.mark.parametrize("delta_forecasting", [True, False])
def test_observation_head_anchors_only_when_target_is_anchorable(
    delta_forecasting: bool,
) -> None:
    model = EpiForecaster(
        variant_type=ModelVariant(
            cases=True, mobility=False, regions=False, biomarkers=False
        ),
        sir_physics=SIRPhysicsConfig(),
        observation_heads=ObservationHeadConfig(delta_forecasting=delta_forecasting),
        temporal_input_dim=9,
        forecast_horizon=_H,
        sequence_length=8,
        head_d_model=16,
    )
    for target in TARGETS:
        head = getattr(model, f"{target.name}_head")
        assert head.delta_forecasting == (delta_forecasting and target.anchorable)


@pytest.mark.parametrize("disabled", TARGET_NAMES)
def test_disable_flag_disables_only_its_target(disabled: str) -> None:
    joint = JointLossConfig(**{f"disable_{disabled}": True})
    criterion = get_loss_from_config(
        LossConfig(joint=joint), observation_heads_config=ObservationHeadConfig()
    )
    assert criterion.disabled_targets == frozenset({disabled})
