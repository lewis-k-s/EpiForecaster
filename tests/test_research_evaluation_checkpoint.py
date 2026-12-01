"""The research evaluation reads and decodes its checkpoint through one seam."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from models.configs import (
    DataConfig,
    EpiForecasterConfig,
    ModelConfig,
    ModelVariant,
    OutputConfig,
    TrainingParams,
)
from scripts.workflow import run_support

pytestmark = pytest.mark.epiforecaster

_OBSOLETE_WARNING = "Dropped obsolete config key model.gnn_receptive_hops"


def _config() -> EpiForecasterConfig:
    return EpiForecasterConfig(
        model=ModelConfig(
            type=ModelVariant(cases=True),
            mobility_embedding_dim=8,
            region_embedding_dim=8,
            input_window_length=14,
            forecast_horizon=7,
            max_neighbors=5,
            head_d_model=16,
        ),
        data=DataConfig(dataset_path="unused.zarr", run_id="real"),
        training=TrainingParams(),
        output=OutputConfig(log_dir="unused", experiment_name="research"),
    )


def _evaluate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    payload: dict,
    overrides: list[str],
) -> None:
    monkeypatch.setattr(run_support, "validate_workflow_contract", lambda _: None)
    config_path = tmp_path / "workflow.yaml"
    config_path.write_text(yaml.safe_dump({"evaluation": {"overrides": overrides}}))
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(payload, checkpoint_path)
    run_support.evaluate_research_model(config_path, tmp_path / "run", checkpoint_path)


def test_research_evaluation_rejects_a_checkpoint_without_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = {"config": _config().to_dict()}

    with pytest.raises(ValueError, match="missing required keys"):
        _evaluate(monkeypatch, tmp_path, payload, [])


def test_research_evaluation_warns_once_for_an_obsolete_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    saved = _config().to_dict()
    saved["model"]["gnn_receptive_hops"] = 2
    payload = {"model_state_dict": {}, "config": saved}

    # The default training role is not the research role, so the evaluation
    # stops after it decodes the checkpoint config.
    with caplog.at_level("WARNING"):
        with pytest.raises(ValueError, match="protected selection/calibration"):
            _evaluate(monkeypatch, tmp_path, payload, ["training.epochs=3"])

    assert caplog.text.count(_OBSOLETE_WARNING) == 1


def test_research_evaluation_rejects_a_changed_observation_objective(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = {"model_state_dict": {}, "config": _config().to_dict()}
    overrides = ["training.loss.joint.observation_loss=crps"]

    with pytest.raises(ValueError, match="trained observation objective"):
        _evaluate(monkeypatch, tmp_path, payload, overrides)
