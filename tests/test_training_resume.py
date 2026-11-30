from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.checkpoint_restore import read_checkpoint, restore_weights
from models.configs import ResidualScheduleConfig
from training.checkpoints import check_checkpoint_contract
from training.progress import TrainingProgress
from training.run_setup import resolve_model_id


@pytest.mark.epiforecaster
def test_resolve_model_id_falls_back_to_slurm(monkeypatch) -> None:
    monkeypatch.delenv("EPIFORECASTER_MODEL_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_NAME", raising=False)
    monkeypatch.delenv("SLURM_JOB_QOS", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    assert resolve_model_id() == "456"


@pytest.mark.epiforecaster
def test_resolve_model_id_interactive_slurm_uses_datetime(monkeypatch) -> None:
    """Interactive SLURM sessions should use datetime ID, not SLURM_JOB_ID."""
    monkeypatch.delenv("EPIFORECASTER_MODEL_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_QOS", raising=False)
    # Simulate interactive SLURM session
    monkeypatch.setenv("SLURM_JOB_ID", "35320487")
    monkeypatch.setenv("SLURM_JOB_NAME", "interactive")
    result = resolve_model_id()
    assert result.startswith("run_")
    assert result != "35320487"


@pytest.mark.epiforecaster
def test_resolve_model_id_interactive_qos_detection(monkeypatch) -> None:
    """Detect interactive sessions via _interactive in QOS."""
    monkeypatch.delenv("EPIFORECASTER_MODEL_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_NAME", raising=False)
    # Simulate interactive SLURM via QOS
    monkeypatch.setenv("SLURM_JOB_ID", "35320487")
    monkeypatch.setenv("SLURM_JOB_QOS", "acc_interactive")
    result = resolve_model_id()
    assert result.startswith("run_")
    assert result != "35320487"


@pytest.mark.epiforecaster
def test_resolve_model_id_batch_job_uses_slurm_id(monkeypatch) -> None:
    """Batch jobs should still use SLURM_JOB_ID."""
    monkeypatch.delenv("EPIFORECASTER_MODEL_ID", raising=False)
    # Simulate batch job (no interactive markers)
    monkeypatch.setenv("SLURM_JOB_ID", "35320487")
    monkeypatch.setenv("SLURM_JOB_NAME", "train_epoch")
    monkeypatch.setenv("SLURM_JOB_QOS", "normal")
    assert resolve_model_id() == "35320487"


@pytest.mark.epiforecaster
def test_resolve_model_id_env_override_has_priority(monkeypatch) -> None:
    monkeypatch.setenv("EPIFORECASTER_MODEL_ID", "override_123")
    monkeypatch.setenv("SLURM_JOB_ID", "35320487")
    monkeypatch.setenv("SLURM_JOB_NAME", "train_epoch")
    monkeypatch.setenv("SLURM_JOB_QOS", "normal")
    assert resolve_model_id() == "override_123"


def _zero_linear() -> torch.nn.Linear:
    model = torch.nn.Linear(2, 2, dtype=torch.float32)
    for param in model.parameters():
        torch.nn.init.constant_(param, 0.0)
    return model


@pytest.mark.epiforecaster
def test_resume_from_legacy_checkpoint_without_residual_schedule_loads_state(
    tmp_path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    config = SimpleNamespace(
        training=SimpleNamespace(
            selection_metric="auto",
            residual_schedule=ResidualScheduleConfig(),
        ),
    )
    model = _zero_linear()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    updated_state = {k: v + 1.0 for k, v in model.state_dict().items()}
    torch.save(
        {
            "epoch": 4,
            "global_step": 123,
            "model_state_dict": updated_state,
            "config": {},
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": 0.123,
            "training_history": {
                "train_loss": [1.0],
                "val_mae": [0.3],
            },
        },
        checkpoint_path,
    )

    restored = read_checkpoint(checkpoint_path)
    check_checkpoint_contract(
        restored.payload,
        config,  # type: ignore[arg-type]
        None,
        resume=True,
    )
    report = restore_weights(model, restored)
    assert report.optimizer_state_compatible
    optimizer.load_state_dict(restored.payload["optimizer_state_dict"])
    progress = TrainingProgress.from_checkpoint(
        restored.payload, selection_metric="auto"
    )

    assert progress.best_selection_score == 0.123
    assert progress.best_joint_loss == 0.123
    assert progress.pending_resume_metric == "mean_target_mae"
    assert progress.history["train_loss"] == [1.0]
    assert progress.history["val_selection_score"] == [0.3]
    assert progress.history["val_selection_metric"] == ["mean_target_mae"]
    assert "val_mae" not in progress.history
    for key, value in model.state_dict().items():
        assert torch.allclose(value, updated_state[key])


@pytest.mark.epiforecaster
def test_initialize_model_from_checkpoint_loads_model_only(tmp_path) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    model = _zero_linear()
    updated_state = {k: v + 3.0 for k, v in model.state_dict().items()}
    torch.save(
        {
            "epoch": 4,
            "model_state_dict": updated_state,
            "config": {},
            "optimizer_state_dict": {"unused": True},
            "best_val_loss": 0.123,
            "training_history": {"train_loss": [1.0]},
        },
        checkpoint_path,
    )

    report = restore_weights(model, read_checkpoint(checkpoint_path))

    assert report.optimizer_state_compatible
    for key, value in model.state_dict().items():
        assert torch.allclose(value, updated_state[key])
