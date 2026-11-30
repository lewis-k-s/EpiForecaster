"""Training progress: auxiliary CRPS selection, resume policy and RNG state."""

import logging
import random

import numpy as np
import pytest
import torch

from models.configs import TrainingParams
from training.checkpoints import CheckpointStore, capture_rng_state, restore_rng_state
from training.grad_utils import group_parameters_by_component
from training.progress import TrainingProgress

HEADS = ["ww", "hosp", "cases", "deaths"]


def _crps(progress: TrainingProgress, metrics: dict, epoch: int = 0):
    return progress.observe_crps(
        metrics, epoch=epoch, observation_loss="nll", required_heads=HEADS
    )


def test_retain_best_crps_requires_probabilistic_loss() -> None:
    params = TrainingParams(retain_best_crps_checkpoint=True)
    assert params.loss.joint.observation_loss == "nll"
    for loss in ["mse", "rmse", "mae"]:
        with pytest.raises(ValueError, match="probabilistic"):
            TrainingParams(
                retain_best_crps_checkpoint=True,
                loss={"joint": {"observation_loss": loss}},
            )
    TrainingParams(
        retain_best_crps_checkpoint=True,
        loss={"joint": {"observation_loss": "crps"}},
    )


def test_invalid_crps_epoch_skips_auxiliary_save_with_warning(caplog) -> None:
    progress = TrainingProgress()
    good = {f"crps_{h}_log1p_per_100k": 2.0 for h in HEADS}
    missing = {f"crps_{h}_log1p_per_100k": 1.0 for h in HEADS[:-1]}
    invalid = dict(good, invalid_prediction_count_ww=3)
    nonfinite = dict(good, crps_ww_log1p_per_100k=float("nan"))
    with caplog.at_level(logging.WARNING, logger="training.progress"):
        for metrics in (missing, invalid, nonfinite):
            assert _crps(progress, metrics) is None
    assert progress.best_crps == float("inf")
    assert len(caplog.records) == 3
    assert _crps(progress, good, epoch=1) == (2.0, "mean_target_crps")


def test_auxiliary_crps_does_not_change_primary_selection() -> None:
    progress = TrainingProgress(
        best_selection_score=7.0, best_selection_metric="mean_target_wis"
    )
    improved = [
        epoch
        for epoch, score in enumerate([2.0, 3.0, 1.0])
        if _crps(progress, {f"crps_{h}_log1p_per_100k": score for h in HEADS}, epoch)
    ]
    assert improved == [0, 2]
    assert progress.best_crps == 1.0
    assert progress.best_selection_score == 7.0
    assert progress.best_selection_metric == "mean_target_wis"


def test_validation_tracks_best_series_and_patience() -> None:
    progress = TrainingProgress()
    metrics = {"loss_ww": 10.0, "mae_hosp_log1p_per_100k": 3.0, "rmse": 1.0}
    verdict = progress.observe_validation(
        val_loss=999.0, val_metrics=metrics, score=2.0, metric="m", patience=2
    )
    assert verdict.improved and not verdict.stop
    assert progress.best_joint_loss == 999.0
    assert progress.best_series_metrics == {
        "loss_ww": 10.0,
        "mae_hosp_log1p_per_100k": 3.0,
    }
    for expected_stop in (False, True):
        verdict = progress.observe_validation(
            val_loss=1.0, val_metrics={}, score=5.0, metric="m", patience=2
        )
        assert verdict == type(verdict)(improved=False, stop=expected_stop)
    assert progress.patience_counter == 2
    # Disabled early stopping keeps the count at zero.
    progress.observe_validation(
        val_loss=1.0, val_metrics={}, score=5.0, metric="m", patience=None
    )
    assert progress.patience_counter == 0
    assert progress.results()["best_val_loss"] == 2.0


def _checkpoint(metric: str, score: float = 1.0) -> dict:
    return {
        "best_val_selection_score": score,
        "best_val_selection_metric": metric,
        "training_history": {"val_mae": [0.3]},
    }


def test_resume_explicit_metric_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="selection metric mismatch"):
        TrainingProgress.from_checkpoint(
            _checkpoint("mean_target_crps"), selection_metric="mean_target_wis"
        )
    TrainingProgress.from_checkpoint(
        _checkpoint("mean_target_wis"), selection_metric="mean_target_wis"
    )


def test_resume_auto_compares_on_first_validation() -> None:
    progress = TrainingProgress.from_checkpoint(
        _checkpoint("mean_target_wis"), selection_metric="auto"
    )
    assert progress.pending_resume_metric == "mean_target_wis"
    with pytest.raises(ValueError, match="selection metric mismatch"):
        progress.check_resumed_metric("mean_target_crps")
    assert progress.pending_resume_metric is None


def test_resume_without_a_finite_best_skips_the_metric_check() -> None:
    progress = TrainingProgress.from_checkpoint(
        _checkpoint("mean_target_crps", score=float("inf")),
        selection_metric="mean_target_wis",
    )
    assert progress.pending_resume_metric is None


def test_resume_migrates_legacy_history_and_best_loss() -> None:
    progress = TrainingProgress.from_checkpoint(
        {"best_val_loss": 0.4, "training_history": {"val_mae": [0.4]}},
        selection_metric="auto",
    )
    assert progress.best_selection_score == 0.4
    assert progress.best_joint_loss == 0.4
    assert progress.history["val_selection_score"] == [0.4]
    assert progress.history["val_selection_metric"] == ["mean_target_mae"]
    assert "val_mae" not in progress.history
    assert progress.history["train_loss"] == []


def test_progress_round_trips_through_checkpoint_fields() -> None:
    progress = TrainingProgress(
        best_selection_score=1.5,
        best_selection_metric="mean_target_wis",
        best_joint_loss=2.0,
        best_series_metrics={"loss_ww": 1.0},
        best_crps=3.0,
        patience_counter=4,
    )
    progress.record_epoch(
        train_loss=1.0,
        val_loss=2.0,
        score=1.5,
        metric="mean_target_wis",
        val_metrics={"rmse": 0.5},
        learning_rate=0.1,
        seconds=1.0,
    )
    restored = TrainingProgress.from_checkpoint(
        progress.checkpoint_fields(), selection_metric="mean_target_wis"
    )
    assert restored == progress


def test_rng_state_round_trip() -> None:
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    state = capture_rng_state()
    expected = (random.random(), np.random.rand(), torch.rand(1).item())
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    restore_rng_state(state)
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected
    restore_rng_state(None)


def test_probe_names_strip_compile_prefix() -> None:
    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.beta_projection = torch.nn.Linear(1, 1)

    _, names = group_parameters_by_component(torch.compile(_Model()))
    assert names == ["beta_projection.weight", "beta_projection.bias"]


def test_checkpoint_store_names_files_and_requires_the_best(tmp_path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    with pytest.raises(FileNotFoundError, match="best checkpoint is missing"):
        store.best_path()
    for kind in ("epoch", "best", "final", "best_crps"):
        store.save({"epoch": 3, "kind": kind}, kind=kind)
    assert sorted(path.name for path in store.directory.iterdir()) == [
        "best_crps_model.pt",
        "best_model.pt",
        "checkpoint_epoch_0003.pt",
        "final_model.pt",
    ]
    assert torch.load(store.best_path(), weights_only=False)["kind"] == "best"
