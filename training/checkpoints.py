"""Checkpoint files of a training and the contract a checkpoint must meet.

``CheckpointStore`` names and writes the checkpoint files and finds the
selected best checkpoint. ``check_checkpoint_contract`` rejects a checkpoint
that does not fit the current configuration. The RNG helpers capture and
restore the host random state that a resume continues from.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from data.latent_supervision import LatentScaleState
from models.configs import EpiForecasterConfig

logger = logging.getLogger(__name__)

CheckpointKind = Literal["epoch", "best", "final", "best_crps"]

BEST_CHECKPOINT = "best_model.pt"
_FILENAMES = {
    "best": BEST_CHECKPOINT,
    "final": "final_model.pt",
    "best_crps": "best_crps_model.pt",
}


class CheckpointStore:
    """The checkpoint directory of one training."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def path(self, kind: CheckpointKind, epoch: int) -> Path:
        if kind == "epoch":
            return self.directory / f"checkpoint_epoch_{epoch:04d}.pt"
        return self.directory / _FILENAMES[kind]

    def save(self, payload: dict[str, Any], *, kind: CheckpointKind) -> Path:
        path = self.path(kind, int(payload["epoch"]))
        torch.save(payload, path)
        logger.info("Saved checkpoint to: %s", path)
        return path

    def best_path(self) -> Path:
        """The selected best checkpoint, which canonical evaluation must use."""
        path = self.directory / BEST_CHECKPOINT
        if not path.exists():
            raise FileNotFoundError(
                "Selected best checkpoint is missing; expected "
                f"{path}. Final evaluation refuses to use live final "
                "weights because canonical artifacts must come from best_model.pt."
            )
        return path


def check_checkpoint_contract(
    checkpoint: dict[str, Any],
    config: EpiForecasterConfig,
    latent_scale_state: LatentScaleState | None,
    *,
    resume: bool,
) -> None:
    """Reject a checkpoint that does not fit the current configuration.

    Every load checks the latent scales and the residual schedule. A resume
    also checks the selection contract, because it continues the selection.
    """
    if resume:
        _check_selection_contract(checkpoint, config)
    _check_latent_scale_state(checkpoint, latent_scale_state)
    _check_residual_schedule(checkpoint, config)


def _check_selection_contract(
    checkpoint: dict[str, Any], config: EpiForecasterConfig
) -> None:
    training = config.training
    if training.selection_metric == "auto":
        return
    saved = checkpoint.get("config", {}).get("training", {})
    selection = {
        "selection_metric": training.selection_metric,
        "selection_required_heads": training.selection_required_heads,
    }
    for key, value in selection.items():
        if saved.get(key) != value:
            raise ValueError(f"Checkpoint selection contract mismatch: {key}")
    saved_joint = saved.get("loss", {}).get("joint", {})
    joint = training.loss.joint
    observation = {
        "observation_loss": joint.observation_loss,
        "distribution_family": joint.distribution_family,
        "distribution_df": joint.distribution_df,
    }
    for key, value in observation.items():
        if saved_joint.get(key) != value:
            raise ValueError(f"Checkpoint observation contract mismatch: {key}")


def _check_latent_scale_state(
    checkpoint: dict[str, Any], latent_scale_state: LatentScaleState | None
) -> None:
    expected_state = (
        None if latent_scale_state is None else latent_scale_state.to_dict()
    )
    expected_hash = (
        None if latent_scale_state is None else latent_scale_state.state_hash
    )
    if (
        checkpoint.get("latent_scale_state") != expected_state
        or checkpoint.get("latent_scale_state_hash") != expected_hash
    ):
        raise ValueError(
            "Checkpoint latent scale state does not match the current training "
            "split and latent supervision configuration."
        )


def _check_residual_schedule(
    checkpoint: dict[str, Any], config: EpiForecasterConfig
) -> None:
    """The schedule is scientific behaviour: changing it across a load would
    change the residual policy that produced the weights. A legacy checkpoint
    without a schedule may only load into a disabled schedule.
    ``restore_residual_budget`` checks the checkpoint's own provenance.
    """
    saved_config = checkpoint.get("config")
    saved_training = (
        saved_config.get("training", {}) if isinstance(saved_config, dict) else None
    )
    saved_schedule = (
        saved_training.get("residual_schedule")
        if isinstance(saved_training, dict)
        else None
    )
    schedule = config.training.residual_schedule
    current_schedule = {
        "enabled": schedule.enabled,
        "schedule": [
            {
                "start_epoch": phase.start_epoch,
                "end_epoch": phase.end_epoch,
                "max_log_location_fraction": phase.max_log_location_fraction,
            }
            for phase in schedule.schedule
        ],
    }
    if saved_schedule is None:
        if current_schedule["enabled"]:
            raise ValueError(
                "Legacy checkpoint without residual schedule state may only "
                "resume into a disabled residual schedule."
            )
        return
    if saved_schedule != current_schedule:
        raise ValueError(
            "Checkpoint residual schedule does not match the configured "
            f"schedule: checkpoint={saved_schedule!r}, "
            f"configured={current_schedule!r}"
        )


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if state is None:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
