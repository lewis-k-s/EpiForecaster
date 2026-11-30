"""Training progress: the selection state that a training carries across epochs.

The module owns the best selection score and metric, the best joint loss, the
best per-series metrics, the best auxiliary CRPS, the early-stopping patience
count and the per-epoch history. It decides whether an epoch improved and
whether training stops, and it is the part of a checkpoint that a resume
restores. It is pure: no tensors, no files.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from evaluation.selection_scores import (
    _SELECTION_METRIC_NAME,
    compute_validation_selection_score,
)

logger = logging.getLogger(__name__)

PER_SERIES_METRIC_KEYS = tuple(
    f"{prefix}_{head}{suffix}"
    for prefix, suffix in (
        ("loss", ""),
        ("mae", "_log1p_per_100k"),
        ("nll", "_log1p_per_100k"),
        ("crps", "_log1p_per_100k"),
        ("wis", "_log1p_per_100k"),
        ("r2", "_log1p_per_100k"),
    )
    for head in ("ww", "hosp", "cases", "deaths")
)

HISTORY_KEYS = (
    "train_loss",
    "val_loss",
    "val_selection_score",
    "val_selection_metric",
    "val_rmse",
    "val_r2",
    "learning_rate",
    "epoch_times",
)


def normalize_training_history(
    history: dict[str, Any],
    *,
    default_selection_metric: str,
) -> dict[str, Any]:
    """Migrate legacy selection history to explicit score/metric series."""
    normalized = dict(history)
    legacy_selection = normalized.pop("val_mae", None)
    if "val_selection_score" not in normalized:
        normalized["val_selection_score"] = list(legacy_selection or [])

    selection_scores = normalized["val_selection_score"]
    selection_metrics = list(normalized.get("val_selection_metric", []))
    if len(selection_metrics) < len(selection_scores):
        selection_metrics.extend(
            [default_selection_metric]
            * (len(selection_scores) - len(selection_metrics))
        )
    normalized["val_selection_metric"] = selection_metrics
    for key in HISTORY_KEYS:
        normalized.setdefault(key, [])
    return normalized


def early_stopping_patience(
    patience: int | None, *, synth_ratio: float | None, has_real_data: bool
) -> int | None:
    """The early-stopping patience of an epoch, or None while it is disabled.

    ``synth_ratio`` is the curriculum's synthetic ratio, or None without a
    curriculum. A curriculum with real data enables early stopping only once
    real data is mixed in; synthetic-only pretraining enables it at once.
    """
    if patience is None:
        return None
    if synth_ratio is None or not has_real_data or synth_ratio < 1.0:
        return patience
    return None


@dataclass(frozen=True)
class EpochVerdict:
    improved: bool
    stop: bool


@dataclass
class TrainingProgress:
    best_selection_score: float = float("inf")
    best_selection_metric: str = _SELECTION_METRIC_NAME
    best_joint_loss: float = float("inf")
    best_series_metrics: dict[str, float] = field(default_factory=dict)
    best_crps: float = float("inf")
    patience_counter: int = 0
    history: dict[str, list[Any]] = field(
        default_factory=lambda: {key: [] for key in HISTORY_KEYS}
    )
    # Set on resume under selection_metric=auto; checked on the first
    # validation, when the auto metric resolves.
    pending_resume_metric: str | None = field(default=None, repr=False)

    def observe_validation(
        self,
        *,
        val_loss: float,
        val_metrics: dict[str, Any],
        score: float,
        metric: str,
        patience: int | None,
    ) -> EpochVerdict:
        """Record one validation pass.

        ``patience`` is ``None`` while early stopping is disabled; the count
        then stays at zero.
        """
        if score < self.best_selection_score:
            self.best_selection_score = score
            self.best_selection_metric = metric
            self.best_joint_loss = val_loss
            self.best_series_metrics = {
                key: value
                for key in PER_SERIES_METRIC_KEYS
                if (value := val_metrics.get(key)) is not None
            }
            self.patience_counter = 0
            return EpochVerdict(improved=True, stop=False)
        if patience is None:
            self.patience_counter = 0
            return EpochVerdict(improved=False, stop=False)
        self.patience_counter += 1
        return EpochVerdict(improved=False, stop=self.patience_counter >= patience)

    def observe_crps(
        self,
        val_metrics: dict[str, Any],
        *,
        epoch: int,
        observation_loss: str,
        required_heads: list[str],
    ) -> tuple[float, str] | None:
        """Return the score and metric name when the auxiliary CRPS improves.

        An epoch without a valid CRPS for every required head is skipped with
        a warning; the primary selection is never changed.
        """
        try:
            score, name = compute_validation_selection_score(
                val_metrics,
                observation_loss=observation_loss,
                selection_metric="mean_target_crps",
                required_heads=required_heads,
            )
        except ValueError as error:
            logger.warning(
                "Skipped auxiliary CRPS checkpoint at epoch %s: %s", epoch, error
            )
            return None
        if score < self.best_crps:
            self.best_crps = score
            return score, name
        return None

    def record_epoch(
        self,
        *,
        train_loss: float,
        val_loss: float,
        score: float,
        metric: str,
        val_metrics: dict[str, Any],
        learning_rate: float | None,
        seconds: float,
    ) -> None:
        def optional(key: str) -> float | None:
            value = val_metrics.get(key)
            return float(value) if value is not None else None

        self.history["train_loss"].append(float(train_loss))
        self.history["val_loss"].append(float(val_loss))
        self.history["val_selection_score"].append(float(score))
        self.history["val_selection_metric"].append(metric)
        self.history["val_rmse"].append(optional("rmse"))
        self.history["val_r2"].append(optional("r2"))
        self.history["learning_rate"].append(learning_rate)
        self.history["epoch_times"].append(float(seconds))

    def check_resumed_metric(self, current_metric: str) -> None:
        """Reject a resume whose selection metric differs from the checkpoint."""
        saved = self.pending_resume_metric or self.best_selection_metric
        self.pending_resume_metric = None
        if saved != current_metric:
            raise ValueError(
                "Resume selection metric mismatch: checkpoint best score uses "
                f"{saved!r} but the current run selects on {current_metric!r}"
            )

    def checkpoint_fields(self) -> dict[str, Any]:
        return {
            # Legacy name of the best selection score.
            "best_val_loss": self.best_selection_score,
            "best_val_crps": self.best_crps,
            "best_val_selection_score": self.best_selection_score,
            "best_val_selection_metric": self.best_selection_metric,
            "best_val_joint_loss": self.best_joint_loss,
            "best_val_series_metrics": self.best_series_metrics,
            "patience_counter": self.patience_counter,
            "training_history": self.history,
        }

    @classmethod
    def from_checkpoint(
        cls, checkpoint: dict[str, Any], *, selection_metric: str
    ) -> TrainingProgress:
        """Restore progress from a checkpoint for a resume.

        ``selection_metric`` is the configured metric. An explicit metric is
        checked at once; ``auto`` is checked on the first validation.
        """
        fresh = cls()
        legacy_best = checkpoint.get("best_val_loss", float("inf"))
        score = checkpoint.get("best_val_selection_score", legacy_best)
        metric = checkpoint.get("best_val_selection_metric", _SELECTION_METRIC_NAME)
        progress = cls(
            best_selection_score=score,
            best_selection_metric=metric,
            best_joint_loss=checkpoint.get("best_val_joint_loss", legacy_best),
            best_series_metrics=checkpoint.get("best_val_series_metrics", {}),
            best_crps=float(checkpoint.get("best_val_crps", float("inf"))),
            patience_counter=int(checkpoint.get("patience_counter", 0)),
            history=normalize_training_history(
                checkpoint.get("training_history", fresh.history),
                default_selection_metric=metric,
            ),
        )
        if math.isfinite(score):
            if selection_metric == "auto":
                progress.pending_resume_metric = metric
            else:
                progress.check_resumed_metric(selection_metric)
        return progress

    def results(self) -> dict[str, Any]:
        return {
            "best_val_loss": self.best_selection_score,
            "best_val_selection_score": self.best_selection_score,
            "best_val_selection_metric": self.best_selection_metric,
            "best_val_joint_loss": self.best_joint_loss,
            "best_val_series_metrics": dict(self.best_series_metrics),
        }

    def dynamics_summary(self) -> dict[str, Any]:
        """Terminal evidence for the training-dynamics manifest."""
        return {
            "training_history": self.history,
            "best_val_selection_score": self.best_selection_score,
            "best_val_selection_metric": self.best_selection_metric,
            "best_val_joint_loss": self.best_joint_loss,
            "best_val_series_metrics": self.best_series_metrics,
            "early_stopping_patience_counter": self.patience_counter,
        }
