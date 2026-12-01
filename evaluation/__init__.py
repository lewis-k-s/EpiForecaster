"""Evaluation module for EpiForecaster.

This module provides evaluation utilities, loss functions, metrics, and
plotting capabilities for epidemiological forecasting models.

Key submodules:
- losses: Loss functions for training and evaluation
- metrics: Metric accumulation and computation
- loaders: Model and data loader construction
- selection: Node selection utilities
- eval_loop: Core evaluation loop implementation
"""

# Core evaluation components
from evaluation.eval_loop import eval_checkpoint, evaluate_loader
from evaluation.loaders import build_loader_from_config
from evaluation.selection import (
    _GLOBAL_RNG,
    select_nodes_by_loss,
    topk_target_nodes_by_mae,
    VALID_NODE_METRIC_TARGETS,
)


# The plotting import is lazy.  Plotting imports ``evaluation.metrics`` and
# must not re-enter this package while initializing.
def __getattr__(name: str):
    if name == "generate_forecast_plots":
        from plotting.forecast_plots import generate_forecast_plots

        return generate_forecast_plots
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Loaders
    "build_loader_from_config",
    # Selection
    "select_nodes_by_loss",
    "topk_target_nodes_by_mae",
    "VALID_NODE_METRIC_TARGETS",
    "_GLOBAL_RNG",
    # Evaluation
    "evaluate_loader",
    # High-level pipelines
    "eval_checkpoint",
    "generate_forecast_plots",
]
