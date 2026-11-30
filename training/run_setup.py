"""Setup facts of one training: staged data, device, model ID, compile options.

These functions read the configuration and the host. They do not touch the
model or the data loaders, so each is testable on its own.
"""

from __future__ import annotations

import logging
import os
import platform
import time
from pathlib import Path
from typing import Any

import torch

from data.latent_supervision import (
    LatentScaleState,
    fit_latent_scale_state,
    validate_complete_latent_targets,
)
from models.configs import EpiForecasterConfig, TrainingParams
from utils.platform import get_nvme_path, is_slurm_cluster, stage_dataset_to_nvme

logger = logging.getLogger(__name__)


def stage_datasets(config: EpiForecasterConfig) -> dict[str, str | None]:
    """Stage the datasets to node-local NVMe on a Slurm cluster.

    The configuration's dataset paths are changed to the staged copies.
    Returns the original paths that saved configs must record, keyed by the
    ``data`` field name; empty when nothing was staged.
    """
    if not is_slurm_cluster():
        return {}
    if os.getenv("EPFORECASTER_STAGE_TO_NVME", "1") == "0":
        logger.info("NVMe staging disabled via EPFORECASTER_STAGE_TO_NVME=0")
        return {}

    logger.info("Detected SLURM cluster - staging data to NVMe")
    staging_root = get_nvme_path()
    data = config.data
    originals: dict[str, str | None] = {
        "dataset_path": data.dataset_path,
        "real_dataset_path": data.real_dataset_path,
    }
    main_path = Path(data.dataset_path)
    if main_path.exists():
        staged = stage_dataset_to_nvme(main_path, staging_root, enable_staging=True)
        if staged != main_path:
            data.dataset_path = str(staged)
            logger.info("Using staged dataset: %s", staged)
    if data.real_dataset_path:
        real_path = Path(data.real_dataset_path)
        if real_path.exists() and real_path != main_path:
            staged = stage_dataset_to_nvme(real_path, staging_root, enable_staging=True)
            if staged != real_path:
                data.real_dataset_path = str(staged)
                logger.info("Using staged real dataset: %s", staged)
    return originals


def fit_latent_scales(
    latent_config: Any,
    splits: tuple[Any, Any, Any],
    *,
    dataset_identity: str,
) -> LatentScaleState | None:
    """Fit fixed latent scales from the training split when the loss uses them.

    ``splits`` is (train, validation, test). Latent supervision with
    ``require_complete_targets`` first checks every present split. Only
    ``scaling`` ``std`` and ``asinh`` read the scales; with ``none`` no fit,
    scale state or receipt is made.
    """
    if latent_config.total_weight <= 0:
        return None
    if latent_config.require_complete_targets:
        started = time.perf_counter()
        for split in splits:
            if split is not None:
                validate_complete_latent_targets(split)
        logger.info(
            "Validated complete latent targets in %.1fs", time.perf_counter() - started
        )
    if latent_config.scaling == "none":
        logger.info("Latent scaling is 'none': skipping the latent scale fit")
        return None
    started = time.perf_counter()
    state = fit_latent_scale_state(
        splits[0], floors=latent_config.scale_floors, dataset_identity=dataset_identity
    )
    logger.info(
        "Fitted latent supervision scales from the training split: "
        "mode=%s, hash=%s, took %.1fs",
        latent_config.scaling,
        state.state_hash,
        time.perf_counter() - started,
    )
    return state


def resolve_device_hint(requested: str) -> str:
    """The device type to plan loaders for, before CUDA may be initialized."""
    if requested == "auto":
        return "cuda" if platform.system() == "Linux" else "cpu"
    try:
        return torch.device(requested).type
    except (TypeError, ValueError):
        return requested


def _mps_available() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def select_device(requested: str) -> torch.device:
    """The device to train on: CUDA, then MPS, then CPU for ``auto``.

    A requested device that is not available falls back to the CPU.
    """
    if requested == "auto":
        if torch.cuda.is_available():
            logger.info("Using CUDA device: %s", torch.cuda.get_device_name())
            return torch.device("cuda")
        if _mps_available():
            logger.info("Using MPS device (Apple Silicon)")
            return torch.device("mps")
        logger.info("Using CPU device")
        return torch.device("cpu")
    device = torch.device(requested)
    if (device.type == "cuda" and not torch.cuda.is_available()) or (
        device.type == "mps" and not _mps_available()
    ):
        logger.info(
            "Warning: %s device %s requested but not available, using CPU",
            device.type.upper(),
            device,
        )
        return torch.device("cpu")
    return device


def resolve_model_id() -> str:
    """The experiment directory name of a training without an explicit ID."""
    override = os.getenv("EPIFORECASTER_MODEL_ID", "").strip()
    if override:
        return override
    job_id = os.getenv("SLURM_JOB_ID", "")
    if job_id:
        job_name = os.getenv("SLURM_JOB_NAME", "")
        job_qos = os.getenv("SLURM_JOB_QOS", "")
        if job_name != "interactive" and "_interactive" not in job_qos:
            return job_id
    return f"run_{time.time_ns()}"


def compile_options(training: TrainingParams) -> dict[str, Any]:
    """``torch.compile`` keyword arguments shared by the model and the step."""
    options: dict[str, Any] = {}
    if training.compile_mode != "default":
        options["mode"] = training.compile_mode
    if training.compile_dynamic is not None:
        options["dynamic"] = training.compile_dynamic
    return options


def startup_report(
    config: EpiForecasterConfig,
    *,
    model_id: str,
    device: torch.device,
    split_sizes: dict[str, tuple[int, int]],
    cases_dim: int,
    biomarkers_dim: int,
    train_batches: int,
    curriculum: bool,
) -> list[str]:
    """The lines that describe a training when it starts.

    ``split_sizes`` maps ``train``, ``val`` and ``test`` to the sample count
    and the target-node count.
    """
    training = config.training
    lines = [
        "=" * 60,
        "EpiForecasterTrainer initialized:",
        f"  Model ID: {model_id}",
        f"  Model type: {config.model.type}",
        f"  Dataset: {config.data.dataset_path}",
        f"  Device: {device}",
    ]
    for name, label in (("train", "Train"), ("val", "Val"), ("test", "Test")):
        samples, nodes = split_sizes[name]
        lines.append(f"  {f'{label} samples:':<15}{samples} ({nodes} nodes)")
    lines += [f"  Cases dim: {cases_dim}", f"  Biomarkers dim: {biomarkers_dim}"]

    heads = config.model.observation_heads
    if heads:
        lines.append("  Observation Heads:")
        kernels = (
            (
                "Wastewater",
                heads.kernel_length_ww,
                heads.learnable_kernel_ww,
                heads.kernel_parameterization_ww,
                "",
            ),
            (
                "Hospital",
                heads.kernel_length_hosp,
                heads.learnable_kernel_hosp,
                heads.kernel_parameterization_hosp,
                "",
            ),
            (
                "Cases",
                heads.kernel_length_cases,
                heads.learnable_kernel_cases,
                heads.kernel_parameterization_cases,
                "",
            ),
            (
                "Deaths",
                heads.kernel_length_deaths,
                heads.learnable_kernel_deaths,
                heads.kernel_parameterization_deaths,
                f", gamma=({heads.kernel_gamma_shape_deaths}, "
                f"{heads.kernel_gamma_scale_deaths})",
            ),
        )
        for label, length, learnable, mode, extra in kernels:
            lines.append(
                f"    - {f'{label}:':<11} kernel={length}, "
                f"learnable={learnable}, mode={mode}{extra}"
            )
        lines.append(
            f"    - Residual:   mode={heads.residual_mode}, scale={heads.residual_scale}"
        )

    physics = config.model.sir_physics
    if physics:
        lines += [
            "  SIR Physics:",
            f"    - dt: {physics.dt}",
            f"    - Mass cons: {physics.enforce_mass_conservation}",
            f"    - Non-neg:   {physics.enforce_nonnegativity}",
        ]

    joint = training.loss.joint
    lines += [
        "  Joint Inference Loss:",
        f"    - Adaptive scheme: {joint.adaptive_scheme}",
        f"    - Obs weight sum (fixed eval objective): {joint.gradnorm_obs_weight_sum}",
        f"    - Latent supervision weight: {joint.latent.total_weight}",
        f"    - Latent scaling: {joint.latent.scaling}",
        "    - n_eff: diagnostic only; no loss scaling",
    ]
    if joint.adaptive_scheme == "gradnorm":
        lines.append(
            "    - GradNorm settings: "
            f"alpha={joint.gradnorm_alpha}, "
            f"weight_lr={joint.gradnorm_weight_lr}, "
            f"warmup_steps={joint.gradnorm_warmup_steps}, "
            f"update_every={joint.gradnorm_update_every}, "
            f"ema_decay={joint.gradnorm_ema_decay}, "
            f"probe={joint.gradnorm_probe}, "
            f"min_weight={joint.gradnorm_min_weight}"
        )

    lines += [
        f"  Learning rate: {training.learning_rate}",
        f"  Batch size: {training.batch_size}",
    ]
    if curriculum:
        lines.append("  Train shuffle: enabled (curriculum batch sampler)")
    elif training.shuffle_train_batches:
        lines.append(
            "  Train shuffle: enabled "
            "(random batch order, contiguous samples within batch)"
        )
    else:
        lines.append("  Train shuffle: disabled (sequential batch order)")
    lines.append(f"  Run ID: {config.data.run_id}")

    accum = training.gradient_accumulation_steps
    if training.max_batches is not None:
        lines.append(f"max_batches={training.max_batches}: Limited to 1 epoch")
    else:
        lines += [
            f"  Epochs: {training.epochs}",
            f"  {train_batches} batches per epoch",
            f"  {(training.epochs * train_batches) // accum} scheduler steps "
            f"(accum={accum})",
        ]
    lines += [
        f"  Optimizer: {training.optimizer} (weight_decay={training.weight_decay})",
        f"  Scheduler: {training.scheduler_type}",
    ]
    if training.warmup_steps > 0:
        lines.append(
            f"  Warmup steps: {training.warmup_steps} batches "
            f"({training.warmup_steps // accum} scheduler steps, accum={accum})"
        )
    lines.append(f"  Gradient clip: {training.gradient_clip_value}")
    for label, path in (
        ("Resume", training.resume_checkpoint_path),
        ("Model init checkpoint", training.init_checkpoint_path),
    ):
        lines.append(f"  {label}: {f'enabled from {path}' if path else 'disabled'}")
    lines.append("=" * 60)
    return lines
