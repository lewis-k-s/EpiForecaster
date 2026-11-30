"""Trainer for the EpiForecaster model.

``EpiForecasterTrainer(config, trial=None, model_id=None).run()`` is one
training: setup, the epoch loop, checkpoints and the final evaluation. The
trainer connects the modules that own each concern:

- ``training.progress``: selection, early stopping and history;
- ``training.checkpoints``: checkpoint files and their contract;
- ``training.gradnorm``: adaptive observation weighting;
- ``training.run_setup`` and ``training.run_artifacts``: setup facts and the
  files of the run directory;
- ``training.dataloader_factory``: the loaders and their workers.
"""

import importlib
import logging
import random
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import wandb
from torch.profiler import (
    ProfilerActivity,
    profile,
    schedule,
    tensorboard_trace_handler,
)
from torch.utils.data import ConcatDataset, DataLoader

from data.crossval_manifest import load_manifest_region_sets
from data.dataset_factory import build_datasets
from data.epi_batch import EpiBatch
from evaluation.aggregate_export import (
    write_evaluation_summary,
    write_main_model_aggregate_csvs,
)
from evaluation.eval_loop import evaluate_loader
from evaluation.losses import JointInferenceLoss, get_loss_from_config
from evaluation.selection_scores import compute_validation_selection_score
from models.checkpoint_restore import (
    build_model,
    read_checkpoint,
    restore_residual_budget,
    restore_weights,
)
from models.configs import EpiForecasterConfig, resolve_residual_schedule_phase
from models.epiforecaster import EpiForecaster
from training.checkpoints import (
    CheckpointKind,
    CheckpointStore,
    capture_rng_state,
    check_checkpoint_contract,
    restore_rng_state,
)
from training.dataloader_factory import (
    build_dataloaders,
    close_loader,
    prestart_workers,
    should_prestart_dataloader_workers,
    shutdown_iterator,
)
from training.grad_utils import (
    compute_gradient_norms_and_clip,
    group_parameters_by_component,
    should_log_gradnorm_components,
)
from training.gradnorm import GradNormWeighting
from training.optim_factory import create_optimizer, create_scheduler
from training.pathway_gradients import (
    compute_latent_parameter_gradient_metrics,
    compute_latent_variation_metrics,
    compute_pathway_gradient_metrics,
    should_probe_pathway_gradients,
)
from training.progress import TrainingProgress, early_stopping_patience
from training.run_artifacts import (
    write_latent_gradient_probe,
    write_latent_scale_receipt,
    write_mobility_diagnostics,
    write_run_config,
)
from training.run_setup import (
    compile_options,
    fit_latent_scales,
    resolve_device_hint,
    resolve_model_id,
    select_device,
    stage_datasets,
    startup_report,
)
from training.schedulers import compute_scheduler_steps
from training.training_dynamics import (
    TrainingDynamicsWriter,
    append_block_build_record,
    step_dynamics_values,
)
from utils.console import (
    format_component_gradnorm_status,
    format_train_progress_status,
)
from utils.device import (
    iter_device_ready_batches,
    setup_device_streams,
    setup_tensor_core_optimizations,
)
from utils.gradient_debug import GradientDebugger
from utils.log_keys import OBSERVATION_HEADS, build_loss_key
from utils.model_diagnostics import (
    capture_model_diagnostics,
    should_capture_model_diagnostics,
)
from utils.precision_policy import (
    create_precision_signature,
    resolve_precision_policy,
)
from utils.train_logging import (
    add_curriculum_metrics,
    build_epoch_logging_bundle,
    build_gradient_histograms,
    build_train_step_log_data,
    build_wandb_step_payload,
)
from utils.training_utils import (
    MAX_DEVICE_CACHED_DATASETS,
    ensure_mobility_adj_dense_ready,
    set_device_cache_limit,
    should_log_step,
)

__all__ = ["EpiForecasterConfig", "EpiForecasterTrainer"]

logger = logging.getLogger(__name__)

# Steps of halved learning rate after a curriculum phase transition.
CURRICULUM_LR_WARMUP_STEPS = 100


class EpiForecasterTrainer:
    """One training of one EpiForecaster model, controlled by its config."""

    def __init__(
        self,
        config: EpiForecasterConfig,
        trial: Any | None = None,
        pruning_start_epoch: int = 10,
        model_id: str | None = None,
    ):
        """Set up the data, the model and the run directory.

        Args:
            config: Trainer configuration.
            trial: Optional Optuna trial for intermediate pruning.
            pruning_start_epoch: First epoch at which a trial may be pruned.
            model_id: Optional explicit experiment directory identity. Callers
                that require a stable path must give it here, because the run
                directory is made during construction.
        """
        self.config = config
        training = config.training
        self._device_hint = resolve_device_hint(str(training.device))
        # Stay on the CPU until loader workers have forked: CUDA must not be
        # initialized before the fork.
        self.device = torch.device("cpu")
        if training.seed is not None:
            # CUDA seeding waits until the workers have forked.
            random.seed(training.seed)
            np.random.seed(training.seed)
            torch.manual_seed(training.seed)
        self.model_id = model_id if model_id is not None else resolve_model_id()
        self.experiment_dir: Path | None = None
        self.wandb_run: wandb.sdk.wandb_run.Run | None = None
        self.training_dynamics_writer: TrainingDynamicsWriter | None = None
        self.checkpoints: CheckpointStore | None = None
        self.trial = trial
        self.pruning_start_epoch = pruning_start_epoch
        # Saved configs record the original dataset paths, not staged copies.
        self._original_paths = stage_datasets(config)

        splits = build_datasets(config)
        self.train_dataset = splits.train
        self.val_dataset = splits.val
        self.test_dataset = splits.test
        self.real_run_id = splits.real_run_id
        self.synth_run_ids = splits.synth_run_ids
        self.block_pipeline = splits.block_pipeline
        self.latent_scale_state = fit_latent_scales(
            config.training.loss.joint.latent,
            (self.train_dataset, self.val_dataset, self.test_dataset),
            dataset_identity=str(
                self._original_paths.get("dataset_path", config.data.dataset_path)
            ),
        )
        train_example = (
            self.train_dataset.datasets[0]
            if isinstance(self.train_dataset, ConcatDataset)
            else self.train_dataset
        )
        self.region_embeddings: torch.Tensor | None = None
        if splits.region_embedding_store is not None:
            self.region_embeddings = splits.region_embedding_store.embeddings.clone()
        elif config.model.type.regions:
            raise ValueError(
                "Region embeddings requested by config but region2vec_path was not provided."
            )
        self._check_dataset_dims(train_example)
        self.model = build_model(config.model, device=self.device)

        loaders = build_dataloaders(
            train_dataset=self.train_dataset,
            val_dataset=self.val_dataset,
            test_dataset=self.test_dataset,
            training_config=training,
            model_type_config=config.model.type,
            curriculum_config=(
                training.curriculum if training.curriculum.enabled else None
            ),
            real_run_id=self.real_run_id or "real",
            device_hint=self._device_hint,
            seed=training.seed,
            block_pipeline=self.block_pipeline,
        )
        self.train_loader: DataLoader | None = loaders.train
        self.val_loader: DataLoader | None = loaders.val
        self.test_loader: DataLoader | None = loaders.test
        self.curriculum_sampler = loaders.curriculum_sampler
        # A curriculum block's runs stay device-resident while it is sampled.
        set_device_cache_limit(
            self.curriculum_sampler.resident_dataset_limit
            if self.curriculum_sampler is not None
            else MAX_DEVICE_CACHED_DATASETS
        )
        if should_prestart_dataloader_workers(
            loaders.multiprocessing_context, self._device_hint
        ):
            prestart_workers(
                (self.train_loader, self.val_loader, self.test_loader),
                self.block_pipeline.quiesced()
                if self.block_pipeline is not None
                else None,
            )

        self.device = select_device(str(training.device))
        self.model.device = self.device
        if training.seed is not None and self.device.type == "cuda":
            torch.cuda.manual_seed_all(training.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        self.precision_policy = resolve_precision_policy(training, self.device)
        logger.info(
            "Using FP32 parameters%s on %s",
            " with BF16 autocast" if self.precision_policy.autocast_enabled else "",
            self.device.type.upper(),
        )
        if self.region_embeddings is not None:
            self.region_embeddings = self.region_embeddings.to(self.device)
        self.model.to(self.device)
        # Checkpoints save and restore the uncompiled model's weights without
        # the torch.compile key prefix; runtime controls bypass the wrapper.
        self._uncompiled_model: EpiForecaster = self.model
        if training.compile:
            options = compile_options(training)
            if training.compile_fullgraph:
                options["fullgraph"] = True
            logger.info("Applying torch.compile to model (%s)", options or "default")
            self.model = torch.compile(self.model, **options)
        if training.init_checkpoint_path:
            restore_weights(
                self._uncompiled_model, read_checkpoint(training.init_checkpoint_path)
            )
            logger.info(
                "Initialized model weights from checkpoint: %s",
                training.init_checkpoint_path,
            )
        setup_tensor_core_optimizations(
            device=self.device,
            enable_tf32=training.enable_tf32,
            enable_mixed_precision=training.enable_mixed_precision,
            mixed_precision_dtype=training.mixed_precision_dtype,
            logger=logger,
        )
        self.device_streams = setup_device_streams(self.device, logger=logger)
        self._grad_norm_groups, self._latent_gradient_probe_names = (
            group_parameters_by_component(self.model)
        )

        self.optimizer = create_optimizer(
            self.model,
            optimizer_name=training.optimizer,
            learning_rate=training.learning_rate,
            weight_decay=training.weight_decay,
            optimizer_eps=self.precision_policy.optimizer_eps,
            device=self.device,
            status_callback=lambda message, level=logging.INFO: logger.log(
                level, message
            ),
        )
        total_steps, warmup_steps = self._scheduler_steps()
        self.scheduler = create_scheduler(
            self.optimizer,
            scheduler_type=training.scheduler_type,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            eta_min=training.min_learning_rate,
            epochs=training.epochs,
        )
        self.criterion: JointInferenceLoss = get_loss_from_config(
            training.loss,
            latent_scales=(
                None
                if self.latent_scale_state is None
                else {
                    name: float(value)
                    for name, value in self.latent_scale_state.scales.items()
                }
            ),
            data_config=config.data,
            observation_heads_config=config.model.observation_heads,
            input_window_length=config.model.input_window_length,
            forecast_horizon=config.model.forecast_horizon,
        )
        self.gradnorm: GradNormWeighting | None = (
            GradNormWeighting(training.loss.joint, self.device)
            if training.loss.joint.adaptive_scheme == "gradnorm"
            else None
        )
        self._compiled_training_step = None
        if training.compile_backward:
            options = compile_options(training)
            # Data-dependent control flow may need graph breaks.
            options["fullgraph"] = False
            logger.info(
                "Compiling %straining step (compile mode=%s)",
                "adaptive " if self.gradnorm is not None else "",
                training.compile_mode,
            )
            self._compiled_training_step = torch.compile(
                self._training_step_impl
                if self.gradnorm is None
                else self._training_step_impl_adaptive,
                **options,
            )

        self._setup_run_directory()
        self.current_epoch = 0
        self.global_step = 0
        self.progress = TrainingProgress()
        self.nan_loss_counter = 0
        self.nan_loss_triggered = False
        self.metric_artifacts: dict[str, Path] = {}
        self._last_node_mae: dict[str, dict[int, float]] = {}
        self._last_curriculum_phase_idx: int | None = None
        self._lr_warmup_remaining = 0
        # The learning rate to restore once the transition warmup ends.
        self._lr_warmup_target_lr = 0.0
        # Active observation-residual budget phase provenance.
        self._active_residual_schedule_state: dict[str, Any] | None = None
        self.gradient_debugger = self._make_gradient_debugger()

        if training.resume_checkpoint_path:
            self._resume_from_checkpoint(training.resume_checkpoint_path)
        self._setup_training_dynamics()

        split_sizes = {
            "train": (len(self.train_dataset), len(train_example.target_nodes)),
            "val": (len(self.val_dataset), len(self.val_dataset.target_nodes)),
            "test": (len(self.test_dataset), len(self.test_dataset.target_nodes)),
        }
        for line in startup_report(
            config,
            model_id=self.model_id,
            device=self.device,
            split_sizes=split_sizes,
            cases_dim=train_example.cases_output_dim,
            biomarkers_dim=train_example.biomarkers_output_dim,
            train_batches=len(loaders.train),
            curriculum=self.curriculum_sampler is not None,
        ):
            logger.info(line)

    def __del__(self) -> None:
        """Release loader workers when a hung or interrupted trainer is collected.

        NVMe staging is not cleaned here: Slurm cleans it at the end of the
        job, and a later trainer in the same job can use the staged copy.
        """
        try:
            self.cleanup_dataloaders()
        except Exception:
            pass

    # Setup

    def _check_dataset_dims(self, dataset: Any) -> None:
        model = self.config.model
        if model.temporal_covariates_dim != dataset.temporal_covariates_dim:
            raise ValueError(
                f"Config temporal_covariates_dim ({model.temporal_covariates_dim}) "
                f"does not match dataset ({dataset.temporal_covariates_dim}). "
                "Set model.params.include_day_of_week and include_holidays to match your dataset."
            )
        if (
            model.cases_dim != dataset.cases_output_dim
            or model.biomarkers_dim != dataset.biomarkers_output_dim
        ):
            raise ValueError(
                "Config clinical and biomarker dims "
                f"({model.cases_dim}, {model.biomarkers_dim}) "
                "do not match the dataset "
                f"({dataset.cases_output_dim}, {dataset.biomarkers_output_dim})."
            )

    def _scheduler_steps(self) -> tuple[int, int]:
        """Scheduler steps, with curriculum epochs of different sizes."""
        training = self.config.training
        accum = training.gradient_accumulation_steps
        if self.curriculum_sampler is not None:
            total_batches = sum(
                self.curriculum_sampler.num_batches_for_epoch(epoch)
                for epoch in range(training.epochs)
            )
            return total_batches // accum, training.warmup_steps // accum
        assert self.train_loader is not None
        return compute_scheduler_steps(
            epochs=training.epochs,
            batches_per_epoch=len(self.train_loader),
            gradient_accumulation_steps=accum,
            warmup_batches=training.warmup_steps,
        )

    def _config_for_save(self) -> dict[str, Any]:
        """The config with the original dataset paths, not the staged ones."""
        config = self.config.to_dict()
        config["data"].update(self._original_paths)
        return config

    def _setup_run_directory(self) -> None:
        """Make the run directory, write its setup files and start W&B."""
        output = self.config.output
        run_dir = Path(output.log_dir) / output.experiment_name / self.model_id
        run_dir.mkdir(parents=True, exist_ok=True)
        saved_config = self._config_for_save()
        write_run_config(run_dir, saved_config)
        self._write_mobility_diagnostics(run_dir)
        if self.latent_scale_state is not None:
            write_latent_scale_receipt(
                run_dir, self.latent_scale_state, config=saved_config
            )
        if self.config.training.pathway_gradient_frequency > 0:
            write_latent_gradient_probe(run_dir, self._latent_gradient_probe_names)
        self.experiment_dir = run_dir

        if wandb.run is None:
            self.wandb_run = wandb.init(
                project=output.wandb_project,
                entity=output.wandb_entity,
                group=output.wandb_group or output.experiment_name,
                name=self.model_id,
                dir=str(run_dir),
                config=saved_config,
                tags=output.wandb_tags or None,
                job_type="train",
                mode=output.wandb_mode,
            )
        else:
            self.wandb_run = wandb.run
        if output.save_checkpoints:
            self.checkpoints = CheckpointStore(run_dir / "checkpoints")
        if self.wandb_run is not None:
            model = self.config.model
            wandb.config.update(
                {
                    "model_type": str(model.type),
                    "learning_rate": self.config.training.learning_rate,
                    "batch_size": self.config.training.batch_size,
                    "epochs": self.config.training.epochs,
                    "use_region_embeddings": model.type.regions,
                    "use_biomarkers": model.type.biomarkers,
                    "use_mobility": model.type.mobility,
                    "input_window_length": model.input_window_length,
                    "forecast_horizon": model.forecast_horizon,
                    "mobility_embedding_dim": model.mobility_embedding_dim,
                    "region_embedding_dim": model.region_embedding_dim,
                    "use_population": model.use_population,
                    "population_dim": model.population_dim,
                },
                allow_val_change=True,
            )

    def _write_mobility_diagnostics(self, run_dir: Path) -> None:
        write_mobility_diagnostics(
            run_dir,
            {
                "train": self.train_dataset,
                "validation": self.val_dataset,
                "test": self.test_dataset,
            },
        )

    def _make_gradient_debugger(self) -> GradientDebugger:
        training = self.config.training
        frequency = training.gradient_snapshot_frequency
        enabled = training.enable_gradient_debug or frequency > 0
        log_dir = training.gradient_debug_log_dir
        if log_dir is None and enabled and self.experiment_dir is not None:
            log_dir = self.experiment_dir / "gradient_debug"
        debugger = GradientDebugger(
            enabled=enabled,
            log_dir=log_dir,
            vanishing_threshold=training.gradient_vanishing_threshold,
            exploding_threshold=training.gradient_exploding_threshold,
            snapshot_top_k=training.gradient_snapshot_top_k,
            logger_instance=logger,
        )
        if frequency > 0:
            logger.info(
                "Periodic gradient snapshots enabled: every %d steps (top_k=%d, "
                "vanishing<=%.1e, exploding>=%.1e); output: %s",
                frequency,
                training.gradient_snapshot_top_k,
                training.gradient_vanishing_threshold,
                training.gradient_exploding_threshold,
                debugger.log_dir
                or "disabled (set training.gradient_debug_log_dir to persist JSON)",
            )
        return debugger

    def _resume_from_checkpoint(self, checkpoint_path: str) -> None:
        restored = read_checkpoint(checkpoint_path)
        checkpoint = restored.payload
        check_checkpoint_contract(
            checkpoint, self.config, self.latent_scale_state, resume=True
        )
        # Checks the checkpoint's budget provenance; the epoch loop then
        # applies the configured schedule.
        restore_residual_budget(self._uncompiled_model, restored)
        report = restore_weights(self._uncompiled_model, restored)
        if "optimizer_state_dict" in checkpoint:
            if report.optimizer_state_compatible:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            else:
                logger.warning(
                    "Skipped legacy optimizer state because restore padded or "
                    "initialized model parameters."
                )
        if self.gradnorm is not None:
            self.gradnorm.restore(checkpoint)
        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = int(checkpoint.get("epoch", -1)) + 1
        self.global_step = int(checkpoint.get("global_step", self.global_step))
        self.progress = TrainingProgress.from_checkpoint(
            checkpoint, selection_metric=self.config.training.selection_metric
        )
        restore_rng_state(checkpoint.get("rng_state"))
        logger.info("Resumed from checkpoint: %s", checkpoint_path)

    def _setup_training_dynamics(self) -> None:
        assert self.experiment_dir is not None
        training = self.config.training
        self.training_dynamics_writer = TrainingDynamicsWriter(
            self.experiment_dir,
            progress_log_frequency=training.progress_log_frequency,
            grad_norm_log_frequency=training.grad_norm_log_frequency,
            mobility_enabled=bool(self.config.model.type.mobility),
            resume=bool(
                training.resume_checkpoint_path
                and (self.experiment_dir / "training_dynamics.jsonl").exists()
            ),
        )
        if self.block_pipeline is not None:
            self.block_pipeline.set_record_sink(self._append_block_build_record)

    def _append_block_build_record(self, record: dict[str, Any]) -> None:
        """Append one block-pipeline profiling record, with the global step."""
        assert self.experiment_dir is not None
        append_block_build_record(
            self.experiment_dir, {**record, "global_step": self.global_step}
        )

    def _setup_profiler(self) -> profile:
        config = self.config.training.profiler
        activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        log_dir = self._profiler_log_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        return profile(
            activities=activities,
            schedule=schedule(
                wait=config.wait_steps,
                warmup=config.warmup_steps,
                active=config.active_steps,
                repeat=config.repeat,
            ),
            on_trace_ready=tensorboard_trace_handler(str(log_dir)),
            record_shapes=False,
            profile_memory=config.record_memory,
            with_stack=config.with_stack,
        )

    def _profiler_log_dir(self) -> Path:
        configured = self.config.training.profiler.log_dir
        if configured != "auto":
            return Path(configured)
        if self.experiment_dir is not None:
            return self.experiment_dir
        output = self.config.output
        return Path(output.log_dir) / output.experiment_name / self.model_id

    # Run

    def run(self) -> dict[str, Any]:
        """Execute training and finalize its dynamics lifecycle."""
        try:
            result = self._run_training()
        except Exception as exc:
            # A pruned or failed trial skips the cleanup at the end of
            # _run_training; release its persistent loader workers here.
            self.cleanup_dataloaders()
            if self.training_dynamics_writer is not None:
                self.training_dynamics_writer.finalize(
                    "pruned" if exc.__class__.__name__ == "TrialPruned" else "failed",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    summary=self.progress.dynamics_summary(),
                )
            raise
        if self.training_dynamics_writer is not None:
            self.training_dynamics_writer.finalize(
                "nonfinite_halt" if self.nan_loss_triggered else "complete",
                summary=self.progress.dynamics_summary(),
            )
        return result

    def _run_training(self) -> dict[str, Any]:
        training = self.config.training
        logger.info("\n%s", "=" * 60)
        logger.info("STARTING TRAINING: %s", self.config.output.experiment_name)
        logger.info("Run directory: %s", self.experiment_dir)
        if self.wandb_run is not None:
            logger.info("W&B run: %s/%s", self.wandb_run.project, self.wandb_run.name)
        if training.profiler.enabled:
            logger.info(
                "Profiler: %s (epochs %s)",
                self._profiler_log_dir(),
                training.profiler.profile_epochs or "all",
            )

        progress = self.progress
        epochs = 1 if training.max_batches else training.epochs
        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            epoch_started_at = time.time()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            train_loss = self._train_epoch()
            if self.device.type == "cuda" and self.wandb_run is not None:
                wandb.log(
                    {
                        "epoch/max_gpu_memory_mb": torch.cuda.max_memory_allocated(
                            self.device
                        )
                        / (1024 * 1024)
                    },
                    step=self.global_step,
                )
            if self.nan_loss_triggered:
                logger.info("Stopping training due to persistent non-finite loss.")
                break

            assert self.val_loader is not None
            val_loss, val_metrics, _ = self._evaluate_split(
                self.val_loader, split_name="Val", write_granular=False
            )
            score, metric = compute_validation_selection_score(
                val_metrics,
                observation_loss=self.criterion.observation_loss,
                selection_metric=training.selection_metric,
                required_heads=training.selection_required_heads,
            )
            self._log_epoch("Val", val_loss, val_metrics, epoch)
            if progress.pending_resume_metric is not None:
                progress.check_resumed_metric(metric)
            if self.scheduler and training.scheduler_type == "step":
                self.scheduler.step()

            verdict = progress.observe_validation(
                val_loss=val_loss,
                val_metrics=val_metrics,
                score=score,
                metric=metric,
                patience=early_stopping_patience(
                    training.early_stopping_patience,
                    synth_ratio=(
                        None
                        if self.curriculum_sampler is None
                        else self.curriculum_sampler.state.synth_ratio
                    ),
                    has_real_data=bool(self.real_run_id),
                ),
            )
            if verdict.improved and self.config.output.save_checkpoints:
                self._save_checkpoint(epoch, val_loss, score, metric, kind="best")
            if verdict.stop:
                logger.info(
                    "Early stopping triggered after %d epochs without improvement",
                    progress.patience_counter,
                )
            progress.record_epoch(
                train_loss=train_loss,
                val_loss=val_loss,
                score=score,
                metric=metric,
                val_metrics=val_metrics,
                learning_rate=float(self.optimizer.param_groups[0]["lr"]),
                seconds=time.time() - epoch_started_at,
            )
            # The auxiliary CRPS checkpoint follows the primary bookkeeping,
            # so it records this epoch's selection state.
            if training.retain_best_crps_checkpoint:
                crps = progress.observe_crps(
                    val_metrics,
                    epoch=epoch,
                    observation_loss=self.criterion.observation_loss,
                    required_heads=training.selection_required_heads,
                )
                if crps is not None and self.config.output.save_checkpoints:
                    self._save_checkpoint(epoch, val_loss, *crps, kind="best_crps")
            # The periodic checkpoint is written last so that it carries this
            # epoch's best score, patience, CRPS and history: an exact resume
            # at epoch + 1 must not derive any of them again.
            if (
                self.config.output.save_checkpoints
                and (epoch + 1) % self.config.output.checkpoint_frequency == 0
            ):
                self._save_checkpoint(epoch, val_loss, score, metric, kind="epoch")

            if self.trial is not None and epoch >= self.pruning_start_epoch:
                self.trial.report(score, epoch)
                if self.trial.should_prune():
                    logger.info(
                        "Trial pruned by Optuna at epoch %d (%s=%.6f, "
                        "val_joint_loss=%.6f)",
                        epoch,
                        progress.best_selection_metric,
                        score,
                        val_loss,
                    )
                    raise importlib.import_module("optuna").TrialPruned()
            if verdict.stop:
                break

        if self.nan_loss_triggered:
            logger.info(
                "TRAINING HALTED: non-finite training loss exceeded patience "
                "after %d epochs.",
                self.current_epoch,
            )
            if self.wandb_run is not None:
                self.wandb_run.finish()
            self.cleanup_dataloaders()
            return self.get_training_results()

        logger.info(
            "TRAINING COMPLETED: best validation selection score (%s) %.4g, "
            "best validation joint loss %.4g, %d epochs",
            progress.best_selection_metric,
            progress.best_selection_score,
            progress.best_joint_loss,
            self.current_epoch,
        )
        if self.config.output.save_checkpoints:
            self._save_checkpoint(
                self.current_epoch, progress.best_joint_loss, kind="final"
            )
        if training.run_final_evaluation:
            test_summary = self._final_evaluation()
        else:
            logger.info(
                "Final evaluation deferred to the workflow: %s",
                self._best_checkpoint_path(),
            )
            test_summary = {}
        self._finish_wandb(test_summary)
        self.cleanup_dataloaders()
        return self.get_training_results()

    def _final_evaluation(self) -> dict[str, float]:
        """Evaluate the selected best checkpoint on validation and test.

        Canonical artifacts come from ``best_model.pt``, not from the live
        weights of the last epoch. Returns the W&B test summary.
        """
        assert self.val_loader is not None and self.test_loader is not None
        assert self.experiment_dir is not None
        best_path = self._load_best_model_for_final_evaluation()
        val_loss, val_metrics, _ = self._evaluate_split(
            self.val_loader,
            split_name="Val",
            write_granular=True,
            checkpoint_path=best_path,
        )
        self._log_epoch("Val", val_loss, val_metrics, self.current_epoch)
        self._write_aggregate_csvs("val", val_metrics)
        shutdown_iterator(self.val_loader)

        started = time.time()
        test_loss, test_metrics, _ = self.test_epoch(checkpoint_path=best_path)
        self._write_aggregate_csvs("test", test_metrics)
        # Run-level latent indicators exist only here, not in the CSVs.
        self.metric_artifacts["test_summary"] = write_evaluation_summary(
            self.experiment_dir / "test_summary.json",
            checkpoint=best_path,
            split="test",
            eval_loss=test_loss,
            metrics=test_metrics,
        )
        shutdown_iterator(self.test_loader)
        hosp_mae = test_metrics.get("mae_hosp_log1p_per_100k")
        ww_mae = test_metrics.get("mae_ww_log1p_per_100k")
        status = [
            f"Test loss: {test_loss:.4g}",
            f"Joint Obs Loss: {test_metrics['mae']:.4g}",
        ]
        if hosp_mae is not None:
            status.append(f"Hosp MAE: {hosp_mae:.4g}")
        if ww_mae is not None:
            status.append(f"WW MAE: {ww_mae:.4g}")
        status.append(f"Time: {time.time() - started:.2f}s")
        logger.info("TESTING COMPLETED: %s", " | ".join(status))
        if self.config.training.plot_forecasts:
            try:
                self._generate_forecast_plots(self.test_loader, split="test")
            except Exception as exc:
                logger.warning("[plot] Test forecast plotting failed: %s", exc)

        summary = {"loss_test": test_loss, "mae_test": test_metrics["mae"]}
        if hosp_mae is not None:
            summary["mae_hosp_test"] = hosp_mae
        if ww_mae is not None:
            summary["mae_ww_test"] = ww_mae
        return summary

    def _finish_wandb(self, summary: dict[str, float]) -> None:
        if self.wandb_run is None:
            return
        results = self.progress.results()
        for key in (
            "best_val_loss",
            "best_val_selection_score",
            "best_val_selection_metric",
            "best_val_joint_loss",
        ):
            summary[key] = results[key]
        for key, value in summary.items():
            self.wandb_run.summary[key] = value
        self.wandb_run.finish()

    def _detect_curriculum_transition(self) -> bool:
        """Whether this epoch starts a new curriculum phase."""
        if self.curriculum_sampler is None or not hasattr(
            self.curriculum_sampler, "config"
        ):
            return False
        current = next(
            (
                index
                for index, phase in enumerate(self.curriculum_sampler.config.schedule)
                if phase.start_epoch <= self.current_epoch < phase.end_epoch
            ),
            None,
        )
        if current is None:
            return False
        transition = (
            self._last_curriculum_phase_idx is not None
            and current != self._last_curriculum_phase_idx
        )
        self._last_curriculum_phase_idx = current
        return transition

    def _apply_residual_schedule_for_epoch(self, epoch: int) -> None:
        """Apply the observation-residual budget of ``epoch`` before its batches.

        A disabled schedule restores the unrestricted residual path.
        """
        schedule = self.config.training.residual_schedule
        phase_index, phase = resolve_residual_schedule_phase(schedule, epoch)
        fraction = None if phase is None else float(phase.max_log_location_fraction)
        self._uncompiled_model.set_observation_residual_max_log_location_fraction(
            fraction
        )
        self._active_residual_schedule_state = {
            "enabled": phase is not None,
            "phase_index": phase_index,
            "phase_start_epoch": None if phase is None else phase.start_epoch,
            "phase_end_epoch": None if phase is None else phase.end_epoch,
            "effective_max_log_location_fraction": fraction,
        }
        if phase is not None:
            epochs = f"{phase.start_epoch}-{phase.end_epoch - 1}"
            if phase_index == len(schedule.schedule) - 1:
                epochs += " and onward"
            logger.info(
                "Residual schedule phase %s (epochs %s): residual log-location "
                "budget %.2f of mechanistic log location",
                phase_index,
                epochs,
                fraction,
            )

    # Steps

    def _autocast(self) -> AbstractContextManager[Any]:
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.precision_policy.autocast_dtype,
            enabled=self.precision_policy.autocast_enabled,
        )

    def _forward(
        self, batch: EpiBatch, *, mask_inputs: bool = True
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Model outputs and targets of a batch; call it under ``_autocast``.

        ``mask_inputs`` applies the criterion's input masks. The GradNorm
        sidecar measures the unmasked forward.
        """
        masks = (
            {
                "mask_cases": self.criterion.mask_input_cases,
                "mask_ww": self.criterion.mask_input_ww,
                "mask_hosp": self.criterion.mask_input_hosp,
                "mask_deaths": self.criterion.mask_input_deaths,
            }
            if mask_inputs
            else {}
        )
        return self.model.forward_batch(
            batch_data=batch, region_embeddings=self.region_embeddings, **masks
        )

    def _forward_components(
        self, batch: EpiBatch, *, mask_inputs: bool = True
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, torch.Tensor]]:
        with self._autocast():
            outputs, targets = self._forward(batch, mask_inputs=mask_inputs)
            components = self.criterion.compute_components_train(
                outputs, targets, batch
            )
        return outputs, targets, components

    def _training_step_impl(self, batch_data: EpiBatch) -> torch.Tensor:
        """Forward and backward only, so that ``torch.compile`` can compile it.

        No CPU syncs, logging, I/O or optimizer calls happen here.
        """
        with self._autocast():
            outputs, targets = self._forward(batch_data)
            loss = self.criterion(outputs, targets, batch_data)
        loss.backward()
        return loss.detach()

    def _training_step_impl_adaptive(
        self, batch_data: EpiBatch, obs_weights: torch.Tensor
    ) -> torch.Tensor:
        """The training step with the GradNorm observation weights."""
        with self._autocast():
            outputs, targets = self._forward(batch_data)
            components = self.criterion.compute_components_train(
                outputs, targets, batch_data
            )
            active = components["obs_active_mask"].to(
                device=obs_weights.device, dtype=torch.bool
            )
            active_weights = torch.where(
                active,
                obs_weights.to(torch.float32),
                torch.zeros_like(obs_weights, dtype=torch.float32),
            )
            normalized = torch.where(
                active,
                active_weights
                * (
                    self.criterion.obs_weight_sum / active_weights.sum().clamp_min(1e-8)
                ),
                torch.zeros_like(active_weights),
            )
            loss = self.criterion.compose_total_loss(
                components=components,
                obs_active_mask=active,
                obs_weights=normalized.detach(),
            )["total"]
        loss.backward()
        return loss.detach()

    def _run_training_step(self, batch: EpiBatch) -> torch.Tensor:
        args: tuple[Any, ...] = (
            (batch,) if self.gradnorm is None else (batch, self.gradnorm.weights)
        )
        if self._compiled_training_step is None:
            step = (
                self._training_step_impl
                if self.gradnorm is None
                else self._training_step_impl_adaptive
            )
            return step(*args)
        ensure_mobility_adj_dense_ready(
            batch,
            required=bool(self.config.model.type.mobility),
            context="compiled adaptive training"
            if self.gradnorm is not None
            else "compiled training",
        )
        return self._compiled_training_step(*args)

    def _pathway_gradient_sidecar(
        self, batch: EpiBatch, *, actual_update_global_norm_preclip: torch.Tensor
    ) -> dict[str, torch.Tensor | float]:
        """Observation-loss gradients through the mechanistic and residual paths."""
        training = self.config.training
        if not should_probe_pathway_gradients(
            self.global_step, training.pathway_gradient_frequency
        ):
            return {}
        started = time.time()
        outputs, targets, components = self._forward_components(batch)
        metrics: dict[str, torch.Tensor | float] = {
            "pathgrad_sidecar_ran": torch.ones((), device=self.device),
        }
        for head in OBSERVATION_HEADS:
            metrics.update(
                compute_pathway_gradient_metrics(
                    head_name=head,
                    loss=components[head],
                    mechanistic_source=outputs[f"observation_source_{head}"],
                    residual_input=outputs[f"residual_input_{head}"],
                    retain_graph=True,
                )
            )
        metrics.update(
            compute_latent_variation_metrics(model_outputs=outputs, targets=targets)
        )
        metrics.update(
            compute_latent_parameter_gradient_metrics(
                components=components,
                selected_parameters=self._grad_norm_groups["sird"],
                all_parameters=[p for p in self.model.parameters() if p.requires_grad],
                latent_total_weight=self.criterion.latent_total_weight,
                clip_value=training.gradient_clip_value,
                actual_update_global_norm_preclip=actual_update_global_norm_preclip,
            )
        )
        metrics["pathgrad_sidecar_time_s"] = time.time() - started
        return metrics

    def _sird_step_metrics(self, batch: EpiBatch) -> tuple[str, dict[str, float]]:
        """SIRHD supervision detail for a logged step, when the batch has targets."""
        if self.criterion.latent_total_weight <= 0 or all(
            getattr(batch, key, None) is None
            for key in (
                "S_target",
                "I_target",
                "H_target",
                "R_target",
                "death_flow_target",
            )
        ):
            return "", {}
        with torch.no_grad():
            _, _, components = self._forward_components(batch)
        raw = float(components["sird_supervision"])
        weighted = float(components["sird_supervision_weighted"])
        metrics = {
            build_loss_key(split="train", component="sird_supervision"): raw,
            build_loss_key(
                split="train", component="sird_supervision", weighted=True
            ): weighted,
        }
        for task in ("s", "i", "h", "r", "death_flow"):
            component = f"latent_{task}"
            metrics[f"loss_train_{component}_raw"] = float(
                components[f"{component}_raw"]
            )
            metrics[f"loss_train_{component}_scaled"] = float(components[component])
            metrics[f"loss_train_{component}_total_weighted"] = float(
                self.criterion.latent_total_weight * components[f"{component}_weighted"]
            )
        return f" | SIRHD: {raw:.4g} (w={weighted:.4g})", metrics

    def _start_curriculum_epoch(self) -> None:
        """Set the epoch's curriculum, with a learning-rate warmup on a new phase.

        The halved learning rate after a phase transition limits gradient
        bursts from a sudden change of sparsity or synthetic ratio.
        """
        if self.curriculum_sampler is None:
            return
        self.curriculum_sampler.set_curriculum(self.current_epoch)
        if not self._detect_curriculum_transition():
            return
        # The current, possibly decayed, rate is the one to restore.
        current_lr = self.optimizer.param_groups[0]["lr"]
        self._lr_warmup_target_lr = current_lr
        for group in self.optimizer.param_groups:
            group["lr"] *= 0.5
        self._lr_warmup_remaining = CURRICULUM_LR_WARMUP_STEPS
        logger.info(
            "Curriculum phase transition - LR warmup: %.2e -> %.2e "
            "(will restore to %.2e)",
            current_lr,
            current_lr * 0.5,
            current_lr,
        )

    def _end_lr_warmup_step(self) -> None:
        if self._lr_warmup_remaining <= 0:
            return
        self._lr_warmup_remaining -= 1
        if self._lr_warmup_remaining == 0:
            for group in self.optimizer.param_groups:
                group["lr"] = self._lr_warmup_target_lr
            logger.info(
                "LR warmup complete - restored to %.2e", self._lr_warmup_target_lr
            )

    def _clip_gradients(self) -> tuple[torch.Tensor, dict[str, float]]:
        """Clip gradients; on logged steps also return the norm of each component."""
        training = self.config.training
        if not should_log_gradnorm_components(
            self.global_step, training.grad_norm_log_frequency
        ):
            return (
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=training.gradient_clip_value,
                    foreach=True,
                ),
                {},
            )
        grad_norm, components = compute_gradient_norms_and_clip(
            grad_norm_groups=self._grad_norm_groups,
            model=self.model,
            device=self.device,
            step=self.global_step,
            frequency=training.grad_norm_log_frequency,
            clip_value=training.gradient_clip_value,
        )
        logger.debug(format_component_gradnorm_status(self.global_step, components))
        return grad_norm, components

    def _handle_nonfinite_step(
        self,
        what: Literal["loss", "gradient norm"],
        *,
        loss: torch.Tensor,
        batch_idx: int,
        log_data: dict[str, Any],
        grad_norm: torch.Tensor,
    ) -> bool:
        """Record a non-finite step and return whether training must halt."""
        if self.training_dynamics_writer is not None:
            values = {**log_data, "loss_train_step": loss.detach()}
            values["train_step/sps"] = None
            add_curriculum_metrics(
                log_data=values,
                curriculum_sampler=self.curriculum_sampler,
                key_suffix="step",
                include_synth_ratio=False,
            )
            self.training_dynamics_writer.append(
                step=self.global_step,
                epoch=self.current_epoch,
                values=step_dynamics_values(
                    values,
                    grad_norm=float(grad_norm.detach().cpu()),
                    clip_threshold=float(self.config.training.gradient_clip_value),
                ),
            )
        self.nan_loss_counter += 1
        logger.warning(
            "Non-finite training %s at epoch=%d, step=%d, batch=%d (counter=%d).",
            what,
            self.current_epoch,
            self.global_step,
            batch_idx,
            self.nan_loss_counter,
        )
        if what == "gradient norm" and self.gradient_debugger.enabled:
            snapshot = self.gradient_debugger.capture_snapshot(
                self.model,
                loss=loss,
                step_info={
                    "step": self.global_step,
                    "epoch": self.current_epoch,
                    "batch_idx": batch_idx,
                },
            )
            self.gradient_debugger.log_summary(snapshot)
            self.gradient_debugger.save_report(snapshot)
        self.optimizer.zero_grad(set_to_none=True)
        patience = self.config.training.nan_loss_patience
        return patience is not None and 0 < patience <= self.nan_loss_counter

    def _train_epoch(self) -> float:
        """Train for one epoch and return the mean training loss."""
        training = self.config.training
        assert self.train_loader is not None
        self.model.train()
        # The residual budget is set once per epoch, before any batch. It is
        # independent of the data curriculum.
        self._apply_residual_schedule_for_epoch(self.current_epoch)
        self._start_curriculum_epoch()

        total_loss: torch.Tensor | float = 0.0
        counted_batches = 0
        batches = iter_device_ready_batches(
            self.train_loader,
            device=self.device,
            prefetch_factor=training.prefetch_factor,
            streams=self.device_streams,
        )
        profiler = None
        sps_samples = 0
        sps_seconds = 0.0
        fetch_started_at = time.time()
        self.optimizer.zero_grad(set_to_none=True)
        # The non-finite check runs at the progress log frequency, to limit
        # GPU-CPU syncs.
        nan_check_frequency = training.progress_log_frequency
        last_grad_norm = torch.tensor(0.0)
        try:
            for batch_idx, batch in enumerate(batches):
                # The profiler starts after the first batch is fetched: an
                # earlier start can deadlock the CUDA context with workers.
                if batch_idx == 0 and self._should_profile_epoch():
                    profiler = self._setup_profiler()
                    profiler.__enter__()
                    logger.info("==== PROFILING ACTIVE ====")
                if (
                    training.max_batches is not None
                    and batch_idx >= training.max_batches
                ):
                    break
                data_time_s = time.time() - fetch_started_at
                batch_started_at = time.time()

                diagnostics_capture = None
                if should_capture_model_diagnostics(
                    self.global_step, training.model_diagnostics_frequency
                ):
                    with capture_model_diagnostics(
                        self.model,
                        include_mobility=training.model_diagnostics_include_mobility,
                    ) as diagnostics_capture:
                        loss = self._run_training_step(batch)
                else:
                    loss = self._run_training_step(batch)
                model_step_time_s = time.time() - batch_started_at

                snapshot_log_data: dict[str, float | int] = {}
                frequency = training.gradient_snapshot_frequency
                if frequency > 0 and should_log_step(self.global_step, 1, frequency):
                    snapshot_log_data = self.gradient_debugger.capture_periodic_snapshot(
                        self.model,
                        loss=loss,
                        step_info={
                            "step": self.global_step,
                            "epoch": self.current_epoch,
                            "batch_idx": batch_idx,
                        },
                        observation_supervision=self.criterion.compute_observation_supervision(
                            EpiForecaster.batch_targets(batch),
                            device=self.device,
                            batch_data=batch,
                        ),
                    )
                diagnostics_log_data: dict[str, float] = (
                    diagnostics_capture.build_log_data(self.model)
                    if diagnostics_capture is not None
                    else {}
                )
                grad_norm, component_log_data = self._clip_gradients()
                pathway_log_data = self._pathway_gradient_sidecar(
                    batch, actual_update_global_norm_preclip=grad_norm
                )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                gradnorm_log_data: dict[str, torch.Tensor] = (
                    self.gradnorm.update(
                        self.global_step,
                        lambda: self._forward_components(batch, mask_inputs=False)[::2],
                        self.model,
                    )
                    if self.gradnorm is not None
                    else {}
                )
                telemetry = {
                    "component_gradnorm_log_data": component_log_data,
                    "gradnorm_step_log_data": gradnorm_log_data,
                    "gradient_snapshot_log_data": snapshot_log_data,
                    "model_diagnostics_log_data": diagnostics_log_data,
                }

                if self.global_step % nan_check_frequency == 0:
                    nonfinite = next(
                        (
                            what
                            for what, value in (
                                ("loss", loss),
                                ("gradient norm", grad_norm),
                            )
                            if not torch.isfinite(value.detach().cpu())
                        ),
                        None,
                    )
                    if nonfinite is not None:
                        if self._handle_nonfinite_step(
                            nonfinite,
                            loss=loss,
                            batch_idx=batch_idx,
                            grad_norm=grad_norm,
                            log_data=build_train_step_log_data(
                                lr=float(self.optimizer.param_groups[0]["lr"]),
                                grad_norm=grad_norm,
                                batch_time_s=time.time() - batch_started_at,
                                data_time_s=data_time_s,
                                model_step_time_s=model_step_time_s,
                                epoch=self.current_epoch,
                                **telemetry,
                            ),
                        ):
                            self.nan_loss_triggered = True
                            break
                        fetch_started_at = time.time()
                        self.global_step += 1
                        continue

                self.nan_loss_counter = 0
                last_grad_norm = grad_norm
                self._end_lr_warmup_step()
                if self.scheduler and training.scheduler_type == "cosine":
                    self.scheduler.step()
                total_loss += loss.detach()
                counted_batches += 1

                batch_time_s = time.time() - batch_started_at
                fetch_started_at = time.time()
                lr = self.optimizer.param_groups[0]["lr"]
                sps_samples += batch.b
                sps_seconds += batch_time_s
                samples_per_s = (
                    sps_samples / sps_seconds if sps_seconds > 0 else float("inf")
                )
                log_this_step = should_log_step(
                    self.global_step, 1, training.progress_log_frequency
                ) or bool(pathway_log_data)
                log_data = build_train_step_log_data(
                    lr=lr,
                    grad_norm=grad_norm,
                    batch_time_s=batch_time_s,
                    data_time_s=data_time_s,
                    model_step_time_s=model_step_time_s,
                    epoch=self.current_epoch,
                    **telemetry,
                )
                log_data.update(pathway_log_data)
                if log_this_step:
                    self._log_step(
                        batch,
                        loss=loss,
                        lr=lr,
                        grad_norm=grad_norm,
                        last_grad_norm=last_grad_norm,
                        samples_per_s=samples_per_s,
                        log_data=log_data,
                        gradnorm_log_data=gradnorm_log_data,
                    )
                    sps_samples = 0
                    sps_seconds = 0.0
                if self.wandb_run is not None:
                    payload = build_wandb_step_payload(
                        log_this_step=log_this_step,
                        log_data=log_data,
                        model_diagnostics_log_data=diagnostics_log_data,
                        histograms=build_gradient_histograms(
                            self.model,
                            step=self.global_step,
                            frequency=training.wandb_gradient_histogram_frequency,
                            patterns=training.wandb_gradient_histogram_patterns,
                            max_params=training.wandb_gradient_histogram_max_params,
                        ),
                    )
                    if payload is not None:
                        wandb.log(payload, step=self.global_step)
                self.global_step += 1

                if profiler is not None:
                    profiler.step()
                    limit = training.profiler.profile_batches
                    if limit is not None and batch_idx + 1 >= limit:
                        profiler.__exit__(None, None, None)
                        profiler = None
                        logger.info("==== PROFILING COMPLETE ====")
        finally:
            if profiler is not None:
                profiler.__exit__(None, None, None)
                logger.info("==== PROFILING COMPLETE ====")

        if self.block_pipeline is not None:
            # Close the epoch's block accounting and write the diagnostics of
            # the runs whose heavy state was built during it.
            self.block_pipeline.end_epoch()
            if self.experiment_dir is not None:
                self._write_mobility_diagnostics(self.experiment_dir)
        result = total_loss / max(1, counted_batches)
        return result.item() if isinstance(result, torch.Tensor) else float(result)

    def _should_profile_epoch(self) -> bool:
        profiler = self.config.training.profiler
        return profiler.enabled and (
            profiler.profile_epochs is None
            or (self.current_epoch + 1) in profiler.profile_epochs
        )

    def _log_step(
        self,
        batch: EpiBatch,
        *,
        loss: torch.Tensor,
        lr: float,
        grad_norm: torch.Tensor,
        last_grad_norm: torch.Tensor,
        samples_per_s: float,
        log_data: dict[str, Any],
        gradnorm_log_data: dict[str, torch.Tensor],
    ) -> None:
        """Log a step to the console and append its training-dynamics record."""
        loss = loss.detach()
        log_data["loss_train_step"] = loss
        loss_detail, sird_metrics = self._sird_step_metrics(batch)
        log_data.update(sird_metrics)
        logger.info(
            format_train_progress_status(
                epoch=self.current_epoch,
                step=self.global_step,
                loss_value=float(loss),
                lr=lr,
                grad_norm=last_grad_norm,
                samples_per_s=samples_per_s,
                loss_detail_suffix=loss_detail,
                gradnorm_status_suffix="",
            )
        )
        if self.gradnorm is not None:
            status = self.gradnorm.status_line(gradnorm_log_data)
            if status:
                logger.info("  %s", status)
        log_data["time_window_start"] = batch.window_start.float().mean()
        log_data["train_step/sps"] = float(samples_per_s)
        add_curriculum_metrics(
            log_data=log_data,
            curriculum_sampler=self.curriculum_sampler,
            key_suffix="step",
            include_synth_ratio=False,
        )
        if self.training_dynamics_writer is None:
            return
        values = step_dynamics_values(
            log_data,
            grad_norm=float(grad_norm.detach().cpu().item()),
            clip_threshold=float(self.config.training.gradient_clip_value),
        )
        residual = self._active_residual_schedule_state
        assert residual is not None
        values.update(
            {f"residual_schedule_{key}": value for key, value in residual.items()}
        )
        self.training_dynamics_writer.append(
            step=self.global_step, epoch=self.current_epoch, values=values
        )

    # Evaluation

    def _generate_forecast_plots(self, loader: DataLoader, split: str) -> None:
        """Plot forecasts of the best and worst regions by hospitalization MAE."""
        from evaluation.selection import select_nodes_by_loss
        from plotting.forecast_plots import generate_forecast_plots

        count = max(1, int(self.config.training.num_forecast_samples))
        node_mae = self._last_node_mae.get("hospitalizations", {})
        node_groups = {
            "Poorly-performing": select_nodes_by_loss(
                node_mae=node_mae,
                target_name="hospitalizations",
                strategy="worst",
                k=count,
            ).get("Worst", []),
            "Well-performing": select_nodes_by_loss(
                node_mae=node_mae,
                target_name="hospitalizations",
                strategy="best",
                k=count,
            ).get("Best", []),
        }
        if not any(node_groups.values()):
            logger.info("[plot] No nodes selected for %s forecast plotting", split)
            return
        assert self.experiment_dir is not None
        generate_forecast_plots(
            model=self.model,
            loader=loader,
            node_groups=node_groups,
            window="last",
            output_path=self.experiment_dir / f"{split}_forecasts_joint.png",
            log_dir=self.experiment_dir,
            wandb_prefix=f"forecasts_{split}",
        )

    def _best_checkpoint_path(self) -> Path:
        if self.checkpoints is None:
            raise RuntimeError(
                "Canonical final evaluation requires output.save_checkpoints=true "
                "so the selected best_model.pt is available."
            )
        return self.checkpoints.best_path()

    def _load_best_model_for_final_evaluation(self) -> Path:
        path = self._best_checkpoint_path()
        restored = read_checkpoint(path)
        check_checkpoint_contract(
            restored.payload, self.config, self.latent_scale_state, resume=False
        )
        # The best checkpoint may come from an earlier residual-schedule phase
        # than the last epoch; the budget buffer is not persistent, so it is
        # restored from the checkpoint's provenance.
        restore_residual_budget(self._uncompiled_model, restored)
        restore_weights(self._uncompiled_model, restored)
        logger.info("Loaded best checkpoint for final evaluation: %s", path)
        return path

    def _evaluate_split(
        self,
        loader: DataLoader,
        split_name: str,
        *,
        write_granular: bool | None = None,
        checkpoint_path: Path | None = None,
    ) -> tuple[float, dict[str, Any], dict[str, dict[int, float]]]:
        """Evaluate one split; returns the loss, the metrics and the node MAE."""
        output = self.config.output
        training = self.config.training
        split = split_name.lower()
        granular_path = None
        if output.write_granular_eval and write_granular is not False:
            assert self.experiment_dir is not None
            granular_path = self.experiment_dir / output.resolve_granular_eval_filename(
                split=split_name
            )
        eval_loss, eval_metrics, node_mae = evaluate_loader(
            model=self.model,
            loader=loader,
            criterion=self.criterion,
            horizon=self.config.model.forecast_horizon,
            device=self.device,
            region_embeddings=self.region_embeddings,
            split_name=split_name,
            max_batches=training.max_batches,
            granular_output_path=granular_path,
            granular_eval_format=output.granular_eval_format,
            latent_information=split == "test",
            region_sets=(
                load_manifest_region_sets(Path(training.crossval_manifest_path))
                if split == "test" and training.crossval_manifest_path
                else None
            ),
            relevant_source_mapping=(
                self.config.model.observation_heads.relevant_source_mapping()
            ),
            granular_metadata={
                "batch_size": loader.batch_size,
                "checkpoint_path": checkpoint_path,
                "config_path": self.experiment_dir / "config.yaml"
                if self.experiment_dir is not None
                else None,
                "forecast_horizon": int(self.config.model.forecast_horizon),
                "input_window_length": int(self.config.model.input_window_length),
                "max_batches": training.max_batches,
                "model_experiment_name": output.experiment_name,
                "overrides": [],
                "run_dir": self.experiment_dir,
                "split": split,
                "window_stride": int(self.config.data.window_stride),
            },
        )
        # Each evaluation pass leaves about 1 GiB of free segments that the
        # caching allocator does not reuse. This frees only this process's
        # unused cache (safe under MPS). expandable_segments would avoid it
        # but breaks cudagraph trees.
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._last_node_mae = node_mae
        return eval_loss, eval_metrics, node_mae

    def test_epoch(
        self, *, checkpoint_path: Path | None = None
    ) -> tuple[float, dict[str, Any], dict[str, dict[int, float]]]:
        """Evaluate the test split and log it."""
        assert self.test_loader is not None
        result = self._evaluate_split(
            self.test_loader,
            split_name="Test",
            write_granular=True,
            checkpoint_path=checkpoint_path,
        )
        self._log_epoch("Test", result[0], result[1], self.current_epoch)
        return result

    def _write_aggregate_csvs(self, split: str, metrics: dict[str, Any]) -> None:
        assert self.experiment_dir is not None
        artifacts = write_main_model_aggregate_csvs(
            run_dir=self.experiment_dir,
            split=split,
            eval_metrics=metrics,
            model_name="epiforecaster",
        )
        self.metric_artifacts.update(artifacts)
        for name, path in artifacts.items():
            logger.debug("Saved %s: %s", name, path)

    def _log_epoch(
        self, split_name: str, loss: float, metrics: dict[str, Any], epoch: int
    ) -> None:
        log_data, status_lines = build_epoch_logging_bundle(
            split_name=split_name,
            loss=loss,
            metrics=metrics,
            epoch=epoch,
            aggregation=self.config.training.horizon_metric_aggregation,
            curriculum_sampler=self.curriculum_sampler,
        )
        if self.wandb_run is not None:
            wandb.log(log_data, step=self.global_step)
        for line in status_lines:
            logger.info(line)

    # Checkpoints

    def _save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        val_selection_score: float | None = None,
        val_selection_metric: str | None = None,
        *,
        kind: CheckpointKind,
    ) -> None:
        assert self.checkpoints is not None
        progress = self.progress
        payload: dict[str, Any] = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self._uncompiled_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "val_selection_score": (
                progress.best_selection_score
                if val_selection_score is None
                else val_selection_score
            ),
            "val_selection_metric": val_selection_metric
            or progress.best_selection_metric,
            **progress.checkpoint_fields(),
            "rng_state": capture_rng_state(),
            "config": self._config_for_save(),
            "residual_schedule_state": self._active_residual_schedule_state,
            "precision_signature": create_precision_signature(self.precision_policy),
            "latent_scale_state": (
                None
                if self.latent_scale_state is None
                else self.latent_scale_state.to_dict()
            ),
            "latent_scale_state_hash": (
                None
                if self.latent_scale_state is None
                else self.latent_scale_state.state_hash
            ),
        }
        if self.scheduler:
            payload["scheduler_state_dict"] = self.scheduler.state_dict()
        if self.gradnorm is not None:
            payload.update(self.gradnorm.checkpoint_fields())
        self.checkpoints.save(payload, kind=kind)

    # Lifecycle

    def cleanup_dataloaders(self) -> None:
        """End loader workers, so no process is orphaned on a Slurm node.

        Each loader's iterator shuts down first, so workers close their Zarr
        handles; workers that remain are terminated. The loaders are then
        dropped.
        """
        for name in ("train", "val", "test"):
            loader = getattr(self, f"{name}_loader", None)
            if loader is None:
                continue
            try:
                close_loader(name, loader)
                setattr(self, f"{name}_loader", None)
            except Exception as error:
                logger.warning("Error cleaning up %s loader: %s", name, error)
        if getattr(self, "block_pipeline", None) is not None:
            self.block_pipeline.shutdown()

    def get_training_results(self) -> dict[str, Any]:
        """The summary of the training that ``run()`` returns."""
        return {
            **self.progress.results(),
            "total_epochs": self.current_epoch,
            "metric_artifacts": dict(self.metric_artifacts),
            "model_info": {
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in self.model.parameters() if p.requires_grad
                ),
            },
        }
