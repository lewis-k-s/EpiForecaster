# Training and evaluation architecture

Status: walk 1, after the trainer split (`refactor/trainer-split`). Update this
file after each refactor of `training/`, `evaluation/` or `models/`.

Vocabulary: domain terms come from `GLOSSARY.md`. Design terms (module,
interface, depth, seam, adapter, leverage, locality, deletion test) come from
the codebase-design skill.

## How a training flows

1. A caller (`cli.py train epiforecaster`, `scripts/hpo/hpsearch_worker.py`,
   `scripts/hpo/ablation_worker.py`) makes
   `EpiForecasterTrainer(config, trial=, model_id=)` and calls `run()`.
2. Setup (`__init__`):
   - `run_setup.stage_datasets` and `data.dataset_factory.build_datasets`;
   - `run_setup.fit_latent_scales`;
   - `checkpoint_restore.build_model`;
   - `dataloader_factory.build_dataloaders` and `prestart_workers`, then
     the device;
   - compile, the optimizer, the scheduler, the criterion and
     `GradNormWeighting`;
   - the run directory (`run_artifacts`), then resume, which restores
     `TrainingProgress` and the checkpoint state.
3. Epoch loop (`_run_training`):
   - `_train_epoch`;
   - validation through `evaluation.eval_loop.evaluate_loader`;
   - `TrainingProgress.observe_validation`, `record_epoch` and
     `observe_crps`;
   - checkpoints through `CheckpointStore`.
4. The final evaluation loads `best_model.pt`, after
   `check_checkpoint_contract`, and evaluates validation and test.
5. Step (`_train_epoch`):
   - forward and backward (compiled or eager, fixed or GradNorm weights);
   - the periodic gradient snapshot (`GradientDebugger.capture_periodic_snapshot`);
   - clipping, the pathway probe, the optimizer step and the GradNorm update;
   - the non-finite guard;
   - the logs and the dynamics record (`step_dynamics_values`).

## Seams

| Seam | From | To |
|---|---|---|
| `EpiForecasterTrainer(...).run()` and the result keys | CLI, HPO worker, ablation worker | trainer |
| checkpoint payload | trainer | `checkpoint_restore`, `run_support evaluate-best`, a resume |
| `training_dynamics.jsonl` and manifest | trainer | `analyze_training_dynamics`, workflow evidence |
| `evaluate_loader(...)` | trainer, `eval_checkpoint`, CLI | `TargetScorer`, granular export |

## Deep modules

- `training/progress.py`, `TrainingProgress`: selection, early stopping, the
  auxiliary CRPS best, history, the checkpoint fields and resume. It is pure.
- `training/checkpoints.py`: checkpoint file names, the selected best path,
  `check_checkpoint_contract` (one rule for resume and for final evaluation)
  and the RNG state.
- `training/gradnorm.py`, `GradNormWeighting`: the controller, its optimizer,
  the weights the step reads, the sidecar update, the status line and its
  checkpoint state.
- `models/checkpoint_restore.py`: model construction and weight restore
  (PR #8).
- `evaluation/eval_loop.py` with `TargetScorer`: evaluation of one loader
  (PR #7).

Modules that only moved code (they fail the deletion test, but are pure and
tested without a trainer):

- `training/schedulers.py`: `TransitionWarmup`, `curriculum_phase_index` and
  `residual_schedule_state`, the per-epoch schedules beside the learning-rate
  schedulers;
- `training/run_setup.py`: staging, device, model ID, compile options, latent
  scale fit and the startup report;
- `training/run_artifacts.py`: the setup files of the run directory.

Proof of the split: a golden trace of three small CPU trainings (fixed
weighting, GradNorm, resume) gave identical records before and after the split,
and again on master `8671dbf` merged with commit `1a4c94c`. The trace test and
its files were then removed; check out `1a4c94c` to run it again.

## Deepening candidates (walk 1)

| # | Candidate | Strength | Est. net lines | Risk |
|---|---|---|---|---|
| 1 | ~~Trainer split~~: done, the trainer has 1,685 lines (was 3,489), −534 production lines, golden identical | Done | −534 | none |
| 2 | One evaluation entry point from config: `evaluate_split(config, model, loader, *, split, checkpoint, out_dir)` and `build_criterion(config, latent_scales)`. The trainer, `eval_checkpoint`, the CLI, `epiforecaster_eval` and `baseline_eval` each build the granular metadata, the region sets and the criterion in their own code | Strong | −80 | low |
| 3 | `models/observation_heads.py`: delete the unused loss classes (lines 1721-1996, only re-exported) | Strong | −275 | none |
| 4 | `observation_heads.py`: one kernel module for `DelayKernel` and `SheddingConvolution`, and one shared head core for the clinical and wastewater heads | Strong | −380 | medium (checkpoint keys) |
| 5 | `scripts/hpo/ablation_worker.py`: one `trial_config(campaign, cell, ...)`; today the identity hash and the trained config are built in two ways. `_deep_merge` is defined twice, and the second definition shadows the first | Strong (correctness) | −60 | medium (reuse receipts) |
| 6 | `evaluation/baseline_eval.py`: dead helpers, a pass-through, duplicated history extraction | Strong | −300 | low |
| 7 | `ablation_worker.py`: a campaign module (`load_campaign` and the trial queue); removes the import of the trainer and optuna into `evaluation/ablation_probabilistic_analysis.py` | Worth exploring | ~0 | low |
| 8 | `models/configs.py`: one config codec (`load`, `apply_overrides`, `from_dict`); `apply_overrides` drops `env` | Worth exploring | −100 | medium |
| 9 | `data/epi_dataset.py`: a run graph context with one object for the 15 attributes that readers use | Worth exploring | −80 | medium |

Constants with more than one source: the Gamma bounds (`configs.py` and
`observation_heads.py`), the latent tasks, and the static adjacency sources
(`epi_dataset.py` and `utils/training_utils.py`).

Done (`refactor/target-table`): one table of target facts,
`utils/targets.py` (`ObservationTarget`, `TARGETS`, `EVALUATION_TARGETS`).
It defines each target once: names, reporting cadence, nowcast, whether
it can be anchored, and permitted latent sources. The default latent sources
stay in `ObservationHeadConfig`. The collate function, `batch_targets`, the joint loss, the
config validation, the scorer and exports, GradNorm and the log keys iterate
over it; this removes the relevant-source sets of `configs.py` and
`eval_loop.py`. Net production lines: −138. Golden identical. Evaluation
outputs keep their own target order (`EVALUATION_TARGETS`). Follow-up: the
per-target fields of `ObservationHeadConfig` and `JointLossConfig` keep
their YAML names.

## Walk 1 notes (after the trainer split)

- The trainer's remaining width is `__init__` (setup order matters: CPU until
  workers fork, then the device) and `_train_epoch`. Their order is behaviour,
  so they stay in one place.
- Known defect, not changed here: the optimizer steps before the non-finite
  guard runs, so a non-finite gradient is already applied when the guard
  skips the step. The guard runs only every `progress_log_frequency` steps.
- A dynamics row of a non-finite step that the guard does not check records a
  clip factor of NaN. Before the split it recorded 1.0 or 0.0.
- No test builds the trainer with `__new__`. The curriculum learning-rate
  warmup (`TransitionWarmup`) and the residual schedule state
  (`residual_schedule_state`) are now functions in `training/schedulers.py`
  with their own tests. A small real training with a forced non-finite loss
  tests the non-finite halt. No test covers the global step in block-build
  records.
