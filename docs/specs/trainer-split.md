# Spec: break apart the EpiForecaster trainer

Status: in progress. Branch `refactor/trainer-split`, base
`refactor/checkpoint-restore` (PR #8), the last branch that changes
`training/`. Architecture notes: `docs/architecture/training.md`.

## Process: reverse grill

Claude writes the design questions and its own answers before it implements.
The user reads the answers during PR review and marks each one **agree** or
**disagree**. A disagreement opens a talk and, if needed, a follow-up commit.

## Problem

`training/epiforecaster_trainer.py` has 3,489 lines. One class,
`EpiForecasterTrainer`, holds 66 methods:

- `__init__` has 510 lines, `_run_training` 335 and `_train_epoch` 500.
- The trainer's interface is small and good:
  `EpiForecasterTrainer(config, trial=None, model_id=None).run()`, plus the
  attributes `model_id`, `config` and `experiment_dir`. The CLI, the HPO
  worker and the ablation worker use only these, plus the keys of the
  `run()` result.
- Inside, the class has no seams. Twenty-one tests make the trainer with
  `__new__`, set a dozen attributes by hand and call private methods.
  These tests test behind the interface, so they break on every internal
  change.
- The `getattr(self, "x", default)` fallbacks in the class exist only so
  that these half-built objects work.

Concepts that are mixed in the one class:

1. **Training progress.** The best selection score, the patience, the
   auxiliary CRPS best and the history. Their bookkeeping per epoch, their
   checkpoint fields and how a resume restores them.
2. **Checkpoint files and their contract.** Which file name each kind of
   checkpoint gets, the selected best checkpoint, and the checks that a
   checkpoint fits the current config (selection, latent scales, residual
   schedule). Also the capture and restore of the RNG state.
3. **GradNorm weighting.** The controller, its optimizer, the cached weights,
   the last active mask, the sidecar update, the status line and the state
   dicts. These are five attributes and three methods today.
4. **Step telemetry.** Gradient snapshot coverage, W&B gradient histograms
   and the training-dynamics record. The record is built twice, once for a
   normal step and once for a non-finite step.
5. **Run setup.** Dataset staging to NVMe and the original paths, device
   choice, the model ID, the compile options (built twice) and the startup
   report (140 lines of log lines).
6. **Run artifacts.** The config, the mobility diagnostics, the latent-scale
   receipt and the latent gradient probe. Two of these repeat the same
   "write once, or verify it is the same" code.
7. **Loader lifecycle.** Prestart, iterator shutdown and worker cleanup.
8. **The loop itself.** Epochs, steps, the final evaluation. This stays in
   the trainer.

The model forward under autocast is also repeated four times: in the
training step, the GradNorm sidecar, the pathway sidecar and the SIRHD step
metrics.

## Goal

The trainer keeps its interface and becomes the loop that connects deep
modules. Each concept above moves behind a small interface that its tests
use directly. The golden trace proves that behaviour does not change.

## Grill questions and Claude's answers

1. **Q: Does the trainer's interface change?**
   A: No. The CLI, `hpsearch_worker` and `ablation_worker` keep `EpiForecasterTrainer(config, trial=,
   pruning_start_epoch=, model_id=)`, `.run()`, `.model_id`, `.config`,
   `.experiment_dir` and the keys of the `run()` result. `test_epoch()` and
   `cleanup_dataloaders()` stay public.

2. **Q: How do we prove that nothing changed?**
   A: A golden trace (`tests/test_trainer_golden.py`) that was made on the
   base commit before any change. It covers three small CPU trainings of the
   tiny synthetic dataset with mobility:
   - fixed weighting, with the residual schedule, snapshots, the pathway
     probe, model diagnostics, the auxiliary CRPS checkpoint and the final
     evaluation;
   - GradNorm;
   - a resume from an epoch checkpoint.

   It records every training-dynamics row, every checkpoint (keys, scalars,
   a hash of the weights, and the optimizer, scheduler and RNG state), the
   evaluation outputs and the `run()` result. Only times are removed. The
   trace is stable over repeated runs. It does not cover curriculum
   training, latent supervision or a non-finite step: the unit tests cover
   those.

3. **Q: What is the training-progress module, and why is it a module?**
   A: `training/progress.py`, `TrainingProgress`, is a dataclass with the
   best selection score and metric, the best joint loss, the best series
   metrics, the best CRPS, the patience count and the history. Its methods:
   - `observe_validation(...) -> EpochVerdict`, which returns whether the
     epoch improved and whether to stop;
   - `observe_crps(...)`, which returns the new best CRPS or `None`;
   - `record_epoch(...)`;
   - `check_resumed_metric(...)`;
   - `checkpoint_fields()` and `from_checkpoint(...)`;
   - `results()` and `dynamics_summary()`.

   It is pure: no torch, no files. Today the tests stub six trainer
   methods to reach this logic. After the change they call it directly.
   It passes the deletion test: without it, the bookkeeping goes back into
   the epoch loop and into resume.

4. **Q: Is `best_val_loss` kept?**
   A: Yes, as a name in the checkpoint and in the `run()` result, because
   old checkpoints and callers read it. In the module it is not a field: it
   is always the best selection score, so the module writes it from that
   field. A resume of an old checkpoint still falls back to `best_val_loss`.

5. **Q: Where do the checkpoint contract checks go?**
   A: `training/checkpoints.py`. One function,
   `check_checkpoint_contract(checkpoint, config, latent_scale_state, *,
   resume)`, runs the latent-scale and residual-schedule checks, and on a
   resume also the selection contract. This is the same rule as today:
   resume runs all three, and the load for the final evaluation runs two.
   The module also holds `CheckpointStore` (file names, save, and the
   selected best path with its errors) and the RNG capture and restore. The
   trainer still builds the checkpoint payload, because the payload reads
   the model, the optimizer and the scheduler.

6. **Q: Does GradNorm get its own module?**
   A: Yes. `GradNormWeighting` goes into `training/gradnorm.py`, next to
   `GradNormController`. It owns:
   - the controller, its optimizer, the cached weights, the last active mask
     and the probe name;
   - `update(step, forward, model)`, where `forward` is a callable that the
     module calls only on an update step, so the extra forward runs only
     then;
   - `status_line(log_data)`, `checkpoint_fields()` and `restore(checkpoint)`.

   The trainer holds `self.gradnorm: GradNormWeighting | None`. The cached
   weights for fixed weighting are not used, so they go away.

7. **Q: The four forward-under-autocast copies are not all the same. Is
   that a problem?**
   A: The GradNorm sidecar does not pass the input masks; the other three
   do. One trainer method, `_forward_components(batch, *, mask_inputs=True)`,
   keeps this as an explicit keyword. The golden trace with GradNorm checks
   it.

8. **Q: Where does step telemetry go?**
   A:
   - Snapshot coverage counting goes into `GradientDebugger`, which already
     owns the snapshots.
   - The per-head supervision summary becomes a function next to it that
     takes the criterion.
   - The W&B histogram payload becomes a pure function in
     `utils/train_logging.py`.
   - One function, `step_dynamics_values(...)` in `training_dynamics.py`,
     builds the dynamics record for both the normal and the non-finite path,
     so the clip factor and the key normalization exist one time.
   - The two non-finite branches (loss, gradient norm) in `_train_epoch`
     become one helper.

9. **Q: Does the startup report move? It only moves lines.**
   A: Yes, into `training/run_setup.py` as `startup_report(...) -> list[str]`,
   together with:
   - `stage_datasets(config) -> dict[str, str | None]`, the original paths that
     were replaced (always a dict, so the `hasattr` checks go away);
   - `select_device`, `resolve_device_hint`, `resolve_model_id`;
   - `compile_options(training)`, which removes one of two copies; each
     call site sets `fullgraph`, because the model and the step differ.

   The report fails the deletion test on its own. It moves because
   `__init__` must read as setup steps, and a pure function can be tested
   without a trainer. The spec records this as a move, not a deepening.

10. **Q: Where do the run artifacts go?**
    A: `training/run_artifacts.py`. It has four functions:
    `write_run_config`, `write_mobility_diagnostics`,
    `write_latent_scale_receipt` and `write_latent_gradient_probe`. They
    share one private `_write_once_json(path, payload, what)`. Each takes a
    run directory and plain data, so a test needs no trainer.

11. **Q: Where does the loader lifecycle go?**
    A: `training/dataloader_factory.py`, next to `DataLoaderBundle`. Its
    functions: `prestart_workers(loaders, guard)`, `shutdown_iterator(loader)`
    and `close_loader(name, loader)`. The trainer keeps
    `cleanup_dataloaders()` as the public call that `run()` and `__del__`
    use.

12. **Q: Does the evaluation front door (one `evaluate_split` from config,
    one `build_criterion`) belong to this change?**
    A: No. It changes `eval_loop`, the CLI, `baseline_eval` and the
    evaluation scripts. It is the next candidate in the architecture doc.
    This change keeps `_evaluate_split` in the trainer.

13. **Q: What happens to the tests that use `__new__`?**
    A: Each test moves to the module that now owns its behaviour and uses
    that module's interface. A test that checks the order of statements in
    the epoch loop with `inspect.getsource` is replaced by a behavioural
    check through `TrainingProgress`, or by the golden trace. No test may
    build a trainer with `__new__` after this change.

14. **Q: Is dead code removed?**
    A: Yes: the commented-out `_log_model_graph`, `_model_graph_logged`,
    `_prev_val_loss` and `_num_batches`, and the `getattr` fallbacks that
    exist only for `__new__` tests. Two `getattr` calls stay in
    `cleanup_dataloaders`, because `__del__` can run after a partial
    `__init__`.

15. **Q: Is there a new domain term?**
    A: Yes. **Resume**: continuing a training from one of its own
    checkpoints, with its optimizer, scheduler, training progress and RNG
    state. It differs from an **init checkpoint**, which gives only weights.
    **Training progress** is an implementation name, not a domain term.

## Implementation notes

- The golden trace passed with no change to the golden files, on the
  first run after the split.
- After the PR opened, the golden files moved from indented JSON (31k lines)
  to one line per record (`tests/golden/trainer/*.tsv`, 5.5k lines). The
  repeated checkpoint config and optimizer states are digests of the same
  normalized content. The JSON files generated on the base, put through the
  new encoding, equal the new files record for record.
- `utils/gradnorm_logging.py` is deleted. Only the trainer used it, and its
  helpers are now methods of `GradNormWeighting` (deletion test: the four
  thin helpers concentrate into one class).
- `get_wandb_step_payload` took two parameters only to delete them. It is
  replaced by `build_wandb_step_payload`, which also merges the gradient
  histograms (`build_gradient_histograms`).
- `_build_targets_dict` duplicated `EpiForecaster.batch_targets`; the
  trainer uses the model's static method.
- The early-stopping rule (`progress.early_stopping_patience`) and the latent
  scale fit (`run_setup.fit_latent_scales`) became functions, so their tests
  need no trainer.
- `close_loader(name, loader)` takes one loader; the trainer loops over its
  three loaders, because it must also drop each reference.
- Review follow-up for Q13: the curriculum learning-rate warmup and the
  residual schedule state moved into `training/schedulers.py`
  (`TransitionWarmup`, `residual_schedule_state`), so that tests reach them
  without a trainer. A small real training with a forced non-finite loss
  tests the non-finite halt. The global step in block-build records has no
  test.
- Review follow-up for standards: `startup_report` reads the head config by
  attribute, not by `getattr`; `GradNormWeighting` takes `JointLossConfig`;
  the run-directory checks raise `RuntimeError` as before, not `assert`.
- Kept: the legacy `best_val_loss` and `val_mae` reading on resume and the
  `best_val_loss` checkpoint key. Old checkpoints and the callers read them;
  a cutover of the checkpoint format is its own change.
- `scripts/analysis/analyze_dataloader.py` uses
  `EpiForecasterTrainer._collate_fn`, which did not exist before this change
  either. That script was already broken; this change does not fix it.
- One intended change: a dynamics row for a non-finite step that the guard
  does not check (between guard steps) records a clip factor of NaN. Before,
  it recorded `min(1, threshold / norm)`, which gives 1.0 for NaN and 0.0
  for infinity. The golden trace has no such step.
- Found, not changed: the optimizer steps before the non-finite guard runs,
  so the guard cannot keep a non-finite gradient out of the optimizer state,
  although its log says "skipping optimizer step". The fix changes training
  behaviour, so it belongs in its own change.
- Result: the trainer has 1,685 lines (was 3,489). Production lines go down
  by 534 net. The 1,600-line target is not met: `__init__` (240 lines) and
  `_train_epoch` (215) stay, because their order is behaviour. Candidate 2
  in the architecture doc (one evaluation entry point) removes most of
  `_evaluate_split`.

## Acceptance

- The golden trace passes for all three cases, with no change to the
  golden files.
- `uv run ruff check .` and `uv run pytest tests/ -m "not integration"`
  pass. The training integration tests pass.
- No test builds `EpiForecasterTrainer` with `__new__`.
- `training/epiforecaster_trainer.py` is below 1,600 lines, and production
  lines in total go down. **Not met for the trainer: 1,685 lines** (see the
  implementation notes). Production lines go down by 534.
