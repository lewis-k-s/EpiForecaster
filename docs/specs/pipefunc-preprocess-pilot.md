# Spec: pipefunc coordinator pilot for preprocess runs

Status: pilot. Stacked on PR #18 (`refactor/dvc-workspace`).

## Goal

Find out if a pipefunc coordinator should replace Snakemake for the MN5
workflow. The pilot migrates one workflow kind, `preprocess`, from start to
end. All other kinds stay on Snakemake.

Snakemake already runs with `executor: local` inside one `sbatch`
allocation and starts each rule as an `srun` step. The pilot therefore does
not change the Slurm job count, the `srun` step shape, the container, the
bundle, or the provenance records. It changes only who orders the steps and
who decides if a step must run again.

## Stop rule

Continue the migration to the other kinds only if the pilot meets all three
conditions. Otherwise, revert the pilot and keep Snakemake.

1. **Net deletion.** The projected full migration deletes clearly more lines
   than it adds. The pilot reports three numbers:
   - A: lines of the shared coordinator (graph runner, step launcher, skip
     rules, CLI), written one time for all kinds;
   - B: lines of the preprocess graph;
   - C: Snakemake lines that the pilot deletes for preprocess.

   The projection is: (Snakemake lines of all kinds + shared Snakemake
   lines: Snakefile header, profile, coordinator Snakemake path, workaround
   code) − (A + B × number of kinds, adjusted for kind size). "Clearly" means
   a net deletion of at least 500 lines.
2. **One resume model.** A preprocess run decides "run again or skip" in one
   place: the coordinator's skip rule, which uses the run's own markers,
   dependency contracts and attempt receipts. No `.snakemake/` metadata, no
   mtime comparison, no `--unlock`, no `rerun-incomplete` for this kind.
3. **No home-grown scheduler.** The coordinator uses no scheduler code beyond
   pipefunc's own ordering and, where needed later, one thread pool. No
   custom job queue, resource accounting, retry loop or polling loop.

## Design

### Module

`scripts/workflow/coordinator.py` is one deep module. Its interface:

```python
def build_pipeline(kind: str, target: str) -> pipefunc.Pipeline
def run_workflow(
    config_path: Path, source_root: Path, run_root: Path, launcher: StepLauncher
) -> Path  # returns .state/workflow.done
def plan_workflow(config_path: Path, source_root: Path, run_root: Path) -> list[PlannedStep]
```

CLI (`python -m scripts.workflow.coordinator`):

- `run --config --source-root --run-root [snakemake args...]`
- `dry-run --config --source-root --run-root [snakemake args...]`
- `unlock --config --source-root --run-root [snakemake args...]`

For `workflow.kind == "preprocess"` the CLI uses the pipefunc graph. For every
other kind it replaces itself with Snakemake (`os.execv`) with the unchanged
Snakemake arguments. This is the only place that selects the engine. When
the full migration ends, the Snakemake branch is deleted.

`unlock` for preprocess prints that the run has no Snakemake metadata and
exits 0. `dry-run` for preprocess prints the plan: one line per stage with
its status (`run` or `skip`) and its exact shell command.

### Stages

A stage is a frozen dataclass: `name`, `outputs` (paths that prove the stage
is complete), and either an in-process function or a step command. Each
stage is one pipefunc node. The preprocess graph is:

| Stage | Kind | Outputs | Work |
|---|---|---|---|
| `prepare_run` | in-process | `.state/prepared.done`, `manifest.yaml`, pinned inputs | `run_support.prepare_run` |
| `dependencies` | in-process | `.state/dependencies/{data,preprocessing}.json` | `run_support.write_dependency_contract` per stage |
| `stage_data` | step | `.state/data_manifest.json`, `.state/data_staged.done` | same command as rule `stage_data` |
| `preprocess_dataset` | step | dataset, effective config, `qa.json`, `.preprocessed.done` | same command as rule `preprocess_dataset` |
| `publish_preprocessed` | step | pointer, `receipt.json`, `.state/preprocessed_published.done` | same command as rule `publish_preprocessed` |
| `complete_workflow` | in-process | `.state/workflow.done` | `run_support.complete_workflow` |

Target `preprocess_qa` ends after `preprocess_dataset`; its terminal artifact
is `.preprocessed.done`. Target `preprocess` ends after
`publish_preprocessed`; its terminal artifact is `receipt.json`. This matches
`DEFAULT_TERMINAL` in the Snakefile.

Step commands are built with the existing `workflow.common.container_command`
and `slurm_step`, with the same arguments that the Snakemake rules use. The
pilot must not change any step command. Each step writes stdout and stderr to
the same `logs/<stage>.log` file as before.

### Skip rule (the one resume model)

Before a stage runs, the coordinator checks it:

- All outputs exist: skip the stage.
- No output exists: run the stage.
- Some outputs exist: fail with an error that names the present and missing
  paths. Exception: `preprocess_dataset` always runs when its marker is
  missing, because `run_preprocessing` restores or replaces its own attempt
  through `attempts.py`.
- `dependencies` with existing contract files: recompute the fingerprint and
  fail if it differs. A prepared run is immutable, so a different
  fingerprint is an integrity error, not a reason to run again.

After a stage runs, the coordinator requires all outputs to exist. A missing
output is an error.

### Step launcher (seam)

```python
class StepLauncher(Protocol):
    def run(self, step: PlannedStep) -> None: ...
```

- `ShellStepLauncher` runs the step command with `subprocess.run(...,
  shell=True)` or the equivalent argument list, sends output to the log, and
  raises `StepFailed(stage, exit_code, log_path)` when the exit code is not 0.
- Tests use a fake launcher that records the steps and writes the outputs.

Two adapters make this a real seam.

### Failures

pipefunc runs with `error_handling="raise"`. A failed stage stops the run,
later stages do not start, and `.state/workflow.done` is not written. The
coordinator exits with a non-zero code. The coordinator shell script keeps
its completion receipt and cache cleanup unchanged.

### pipefunc use

- Build a new `Pipeline` for each run (pipefunc keeps error snapshots on its
  function copies after a failed run).
- Use `pipeline.map(inputs, run_folder=None, storage="dict", parallel=False)`
  or the sequential call API. Do not use the pipefunc cache or `run_folder`
  as the resume authority.
- Plain output names (no dots).

### Wiring

- `scripts/workflow/snakemake_coordinator.sh`: start
  `python -m scripts.workflow.coordinator run` in the container instead of
  `/usr/local/bin/snakemake`, with the same Snakemake arguments after the
  coordinator arguments.
- `scripts/workflow/remote_run.sh`: `dry_run` and `unlock_run` call the
  coordinator CLI instead of Snakemake.
- Delete `workflow/rules/preprocessing.smk`, the preprocess branch of the
  Snakefile, the `preprocess` and `preprocess_qa` target rules, and the
  `preprocess` entry in `ACTIVE_STAGES`. The Snakefile raises a clear error
  for `workflow.kind == "preprocess"`.
- `pyproject.toml`: add `pipefunc` to the `workflow` dependency group and
  update `uv.lock`. The SIF installs the `workflow` group, so an MN5
  preprocess run needs a new SIF. The pilot does not build it.
- `docs/MN5_SNAKEMAKE.md`: the preprocess sections describe the coordinator.

## Verification

- Unit tests with the fake launcher: stage order for both targets, skip when
  all outputs exist, failure on partial outputs, failure on a changed
  contract fingerprint, a failed step stops later stages and leaves no
  `workflow.done`, and a second run after a failure runs only the remaining
  stages.
- Port `test_preprocessing_publication_launches_a_host_slurm_step` from the
  Snakemake dry-run to `plan_workflow`.
- Parity gate: for the template
  `workflow/config/mn5_preprocess_sirhd_v1_a97c812_reactive_n100.yaml`,
  the step commands of `plan_workflow` are equal, byte for byte, to the
  `Shell command:` lines of the Snakemake dry-run on the base commit.
- `uv run ruff check .` and `uv run pytest tests/` pass.
- Not in scope: an MN5 run. It needs a new SIF.

## Tickets

| ID | Title | Depends on |
|---|---|---|
| T1 | Coordinator module, stages, skip rule, launchers, unit tests | – |
| T2 | Wire coordinator into the launcher scripts; delete preprocess from Snakemake; dependency; docs; port dry-run test | T1 |
| T3 | Parity gate and stop-rule line accounting in the PR | T2 |
| T4 | Code review against the stop rule | T3 |
