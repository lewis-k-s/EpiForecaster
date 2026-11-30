# Spec: consolidate the MN5 Snakemake workflow

Status: in progress. Stacked on PR #18 (`refactor/dvc-workspace`).
Architecture and candidate list: `docs/architecture/mn5-workflow.md`.

Snakemake stays the engine (the pipefunc pilot, PR #19, was rejected). This
spec makes the modules around Snakemake deeper and the configs smaller, in
three loops. Each loop is one PR in a stack.

## Process: reverse grill

For each loop, Claude writes the design questions and its own answers before
it implements. The user reads the answers during PR review and marks each one
**agree** or **disagree**. A disagreement opens a talk about the change after
the PR is made, and a follow-up commit if needed.

Each loop then: implement, review (standards and spec axes), open the PR,
walk the code again and update the architecture doc.

## Global rules

- Step commands, rendered configs and provenance records stay byte-identical
  unless a loop says otherwise. A golden test proves it.
- Cutover: no compatibility layer for removed names.
- No MN5 run is needed for a loop whose golden test passes.

## Loop 1: step builder

### Goal

Today every rule builds its step command with `container_command(...)` and
`slurm_step(...)` from `workflow/common.py`. Each of 12 call sites passes the
same five run values (`run_root`, `source_root`, `sif`, `dvc_remote`,
`dvc_cache`), rebuilds the `python -m scripts.workflow.run_support <command>
--config … --run-root …` prefix by hand, and selects the step shape with
three flags (`host_step`, `nv` with `stage_data`, `gpu`). The shape is never
named.

Make one step builder module: it is bound to the run one time in the
Snakefile, it has one method per named step shape, and it takes a
`run_support` command and its extra arguments.

### Grill questions and Claude's answers

1. **Q: Is the builder an object bound to the run, or free functions that
   take a context?**
   A: A frozen dataclass bound to the run, made one time in the Snakefile from
   the config and the allocation. The run values are then part of the
   builder and not of each call. Free functions with a context argument keep
   the data clump at every call site.

2. **Q: Which step shapes exist, and what are they called?**
   A: Four, named after what the step does on the node:
   - a GPU step: `srun` with one GPU, the container with `--nv` and
     `--stage-data` (train, evaluate, cross-validation folds);
   - a CPU step: `srun` without a GPU, the container without `--nv`;
   - a DVC step: the container on the host `srun` with `--dvc-mode pull` or
     `push` (stage data, promotion, evidence retention, preprocessing
     promotion);
   - a worker launch: `launch_parallel_workers.sh` for HPO, ablation and the
     ablation suite.
   The implementation records the exact flags of each shape from today's
   calls. If a call site does not fit a shape, the shape takes an explicit
   keyword, and the spec records why.

3. **Q: Does the builder build the `run_support` argument prefix?**
   A: Yes. A call gives the `run_support` command name and its extra
   arguments. The builder adds `python -m scripts.workflow.run_support`,
   `--config /workspace/run/config.yaml` and `--run-root /workspace/run`.
   Worker steps that start another module (`scripts.hpo.*`) give the full
   argument list.

4. **Q: Do `container_command` and `slurm_step` stay public?**
   A: No. They become private helpers of the builder module. Tests go
   through the builder, because the interface is the test surface.

5. **Q: Where does the module live?**
   A: `workflow/steps.py`. The worker argument builders
   (`crossval_worker_arguments`, `hpo_worker_arguments`,
   `ablation_worker_arguments`) move there too, because they make step
   arguments. `workflow/common.py` keeps only the source inventory and
   fingerprint helpers, which loop 3 can absorb into the run plan.

6. **Q: `slurm_step` reads `EPIFORECASTER_EXECUTION_MODE` from the
   environment. Does the builder keep that?**
   A: The builder reads it one time when it is made and stores it as a
   field. Behaviour stays the same, and tests can set the field directly
   instead of the environment.

7. **Q: How do we prove that the commands did not change?**
   A: A golden test. For one template of each workflow kind, a Snakemake
   dry-run with `--printshellcmds` on the base commit gives the shell
   commands. The run root and the source root are replaced by fixed tokens,
   and the result is committed under `tests/golden/workflow_steps/`. An
   integration test runs the same dry-run on the branch and compares. Loops
   2 and 3 use the same golden files.

8. **Q: Is "step" a domain term?**
   A: Yes. A stage is a logical part of a run. A step is one Slurm step in
   the run's allocation that runs a stage, or one part of a stage, in the
   container. The glossary gets **Step**.

9. **Q: Does this loop change the dependency-contract rule
   (`dependency_command`)?**
   A: No. It runs the host Python, not the container. It stays in the
   Snakefile until loop 3 or candidate 5.

### Implementation notes

- `StepBuilder` in `workflow/steps.py` has `gpu_step`, `cpu_step`,
  `dvc_step` and `worker_launch`. The Snakefile makes it one time as `STEPS`.
- `source_root=True` puts `--source-root /workspace/source` between
  `--config` and `--run-root`. `stage-data`, `train`, `preprocess` and
  `crossval-train-fold` use it.
- Explicit keywords: `dvc_step(cpus=1)` for `stage_data`, because the DVC
  pull uses one CPU and not the task CPUs. `cpu_step(stage_data=True)` for
  `preprocess` and `finalize-ablation`, because they read the staged data.
  `cpu_step(input_paths=...)` for `finalize-ablation` with
  `reuse_evidence_dir`.
- `dvc_step` rejects a promotion root on a pull.
- Removed dead code: `crossval_worker_arguments` (the fold steps use
  `gpu_step`) and `EVALUATION_INPUT_PATHS` (always empty).
- The golden test (`tests/test_workflow_step_golden.py`) removes the
  `--source` list from the dependency-contract command. That list is the
  source inventory, and it changes when a file is added.

### Acceptance

- No rule file calls `container_command` or `slurm_step`.
- The golden test passes for every kind.
- `uv run ruff check .` and `uv run pytest tests/ -m "not integration"` pass;
  the workflow integration tests pass.
