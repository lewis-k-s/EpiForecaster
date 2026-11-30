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

## Loop 2: derived allocation and lean templates

### Goal

`validate_mn5_allocation` works out the correct `account`, `partition`,
`nodes`, `tasks`, `cpus_per_task` and `gres` from the workflow kind, the
worker count and the MPS clients. It then rejects a template that does not
spell out the same values. The 140 templates repeat `account: bsc08` and
`nodes: 1` 140 times, `tasks: 1` and `gres: gpu:1` about 125 times, and
`run: {}`, `source: {}`, `container: {}` in each file.
`ablation.timeout_s` must equal `runtime × 60 − closeout_signal_seconds`,
which is again a value that the author copies by hand.

Make render derive these values. A template declares only what a person
chooses.

### Grill questions and Claude's answers

1. **Q: Which allocation fields stay in a template?**
   A: The choices: `qos`, `runtime`, `mps_clients_per_gpu` (default 1) and,
   for a CPU partition, `partition` and `cpus_per_task` (they size the core
   count and the memory). The ACC partition is the default. The worker count
   stays where it is today (`optuna.workers`, `ablation.workers`, the fold
   count). Everything else is derived: `account`, `nodes`, `tasks`,
   `cpus_per_task` and `gres` on ACC.

2. **Q: Does a template that still writes a derived field fail, or is the
   field accepted when it agrees?**
   A: It fails. This is a cutover: one way to say an allocation. A
   "accept if equal" rule keeps the old comparison code alive and lets
   copies drift again. A one-time script rewrites every template, including
   the dated records under `integration_dev/` and `transfer_dev/`, so all
   checked-in configs stay valid.

3. **Q: The dated records under `integration_dev/` describe runs that were
   already made. Is it right to rewrite them?**
   A: Yes. An executed run's authority is its own run root and source
   snapshot, not the checked-in template (AGENTS.md, immutable deployment).
   The checked-in copy only has to stay renderable, so that the run can be
   made again. The rewrite does not change what they render.

4. **Q: Does the rendered `config.yaml` stay byte-identical?**
   A: Not byte for byte. Render writes the full allocation back in one
   canonical field order, so the key order can differ from a hand-written
   template. The proof is: for every template, the parsed rendered config
   and `dispatch.tsv` on the branch equal those on the base commit. The
   golden step commands of loop 1 must also stay the same. A rendered config
   is still standalone: Snakemake, the dispatch and `run_support` read the
   derived values from it and never derive them again.

5. **Q: Is `ablation.timeout_s` derived too?**
   A: Yes, for `ablation` and `ablation_suite`: `timeout_s = runtime × 60 −
   closeout_signal_seconds`, written by render. A template that sets it
   fails. `optuna.timeout_s` is a per-worker trial budget, not a copy of the
   runtime, so it stays a choice.

6. **Q: Do `run: {}`, `source: {}` and `container: {}` go away?**
   A: Yes. Render always writes `run` and `source` and fills `container`.
   Empty placeholders carry no information.

7. **Q: Where does the derivation live?**
   A: In `run_config.py`, as one function that turns a template allocation
   into the full allocation, and that `render_config` calls before it writes
   the config. `validate_mn5_allocation` then checks a rendered config only
   for the rules a person can break (QOS limits, GPU count, runtime), so
   most of the "expected against actual" code goes away.

8. **Q: Do the four same-shape campaign templates (scale floor v1 and v2,
   region coverage, censored likelihood) use `extends`?**
   A: Not in this loop. After the derived fields are gone, each file is
   about 25 lines and states its campaign in full. `extends` saves a little
   and makes a reader open two files. Revisit only if a fifth copy appears.

9. **Q: Does `account: bsc08` move to a constant?**
   A: Yes. It is a fact of the project, not of a run. The allocation module
   owns it, as it already owns the partition limits.

### Implementation notes

- `derive_resources(template) -> dict` in `run_config.py` returns a copy of
  the template with the full allocation and the ablation `timeout_s`.
  `render_config` calls it on the loaded template. The allocation golden test
  (`tests/test_workflow_allocation_golden.py`) and the loop 1 step golden test
  call it too, in place of a full render.
- Deviation from answer 4: the rendered allocation always holds all nine
  fields. A template that omits `mps_clients_per_gpu` now renders
  `mps_clients_per_gpu: 1`, and a CPU partition renders `gres: none`. Before,
  validation added these two values at read time. The dispatch request does
  not change, because it already carried both values. Reason: a default is set
  at render, not by a later reader.
- `derive_resources` runs `validate_workflow_contract` first, because it reads
  the worker count and the close-out seconds. The contract no longer checks
  the ablation `timeout_s`.
- The checks that the derivation needs are in `derive_resources`: the
  allowed template fields, the MPS clients (only `hpo` and `ablation` accept
  more than one), and whether the worker count fits one ACC node. A template
  field that is not a choice fails, so the explicit-memory pattern
  (`mem_mb`, `mem_mb_per_cpu`, `slurm_extra`) and `gpu`/`gpus` checks are
  gone. `validate_mn5_allocation` checks a rendered config: all nine fields
  and no other field, the partition for the workflow kind, the QOS, the
  `acc_interactive` limits and the CPU ceiling of a CPU partition.
- The rewrite also removed `partition: acc`, because ACC is the default.
- Three copy-and-fill templates (`mn5_evaluate.yaml` and the two
  `mn5_synth_pretrain_finetune*.template.yaml`) have no checkpoint. The
  allocation golden test fills one in, as a person does before render.

### Acceptance

- No template under `workflow/config/` sets a derived field or an empty
  `run`, `source` or `container` mapping.
- A golden file, made on the unchanged code, holds for every template the
  validated allocation and the ablation timeouts. A test derives and
  validates every template on the branch and finds the same values. A full
  render (source snapshot, git identity) is not needed for this proof,
  because render changes nothing else in these fields.
- The loop 1 golden test passes unchanged.
