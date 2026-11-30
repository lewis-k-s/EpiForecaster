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

## Loop 3: run plan and flags in place of targets

### Goal

The Snakefile works out every artifact path of a run in one `if/elif` on
`workflow.kind` (about 170 lines). `run_support.py` works out the same paths
again in its stage bodies, and `run_config.py` holds more kind tables (active
stages, required sections, closeout fields). The copies already drift: the
Snakefile picks the required ablation outputs from the campaign's
`analysis.kind`, but `run_support` picks them from `campaign_analysis_spec`.

`workflow.target` makes this worse. The run path always builds `all`, and
`mn5_workflow.sh` rejects a target on the command line, so a target is only a
boolean choice in disguise. Of 140 templates, 3 use target `train` (train
without evaluation), and none use `preprocess_qa` or the HPO `evaluate`
target. Each other template repeats the default.

Make one pure run plan module that turns a config and a run root into the
paths, the active stages and the terminal artifact of the run. The Snakefile
and `run_support` read it. Replace `workflow.target` with flags.

### Grill questions and Claude's answers

1. **Q: What is the interface of the run plan?**
   A: One function, `plan_run(config, run_root) -> RunPlan`. `RunPlan` is a
   frozen dataclass: the workflow kind, the active stages, the terminal
   artifact, the shared run paths (manifest, markers, data manifest,
   dependency contracts), and one nested path group per kind (training,
   evaluation, study, ablation, cross-validation, preprocessing). A group
   that does not apply to the kind is `None`. The function reads only the
   config and the source files that the config names (the campaign file).
   It does not touch the run root.

2. **Q: Where does it live?**
   A: `scripts/workflow/run_plan.py`. `run_support` runs in the container
   and imports `scripts.workflow`; the Snakefile already imports from
   `scripts.workflow`. A module under `workflow/` would not be on the
   container's import path for `run_support`.

3. **Q: Does `run_support` take its paths from the plan, or does the
   Snakefile pass every path on the command line?**
   A: From the plan. `run_support` already gets `--config` and `--run-root`,
   which is all the plan needs. More path arguments on the command line
   would widen every step's interface and change the golden step commands.

4. **Q: Container paths and host paths differ (`/workspace/run` against the
   GPFS run root). Does the plan know both?**
   A: The plan is built with one run root. The Snakefile builds it with the
   host run root, and `run_support` builds it with the run root it gets,
   which is `/workspace/run` in the container. The relative layout is the
   same, which is the point. The step builder keeps the host-to-container
   mapping for command arguments.

5. **Q: What replaces `workflow.target`?**
   A: Two flags, each with a default at render:
   - `evaluation.enabled` (default `true`): only a train run may set it to
     `false`. Then the terminal artifact is the training evidence, as with
     the former target `train`.
   - `preprocessing.promote` (default `true`): `false` stops after quality
     checks, as with the former target `preprocess_qa`. It uses the
     glossary term "promote", not "publish".
   The HPO `evaluate` target is removed without a flag, because no template
   uses it.

6. **Q: Is this a cutover for the templates?**
   A: Yes. `workflow.target` is rejected. A one-time edit removes it from
   every template and sets `evaluation.enabled: false` in the three
   templates that used target `train`.

7. **Q: What happens to `workflow_target` in the manifest, the dispatch
   record and `workflow.done`?**
   A: It goes away. The flags are in the rendered config, which the manifest
   already records. The tools that read old runs
   (`query_run_provenance.py`, `analyze_hpsearch_journal.py`) keep reading
   the field when it is present, because old run records are immutable.
   They do not need it for new runs.

8. **Q: Are the public target rules (`targets.smk`) still needed?**
   A: No. Delete the file. `rule all` asks for the terminal artifact of the
   plan.

9. **Q: Does the plan fix the drift in the required ablation outputs?**
   A: It removes the second copy. The Snakefile tests `analysis.kind ==
   "probabilistic_full_coverage"`, and `run_support` tests
   `campaign_analysis_spec(...) is not None`. For a valid campaign the two
   agree, because `campaign_analysis_spec` rejects any other `analysis.kind`.
   So this is a copy, not yet a bug. The plan decides one time, with the
   light test "the campaign declares `analysis`", and both readers use the
   plan. The plan does not import `evaluation.ablation_probabilistic_analysis`,
   because that module imports numpy, pandas and the data package, which the
   Snakefile must not load at parse time. `finalize-ablation` keeps calling
   `campaign_analysis_spec` to validate the declaration.

10. **Q: Does the plan absorb the dependency-contract stage table
    (`ACTIVE_STAGES`, the contract paths)?**
    A: It absorbs the stage table and the contract paths. The source
    fingerprint code stays in `workflow/common.py` for now, because
    candidate 5 (one source contract per run) may delete it.

11. **Q: How do we prove nothing changed?**
    A: The loop 1 step golden must stay byte-identical. Only the case files
    of the removed targets change their config: their content must not
    change. A new unit test runs `plan_run` for one config of each kind and
    checks the terminal artifact and the active stages. `run_support` tests
    that use paths keep passing.

### Implementation notes

- `plan_run(config, run_root, *, source_root=None) -> RunPlan` in
  `scripts/workflow/run_plan.py`. Deviation from answer 1: the optional
  `source_root` keyword. Only the ablation kinds read a campaign file, and the
  host source root in the config does not exist in the container. The
  default is `run.source_root` of the config. `finalize-ablation` runs in the
  container in `/workspace/source` and gives `Path.cwd()`, as `load_campaign`
  already reads the campaign path relative to that directory.
- `RunPlan` holds `kind`, `stages`, `terminal`, `run` (`RunPaths`),
  `dependency_contracts`, `study_journal` (an `hpo` or `ablation` run) and
  the groups `training`, `evaluation`, `hpo`, `ablation`, `crossval` and
  `preprocessing`. The groups hold paths only; the Snakefile reads worker
  counts and the promotion root from the config. `CrossvalPaths.fold(id)` and
  `ablation_study_paths(run_root, name, suite=True)` also give the Snakemake
  wildcard patterns when the id or name is `{fold}` or `{study}`.
  `evaluation_paths(directory, options)` is the layout of one evaluation
  directory; `evaluate_best` uses it too. `TrainingPaths.evidence_record` is
  `None` unless the run retains its training evidence in DVC.
- `RunPaths.bundle_ready` names `.state/published.done`, the marker that the
  bundle is installed. The file name does not change.
- `derive_resources` writes every default that the plan reads:
  `evaluation.enabled: true`, `split: test`, `granular: false` and
  `research_outputs: false` for `train`, `evaluate`, `hpo` and `crossval`;
  `preprocessing.promote: true` for `preprocess`; and
  `provenance.training_evidence_retention: run` for every kind. It is the
  function that render and the golden tests call. `plan_run` reads these
  values without a fallback, so hand-written test configs state them.
- With `evaluation.enabled: false`, `evaluation` is not an active stage, so the
  run has no evaluation dependency contract and no `evaluate_model` rule. The
  former target `train` left both in the Snakefile but out of the DAG, so the
  step commands do not change.
- A cross-validation fold config sets `evaluation.enabled: true`, because a
  fold is a `train` config that always evaluates.
- Fix: the former Snakefile named the fold evaluation artifacts by file name
  only, so `calibration/test_summary.json` became `test_summary.json`. The plan
  keeps the path relative to the evaluation directory. No cross-validation
  template sets `research_outputs`, so no golden changes.
- `complete` now rejects a terminal artifact that is not the terminal of the
  plan.
- `crossval_fold_command` is deleted: the fold rules call `gpu_step`
  directly. `StepBuilder.container_path` maps a host run path to
  `/workspace/run`.
- Identity cutover: render now writes `evaluation.enabled` and the other
  evaluation defaults into the config. This changes the config SHA-256 and the
  evaluation section of the evaluation and cross-validation dependency
  contracts, so an attempt or reuse identity from a run before the cutover
  cannot match a new run. This is an accepted cutover.
- The dispatch request schema is now 2, because `workflow_target` left the
  record. `remote_run.sh` accepts only schema 2.
- Follow-ups: rename `publication/receipt.json`,
  `.state/preprocessed_published.done`, the rule `publish_preprocessed` and
  the command `publish-preprocessed` to promotion terms; this changes the step
  commands and the run layout. Collect the remaining kind facts of
  `run_config` (`required_sections`, `_worker_count`, the close-out field of
  the dispatch request) in the plan's kind table. Move the template test
  helpers to one shared test module (`tests/test_workflow_run_plan.py` now
  imports them from the golden test).

### Acceptance

- The Snakefile has no `if/elif` on `workflow.kind` that works out paths.
- `run_support.py` gets every artifact path that the Snakefile also names
  from the run plan.
- `workflow.target` and `targets.smk` are gone; the flags work.
- The step golden passes with the same commands.
