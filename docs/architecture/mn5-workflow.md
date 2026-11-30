# MN5 workflow architecture

Status: walk 3, after loop 2 (derived allocation). Base `cb8e2c8`, branch
`refactor/snakemake-workflow`.
Update this file after each refactor in
`docs/specs/snakemake-workflow-refactor.md`.

Vocabulary: domain terms come from `GLOSSARY.md`. Design terms (module,
interface, depth, seam, adapter, leverage, locality) come from the
codebase-design skill. ADR 0001 (one node) applies. Snakemake stays the
engine: a pipefunc coordinator was piloted and rejected (PR #19), because the
projected net deletion was too small.

## How a run flows

1. `scripts/workflow/mn5_workflow.sh` runs on the Mac. `prepare`:
   - resolves and checks the SIF over SSH;
   - calls `run_config render`, which derives the full allocation and the
     ablation timeouts from the template's choices (`derive_resources`) and
     writes the source snapshot, the
     rendered `config.yaml`, `.state/dispatch.tsv` and
     `.state/source-files.bin`;
   - checks the SIF build against `uv.lock`;
   - copies the bundle with rsync to a hidden staging leaf;
   - calls `remote_run.sh publish` from the snapshot. That command verifies
     the bundle in the SIF, reserves the run ID, moves the bundle into place
     and writes `published.done`.
2. `remote_run.sh submit` reads only the sealed dispatch TSV and calls
   `sbatch snakemake_coordinator.sbatch`. `run-interactive` (`attach`) starts
   the same coordinator as an `srun --overlap` step. These are the two
   adapters at the execution seam.
3. `snakemake_coordinator.sh` checks the allocation, takes the run lock and
   starts Snakemake in the SIF with `executor: local` and the host `srun`
   bound in.
4. The `Snakefile` works out the paths of the workflow kind in one `if/elif`
   on `workflow.kind`, makes one `StepBuilder` (`workflow/steps.py`) bound to
   the run, and includes the rule files. Each scientific rule asks the step
   builder for one named step shape: `gpu_step`, `cpu_step`, `dvc_step` or
   `worker_launch`. The builder makes the shell string
   `srun … mn5_container_exec.sh … -- python -m scripts.workflow.run_support <command>`.
5. `mn5_container_exec.sh` sets up scratch, binds and the node input cache
   (`node_input_cache.sh`, `parallel_copy.py`). Study rules go through
   `launch_parallel_workers.sh`, which runs one `srun` with
   `run_parallel_worker.sh` per rank.
6. `run_support.py` holds every stage body. It uses `attempts.py` (stage
   attempts), `pinned_inputs.py` and `dvc_workspace.py`.
   `complete_workflow` writes `workflow.done`. The coordinator writes
   `completed.tsv` and uses exit code 75 for a close-out.

## Seams

| Seam | From | To |
|---|---|---|
| `config.yaml` | `run_config render` | Snakefile, `run_support` |
| `dispatch.tsv` | `run_config` (Python) | `remote_run.sh` (Bash) |
| `/workspace/run`, `/workspace/source` | Snakefile | container steps |
| step builder | rule files | `srun`, `mn5_container_exec.sh`, `launch_parallel_workers.sh` |
| `run_support` CLI | step commands | stage bodies |
| worker receipt and exit 75 | worker | launcher, coordinator |
| execution | `sbatch` adapter, `attach` adapter | coordinator |

## Deep modules already in place

- `pinned_inputs.py`: pinned inputs (PR #17).
- `dvc_workspace.py`: DVC pull and push (PR #18).
- `attempts.py`: stage attempts.
- `run_config.derive_resources`: the allocation of a run (loop 2). A
  template declares only `qos`, `runtime`, the worker count and the MPS
  clients (and `partition`, `cpus_per_task` on a CPU partition). The golden
  `tests/golden/workflow_allocations.json` locks the derived allocation of
  every template.
- `workflow/steps.py`: step commands (loop 1). The golden test
  `tests/test_workflow_step_golden.py` locks every step command of 14 run
  cases; `UPDATE_WORKFLOW_GOLDEN=1` regenerates it when a change is intended.

## Deepening candidates (walk 1)

| # | Candidate | Strength | Est. lines | MN5 risk |
|---|---|---|---|---|
| 1 | ~~Step builder~~ done in loop 1: −195 production lines, golden identical | Done | −195 | none |
| 2 | Run plan: the path layout and kind table of a run, read by the Snakefile and `run_support` | Strong | −80 | low |
| 3 | ~~Derived allocation and lean templates~~ done in loop 2: −1303 YAML lines, Python about even | Done | −1303 YAML | none (dispatch unchanged) |
| 4 | Promote flags in place of public targets; one promotion module | Strong (flags), Worth exploring (module) | −150 | medium-low |
| 5 | One source contract per run in place of per-stage contracts | Worth exploring | −120 | medium (provenance layout) |
| 6 | Ablation as a list of studies; one study-worker rule | Worth exploring | −150 | medium (output paths) |
| 7 | One resume model (study progress owns exit 75; delete the dead wave loop) | Worth exploring | −60 | medium-high (close-out) |
| 8 | Shared MN5 shell library | Worth exploring | −110 | low-medium |

Naming drift: the shell scripts call an execution an "attempt"
(`new_attempt`, `.state/executions/<attempt-id>`), which collides with a stage
attempt. Code uses "publish" for promotion.

## Walk 2 notes (after loop 1)

- Rule files are now short: the remaining width of a rule is its inputs and
  outputs, which are the path copies of candidate 2.
- `crossval_fold_command` in the Snakefile still switches on a stage string
  to pick the `run_support` command. The run plan of candidate 2 can own it.
- `dependency_command` still builds a host Python command by hand. It belongs
  to candidate 5 (one source contract per run).
- `workflow/common.py` now holds only the source inventory and fingerprint
  helpers, which candidate 2 or 5 absorbs.
- The golden test imports private helpers from
  `tests/test_workflow_support.py`. Move them to a shared test module when
  a third test file needs them.
- The ranking does not change. Loop 2 (candidate 3) is still the best next
  value: it does not depend on the rule files, and its proof is a parsed
  render comparison over every template.

## Walk 3 notes (after loop 2)

- The Python saving of loop 2 was small (net −5 plus new checks): the
  derivation takes the space of the old comparison code. The win is in the
  templates, which now state only choices.
- The workflow kind is now switched on in `_worker_count`,
  `derive_resources`, `validate_workflow_contract`, the Snakefile and
  `run_support`. A kind table owned by the run plan (loop 3) is the place to
  collect the kind facts: worker count, MPS support, required sections,
  active stages and the terminal artifact.
- Ablation suite studies still write `workers: 4` by hand, although render
  knows the value. Fold this into candidate 6.
- Test helpers that build a template config exist in three test files with
  different meanings. Collect them in one shared test module.
- `workflow.target` is now the largest remaining repeated field: 102
  templates write the default `train_evaluate`. Loop 3 removes it.
- The ranking does not change: loop 3 (run plan with flags) is next.

## Refactor order

Loop 1: candidate 1. Loop 2: candidate 3. Loop 3: candidate 2 with the promote
flags of candidate 4. The order puts the byte-identical, locally testable
changes first, and each loop makes the next one smaller.
