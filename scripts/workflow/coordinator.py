"""Order and resume the stages of an immutable workflow run with pipefunc.

Only ``workflow.kind == "preprocess"`` uses this graph. The CLI replaces
itself with Snakemake for every other kind.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pipefunc import PipeFunc, Pipeline

from scripts.workflow import run_support
from scripts.workflow.pinned_inputs import declared_inputs
from scripts.workflow.run_config import (
    preprocessing_dataset_name,
    validate_mn5_allocation,
    workflow_kind,
    workflow_target,
)
from workflow.common import (
    CONTAINER_RUN,
    CONTAINER_SOURCE,
    container_command,
    dependency_sources,
    read_source_inventory,
    slurm_step,
)

Status = Literal["run", "skip"]

PREPROCESS_STAGES = {
    "preprocess": (
        "prepare_run",
        "dependencies",
        "stage_data",
        "preprocess_dataset",
        "publish_preprocessed",
        "complete_workflow",
    ),
    "preprocess_qa": (
        "prepare_run",
        "dependencies",
        "stage_data",
        "preprocess_dataset",
        "complete_workflow",
    ),
}
DEPENDENCY_STAGES = ("data", "preprocessing")


class StepFailed(RuntimeError):
    """A step command stopped with a non-zero exit code."""

    def __init__(self, stage: str, exit_code: int, log_path: Path) -> None:
        super().__init__(
            f"Stage {stage} failed with exit code {exit_code}; see {log_path}"
        )
        self.stage = stage
        self.exit_code = exit_code
        self.log_path = log_path


class WorkflowStateError(RuntimeError):
    """The run state does not agree with the skip rule."""


@dataclass(frozen=True)
class InProcessStage:
    name: str
    outputs: tuple[Path, ...]
    work: Callable[[], object]
    # Called when all outputs exist; it raises if the outputs are not valid.
    verify: Callable[[], None] | None = None


@dataclass(frozen=True)
class StepStage:
    name: str
    outputs: tuple[Path, ...]
    command: str
    log: Path
    # When this marker is missing, the stage runs, also with partial outputs.
    restart_marker: Path | None = None


Stage = InProcessStage | StepStage


@dataclass(frozen=True)
class PlannedStep:
    stage: str
    status: Status
    command: str | None
    log: Path | None
    outputs: tuple[Path, ...]


class StepLauncher(Protocol):
    def run(self, step: PlannedStep) -> None: ...


class ShellStepLauncher:
    """Run a step command in bash and write stdout and stderr to its log."""

    def run(self, step: PlannedStep) -> None:
        if step.command is None or step.log is None:
            raise ValueError(f"Stage {step.stage} has no step command")
        step.log.parent.mkdir(parents=True, exist_ok=True)
        with step.log.open("wb") as log:
            result = subprocess.run(
                step.command,
                shell=True,
                executable="/bin/bash",
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode != 0:
            raise StepFailed(step.stage, result.returncode, step.log)


@dataclass(frozen=True)
class RunContext:
    stages: dict[str, Stage]
    launcher: StepLauncher


def stage_status(stage: Stage) -> Status:
    """Apply the skip rule to one stage before it runs."""
    present = [path for path in stage.outputs if path.exists()]
    missing = [path for path in stage.outputs if not path.exists()]
    if not missing:
        if isinstance(stage, InProcessStage) and stage.verify is not None:
            stage.verify()
        return "skip"
    if not present:
        return "run"
    if isinstance(stage, StepStage) and stage.restart_marker in missing:
        return "run"
    raise WorkflowStateError(
        f"Stage {stage.name} has partial outputs. "
        f"Present: {[str(path) for path in present]}. "
        f"Missing: {[str(path) for path in missing]}."
    )


def planned_step(stage: Stage, status: Status) -> PlannedStep:
    if isinstance(stage, StepStage):
        return PlannedStep(stage.name, status, stage.command, stage.log, stage.outputs)
    return PlannedStep(stage.name, status, None, None, stage.outputs)


def execute_stage(context: RunContext, name: str) -> Status:
    stage = context.stages[name]
    status = stage_status(stage)
    if status == "skip":
        return status
    if isinstance(stage, StepStage):
        context.launcher.run(planned_step(stage, status))
    else:
        stage.work()
    missing = [str(path) for path in stage.outputs if not path.exists()]
    if missing:
        raise WorkflowStateError(f"Stage {name} did not write outputs: {missing}")
    return status


def _node(name: str, previous: str | None) -> PipeFunc:
    if previous is None:

        def first(context: RunContext) -> str:
            return execute_stage(context, name)

        return PipeFunc(first, output_name=name)

    def following(context: RunContext, previous: str) -> str:
        return execute_stage(context, name)

    return PipeFunc(following, output_name=name, renames={"previous": previous})


def build_pipeline(kind: str, target: str) -> Pipeline:
    """Return a new linear pipeline with one node per stage."""
    if kind != "preprocess":
        raise ValueError(f"The coordinator graph supports only preprocess: {kind!r}")
    if target not in PREPROCESS_STAGES:
        raise ValueError(f"Unknown preprocess target: {target!r}")
    names = PREPROCESS_STAGES[target]
    previous = (None, *names[:-1])
    return Pipeline([_node(name, before) for name, before in zip(names, previous)])


def _verify_contract(
    config_path: Path,
    source_root: Path,
    contract: Path,
    stage: str,
    sources: list[Path],
) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        expected = run_support.write_dependency_contract(
            config_path, source_root, Path(scratch) / "contract.json", stage, sources
        )
        expected_fingerprint = json.loads(expected.read_text())["fingerprint"]
    recorded_fingerprint = json.loads(contract.read_text())["fingerprint"]
    if recorded_fingerprint != expected_fingerprint:
        raise WorkflowStateError(
            f"Dependency contract {contract} has fingerprint {recorded_fingerprint}, "
            f"but the prepared run gives {expected_fingerprint}"
        )


def _write_contracts(
    config_path: Path,
    source_root: Path,
    contracts: dict[str, Path],
    sources: dict[str, list[Path]],
) -> None:
    for stage, contract in contracts.items():
        run_support.write_dependency_contract(
            config_path, source_root, contract, stage, sources[stage]
        )


def _verify_contracts(
    config_path: Path,
    source_root: Path,
    contracts: dict[str, Path],
    sources: dict[str, list[Path]],
) -> None:
    for stage, contract in contracts.items():
        _verify_contract(config_path, source_root, contract, stage, sources[stage])


def preprocess_stages(
    config_path: Path, source_root: Path, run_root: Path
) -> dict[str, Stage]:
    """Return every stage of a preprocess run, keyed by stage name."""
    config = run_support.load_yaml(config_path)
    cpus = int(validate_mn5_allocation(config)["cpus_per_task"])
    container = partial(
        container_command,
        run_root=run_root,
        source_root=source_root,
        sif=str(config["container"]["sif"]),
        dvc_remote=str(config["dvc"]["remote"]),
        dvc_cache=str(config["dvc"]["cache"]),
    )
    container_config = CONTAINER_RUN / "config.yaml"
    run_support_module = ["python", "-m", "scripts.workflow.run_support"]
    logs = run_root / "logs"
    dataset_name = preprocessing_dataset_name(config)
    preprocessing_root = run_root / "outputs/preprocessing"
    done = preprocessing_root / ".preprocessed.done"
    receipt = preprocessing_root / "publication/receipt.json"
    terminal = done if workflow_target(config) == "preprocess_qa" else receipt

    inventory = read_source_inventory(run_root)
    sources = {
        stage: [
            Path(source)
            for source in dependency_sources(source_root, inventory, config, stage)
        ]
        for stage in DEPENDENCY_STAGES
    }
    contracts = {
        stage: run_root / ".state/dependencies" / f"{stage}.json"
        for stage in DEPENDENCY_STAGES
    }
    pinned = [run_root / item.relative for item in declared_inputs(config, source_root)]

    stages: list[Stage] = [
        InProcessStage(
            "prepare_run",
            (run_root / ".state/prepared.done", run_root / "manifest.yaml", *pinned),
            partial(run_support.prepare_run, config_path, source_root, run_root),
        ),
        InProcessStage(
            "dependencies",
            tuple(contracts.values()),
            partial(_write_contracts, config_path, source_root, contracts, sources),
            verify=partial(
                _verify_contracts, config_path, source_root, contracts, sources
            ),
        ),
        StepStage(
            "stage_data",
            (
                run_root / ".state/data_manifest.json",
                run_root / ".state/data_staged.done",
            ),
            container(
                [
                    *run_support_module,
                    "stage-data",
                    "--config",
                    container_config,
                    "--source-root",
                    CONTAINER_SOURCE,
                    "--run-root",
                    CONTAINER_RUN,
                ],
                dvc_mode="pull",
                cpus=1,
                host_step=True,
            ),
            logs / "stage_data.log",
        ),
        StepStage(
            "preprocess_dataset",
            (
                preprocessing_root / f"{dataset_name}.zarr.zip",
                preprocessing_root / "effective_config.yaml",
                preprocessing_root / "qa.json",
                done,
            ),
            slurm_step(
                container(
                    [
                        *run_support_module,
                        "preprocess",
                        "--config",
                        container_config,
                        "--source-root",
                        CONTAINER_SOURCE,
                        "--run-root",
                        CONTAINER_RUN,
                    ],
                    stage_data=True,
                    cpus=cpus,
                ),
                cpus,
                gpu=False,
            ),
            logs / "preprocess_dataset.log",
            restart_marker=done,
        ),
        StepStage(
            "publish_preprocessed",
            (
                preprocessing_root / "publication" / f"{dataset_name}.zarr.zip.dvc",
                receipt,
                run_root / ".state/preprocessed_published.done",
            ),
            container(
                [
                    *run_support_module,
                    "publish-preprocessed",
                    "--config",
                    container_config,
                    "--run-root",
                    CONTAINER_RUN,
                ],
                dvc_mode="push",
                cpus=cpus,
                promotion_root=str(preprocessing_root),
                host_step=True,
            ),
            logs / "publish_preprocessed.log",
        ),
        InProcessStage(
            "complete_workflow",
            (run_root / ".state/workflow.done",),
            partial(run_support.complete_workflow, config_path, run_root, terminal),
        ),
    ]
    return {stage.name: stage for stage in stages}


def _pipeline_for(config_path: Path) -> Pipeline:
    config = run_support.load_yaml(config_path)
    return build_pipeline(workflow_kind(config), workflow_target(config))


def run_workflow(
    config_path: Path, source_root: Path, run_root: Path, launcher: StepLauncher
) -> Path:
    """Run every stage that the skip rule does not skip; return workflow.done."""
    pipeline = _pipeline_for(config_path)
    context = RunContext(
        preprocess_stages(config_path, source_root, run_root), launcher
    )
    pipeline.map(
        {"context": context},
        run_folder=None,
        storage="dict",
        parallel=False,
        show_progress=False,
        error_handling="raise",
    )
    return run_root / ".state/workflow.done"


def plan_workflow(
    config_path: Path, source_root: Path, run_root: Path
) -> list[PlannedStep]:
    """Return the stages in run order with their status and step command."""
    pipeline = _pipeline_for(config_path)
    stages = preprocess_stages(config_path, source_root, run_root)
    ordered = [stages[function.output_name] for function in pipeline.sorted_functions]
    return [planned_step(stage, stage_status(stage)) for stage in ordered]


def snakemake_binary() -> str:
    local = Path(sys.executable).parent / "snakemake"
    if local.is_file():
        return str(local)
    found = shutil.which("snakemake")
    if found is None:
        raise FileNotFoundError("Snakemake is not next to Python or on PATH")
    return found


SNAKEMAKE_FLAGS = {"run": [], "dry-run": ["--dry-run"], "unlock": ["--unlock"]}
COORDINATOR_OPTIONS = ("--config", "--source-root", "--run-root")


def split_arguments(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split the leading coordinator arguments from the Snakemake arguments."""
    index = 1
    while index < len(argv):
        option = argv[index].split("=", 1)[0]
        if option not in COORDINATOR_OPTIONS:
            break
        index += 1 if "=" in argv[index] else 2
    return argv[:index], argv[index:]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=list(SNAKEMAKE_FLAGS))
    for option in COORDINATOR_OPTIONS:
        parser.add_argument(option, type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    coordinator_args, snakemake_args = split_arguments(
        sys.argv[1:] if argv is None else argv
    )
    args = build_parser().parse_args(coordinator_args)
    config = yaml.safe_load(args.config.read_text())
    if workflow_kind(config) != "preprocess":
        binary = snakemake_binary()
        os.execv(binary, [binary, *snakemake_args, *SNAKEMAKE_FLAGS[args.command]])
    if args.command == "unlock":
        print("Preprocess runs have no Snakemake metadata; nothing to unlock.")
        return 0
    try:
        if args.command == "dry-run":
            for step in plan_workflow(args.config, args.source_root, args.run_root):
                print(f"{step.status}\t{step.stage}\t{step.command or 'in-process'}")
            return 0
        run_workflow(args.config, args.source_root, args.run_root, ShellStepLauncher())
    except (StepFailed, WorkflowStateError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
