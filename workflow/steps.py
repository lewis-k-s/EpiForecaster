"""Step commands of the modular Snakemake DAG.

A step is one Slurm step in the run's allocation that runs a stage, or one part
of a stage, in the container. `StepBuilder` is bound to the run one time in the
Snakefile and has one method per step shape.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shlex
from typing import Any, Literal


CONTAINER_RUN = Path("/workspace/run")
CONTAINER_SOURCE = Path("/workspace/source")


@dataclass(frozen=True)
class StepBuilder:
    """Build the shell command of each step shape for one run."""

    run_root: Path
    source_root: Path
    sif: str
    dvc_remote: str
    dvc_cache: str
    cpus_per_task: int
    mps_clients_per_gpu: int
    execution_mode: str | None

    @classmethod
    def for_run(cls, config: dict[str, Any], allocation: dict[str, Any]) -> StepBuilder:
        """Bind the builder to a rendered config and its validated allocation."""
        return cls(
            run_root=Path(config["run"]["root"]),
            source_root=Path(config["run"]["source_root"]),
            sif=str(config["container"]["sif"]),
            dvc_remote=str(config["dvc"]["remote"]),
            dvc_cache=str(config["dvc"]["cache"]),
            cpus_per_task=int(allocation["cpus_per_task"]),
            mps_clients_per_gpu=int(allocation["mps_clients_per_gpu"]),
            execution_mode=os.environ.get("EPIFORECASTER_EXECUTION_MODE"),
        )

    def container_path(self, host_path: Path) -> Path:
        """Return the container path of a path under the host run root."""
        return CONTAINER_RUN / host_path.relative_to(self.run_root)

    def gpu_step(
        self, command: str, *arguments: object, source_root: bool = False
    ) -> str:
        """Run a `run_support` command on one GPU with staged data."""
        container = self._container_command(
            _run_support_arguments(command, arguments, source_root),
            stage_data=True,
            nv=True,
            cpus=self.cpus_per_task,
        )
        return self._slurm_step(container, self.cpus_per_task, gpu=True)

    def cpu_step(
        self,
        command: str,
        *arguments: object,
        source_root: bool = False,
        stage_data: bool = False,
        input_paths: tuple[str, ...] = (),
    ) -> str:
        """Run a `run_support` command without a GPU."""
        container = self._container_command(
            _run_support_arguments(command, arguments, source_root),
            stage_data=stage_data,
            cpus=self.cpus_per_task,
            input_paths=input_paths,
        )
        return self._slurm_step(container, self.cpus_per_task, gpu=False)

    def dvc_step(
        self,
        command: str,
        *arguments: object,
        mode: Literal["pull", "push"],
        source_root: bool = False,
        cpus: int | None = None,
        promotion_root: str | None = None,
    ) -> str:
        """Run a `run_support` command that pulls from or pushes to DVC.

        A push gives `--promotion-root` to the container only when the root is
        outside the run root, because the run root is already bound.
        """
        if promotion_root is not None and mode != "push":
            raise ValueError("Only a DVC push step takes a promotion root")
        step_cpus = self.cpus_per_task if cpus is None else cpus
        container = self._container_command(
            _run_support_arguments(command, arguments, source_root),
            dvc_mode=mode,
            cpus=step_cpus,
            promotion_root=promotion_root,
        )
        return self._slurm_step(container, step_cpus, gpu=False)

    def worker_launch(
        self, arguments: list[object], *, workers: int, worker_group: str
    ) -> str:
        """Start `workers` parallel study workers that run `arguments`."""
        return shlex.join(
            [
                str(self.source_root / "scripts/workflow/launch_parallel_workers.sh"),
                "--run-root",
                str(self.run_root),
                "--source-root",
                str(self.source_root),
                "--sif",
                self.sif,
                "--workers",
                str(workers),
                "--cpus-per-task",
                str(self.cpus_per_task),
                "--worker-group",
                worker_group,
                "--mps-clients-per-gpu",
                str(self.mps_clients_per_gpu),
                "--",
                *[str(value) for value in arguments],
            ]
        )

    def _container_command(
        self,
        arguments: list[object],
        *,
        cpus: int,
        stage_data: bool = False,
        nv: bool = False,
        dvc_mode: Literal["pull", "push"] | None = None,
        promotion_root: str | None = None,
        input_paths: tuple[str, ...] = (),
    ) -> str:
        command = [
            str(self.source_root / "scripts/workflow/mn5_container_exec.sh"),
            "--run-root",
            str(self.run_root),
            "--source-root",
            str(self.source_root),
            "--sif",
            self.sif,
        ]
        if dvc_mode is not None:
            command.extend(
                [
                    "--dvc-mode",
                    dvc_mode,
                    "--dvc-remote",
                    self.dvc_remote,
                    "--dvc-cache",
                    self.dvc_cache,
                ]
            )
            if dvc_mode == "push" and promotion_root is not None:
                resolved_run_root = self.run_root.resolve()
                resolved_promotion_root = Path(promotion_root).resolve()
                if not resolved_promotion_root.is_relative_to(resolved_run_root):
                    command.extend(["--promotion-root", promotion_root])
        for input_path in input_paths:
            command.extend(["--input-path", str(input_path)])
        if stage_data:
            command.append("--stage-data")
        if nv:
            command.append("--nv")
        command.extend(["--cpus", str(cpus)])
        command.extend(["--", *[str(value) for value in arguments]])
        return shlex.join(command)

    def _slurm_step(self, command: str, cpus_per_task: int, *, gpu: bool) -> str:
        step = [
            "srun",
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={cpus_per_task}",
            "--exact",
            "--kill-on-bad-exit=1",
        ]
        if self.execution_mode == "existing-allocation":
            step.append("--cpu-bind=none")
        if gpu:
            step.append("--gpus-per-task=1")
        return f"{shlex.join(step)} {command}"


def _run_support_arguments(
    command: str, arguments: tuple[object, ...], source_root: bool
) -> list[object]:
    """Return the `run_support` argument list of one stage command.

    `source_root` puts `--source-root` between `--config` and `--run-root`.
    """
    prefix: list[object] = [
        "python",
        "-m",
        "scripts.workflow.run_support",
        command,
        "--config",
        CONTAINER_RUN / "config.yaml",
    ]
    if source_root:
        prefix.extend(["--source-root", CONTAINER_SOURCE])
    return [*prefix, "--run-root", CONTAINER_RUN, *arguments]


def hpo_worker_arguments(config: dict[str, Any]) -> list[object]:
    options = config["optuna"]
    study_name = str(options["study_name"])
    arguments: list[object] = [
        "python",
        "-m",
        "scripts.hpo.hpsearch_worker",
        "--config",
        CONTAINER_SOURCE / str(options["base_config"]),
        "--study-name",
        study_name,
        "--journal-file",
        CONTAINER_RUN / "optuna" / f"{study_name}.journal",
        "--run-root",
        CONTAINER_RUN / "optuna/trials",
        "--n-trials",
        int(options["trials_per_worker"]),
        "--timeout-s",
        int(options["timeout_s"]),
        "--epochs",
        int(options["epochs"]),
        "--seed",
        int(options["seed"]),
        "--sampler",
        options["sampler"],
        "--pruning-start-epoch",
        int(options["pruning_start_epoch"]),
        "--pruning-startup-trials",
        int(options["pruning_startup_trials"]),
        "--search-space",
        options["search_space"],
    ]
    if options.get("max_batches") is not None:
        arguments.extend(["--max-batches", int(options["max_batches"])])
    for override in options.get("overrides", []):
        arguments.extend(["--override", str(override)])
    arguments.extend(["--override", "training.run_final_evaluation=false"])
    if options.get("sample_training_loss_objective", False):
        arguments.append("--sample-training-loss-objective")
    return arguments


def ablation_worker_arguments(
    config: dict[str, Any], options: dict[str, Any] | None = None
) -> list[object]:
    study = config["ablation"] if options is None else options
    study_name = str(study["study_name"])
    arguments: list[object] = [
        "python",
        "-m",
        "scripts.hpo.ablation_worker",
        "--campaign",
        CONTAINER_SOURCE / str(study["campaign"]),
        "--study-name",
        study_name,
        "--journal-file",
        CONTAINER_RUN / "optuna" / f"{study_name}.journal",
        "--run-root",
        CONTAINER_RUN / "outputs/training",
        "--timeout-s",
        int(study["timeout_s"]),
        "--seed",
        int(study["sampler_seed"]),
    ]
    if study.get("trials_per_worker") is not None:
        arguments.extend(["--n-trials", int(study["trials_per_worker"])])
    if study.get("smoketest", False):
        arguments.append("--smoketest")
    if study.get("requeue_running", False):
        arguments.append("--requeue-running")
    if study.get("reuse_receipt") is not None:
        arguments.extend(
            [
                "--reuse-receipt",
                CONTAINER_SOURCE / str(study["reuse_receipt"]),
                "--run-manifest",
                CONTAINER_RUN / "manifest.yaml",
            ]
        )
    if study.get("recover_stale_running", False):
        arguments.append("--recover-stale-running")
    return arguments
