"""Unit tests of the workflow step builder."""

from __future__ import annotations

from pathlib import Path
import shlex

import pytest

from workflow.steps import StepBuilder


RUN_ROOT = Path("/runs/test-run")
SOURCE_ROOT = Path("/runs/test-run/source")
EXEC = "/runs/test-run/source/scripts/workflow/mn5_container_exec.sh"
CONTAINER_PREFIX = [
    EXEC,
    "--run-root",
    "/runs/test-run",
    "--source-root",
    "/runs/test-run/source",
    "--sif",
    "/containers/runtime.sif",
]
SRUN = [
    "srun",
    "--nodes=1",
    "--ntasks=1",
    "--cpus-per-task=20",
    "--exact",
    "--kill-on-bad-exit=1",
]


def _steps(**changes: object) -> StepBuilder:
    fields: dict[str, object] = {
        "run_root": RUN_ROOT,
        "source_root": SOURCE_ROOT,
        "sif": "/containers/runtime.sif",
        "dvc_remote": "/dvc/storage",
        "dvc_cache": "/dvc/cache",
        "cpus_per_task": 20,
        "mps_clients_per_gpu": 1,
        "execution_mode": None,
    }
    fields.update(changes)
    return StepBuilder(**fields)  # type: ignore[arg-type]


def _run_support(command: str, *arguments: str, source_root: bool = False) -> list:
    prefix = [
        "python",
        "-m",
        "scripts.workflow.run_support",
        command,
        "--config",
        "/workspace/run/config.yaml",
    ]
    if source_root:
        prefix += ["--source-root", "/workspace/source"]
    return [*prefix, "--run-root", "/workspace/run", *arguments]


def test_gpu_step_runs_on_one_gpu_with_staged_data() -> None:
    command = _steps().gpu_step("train", source_root=True)

    assert shlex.split(command) == [
        *SRUN,
        "--gpus-per-task=1",
        *CONTAINER_PREFIX,
        "--stage-data",
        "--nv",
        "--cpus",
        "20",
        "--",
        *_run_support("train", source_root=True),
    ]


def test_cpu_step_has_no_gpu_and_takes_input_paths() -> None:
    command = _steps().cpu_step(
        "finalize-ablation",
        "--journal",
        "/workspace/run/optuna/study.journal",
        stage_data=True,
        input_paths=("/gpfs/evidence",),
    )

    assert shlex.split(command) == [
        *SRUN,
        *CONTAINER_PREFIX,
        "--input-path",
        "/gpfs/evidence",
        "--stage-data",
        "--cpus",
        "20",
        "--",
        *_run_support(
            "finalize-ablation", "--journal", "/workspace/run/optuna/study.journal"
        ),
    ]


def test_dvc_pull_step_uses_explicit_cpu_count() -> None:
    command = _steps().dvc_step("stage-data", mode="pull", source_root=True, cpus=1)

    assert shlex.split(command) == [
        *[
            part if part != "--cpus-per-task=20" else "--cpus-per-task=1"
            for part in SRUN
        ],
        *CONTAINER_PREFIX,
        "--dvc-mode",
        "pull",
        "--dvc-remote",
        "/dvc/storage",
        "--dvc-cache",
        "/dvc/cache",
        "--cpus",
        "1",
        "--",
        *_run_support("stage-data", source_root=True),
    ]


@pytest.mark.parametrize(
    ("promotion_root", "expected"),
    [
        ("/runs/test-run/evidence", None),
        ("/runs/test-run", None),
        ("/gpfs/promoted", "/gpfs/promoted"),
        ("/runs/test-run-other", "/runs/test-run-other"),
    ],
)
def test_dvc_push_binds_promotion_root_only_outside_the_run(
    promotion_root: str, expected: str | None
) -> None:
    parts = shlex.split(
        _steps().dvc_step("promote", mode="push", promotion_root=promotion_root)
    )

    if expected is None:
        assert "--promotion-root" not in parts
    else:
        assert parts[parts.index("--promotion-root") + 1] == expected
        assert parts.index("--promotion-root") < parts.index("--cpus")


def test_dvc_pull_rejects_promotion_root() -> None:
    with pytest.raises(ValueError, match="promotion root"):
        _steps().dvc_step("stage-data", mode="pull", promotion_root="/gpfs/promoted")


def test_worker_launch_uses_run_cpus_and_mps_clients() -> None:
    command = _steps(mps_clients_per_gpu=2).worker_launch(
        ["python", "-m", "scripts.hpo.hpsearch_worker", Path("/workspace/x")],
        workers=8,
        worker_group="hpo",
    )

    assert shlex.split(command) == [
        "/runs/test-run/source/scripts/workflow/launch_parallel_workers.sh",
        "--run-root",
        "/runs/test-run",
        "--source-root",
        "/runs/test-run/source",
        "--sif",
        "/containers/runtime.sif",
        "--workers",
        "8",
        "--cpus-per-task",
        "20",
        "--worker-group",
        "hpo",
        "--mps-clients-per-gpu",
        "2",
        "--",
        "python",
        "-m",
        "scripts.hpo.hpsearch_worker",
        "/workspace/x",
    ]


def test_execution_mode_field_controls_cpu_binding() -> None:
    batch = shlex.split(_steps().cpu_step("cleanup-study"))
    attached = shlex.split(
        _steps(execution_mode="existing-allocation").gpu_step("train")
    )

    assert "--cpu-bind=none" not in batch
    assert attached[: len(SRUN) + 2] == [*SRUN, "--cpu-bind=none", "--gpus-per-task=1"]


def test_for_run_reads_the_run_and_the_execution_mode_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = {
        "run": {"root": str(RUN_ROOT), "source_root": str(SOURCE_ROOT)},
        "container": {"sif": "/containers/runtime.sif"},
        "dvc": {"remote": "/dvc/storage", "cache": "/dvc/cache"},
    }
    allocation = {"cpus_per_task": 20, "mps_clients_per_gpu": 2}
    monkeypatch.setenv("EPIFORECASTER_EXECUTION_MODE", "existing-allocation")

    steps = StepBuilder.for_run(config, allocation)
    monkeypatch.delenv("EPIFORECASTER_EXECUTION_MODE")

    assert steps == _steps(mps_clients_per_gpu=2, execution_mode="existing-allocation")
    assert "--cpu-bind=none" in steps.cpu_step("cleanup-study")
