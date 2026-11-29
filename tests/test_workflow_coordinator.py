from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.workflow import coordinator, run_config, run_support
from scripts.workflow.coordinator import (
    PlannedStep,
    ShellStepLauncher,
    StepFailed,
    WorkflowStateError,
    build_pipeline,
    plan_workflow,
    run_workflow,
)
from tests.test_workflow_support import (
    REPO_ROOT,
    _run_workflow_dry_run,
    _workflow_mode_config,
    _write_source_inventory,
)

TEMPLATE = (
    REPO_ROOT / "workflow/config/mn5_preprocess_sirhd_v1_a97c812_reactive_n100.yaml"
)
STEP_STAGES = ["stage_data", "preprocess_dataset", "publish_preprocessed"]


class FakeLauncher:
    """Record each step and write its outputs, or fail one named stage."""

    def __init__(self, fail_stage: str | None = None) -> None:
        self.fail_stage = fail_stage
        self.stages: list[str] = []

    def run(self, step: PlannedStep) -> None:
        self.stages.append(step.stage)
        assert step.log is not None
        if step.stage == self.fail_stage:
            raise StepFailed(step.stage, 3, step.log)
        for output in step.outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("{}\n")


def _preprocess_run(tmp_path: Path, publish: bool = True) -> Path:
    run_root = tmp_path / "run"
    config = _workflow_mode_config("preprocess", run_root)
    template = run_config.load_template(TEMPLATE)
    config["workflow"].update(template["workflow"])
    config["dvc"].update(template["dvc"])
    for key in ["preprocessing", "resources"]:
        config[key] = template[key]
    config["preprocessing"]["publish"] = publish
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)
    return config_path


@pytest.fixture
def prepare_calls(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []

    def fake_prepare(config_path: Path, source_root: Path, run_root: Path) -> Path:
        calls.append(run_root)
        (run_root / ".state").mkdir(parents=True, exist_ok=True)
        (run_root / ".state/prepared.done").write_text("{}\n")
        (run_root / "manifest.yaml").write_text("{}\n")
        return run_root / "manifest.yaml"

    monkeypatch.setattr(run_support, "prepare_run", fake_prepare)
    return calls


def _run(config_path: Path, launcher: FakeLauncher) -> Path:
    run_root = config_path.parent
    return run_workflow(config_path, REPO_ROOT, run_root, launcher)


@pytest.mark.parametrize(
    ("publish", "steps", "terminal"),
    [
        (True, STEP_STAGES, "outputs/preprocessing/publication/receipt.json"),
        (False, STEP_STAGES[:2], "outputs/preprocessing/.preprocessed.done"),
    ],
)
def test_run_orders_stages_and_completes_with_the_publish_terminal(
    tmp_path: Path,
    prepare_calls: list[Path],
    publish: bool,
    steps: list[str],
    terminal: str,
) -> None:
    config_path = _preprocess_run(tmp_path, publish)
    launcher = FakeLauncher()

    marker = _run(config_path, launcher)

    run_root = config_path.parent
    assert launcher.stages == steps
    assert len(prepare_calls) == 1
    for stage in ("data", "preprocessing"):
        contract = json.loads(
            (run_root / f".state/dependencies/{stage}.json").read_text()
        )
        assert contract["stage"] == stage
    record = json.loads(marker.read_text())
    assert record["workflow_target"] == "preprocess"
    assert record["terminal_artifact"] == str(run_root / terminal)
    expected = ["prepare_run", "dependencies", *steps, "complete_workflow"]
    order = [
        function.output_name
        for function in build_pipeline("preprocess", publish).sorted_functions
    ]
    assert order == expected


def test_build_pipeline_rejects_kinds_outside_the_pilot() -> None:
    with pytest.raises(ValueError, match="only preprocess"):
        build_pipeline("train", True)


def test_complete_run_skips_every_stage(
    tmp_path: Path, prepare_calls: list[Path]
) -> None:
    config_path = _preprocess_run(tmp_path)
    _run(config_path, FakeLauncher())
    launcher = FakeLauncher()

    _run(config_path, launcher)

    assert launcher.stages == []
    assert len(prepare_calls) == 1
    plan = plan_workflow(config_path, REPO_ROOT, config_path.parent)
    assert {step.status for step in plan} == {"skip"}


def test_partial_step_outputs_fail_and_name_the_paths(
    tmp_path: Path, prepare_calls: list[Path]
) -> None:
    config_path = _preprocess_run(tmp_path)
    run_root = config_path.parent
    (run_root / ".state/data_manifest.json").write_text("{}\n")
    launcher = FakeLauncher()

    with pytest.raises(WorkflowStateError) as raised:
        _run(config_path, launcher)

    message = str(raised.value)
    assert "stage_data" in message
    assert str(run_root / ".state/data_manifest.json") in message
    assert str(run_root / ".state/data_staged.done") in message
    assert launcher.stages == []
    assert not (run_root / ".state/workflow.done").exists()


def test_preprocessing_runs_again_when_its_marker_is_missing(
    tmp_path: Path, prepare_calls: list[Path]
) -> None:
    config_path = _preprocess_run(tmp_path, publish=False)
    run_root = config_path.parent
    (run_root / "outputs/preprocessing").mkdir(parents=True)
    (run_root / "outputs/preprocessing/qa.json").write_text("{}\n")
    launcher = FakeLauncher()

    _run(config_path, launcher)

    assert launcher.stages == ["stage_data", "preprocess_dataset"]


def test_missing_dataset_with_its_marker_runs_the_restoring_step(
    tmp_path: Path, prepare_calls: list[Path]
) -> None:
    config_path = _preprocess_run(tmp_path, publish=False)
    run_root = config_path.parent
    _run(config_path, FakeLauncher())
    (run_root / ".state/workflow.done").unlink()
    dataset = next((run_root / "outputs/preprocessing").glob("*.zarr.zip"))
    dataset.unlink()
    launcher = FakeLauncher()

    _run(config_path, launcher)

    assert launcher.stages == ["preprocess_dataset"]
    assert dataset.is_file()
    assert (run_root / ".state/workflow.done").is_file()


def test_changed_dependency_fingerprint_is_an_integrity_error(
    tmp_path: Path, prepare_calls: list[Path]
) -> None:
    config_path = _preprocess_run(tmp_path)
    run_root = config_path.parent
    launcher = FakeLauncher(fail_stage="stage_data")
    with pytest.raises(StepFailed):
        _run(config_path, launcher)
    contract_path = run_root / ".state/dependencies/preprocessing.json"
    contract = json.loads(contract_path.read_text())
    contract["fingerprint"] = "0" * 64
    contract_path.write_text(json.dumps(contract))
    launcher = FakeLauncher()

    with pytest.raises(WorkflowStateError, match="fingerprint"):
        _run(config_path, launcher)

    assert launcher.stages == []


def test_failed_step_stops_the_run_and_rerun_finishes_the_rest(
    tmp_path: Path, prepare_calls: list[Path]
) -> None:
    config_path = _preprocess_run(tmp_path)
    run_root = config_path.parent
    failing = FakeLauncher(fail_stage="preprocess_dataset")

    with pytest.raises(StepFailed) as raised:
        _run(config_path, failing)

    assert raised.value.exit_code == 3
    assert failing.stages == ["stage_data", "preprocess_dataset"]
    assert not (run_root / ".state/workflow.done").exists()
    assert not (run_root / "outputs/preprocessing/publication").exists()

    launcher = FakeLauncher()
    _run(config_path, launcher)

    assert launcher.stages == ["preprocess_dataset", "publish_preprocessed"]
    assert len(prepare_calls) == 1
    assert (run_root / ".state/workflow.done").is_file()


def test_missing_output_after_a_step_is_an_error(
    tmp_path: Path, prepare_calls: list[Path]
) -> None:
    class SilentLauncher(FakeLauncher):
        def run(self, step: PlannedStep) -> None:
            self.stages.append(step.stage)

    config_path = _preprocess_run(tmp_path)

    with pytest.raises(WorkflowStateError, match="did not write outputs"):
        _run(config_path, SilentLauncher())


def test_plan_launches_publication_as_a_host_slurm_step(tmp_path: Path) -> None:
    config_path = _preprocess_run(tmp_path)

    plan = plan_workflow(config_path, REPO_ROOT, config_path.parent)

    assert [step.stage for step in plan] == [
        "prepare_run",
        "dependencies",
        *STEP_STAGES,
        "complete_workflow",
    ]
    assert {step.status for step in plan} == {"run"}
    assert sum("publish-preprocessed" in (step.command or "") for step in plan) == 1
    publication = next(step for step in plan if step.stage == "publish_preprocessed")
    assert publication.command is not None
    assert publication.command.startswith("srun ")
    assert "--cpus-per-task=64" in publication.command
    assert "--gpus-per-task" not in publication.command
    assert "publish-preprocessed" in publication.command
    assert publication.log == config_path.parent / "logs/publish_preprocessed.log"


def test_shell_launcher_writes_the_log_and_raises_on_failure(tmp_path: Path) -> None:
    log = tmp_path / "logs/step.log"
    launcher = ShellStepLauncher()
    launcher.run(PlannedStep("ok", "run", "echo out; echo err >&2", log, ()))
    assert log.read_text() == "out\nerr\n"

    with pytest.raises(StepFailed) as raised:
        launcher.run(PlannedStep("bad", "run", "echo failed; exit 7", log, ()))

    assert (raised.value.stage, raised.value.exit_code) == ("bad", 7)
    assert raised.value.log_path == log
    assert log.read_text() == "failed\n"


def test_cli_unlock_is_a_no_op_for_preprocess(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _preprocess_run(tmp_path)
    paths = [
        "--config",
        str(config_path),
        "--source-root",
        str(REPO_ROOT),
        "--run-root",
        str(config_path.parent),
    ]

    assert coordinator.main(["unlock", *paths, "--cores", "8"]) == 0

    assert "no Snakemake metadata" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "flags"),
    [("run", []), ("dry-run", ["--dry-run"]), ("unlock", ["--unlock"])],
)
def test_cli_execs_the_configured_snakemake_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, flags: list[str]
) -> None:
    config_path = tmp_path / "config.yaml"
    binary = "/opt/tooling/bin/snakemake"
    config_path.write_text(
        yaml.safe_dump({"workflow": {"kind": "train", "snakemake_bin": binary}})
    )
    calls: list[tuple[str, list[str]]] = []

    def fake_execv(path: str, args: list[str]) -> None:
        calls.append((path, args))
        raise SystemExit(0)

    monkeypatch.setattr(coordinator.os, "execv", fake_execv)
    paths = ["--config", str(config_path), "--source-root", "/s", "--run-root", "/r"]
    snakemake_args = ["--snakefile", "/s/workflow/Snakefile", "--resources", "gpu=2"]

    with pytest.raises(SystemExit):
        coordinator.main([command, *paths, *snakemake_args])

    assert calls == [(binary, [binary, *snakemake_args, *flags])]


def test_publish_must_be_boolean(tmp_path: Path) -> None:
    config = yaml.safe_load(_preprocess_run(tmp_path).read_text())
    assert run_config.preprocessing_publish(config) is True
    del config["preprocessing"]["publish"]
    assert run_config.preprocessing_publish(config) is True
    config["preprocessing"]["publish"] = "false"

    with pytest.raises(ValueError, match="preprocessing.publish must be Boolean"):
        run_config.validate_workflow_contract(config)


@pytest.mark.integration
def test_snakefile_rejects_preprocess_runs(tmp_path: Path) -> None:
    config_path = _preprocess_run(tmp_path)

    result = _run_workflow_dry_run(config_path, config_path.parent, tmp_path / "home")

    assert result.returncode != 0
    assert "runs through the pipefunc coordinator" in result.stdout + result.stderr
