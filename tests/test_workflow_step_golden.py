"""Golden step commands of the MN5 Snakemake workflow.

Each case renders one run of a workflow kind, runs a Snakemake dry-run and
compares its shell commands with `tests/golden/workflow_steps/<case>.txt`.
The commands of a refactor must stay byte-identical.

Regenerate the files with `UPDATE_WORKFLOW_GOLDEN=1` only when a change of the
step commands is intended.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import re
import sys

import pytest
import yaml

from scripts.workflow import run_config
from tests.test_workflow_support import (
    REPO_ROOT,
    _run_workflow_dry_run,
    _workflow_config,
    _write_source_inventory,
)


GOLDEN_ROOT = Path(__file__).resolve().parent / "golden/workflow_steps"
TEMPLATES = REPO_ROOT / "workflow/config"
# The dependency contract lists every file of the source inventory, so the
# list changes when a file is added. The golden records the command without it.
HOST_PYTHON = re.compile(r"<HOST_BIN>/python3(?:\.\d+)?(?=\s|$)")
SOURCE_ARGUMENT = re.compile(r" --source <SOURCE_ROOT>/\S+")


def _template_config(name: str, tmp_path: Path) -> dict:
    """Return the template with the run values of a render, before derivation."""
    run_root = tmp_path / "run"
    base = _workflow_config(run_root, REPO_ROOT)
    config = run_config.load_template(TEMPLATES / name)
    config["run"] = base["run"]
    config["source"] = base["source"]
    config["container"] = base["container"]
    config["workflow"] = {
        **{k: v for k, v in base["workflow"].items() if k != "kind"},
        **config["workflow"],
    }
    config["dvc"] = {
        "remote": base["dvc"]["remote"],
        "cache": base["dvc"]["cache"],
        **config["dvc"],
    }
    return config


def _from_template(
    name: str, edit: Callable[[dict, Path], None] | None = None
) -> Callable[[Path], dict]:
    def build(tmp_path: Path) -> dict:
        config = _template_config(name, tmp_path)
        if edit is not None:
            edit(config, tmp_path)
        return run_config.derive_resources(config)

    return build


def _train_evidence(config: dict, tmp_path: Path) -> None:
    config["provenance"] = {"training_evidence_retention": "dvc"}


def _evaluate_checkpoint(config: dict, tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint/best_model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    config["evaluation"]["checkpoint"] = str(checkpoint)


def _reuse_evidence(config: dict, tmp_path: Path) -> None:
    config["ablation"]["reuse_evidence_dir"] = "/gpfs/evidence/previous"


def _preprocess_qa(config: dict, tmp_path: Path) -> None:
    config["workflow"]["target"] = "preprocess_qa"


def _ablation_suite(tmp_path: Path) -> dict:
    config = _template_config("mn5_ablation.yaml", tmp_path)
    config.pop("ablation")
    config["workflow"].update(kind="ablation_suite", target="ablation_suite")
    config["ablation_suite"] = {
        "closeout_signal_seconds": 1200,
        "studies": [
            {
                "study_name": study_name,
                "campaign": campaign,
                "workers": 4,
                "recover_stale_running": True,
                "sampler_seed": 52,
                "smoketest": False,
                "requeue_running": False,
            }
            for study_name, campaign in [
                (
                    "epiforecaster_ablation_smoke_v1",
                    "configs/campaigns/ablation_smoke_v1.yaml",
                ),
                (
                    "epiforecaster_ablation_v2",
                    "configs/campaigns/ablation_default_v2.yaml",
                ),
            ]
        ],
    }
    config["resources"]["allocation"].update(qos="acc_debug", runtime=120)
    return run_config.derive_resources(config)


# Case name -> (config builder, EPIFORECASTER_EXECUTION_MODE or None).
CASES: dict[str, tuple[Callable[[Path], dict], str | None]] = {
    "train": (_from_template("mn5_train.yaml"), None),
    "train_evaluate": (_from_template("mn5_train_smoke.yaml"), None),
    "train_dvc_evidence": (
        _from_template("mn5_train_smoke.yaml", _train_evidence),
        None,
    ),
    "evaluate": (_from_template("mn5_evaluate.yaml", _evaluate_checkpoint), None),
    "hpo": (_from_template("mn5.yaml"), None),
    "hpo_existing_allocation": (_from_template("mn5.yaml"), "existing-allocation"),
    "hpo_mps": (_from_template("mn5_hpo_core_v2.yaml"), None),
    "ablation": (_from_template("mn5_ablation.yaml"), None),
    "ablation_reuse_evidence": (
        _from_template("mn5_ablation.yaml", _reuse_evidence),
        None,
    ),
    "ablation_suite": (_ablation_suite, None),
    "crossval": (_from_template("mn5_crossval.yaml"), None),
    "preprocess_real": (_from_template("mn5_preprocess_real.yaml"), None),
    "preprocess_qa": (
        _from_template("mn5_preprocess_real.yaml", _preprocess_qa),
        None,
    ),
}


def _normalize(command: str, tmp_path: Path) -> str:
    replacements = [
        (str(Path(sys.executable).parent), "<HOST_BIN>"),
        (str(REPO_ROOT / ".venv/bin"), "<HOST_BIN>"),
        (str(tmp_path / "run"), "<RUN_ROOT>"),
        (str(tmp_path.resolve() / "run"), "<RUN_ROOT>"),
        (str(tmp_path), "<TMP>"),
        (str(tmp_path.resolve()), "<TMP>"),
        (str(REPO_ROOT), "<SOURCE_ROOT>"),
    ]
    for value, token in replacements:
        command = command.replace(value, token)
    # The venv names its interpreter python or python3; both are the host Python.
    command = HOST_PYTHON.sub("<HOST_BIN>/python", command)
    return SOURCE_ARGUMENT.sub("", command)


def _step_commands(stdout: str, tmp_path: Path) -> str:
    """Return the sorted `<rule>: <command>` lines of a dry-run."""
    entries: list[str] = []
    rule = None
    for line in stdout.splitlines():
        match = re.match(r"^(?:local)?rule (\w+):$", line)
        if match:
            rule = match.group(1)
        elif line.startswith("Shell command: "):
            command = line.removeprefix("Shell command: ")
            entries.append(f"{rule}: {_normalize(command, tmp_path)}")
    return "".join(f"{entry}\n" for entry in sorted(entries))


@pytest.mark.integration
@pytest.mark.parametrize("case", sorted(CASES))
def test_step_commands_match_golden(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, execution_mode = CASES[case]
    if execution_mode is None:
        monkeypatch.delenv("EPIFORECASTER_EXECUTION_MODE", raising=False)
    else:
        monkeypatch.setenv("EPIFORECASTER_EXECUTION_MODE", execution_mode)
    run_root = tmp_path / "run"
    config = build(tmp_path)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode == 0, result.stdout + result.stderr
    commands = _step_commands(result.stdout, tmp_path)
    assert commands
    golden = GOLDEN_ROOT / f"{case}.txt"
    if os.environ.get("UPDATE_WORKFLOW_GOLDEN") == "1":
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(commands)
    assert commands == golden.read_text()
