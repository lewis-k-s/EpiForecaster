from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
import tomllib
from importlib.metadata import version
from collections.abc import Callable
from pathlib import Path

import optuna
import pytest
import torch
import yaml

from scripts.hpo.trial_artifacts import (
    BEST_MODEL_PATH_ATTR,
    BEST_MODEL_SHA256_ATTR,
    TRAINING_DYNAMICS_MANIFEST_ATTR,
    TRAINING_DYNAMICS_MANIFEST_SHA256_ATTR,
    TRAINING_DYNAMICS_STATUS_ATTR,
    TRIAL_DIR_ATTR,
    best_model_path,
    trial_directory,
)
from scripts.workflow import (
    dvc_workspace,
    pinned_inputs,
    run_config,
    run_plan,
    run_support,
)
from tests.dvc_test_helpers import publish_pointer, remote_object
from workflow.steps import StepBuilder
from training.training_dynamics import (
    TrainingDynamicsWriter,
    load_training_dynamics_identity,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _training_paths(config: dict, run_root: Path) -> tuple[Path, Path]:
    """Return the checkpoint and the model root of a train config."""
    training = config["training"]
    paths = run_plan.training_paths(
        run_root,
        training["experiment_name"],
        training["model_id"],
        retain_evidence=False,
    )
    return paths.checkpoint, paths.model_root


def _complete_training_dynamics(model_root: Path) -> dict[str, object]:
    writer = TrainingDynamicsWriter(
        model_root,
        progress_log_frequency=10,
        grad_norm_log_frequency=10,
        mobility_enabled=True,
    )
    writer.append(step=0, epoch=0, values={"loss_train_step": 1.0})
    writer.finalize("complete")
    return load_training_dynamics_identity(model_root)


def _workflow_shell_source(tmp_path: Path) -> str:
    """Return Bash that sources the dispatcher with an isolated test config."""
    config = tmp_path / "mn5.conf"
    config.write_text(
        "\n".join(
            [
                "COMPUTE_HOST=fake-compute",
                "TRANSFER_HOST=fake-transfer",
                "CONTAINER_NETWORK_HOST=fake-network",
                f"REMOTE_WORKFLOW_RUN_ROOT={tmp_path / 'remote-runs'}",
                f"REMOTE_WORKFLOW_TOOLING_ROOT={tmp_path / 'tooling'}",
                f"REMOTE_CONTAINER_SIF={tmp_path / 'runtime.sif'}",
                f"DVC_REMOTE_PATH={tmp_path / 'dvc-remote'}",
                f"DVC_CACHE_PATH={tmp_path / 'dvc-cache'}",
            ]
        )
        + "\n"
    )
    dispatcher = REPO_ROOT / "scripts/workflow/mn5_workflow.sh"
    return (
        f"export CLUSTER_CONF={shlex.quote(str(config))}\n"
        f"source {shlex.quote(str(dispatcher))}\n"
    )


def _write_pointer(
    source_root: Path,
    relative: str,
    *,
    md5: str,
    output_name: str,
) -> None:
    path = source_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "outs": [
                    {
                        "md5": md5,
                        "size": 10,
                        "nfiles": 2,
                        "hash": "md5",
                        "path": output_name,
                    }
                ]
            },
            sort_keys=False,
        )
    )


def test_ablation_smoke_uses_bounded_declarative_matrix() -> None:
    smoke = run_config.load_template(
        REPO_ROOT / "workflow/config/mn5_ablation_smoke.yaml"
    )

    assert smoke["workflow"] == {"kind": "ablation"}
    assert smoke["ablation"] == {
        "study_name": "epiforecaster_ablation_smoke_v1",
        "campaign": "configs/campaigns/ablation_smoke_v1.yaml",
        "workers": 2,
        "trials_per_worker": 4,
        "closeout_signal_seconds": 300,
        "sampler_seed": 42,
        "smoketest": True,
        "requeue_running": False,
        "recover_stale_running": True,
    }
    assert smoke["resources"]["allocation"] == {"qos": "acc_bscls", "runtime": 60}
    rendered = run_config.derive_resources(smoke)
    assert rendered["ablation"]["timeout_s"] == 3300
    assert rendered["resources"]["allocation"] == {
        "account": "bsc08",
        "partition": "acc",
        "qos": "acc_bscls",
        "nodes": 1,
        "tasks": 2,
        "cpus_per_task": 20,
        "gres": "gpu:2",
        "runtime": 60,
        "mps_clients_per_gpu": 1,
    }


def test_coverage_smoke_exercises_full_campaign_subset() -> None:
    smoke = run_config.load_template(
        REPO_ROOT / "workflow/config/mn5_ablation_coverage_smoke.yaml"
    )

    assert smoke["workflow"] == {"kind": "ablation"}
    assert smoke["ablation"] == {
        "study_name": "epiforecaster_ablation_default_smoke_v2",
        "campaign": "configs/campaigns/ablation_default_v2.yaml",
        "workers": 2,
        "closeout_signal_seconds": 600,
        "sampler_seed": 42,
        "smoketest": True,
        "requeue_running": False,
        "recover_stale_running": True,
    }
    assert smoke["resources"]["allocation"] == {"qos": "acc_bscls", "runtime": 110}
    rendered = run_config.derive_resources(smoke)
    assert rendered["ablation"]["timeout_s"] == 6000
    assert rendered["resources"]["allocation"] == {
        "account": "bsc08",
        "partition": "acc",
        "qos": "acc_bscls",
        "nodes": 1,
        "tasks": 2,
        "cpus_per_task": 20,
        "gres": "gpu:2",
        "runtime": 110,
        "mps_clients_per_gpu": 1,
    }


def test_ablation_timeout_reserves_the_declared_slurm_closeout() -> None:
    template = run_config.load_template(REPO_ROOT / "workflow/config/mn5_ablation.yaml")
    config = run_config.derive_resources(template)

    assert run_config.validate_mn5_allocation(config)["runtime"] == 420
    assert config["ablation"]["timeout_s"] == 420 * 60 - 3600

    template["ablation"]["timeout_s"] = 21600
    with pytest.raises(ValueError, match="ablation.timeout_s is derived"):
        run_config.derive_resources(template)

    template["ablation"].pop("timeout_s")
    template["resources"]["allocation"]["runtime"] = 60
    with pytest.raises(ValueError, match="runtime must exceed"):
        run_config.derive_resources(template)


def _workflow_config(run_root: Path, source_root: Path) -> dict:
    resources = {
        "allocation": {
            "account": "bsc08",
            "partition": "acc",
            "qos": "acc_bscls",
            "nodes": 1,
            "tasks": 4,
            "cpus_per_task": 20,
            "gres": "gpu:4",
            "runtime": 60,
            "mps_clients_per_gpu": 1,
        }
    }
    return {
        "run": {
            "id": "test-run",
            "root": str(run_root),
            "source_root": str(source_root),
        },
        "source": {
            "git_sha": "a" * 40,
            "git_branch": "test",
            "dirty": False,
            "git_status": [],
            "dirty_patch_sha256": "b" * 64,
            "source_snapshot_sha256": "c" * 64,
            "source_file_count": 3,
        },
        "container": {
            "sif": "/containers/runtime.sif",
            "digest": f"sha256:{'d' * 64}",
        },
        "workflow": {
            "kind": "hpo",
            "tooling_key": "workflow-key",
            "snakemake_bin": "/tooling/bin/snakemake",
            "snakemake_version": version("snakemake"),
            "execution_mode": "single-node-preallocated",
        },
        "dvc": {
            "remote": str(run_root / "dvc-project/storage"),
            "cache": str(run_root / "dvc-project/cache"),
            "targets": [
                "data/files/raw.zarr.dvc",
                "data/processed/processed.zarr.dvc",
            ],
        },
        "optuna": {
            "study_name": "test-study",
            "base_config": "configs/production_only/train_epifor_mn5_full.yaml",
            "workers": 4,
            "trials_per_worker": 1,
            "timeout_s": 60,
            "epochs": 1,
            "seed": 42,
            "sampler": "random",
            "pruning_start_epoch": 1,
            "pruning_startup_trials": 2,
            "search_space": "default",
            "overrides": [],
        },
        "evaluation": {
            "enabled": True,
            "split": "test",
            "granular": False,
            "research_outputs": False,
            "overrides": [],
        },
        "provenance": {"training_evidence_retention": "run"},
        "promotion": {"root": str(run_root / "promoted")},
        "resources": resources,
    }


def _write_published_run_contract(
    run_root: Path,
    config_path: Path,
    config: dict,
) -> str:
    state = run_root / ".state"
    state.mkdir(parents=True, exist_ok=True)
    dispatch = state / "dispatch.tsv"
    dispatch.write_text("schema_version\t2\n")
    dispatch_sha256 = run_support.sha256_file(dispatch)
    (state / "dispatch.tsv.sha256").write_text(f"{dispatch_sha256}  dispatch.tsv\n")
    (state / "published.done").write_text(
        "\n".join(
            [
                "schema_version=1",
                f"run_id={config['run']['id']}",
                f"source_snapshot_sha256={config['source']['source_snapshot_sha256']}",
                f"config_sha256={run_support.sha256_file(config_path)}",
                f"tooling_key={config['workflow']['tooling_key']}",
                "",
            ]
        )
    )
    return dispatch_sha256


def test_source_snapshot_tracks_nonignored_worktree_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo)
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / "tracked.txt").write_text("tracked\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "initial"], cwd=repo, check=True)
    (repo / "untracked.txt").write_text("untracked\n")
    (repo / "ignored.txt").write_text("ignored\n")

    identity = run_config.git_identity(repo)

    assert identity["dirty"] is True
    assert identity["files"] == [
        Path(".gitignore"),
        Path("tracked.txt"),
        Path("untracked.txt"),
    ]
    original_digest = identity["source_snapshot_sha256"]
    (repo / "untracked.txt").write_text("changed\n")
    assert run_config.git_identity(repo)["source_snapshot_sha256"] != original_digest


def test_relocatable_bundle_keeps_dvc_pointer_but_excludes_payload(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("data/input.bin\n")
    (repo / "workflow").mkdir()
    (repo / "workflow/Snakefile").write_text("rule all:\n    input: []\n")
    _write_pointer(
        repo,
        "data/input.bin.dvc",
        md5="input-md5",
        output_name="input.bin",
    )
    (repo / "data/input.bin").write_bytes(b"vendored data")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    config = {"dvc": {"targets": ["data/input.bin.dvc"]}}

    paths = run_config.source_files(repo)
    payloads = run_config.validate_code_data_separation(repo, paths, config)

    assert Path("workflow/Snakefile") in paths
    assert Path("data/input.bin.dvc") in paths
    assert Path("data/input.bin") not in paths
    assert payloads == {Path("data/input.bin.dvc"): Path("data/input.bin")}


def test_relocatable_bundle_includes_provenance_only_dvc_pointer(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / ".gitignore").write_text("data/raw.bin\ndata/processed.bin\n")
    _write_pointer(
        repo,
        "data/raw.bin.dvc",
        md5="raw-md5",
        output_name="raw.bin",
    )
    _write_pointer(
        repo,
        "data/processed.bin.dvc",
        md5="processed-md5",
        output_name="processed.bin",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    config = {
        "dvc": {
            "targets": ["data/processed.bin.dvc"],
            "provenance_targets": ["data/raw.bin.dvc"],
        }
    }

    paths = run_config.source_files(repo)
    payloads = run_config.validate_code_data_separation(repo, paths, config)

    assert payloads == {
        Path("data/processed.bin.dvc"): Path("data/processed.bin"),
        Path("data/raw.bin.dvc"): Path("data/raw.bin"),
    }


def test_relocatable_bundle_rejects_tracked_dvc_payload(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    _write_pointer(
        repo,
        "data/input.bin.dvc",
        md5="input-md5",
        output_name="input.bin",
    )
    (repo / "data/input.bin").write_bytes(b"vendored data")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    config = {"dvc": {"targets": ["data/input.bin.dvc"]}}

    with pytest.raises(ValueError, match="DVC payloads must not be included"):
        run_config.validate_code_data_separation(
            repo,
            run_config.source_files(repo),
            config,
        )


def test_dispatch_request_pins_submission_contract(tmp_path: Path) -> None:
    run_root = tmp_path / "runs/test-run"
    source_root = run_root / "source"
    config = _workflow_config(run_root, source_root)
    config["container"] = {
        "sif": "/containers/runtime.sif",
        "digest_file": "/containers/runtime.sif.sha256",
    }
    config_path = tmp_path / "config.yaml"
    dispatch_path = tmp_path / "dispatch.tsv"
    config_path.write_text(yaml.safe_dump(config))

    request = run_config.write_dispatch_request(config_path, dispatch_path, tmp_path)

    assert request["run_id"] == "test-run"
    assert request["run_root"] == str(run_root)
    assert request["source_root"] == str(source_root)
    assert request["workflow_kind"] == "hpo"
    assert "workflow_target" not in request
    assert request["tasks"] == "4"
    assert request["cpus_per_task"] == "20"
    assert request["gres"] == "gpu:4"
    assert request["config_sha256"] == run_support.sha256_file(config_path)
    assert dispatch_path.with_suffix(".tsv.sha256").is_file()
    assert "snakemake_arg" not in request


def test_dispatch_request_carries_ablation_closeout_signal(tmp_path: Path) -> None:
    run_root = tmp_path / "runs/test-run"
    source_root = run_root / "source"
    config = _workflow_config(run_root, source_root)
    config["workflow"]["kind"] = "ablation"
    config["ablation"] = {
        "study_name": "test-ablation",
        "campaign": "configs/campaigns/ablation_smoke_v1.yaml",
        "workers": 4,
        "timeout_s": 3000,
        "closeout_signal_seconds": 600,
        "recover_stale_running": True,
    }
    config_path = tmp_path / "ablation-config.yaml"
    config["container"] = {
        "sif": "/containers/runtime.sif",
        "digest_file": "/containers/runtime.sif.sha256",
    }
    dispatch_path = tmp_path / "ablation-dispatch.tsv"
    config_path.write_text(yaml.safe_dump(config))

    request = run_config.write_dispatch_request(config_path, dispatch_path, REPO_ROOT)

    assert request["closeout_signal_seconds"] == "600"


def test_dispatch_request_lists_checkpoint_input_directories(tmp_path: Path) -> None:
    run_root = tmp_path / "runs/test-run"
    config = _workflow_config(run_root, run_root / "source")
    config["workflow"]["kind"] = "train"
    config["training"] = {
        "base_config": "configs/train.yaml",
        "experiment_name": "pretrain",
        "model_id": "model",
        "resume_checkpoint": "/gpfs/prev/checkpoints/checkpoint_epoch_0002.pt",
        "resume_best_checkpoint": "/gpfs/prev/checkpoints/best_model.pt",
    }
    config["resources"]["allocation"].update({"tasks": 1, "gres": "gpu:1"})
    config["container"] = {
        "sif": "/containers/runtime.sif",
        "digest_file": "/containers/runtime.sif.sha256",
    }
    config_path = tmp_path / "config.yaml"
    dispatch_path = tmp_path / "dispatch.tsv"
    config_path.write_text(yaml.safe_dump(config))

    run_config.write_dispatch_request(config_path, dispatch_path, tmp_path)

    lines = dispatch_path.read_text().splitlines()
    assert [line for line in lines if line.startswith("checkpoint_input_dir")] == [
        "checkpoint_input_dir\t/gpfs/prev/checkpoints"
    ]


def test_copied_source_snapshot_verifies_after_worktree_changes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo)
    source = repo / "workflow.py"
    source.write_text("value = 1\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "snapshot"], cwd=repo, check=True)

    snapshot = tmp_path / "snapshot"
    paths = run_config.copy_source_snapshot(repo, snapshot)
    identity = run_config.git_identity(repo, snapshot_root=snapshot, paths=paths)
    source.write_text("value = 2\n")

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"source": {"source_snapshot_sha256": identity["source_snapshot_sha256"]}}
        )
    )
    file_list = tmp_path / "source-files.bin"
    file_list.write_bytes(
        b"".join(os.fsencode(path.as_posix()) + b"\0" for path in paths)
    )

    observed = run_config.verify_snapshot(config_path, snapshot, file_list)

    assert observed == identity["source_snapshot_sha256"]
    assert (snapshot / "workflow.py").read_text() == "value = 1\n"


def test_prepare_run_writes_provenance_identity(tmp_path: Path) -> None:
    run_root = tmp_path / "runs/test-run"
    source_root = run_root / "source"
    _write_pointer(
        source_root,
        "data/files/raw.zarr.dvc",
        md5="raw.dir",
        output_name="raw.zarr",
    )
    _write_pointer(
        source_root,
        "data/processed/processed.zarr.dvc",
        md5="processed.dir",
        output_name="processed.zarr",
    )
    config = _workflow_config(run_root, source_root)
    _write_pointer(
        source_root,
        "data/files/upstream.zarr.dvc",
        md5="upstream.dir",
        output_name="upstream.zarr",
    )
    config["dvc"]["provenance_targets"] = ["data/files/upstream.zarr.dvc"]
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config))
    dispatch_sha256 = _write_published_run_contract(run_root, config_path, config)
    config_path.chmod(0o444)
    source_root.chmod(0o555)

    try:
        manifest_path = run_support.prepare_run(config_path, source_root, run_root)
    finally:
        source_root.chmod(0o755)

    manifest = yaml.safe_load(manifest_path.read_text())
    assert manifest["identity"] == {
        "git_sha": "a" * 40,
        "source_snapshot_sha256": "c" * 64,
        "dvc_hashes": {
            "data/files/raw.zarr.dvc": "raw.dir",
            "data/files/upstream.zarr.dvc": "upstream.dir",
            "data/processed/processed.zarr.dvc": "processed.dir",
        },
        "container_digest": f"sha256:{'d' * 64}",
        "workflow_tooling_key": "workflow-key",
        "snakemake_config_sha256": run_support.sha256_file(config_path),
        "dispatch_request_sha256": dispatch_sha256,
        "workflow_kind": "hpo",
        "study_name": "test-study",
    }
    assert manifest["workflow"]["version"] == version("snakemake")
    assert manifest["workflow"]["installed_location"]
    assert manifest["workflow"]["execution_mode"] == "single-node-preallocated"
    assert manifest["workflow"]["execution_adapter"] == "batch"
    assert manifest["workflow"]["execution_attempt_id"] is None
    assert manifest["workflow"]["initial_coordinator_step_id"] is None
    assert manifest["dvc"]["targets"]["data/files/raw.zarr.dvc"]["role"] == (
        "materialized"
    )
    assert manifest["dvc"]["targets"]["data/files/upstream.zarr.dvc"]["role"] == (
        "provenance"
    )
    assert (run_root / ".state/prepared.done").is_file()
    assert not manifest_path.stat().st_mode & 0o222
    assert not (run_root / ".state/prepared.done").stat().st_mode & 0o222


def test_prepare_run_pins_evaluation_checkpoint_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs/evaluate"
    source_root = run_root / "source"
    _write_pointer(
        source_root,
        "data/files/raw.zarr.dvc",
        md5="raw.dir",
        output_name="raw.zarr",
    )
    _write_pointer(
        source_root,
        "data/processed/processed.zarr.dvc",
        md5="processed.dir",
        output_name="processed.zarr",
    )
    external_checkpoint = tmp_path / "external/best_model.pt"
    external_checkpoint.parent.mkdir()
    external_checkpoint.write_bytes(b"original checkpoint")
    config = _workflow_config(run_root, source_root)
    config["workflow"].update({"kind": "evaluate"})
    config["evaluation"]["checkpoint"] = str(external_checkpoint)
    config.pop("optuna")
    config.pop("promotion")
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_published_run_contract(run_root, config_path, config)
    config_path.chmod(0o444)
    source_root.chmod(0o555)

    try:
        manifest_path = run_support.prepare_run(config_path, source_root, run_root)
    finally:
        source_root.chmod(0o755)

    pinned = run_root / "inputs/evaluation_checkpoint.pt"
    expected_hash = run_support.sha256_file(pinned)
    manifest = yaml.safe_load(manifest_path.read_text())
    assert pinned.read_bytes() == b"original checkpoint"
    assert not pinned.stat().st_mode & 0o222
    assert manifest["schema_version"] == 2
    record = manifest["pinned_inputs"]["evaluation"]
    assert record["configured_checkpoint"] == str(external_checkpoint)
    assert record["pinned_checkpoint"] == str(pinned)
    assert record["pinned_checkpoint_relative"] == "inputs/evaluation_checkpoint.pt"
    assert record["checkpoint_sha256"] == expected_hash
    assert manifest["identity"]["input_checkpoint_sha256"] == expected_hash

    external_checkpoint.write_bytes(b"later mutation")
    captured: dict[str, Path] = {}

    def fake_evaluate(checkpoint_path, output_dir, split, overrides, granular):
        captured["checkpoint"] = checkpoint_path
        return output_dir / "evaluation_manifest.json"

    monkeypatch.setattr(run_support, "evaluate_best", fake_evaluate)
    run_support.evaluate_configured_model(config_path, run_root, pinned)
    assert captured["checkpoint"] == pinned
    assert run_support.sha256_file(pinned) == expected_hash


def test_evaluation_resolves_pinned_checkpoint_in_runtime_run_namespace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "workspace/run"
    pinned = run_root / "inputs/evaluation_checkpoint.pt"
    pinned.parent.mkdir(parents=True)
    pinned.write_bytes(b"checkpoint")
    config_path = run_root / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "workflow": {"kind": "evaluate"},
                "evaluation": {
                    "checkpoint": "/gpfs/project/models/best_model.pt",
                    "split": "test",
                    "overrides": [],
                    "granular": True,
                    "research_outputs": False,
                },
            }
        )
    )
    (run_root / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "pinned_inputs": {
                    "evaluation": {
                        "configured_checkpoint": "/gpfs/project/models/best_model.pt",
                        "pinned_checkpoint": (
                            "/gpfs/project/runs/evaluate/inputs/evaluation_checkpoint.pt"
                        ),
                        "pinned_checkpoint_relative": "inputs/evaluation_checkpoint.pt",
                        "checkpoint_sha256": run_support.sha256_file(pinned),
                    }
                },
            }
        )
    )
    captured: dict[str, Path] = {}

    def fake_evaluate(checkpoint_path, output_dir, split, overrides, granular):
        captured["checkpoint"] = checkpoint_path
        return output_dir / "evaluation_manifest.json"

    monkeypatch.setattr(run_support, "evaluate_best", fake_evaluate)

    run_support.evaluate_configured_model(config_path, run_root, pinned)

    assert captured["checkpoint"] == pinned.resolve()


def test_prepare_run_pins_training_initialization_checkpoint(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs/fine-tune"
    source_root = run_root / "source"
    _write_pointer(
        source_root,
        "data/files/raw.zarr.dvc",
        md5="raw.dir",
        output_name="raw.zarr",
    )
    _write_pointer(
        source_root,
        "data/processed/processed.zarr.dvc",
        md5="processed.dir",
        output_name="processed.zarr",
    )
    external_checkpoint = tmp_path / "pretrain/best_model.pt"
    external_checkpoint.parent.mkdir()
    external_checkpoint.write_bytes(b"pretrained checkpoint")
    config = _workflow_config(run_root, source_root)
    config["workflow"].update({"kind": "train"})
    config["training"] = {
        "base_config": "configs/production_only/train_epifor_mn5_full.yaml",
        "experiment_name": "fine-tune",
        "model_id": "model",
        "init_checkpoint": str(external_checkpoint),
        "overrides": [],
    }
    config.pop("optuna")
    config.pop("promotion")
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_published_run_contract(run_root, config_path, config)
    config_path.chmod(0o444)
    source_root.chmod(0o555)

    try:
        manifest_path = run_support.prepare_run(config_path, source_root, run_root)
    finally:
        source_root.chmod(0o755)

    pinned = run_root / "inputs/training_init_checkpoint.pt"
    manifest = yaml.safe_load(manifest_path.read_text())
    assert pinned.read_bytes() == b"pretrained checkpoint"
    assert not pinned.stat().st_mode & 0o222
    assert manifest["pinned_inputs"]["training_init"]["pinned_checkpoint"] == str(
        pinned
    )
    assert manifest["identity"]["init_checkpoint_sha256"] == (
        run_support.sha256_file(pinned)
    )


def _write_resume_pair(
    directory: Path,
    *,
    resume_epoch: int = 2,
    best_epoch: int = 1,
    best_score: float = 0.5,
    resume_best_score: float = 0.5,
    best_metric: str = "mean_target_wis",
    resume_best_metric: str = "mean_target_wis",
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    resume = directory / "checkpoint_epoch_0002.pt"
    best = directory / "best_model.pt"
    torch.save(
        {
            "epoch": resume_epoch,
            "val_selection_score": 0.7,
            "val_selection_metric": resume_best_metric,
            "best_val_selection_score": resume_best_score,
            "best_val_selection_metric": resume_best_metric,
        },
        resume,
    )
    torch.save(
        {
            "epoch": best_epoch,
            "val_selection_score": best_score,
            "val_selection_metric": best_metric,
            "best_val_selection_score": best_score,
            "best_val_selection_metric": best_metric,
        },
        best,
    )
    return resume, best


def test_prepare_run_pins_training_resume_checkpoints(tmp_path: Path) -> None:
    run_root = tmp_path / "runs/continuation"
    source_root = run_root / "source"
    _write_pointer(
        source_root,
        "data/files/raw.zarr.dvc",
        md5="raw.dir",
        output_name="raw.zarr",
    )
    _write_pointer(
        source_root,
        "data/processed/processed.zarr.dvc",
        md5="processed.dir",
        output_name="processed.zarr",
    )
    external_resume, external_best = _write_resume_pair(tmp_path / "previous")
    config = _workflow_config(run_root, source_root)
    config["workflow"].update({"kind": "train"})
    config["evaluation"]["enabled"] = False
    config["training"] = {
        "base_config": "configs/production_only/train_epifor_mn5_full.yaml",
        "experiment_name": "pretrain",
        "model_id": "model",
        "resume_checkpoint": str(external_resume),
        "resume_best_checkpoint": str(external_best),
        "overrides": [],
    }
    config.pop("optuna")
    config.pop("promotion")
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_published_run_contract(run_root, config_path, config)
    config_path.chmod(0o444)
    source_root.chmod(0o555)

    try:
        manifest_path = run_support.prepare_run(config_path, source_root, run_root)
    finally:
        source_root.chmod(0o755)

    pinned_resume = run_root / "inputs/training_resume_checkpoint.pt"
    pinned_best = run_root / "inputs/training_resume_best_checkpoint.pt"
    manifest = yaml.safe_load(manifest_path.read_text())
    assert pinned_resume.read_bytes() == external_resume.read_bytes()
    assert pinned_best.read_bytes() == external_best.read_bytes()
    assert not pinned_resume.stat().st_mode & 0o222
    assert not pinned_best.stat().st_mode & 0o222
    assert set(manifest["pinned_inputs"]) == {
        "training_resume",
        "training_resume_best",
    }
    resume_input = manifest["pinned_inputs"]
    assert resume_input["training_resume"]["pinned_checkpoint"] == str(pinned_resume)
    assert resume_input["training_resume_best"]["pinned_checkpoint"] == str(pinned_best)
    assert manifest["identity"]["resume_checkpoint_sha256"] == (
        run_support.sha256_file(pinned_resume)
    )
    assert manifest["identity"]["resume_best_checkpoint_sha256"] == (
        run_support.sha256_file(pinned_best)
    )
    assert "init_checkpoint_sha256" not in manifest["identity"]


@pytest.mark.parametrize(
    ("training_update", "message"),
    [
        ({"resume_checkpoint": "/gpfs/run/checkpoint_epoch_0002.pt"}, "together"),
        ({"resume_best_checkpoint": "/gpfs/run/best_model.pt"}, "together"),
        (
            {
                "resume_checkpoint": "relative/checkpoint_epoch_0002.pt",
                "resume_best_checkpoint": "/gpfs/run/best_model.pt",
            },
            "training.resume_checkpoint must be an absolute",
        ),
        (
            {
                "resume_checkpoint": "/gpfs/run/checkpoint_epoch_0002.pt",
                "resume_best_checkpoint": "relative/best_model.pt",
            },
            "training.resume_best_checkpoint must be an absolute",
        ),
        (
            {
                "resume_checkpoint": "/gpfs/run/checkpoint_epoch_0002.pt",
                "resume_best_checkpoint": "/gpfs/run/best_model.pt",
                "init_checkpoint": "/gpfs/pretrain/best_model.pt",
            },
            "mutually exclusive",
        ),
        (
            {
                "resume_checkpoint": "/gpfs/run/checkpoint_epoch_0002.pt",
                "resume_best_checkpoint": "/gpfs/run/best_model.pt",
                "require_init_checkpoint": True,
            },
            "training.init_checkpoint is required",
        ),
    ],
)
def test_workflow_contract_rejects_invalid_training_resume(
    training_update: dict[str, object], message: str
) -> None:
    config = yaml.safe_load(
        (
            REPO_ROOT / "workflow/config/mn5_synth_pretrain_reactive_n400.yaml"
        ).read_text()
    )
    config["training"].update(training_update)

    with pytest.raises(ValueError, match=message):
        run_config.validate_workflow_contract(config)


def test_workflow_contract_accepts_training_resume_pair() -> None:
    config = yaml.safe_load(
        (
            REPO_ROOT / "workflow/config/mn5_synth_pretrain_reactive_n400.yaml"
        ).read_text()
    )
    config["training"]["resume_checkpoint"] = "/gpfs/run/checkpoint_epoch_0002.pt"
    config["training"]["resume_best_checkpoint"] = "/gpfs/run/best_model.pt"

    assert run_config.validate_workflow_contract(config) == "train"


def test_production_workflow_tracks_required_region_embedding() -> None:
    workflow = yaml.safe_load((REPO_ROOT / "workflow/config/mn5.yaml").read_text())
    training = yaml.safe_load(
        (REPO_ROOT / "configs/production_only/train_epifor_mn5_full.yaml").read_text()
    )
    pointer_relative = Path("outputs/region_embeddings/region_embeddings.pt.dvc")
    pointer = REPO_ROOT / pointer_relative

    assert pointer_relative.as_posix() in workflow["dvc"]["targets"]
    output = dvc_workspace.read_pointer(pointer)
    assert pointer_relative.parent / output.path == Path(
        training["data"]["region2vec_path"]
    )
    assert output.md5 == "5205439ed1bd8a079aa57aed37507654"


def test_production_source_bundle_contains_pipeline_without_dvc_payloads() -> None:
    workflow = yaml.safe_load((REPO_ROOT / "workflow/config/mn5.yaml").read_text())
    paths = run_config.source_files(REPO_ROOT)

    payloads = run_config.validate_code_data_separation(REPO_ROOT, paths, workflow)

    assert Path("workflow/Snakefile") in paths
    assert Path("scripts/workflow/mn5_container_exec.sh") in paths
    assert Path("scripts/workflow/remote_run.sh") in paths
    assert set(payloads) == {
        Path("data/files/mobility.zarr.zip.dvc"),
        Path("data/processed/real_with_id_v2.zarr.zip.dvc"),
        Path("outputs/region_embeddings/region_embeddings.pt.dvc"),
    }
    assert not any(
        path == payload or payload in path.parents
        for path in paths
        for payload in payloads.values()
    )


def test_mn5_profile_uses_one_preallocated_acc_node() -> None:
    profile = yaml.safe_load(
        (REPO_ROOT / "workflow/profiles/mn5/config.yaml").read_text()
    )
    workflow = run_config.derive_resources(
        run_config.load_template(REPO_ROOT / "workflow/config/mn5.yaml")
    )
    coordinator = (
        REPO_ROOT / "scripts/workflow/snakemake_coordinator.sbatch"
    ).read_text()
    shared_coordinator = (
        REPO_ROOT / "scripts/workflow/snakemake_coordinator.sh"
    ).read_text()
    launcher = (REPO_ROOT / "scripts/workflow/launch_parallel_workers.sh").read_text()

    assert profile["executor"] == "local"
    assert profile["jobs"] == 4
    assert profile["resources"]["gpu"] == 4
    assert profile["cores"] == 80
    assert not any(key.startswith("slurm-") for key in profile)
    allocation = workflow["resources"]["allocation"]
    assert allocation == {
        "account": "bsc08",
        "partition": "acc",
        "qos": "acc_bscls",
        "nodes": 1,
        "tasks": 4,
        "cpus_per_task": 20,
        "gres": "gpu:4",
        "runtime": 420,
        "mps_clients_per_gpu": 1,
    }
    assert "#SBATCH --partition=acc" in coordinator
    assert "#SBATCH --ntasks=4" in coordinator
    assert "#SBATCH --cpus-per-task=20" in coordinator
    assert "#SBATCH --gres=gpu:4" in coordinator
    assert '--ntasks="$wave_workers"' in launcher
    assert '--worker-offset "$worker_offset"' in launcher
    assert '--cpus-per-task="$CPUS_PER_TASK"' in launcher
    assert "--gpus-per-task=1" in launcher
    assert "--kill-on-bad-exit=1" in launcher
    assert 'exec "$COORDINATOR" "$@"' in coordinator
    assert 'exec 9>"$RUN_ROOT/.state/coordinator.run.lock"' in shared_coordinator
    assert "--mem" not in coordinator
    assert "--mem" not in launcher


def _template_config(tmp_path: Path, **allocation: object) -> dict:
    """Return the HPO fixture with the allocation choices of a template."""
    config = _workflow_config(tmp_path / "run", tmp_path / "run/source")
    config["resources"]["allocation"] = {
        "qos": "acc_bscls",
        "runtime": 60,
        **allocation,
    }
    return config


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("account", "bsc08"),
        ("nodes", 1),
        ("tasks", 4),
        ("cpus_per_task", 20),
        ("gres", "gpu:4"),
    ],
)
def test_template_rejects_derived_allocation_fields(
    tmp_path: Path, field: str, value: int | str
) -> None:
    config = _template_config(tmp_path, **{field: value})

    with pytest.raises(ValueError, match=f"allocation.{field} is derived at render"):
        run_config.derive_resources(config)


@pytest.mark.parametrize(
    "field", ["gpu", "gpus", "mem_mb", "mem_mb_per_cpu", "slurm_extra"]
)
def test_template_rejects_unknown_allocation_fields(tmp_path: Path, field: str) -> None:
    config = _template_config(tmp_path, **{field: 1})

    with pytest.raises(ValueError, match=f"allocation.{field} is not an allocation"):
        run_config.derive_resources(config)


def test_render_derives_the_full_acc_allocation(tmp_path: Path) -> None:
    config = run_config.derive_resources(_template_config(tmp_path))

    assert config["resources"]["allocation"] == {
        "account": "bsc08",
        "partition": "acc",
        "qos": "acc_bscls",
        "nodes": 1,
        "tasks": 4,
        "cpus_per_task": 20,
        "gres": "gpu:4",
        "runtime": 60,
        "mps_clients_per_gpu": 1,
    }
    assert (
        run_config.validate_mn5_allocation(config) == config["resources"]["allocation"]
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("gres", "gpu:2", "does not match tasks / mps_clients_per_gpu"),
        ("account", "bsc99", "account='bsc08' and nodes=1"),
        ("nodes", 2, "account='bsc08' and nodes=1"),
        ("runtime", "60", "positive integer minutes"),
    ],
)
def test_validation_rejects_an_edited_rendered_allocation(
    tmp_path: Path, field: str, value: int | str, message: str
) -> None:
    config = run_config.derive_resources(_template_config(tmp_path))
    config["resources"]["allocation"][field] = value

    with pytest.raises(ValueError, match=message):
        run_config.validate_mn5_allocation(config)


def test_validation_requires_a_rendered_allocation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="render the template first"):
        run_config.validate_mn5_allocation(_template_config(tmp_path))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"qos": "gp_debug"}, "qos='gp_debug'"),
        ({"qos": "acc_interactive", "runtime": 121}, "at most 120 minutes"),
        ({"qos": "acc_interactive"}, "at most 2 GPUs"),
    ],
)
def test_mn5_allocation_rejects_invalid_acc_choices(
    tmp_path: Path, change: dict, message: str
) -> None:
    config = _template_config(tmp_path, **change)
    config = run_config.derive_resources(config)

    with pytest.raises(ValueError, match=re.escape(message)):
        run_config.validate_mn5_allocation(config)


def test_render_rejects_an_unknown_partition(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="partition must be one of acc, gpp, main"):
        run_config.derive_resources(_template_config(tmp_path, partition="gpu"))


@pytest.mark.parametrize(
    ("qos", "runtime"),
    [("acc_bscls", 48 * 60 + 1), ("acc_debug", 121)],
)
def test_mn5_allocation_rejects_a_runtime_over_the_qos_limit(
    tmp_path: Path, qos: str, runtime: int
) -> None:
    config = run_config.derive_resources(
        _template_config(tmp_path, qos=qos, runtime=runtime)
    )

    with pytest.raises(ValueError, match=f"{qos} allows at most"):
        run_config.validate_mn5_allocation(config)


@pytest.mark.parametrize(
    ("qos", "runtime"), [("acc_bscls", 48 * 60), ("acc_debug", 120)]
)
def test_mn5_allocation_accepts_the_qos_runtime_limit(
    tmp_path: Path, qos: str, runtime: int
) -> None:
    config = run_config.derive_resources(
        _template_config(tmp_path, qos=qos, runtime=runtime)
    )

    assert run_config.validate_mn5_allocation(config)["runtime"] == runtime


def _gpp_preprocess_allocation(config: dict) -> None:
    """Make the fixture a rendered GPP preprocessing config."""
    config["workflow"]["kind"] = "preprocess"
    config["preprocessing"] = {
        "base_config": "configs/production_only/preprocess.yaml",
        "dataset_name": "synthetic_smoke",
        "promote": True,
    }
    for section in ("optuna", "evaluation", "promotion"):
        config.pop(section, None)
    config["resources"] = {
        "allocation": {
            "partition": "gpp",
            "qos": "gp_bscls",
            "cpus_per_task": 112,
            "runtime": 600,
        }
    }
    config.update(run_config.derive_resources(config))


def test_mn5_allocation_accepts_cpu_only_gpp_preprocessing(tmp_path: Path) -> None:
    config = _workflow_config(tmp_path / "run", tmp_path / "run/source")
    _gpp_preprocess_allocation(config)

    allocation = run_config.validate_mn5_allocation(config)

    assert allocation == {
        "account": "bsc08",
        "partition": "gpp",
        "qos": "gp_bscls",
        "nodes": 1,
        "tasks": 1,
        "cpus_per_task": 112,
        "gres": "none",
        "runtime": 600,
        "mps_clients_per_gpu": 1,
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"cpus_per_task": 113}, "cpus_per_task=113"),
        ({"qos": "acc_bscls"}, "qos='acc_bscls'"),
        ({"qos": "gp_debug", "runtime": 121}, "gp_debug allows at most 120 minutes"),
        ({"mps_clients_per_gpu": 2}, "MPS clients must be 1"),
    ],
)
def test_mn5_gpp_allocation_rejects_invalid_choices(
    tmp_path: Path,
    change: dict,
    message: str,
) -> None:
    config = _workflow_config(tmp_path / "run", tmp_path / "run/source")
    _gpp_preprocess_allocation(config)
    config["resources"]["allocation"].update(change)

    with pytest.raises(ValueError, match=re.escape(message)):
        run_config.validate_mn5_allocation(config)


def test_cpu_partition_template_keeps_cpus_and_rejects_gres(tmp_path: Path) -> None:
    config = _template_config(
        tmp_path, partition="gpp", qos="gp_bscls", cpus_per_task=112, gres="none"
    )

    with pytest.raises(ValueError, match="allocation.gres is derived at render"):
        run_config.derive_resources(config)


def test_mn5_gpp_allocation_is_preprocessing_only(tmp_path: Path) -> None:
    config = run_config.derive_resources(
        _template_config(tmp_path, partition="gpp", qos="gp_bscls", cpus_per_task=112)
    )

    with pytest.raises(ValueError, match="only for workflow.kind='preprocess'"):
        run_config.validate_mn5_allocation(config)


def test_mn5_allocation_accepts_cpu_only_nord4_preprocessing(tmp_path: Path) -> None:
    config = _workflow_config(tmp_path / "run", tmp_path / "run/source")
    _gpp_preprocess_allocation(config)
    config["resources"]["allocation"].update(
        {"partition": "main", "qos": "bsc_ls", "cpus_per_task": 48}
    )

    allocation = run_config.validate_mn5_allocation(config)

    assert allocation["partition"] == "main"
    assert allocation["cpus_per_task"] == 48
    assert allocation["gres"] == "none"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"cpus_per_task": 49}, "cpus_per_task=49"),
        ({"qos": "gp_bscls"}, "qos='gp_bscls'"),
        ({"qos": "debug", "runtime": 121}, "debug allows at most 120 minutes"),
    ],
)
def test_mn5_nord4_allocation_rejects_invalid_choices(
    tmp_path: Path,
    change: dict,
    message: str,
) -> None:
    config = _workflow_config(tmp_path / "run", tmp_path / "run/source")
    _gpp_preprocess_allocation(config)
    config["resources"]["allocation"].update(
        {"partition": "main", "qos": "bsc_ls", "cpus_per_task": 48}
    )
    config["resources"]["allocation"].update(change)

    with pytest.raises(ValueError, match=re.escape(message)):
        run_config.validate_mn5_allocation(config)


def test_mn5_allocation_scales_with_study_worker_count(tmp_path: Path) -> None:
    config = _template_config(tmp_path)
    config["optuna"]["workers"] = 2

    allocation = run_config.derive_resources(config)["resources"]["allocation"]

    assert allocation["tasks"] == 2
    assert allocation["cpus_per_task"] == 20
    assert allocation["gres"] == "gpu:2"

    config["optuna"]["workers"] = 5
    with pytest.raises(ValueError, match="need 5 GPUs"):
        run_config.derive_resources(config)


def test_single_training_derives_one_task_and_one_gpu(tmp_path: Path) -> None:
    config = _workflow_mode_config("train", tmp_path / "run")

    allocation = run_config.validate_mn5_allocation(config)

    assert allocation["tasks"] == 1
    assert allocation["cpus_per_task"] == 20
    assert allocation["gres"] == "gpu:1"


def test_stage_dvc_records_pulled_inputs(tmp_path: Path) -> None:
    run_root = tmp_path / "runs/test-run"
    source_root = run_root / "source"
    config = _workflow_config(run_root, source_root)
    config["dvc"]["targets"] = ["data/files/raw.zarr.dvc"]
    store = dvc_workspace.DvcStore.from_config(config)
    published = publish_pointer(
        store,
        tmp_path / "scratch",
        source_root,
        "data/files/raw.zarr.dvc",
        {"zarr.json": b"{}"},
    )
    config_path = run_root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    run_support.stage_dvc(config_path, source_root, run_root)

    marker = json.loads((run_root / ".state/data_staged.done").read_text())
    assert marker["data_manifest"] == str(run_root / ".state/data_manifest.json")
    assert marker["targets"] == {
        "data/files/raw.zarr.dvc": {
            "md5": published.md5,
            "output": "data/files/raw.zarr",
        }
    }
    assert (run_root / ".state/dvc-workspace/data/files/raw.zarr/zarr.json").is_file()


def _complete_trial(
    study: optuna.Study,
    run_root: Path,
    *,
    value: float,
    checkpoint_bytes: bytes,
) -> tuple[Path, Path]:
    trial = study.ask()
    trial_dir = trial_directory(
        run_root / "optuna/trials",
        study.study_name,
        trial.number,
    )
    checkpoint = best_model_path(trial_dir)
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(checkpoint_bytes)
    (trial_dir / "config.yaml").write_text(
        yaml.safe_dump({"trial_number": trial.number, "value": value})
    )
    trial.set_user_attr(TRIAL_DIR_ATTR, str(trial_dir))
    trial.set_user_attr(BEST_MODEL_PATH_ATTR, str(checkpoint))
    trial.set_user_attr(
        BEST_MODEL_SHA256_ATTR,
        run_support.sha256_file(checkpoint),
    )
    training_dynamics = _complete_training_dynamics(trial_dir)
    trial.set_user_attr(
        TRAINING_DYNAMICS_MANIFEST_ATTR,
        training_dynamics["manifest"],
    )
    trial.set_user_attr(
        TRAINING_DYNAMICS_MANIFEST_SHA256_ATTR,
        training_dynamics["manifest_sha256"],
    )
    trial.set_user_attr(
        TRAINING_DYNAMICS_STATUS_ATTR,
        training_dynamics["status"],
    )
    study.tell(trial, value)
    return trial_dir, checkpoint


@pytest.mark.parametrize("study_name", ["", ".", "..", "nested/study"])
def test_trial_directory_rejects_unsafe_study_names(
    tmp_path: Path,
    study_name: str,
) -> None:
    with pytest.raises(ValueError, match="one path component"):
        trial_directory(tmp_path, study_name, 0)


def test_resolve_best_trial_uses_recorded_checkpoint_and_config(tmp_path: Path) -> None:
    journal = tmp_path / "study.journal"
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(journal))
    )
    study = optuna.create_study(
        study_name="test-study", storage=storage, direction="minimize"
    )
    run_root = tmp_path / "run"
    best_trial_dir, best_checkpoint = _complete_trial(
        study,
        run_root,
        value=0.5,
        checkpoint_bytes=b"best",
    )
    _complete_trial(study, run_root, value=1.0, checkpoint_bytes=b"loser")
    config = _workflow_config(run_root, REPO_ROOT)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config))
    summary_path = run_root / "optuna/study_summary.json"
    best_config = run_root / "optuna/best_config.yaml"

    selected = run_support.resolve_best_trial_artifacts(
        config_path,
        run_root,
        journal,
        summary_path,
        best_config,
    )

    effective = yaml.safe_load(best_config.read_text())
    summary = selected["summary"]
    assert summary["best_trial"]["number"] == 0
    assert selected["trial_dir"] == best_trial_dir
    assert selected["checkpoint"] == best_checkpoint
    assert summary["selected_checkpoint_sha256"] == run_support.sha256_file(
        best_checkpoint
    )
    assert effective == {"trial_number": 0, "value": 0.5}


def test_resolve_best_trial_rejects_tampered_checkpoint(tmp_path: Path) -> None:
    journal = tmp_path / "study.journal"
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(journal))
    )
    study = optuna.create_study(
        study_name="test-study", storage=storage, direction="minimize"
    )
    run_root = tmp_path / "run"
    _, checkpoint = _complete_trial(
        study,
        run_root,
        value=0.5,
        checkpoint_bytes=b"original",
    )
    checkpoint.write_bytes(b"tampered")
    config_path = run_root / "config.yaml"
    config_path.write_text(yaml.safe_dump(_workflow_config(run_root, REPO_ROOT)))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_support.resolve_best_trial_artifacts(
            config_path,
            run_root,
            journal,
            run_root / "optuna/study_summary.json",
            run_root / "optuna/best_config.yaml",
        )


def test_hpo_selection_and_post_promotion_cleanup_are_separate(
    tmp_path: Path,
) -> None:
    journal = tmp_path / "study.journal"
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(journal))
    )
    study = optuna.create_study(
        study_name="test-study", storage=storage, direction="minimize"
    )
    run_root = tmp_path / "run"
    best_trial_dir, best_checkpoint = _complete_trial(
        study,
        run_root,
        value=0.25,
        checkpoint_bytes=b"selected model",
    )
    losing_trial_dir, _ = _complete_trial(
        study,
        run_root,
        value=0.75,
        checkpoint_bytes=b"losing model",
    )
    config_path = run_root / "config.yaml"
    config_path.write_text(yaml.safe_dump(_workflow_config(run_root, REPO_ROOT)))
    selection_path = run_support.select_best_trial(config_path, run_root, journal)

    assert selection_path == run_root / "outputs/selection.json"
    assert best_model_path(best_trial_dir).is_file()
    assert (losing_trial_dir / "checkpoints").is_dir()
    selected_checkpoint = run_root / "outputs/best_model.pt"
    assert selected_checkpoint.read_bytes() == best_checkpoint.read_bytes()
    selection = json.loads(selection_path.read_text())
    assert selection["source_checkpoint"] == str(best_checkpoint)
    assert selection["selected_checkpoint_sha256"] == run_support.sha256_file(
        best_checkpoint
    )

    promoted = run_root / ".state/promoted.done"
    run_support.write_json(promoted, {"promoted": True})
    cleanup = run_support.cleanup_study_checkpoints(config_path, run_root)

    assert best_model_path(best_trial_dir).is_file()
    assert not (losing_trial_dir / "checkpoints").exists()
    cleanup_record = json.loads(cleanup.read_text())
    assert cleanup_record["deleted_losing_checkpoint_dirs"] == [
        str(losing_trial_dir / "checkpoints")
    ]


def test_finalize_ablation_runs_analysis_only_after_complete_matrix(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    journal = tmp_path / "ablation.journal"
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(journal))
    )
    study = optuna.create_study(
        study_name="ablation-study",
        storage=storage,
        direction="minimize",
    )
    base_config = Path("configs/train_epifor_smoke.yaml").resolve()
    campaign_path = tmp_path / "campaign.yaml"
    campaign_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "campaign_id": "campaign-a",
                "stage": "ablation_smoke",
                "hypothesis": "paired conditions",
                "base_config": str(base_config),
                "baseline_condition": "baseline",
                "fixed_overrides": {},
                "conditions": [
                    {
                        "name": "baseline",
                        "hypothesis": "reference",
                        "overrides": {},
                        "allowed_difference_paths": [],
                    },
                    {
                        "name": "mobility:off",
                        "hypothesis": "intervention",
                        "overrides": {"model": {"type": {"mobility": False}}},
                        "allowed_difference_paths": ["model.type.mobility"],
                    },
                ],
                "paired_model_seeds": [42],
                "metrics": {
                    "primary": {"name": "mae_median", "direction": "minimize"},
                    "secondary": [],
                    "safety": [],
                    "diagnostic": [],
                },
                "equal_budget_policy": {
                    "paths": ["training.epochs", "training.max_batches"]
                },
                "completeness_requirements": {
                    "require_exact_identity_matrix": True,
                    "require_terminal_trials": True,
                    "require_finite_primary_metric": True,
                },
                "provenance_requirements": {
                    "require_campaign_sha256": True,
                    "require_output_identity": True,
                },
            }
        )
    )
    conditions = ["baseline", "mobility:off"]
    distributions = {
        "condition": optuna.distributions.CategoricalDistribution(conditions),
        "seed": optuna.distributions.CategoricalDistribution([42]),
    }
    for condition in conditions:
        study.add_trial(
            optuna.trial.create_trial(
                params={"condition": condition, "seed": 42},
                distributions=distributions,
                value=1.0,
            )
        )

    run_root = tmp_path / "run"
    config = {
        "workflow": {"kind": "ablation"},
        "ablation": {
            "study_name": "ablation-study",
            "campaign": str(campaign_path),
            "workers": 1,
        },
    }
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    captured: dict[str, list[str]] = {}

    def fake_run(command, *, cwd=None, env=None):
        captured["command"] = command
        output_dir = Path(command[command.index("--output-dir") + 1])
        output_dir.mkdir(parents=True)
        (output_dir / "seed_coverage_report.csv").write_text("seed\n")
        (output_dir / "ablation_run_context.csv").write_text("run\n")
        (output_dir / "ablation_metrics_aggregated.csv").write_text("metric\n")

    monkeypatch.setattr(run_support, "_run", fake_run)

    marker = run_support.finalize_ablation(config_path, run_root, journal)

    metadata = json.loads(marker.read_text())
    assert metadata["trial_count"] == 2
    manifest = json.loads(
        (run_root / "outputs/ablation_analysis/ablation_manifest.json").read_text()
    )
    assert manifest["campaign_sha256"]
    assert [artifact["path"] for artifact in manifest["artifacts"]] == [
        "ablation_metrics_aggregated.csv",
        "ablation_run_context.csv",
        "seed_coverage_report.csv",
    ]
    assert captured["command"][:3] == [
        os.sys.executable,
        "-m",
        "scripts.analysis.analyze_ablations",
    ]
    assert captured["command"][captured["command"].index("--campaign") + 1] == str(
        campaign_path.resolve()
    )
    assert captured["command"][captured["command"].index("--journal") + 1] == str(
        journal
    )


def test_finalize_crossval_validates_folds_and_aggregates_scalar_metrics(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    split_manifest = tmp_path / "split_manifest.json"
    split_manifest.write_text("{}")
    config = {
        "workflow": {"kind": "crossval"},
        "crossval": {
            "campaign_id": "campaign-a",
            "folds": 2,
            "model_seed": 42,
            "split_manifest": str(split_manifest),
        },
        "evaluation": {"split": "test", "granular": False, "research_outputs": False},
    }
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))

    for fold, mae in enumerate((0.2, 0.4)):
        fold_root = run_root / "outputs/crossval/campaign-a" / f"fold-{fold:03d}"
        checkpoint = (
            fold_root / "outputs/training/training/model/checkpoints/best_model.pt"
        )
        training_manifest = fold_root / "fold_training_manifest.json"
        evaluation_manifest = fold_root / "outputs/evaluation/evaluation_manifest.json"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(f"checkpoint-{fold}".encode())
        run_support.write_json(training_manifest, {"fold": fold})
        run_support.write_json(evaluation_manifest, {"fold": fold})
        run_support.write_json(
            fold_root / "outputs/evaluation/test_summary.json",
            {
                "eval_loss": mae + 0.1,
                "metrics": {"mae": mae, "mae_by_horizon": [mae]},
            },
        )
        run_support.write_json(
            fold_root / "fold_manifest.json",
            {
                "fold": fold,
                "split_manifest": str(split_manifest),
                "split_manifest_sha256": run_support.sha256_file(split_manifest),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": run_support.sha256_file(checkpoint),
                "training_fold_manifest": str(training_manifest),
                "training_fold_manifest_sha256": run_support.sha256_file(
                    training_manifest
                ),
                "evaluation_manifest": str(evaluation_manifest),
                "evaluation_manifest_sha256": run_support.sha256_file(
                    evaluation_manifest
                ),
            },
        )

    manifest_path = run_support.finalize_crossval(config_path, run_root)

    aggregate = (
        run_root / "outputs/crossval/campaign-a/test_aggregate_metrics.csv"
    ).read_text()
    assert "mae,2,0.30000000000000004" in aggregate
    manifest = json.loads(manifest_path.read_text())
    assert len(manifest["folds"]) == 2
    assert (run_root / ".state/crossval.done").is_file()


def test_crossval_fold_builds_isolated_train_evaluate_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    source_root = tmp_path / "source"
    source_root.mkdir()
    split_manifest = source_root / "configs/crossval/manifest.json"
    split_manifest.parent.mkdir(parents=True)
    split_manifest.write_text("{}")
    config = {
        "workflow": {"kind": "crossval"},
        "crossval": {
            "campaign_id": "campaign-a",
            "base_config": "configs/production_only/train.yaml",
            "folds": 3,
            "model_seed": 17,
            "split_manifest": "configs/crossval/manifest.json",
            "holdout_role": "test",
            "max_batches": 2,
            "overrides": ["training.compile=false"],
        },
        "evaluation": {
            "split": "test",
            "granular": False,
            "research_outputs": False,
            "overrides": [],
        },
        "provenance": {"training_evidence_retention": "run"},
    }
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    captured: dict[str, object] = {}

    def fake_train(path: Path, source: Path, fold_root: Path) -> Path:
        fold_config = run_support.load_yaml(path)
        captured["config"] = fold_config
        captured["source"] = source
        checkpoint, model_root = _training_paths(fold_config, fold_root)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"fold checkpoint")
        training_dynamics = _complete_training_dynamics(model_root)
        run_support.write_json(
            model_root / "training_manifest.json",
            {"ok": True, "training_dynamics": training_dynamics},
        )
        return fold_root / ".state/training.done"

    def fake_evaluate(path: Path, fold_root: Path, checkpoint: Path) -> Path:
        captured["checkpoint"] = checkpoint
        manifest = fold_root / "outputs/evaluation/evaluation_manifest.json"
        run_support.write_json(manifest, {"ok": True})
        return manifest

    monkeypatch.setattr(run_support, "train_model", fake_train)
    monkeypatch.setattr(run_support, "evaluate_configured_model", fake_evaluate)

    training_manifest = run_support.train_crossval_fold(
        config_path, source_root, run_root, fold=1
    )
    manifest = run_support.evaluate_crossval_fold(config_path, run_root, fold=1)

    fold_config = captured["config"]
    assert isinstance(fold_config, dict)
    assert fold_config["workflow"] == {"kind": "train"}
    assert fold_config["evaluation"]["enabled"] is True
    assert fold_config["training"]["model_id"] == "model"
    assert "training.crossval_fold_index=1" in fold_config["training"]["overrides"]
    assert "training.crossval_num_folds=3" in fold_config["training"]["overrides"]
    assert (
        "training.crossval_manifest_path=configs/crossval/manifest.json"
        in fold_config["training"]["overrides"]
    )
    assert "training.seed=17" in fold_config["training"]["overrides"]
    assert captured["source"] == source_root
    assert captured["checkpoint"] == (
        run_root
        / "outputs/crossval/campaign-a/fold-001"
        / "outputs/training/training/model/checkpoints/best_model.pt"
    )
    assert json.loads(training_manifest.read_text())["fold"] == 1
    assert json.loads(manifest.read_text())["fold"] == 1


def _run_workflow_dry_run(
    config_path: Path,
    run_root: Path,
    home: Path,
    *targets: str,
) -> subprocess.CompletedProcess[str]:
    snakemake = shutil.which("snakemake")
    assert snakemake is not None
    env = os.environ.copy()
    env["HOME"] = str(home)
    return subprocess.run(
        [
            snakemake,
            "--snakefile",
            str(REPO_ROOT / "workflow/Snakefile"),
            "--configfile",
            str(config_path),
            "--workflow-profile",
            str(REPO_ROOT / "workflow/profiles/mn5"),
            "--directory",
            str(run_root),
            "--runtime-source-cache-path",
            str(run_root / ".snakemake/source-cache"),
            "--dry-run",
            *targets,
        ],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


def _write_source_inventory(run_root: Path) -> None:
    inventory = run_root / ".state/source-files.bin"
    inventory.parent.mkdir(parents=True, exist_ok=True)
    inventory.write_bytes(
        b"".join(
            os.fsencode(path.as_posix()) + b"\0"
            for path in run_config.source_files(REPO_ROOT)
        )
    )
    (run_root / ".state/dispatch.tsv").write_text("test\tdispatch\n")
    (run_root / ".state/published.done").write_text("run_id=test-run\n")


def test_retain_training_evidence_publishes_one_dvc_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    model_root = run_root / "outputs/training/single/model"
    _complete_training_dynamics(model_root)
    (model_root / "training_manifest.json").write_text('{"schema_version": 1}\n')
    (model_root / "training_provenance.json").write_text('{"schema_version": 1}\n')
    (model_root / "worker.pt.trace.json").write_text('{"traceEvents": []}\n')
    remote = tmp_path / "remote"
    cache = tmp_path / "cache"
    remote.mkdir()
    cache.mkdir()
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "run": {"id": "run-1"},
                "workflow": {"kind": "train"},
                "evaluation": {"enabled": False},
                "provenance": {"training_evidence_retention": "dvc"},
                "training": {
                    "experiment_name": "single",
                    "model_id": "model",
                },
                "dvc": {
                    "remote": str(remote),
                    "cache": str(cache),
                },
            }
        )
    )

    retention_path = run_support.retain_training_evidence(
        config_path,
        run_root,
        model_root,
    )

    retention = json.loads(retention_path.read_text())
    assert retention["retention_class"] == "dvc_retained"
    pointer = dvc_workspace.read_pointer(retention_path.parent / "artifacts.dvc")
    assert retention["dvc_md5"] == pointer.md5
    assert remote_object(dvc_workspace.DvcStore(remote, cache), pointer.md5).is_file()
    assert set(retention["artifacts"]) == {
        "training_dynamics.jsonl",
        "training_dynamics_manifest.json",
        "training_manifest.json",
        "training_provenance.json",
        "worker.pt.trace.json",
    }
    assert (retention_path.parent / "artifacts.dvc").is_file()
    assert not (retention_path.parent / "artifacts").exists()
    assert (run_root / ".state/training_evidence_retained.done").is_file()


def _use_repository_sources(config: dict) -> None:
    production = yaml.safe_load((REPO_ROOT / "workflow/config/mn5.yaml").read_text())
    config["run"]["source_root"] = str(REPO_ROOT)
    config["dvc"]["targets"] = production["dvc"]["targets"]


def _workflow_mode_config(kind: str, run_root: Path) -> dict:
    config = _workflow_config(run_root, REPO_ROOT)
    _use_repository_sources(config)
    config["workflow"]["kind"] = kind
    if kind == "train":
        template = yaml.safe_load(
            (REPO_ROOT / "workflow/config/mn5_train.yaml").read_text()
        )
        config["training"] = template["training"]
        config["evaluation"] = template["evaluation"]
        config["resources"] = template["resources"]
        config.pop("optuna")
        config.pop("promotion")
    elif kind == "evaluate":
        template = yaml.safe_load(
            (REPO_ROOT / "workflow/config/mn5_train.yaml").read_text()
        )
        config["evaluation"] = {
            **template["evaluation"],
            "enabled": True,
            "checkpoint": str(run_root / "inputs/best_model.pt"),
        }
        config["resources"] = template["resources"]
        config.pop("optuna")
        config.pop("promotion")
    elif kind == "ablation":
        template = yaml.safe_load(
            (REPO_ROOT / "workflow/config/mn5_ablation.yaml").read_text()
        )
        config["ablation"] = template["ablation"]
        config["resources"] = template["resources"]
        config.pop("optuna")
        config.pop("evaluation")
        config.pop("promotion")
    elif kind == "crossval":
        template = yaml.safe_load(
            (REPO_ROOT / "workflow/config/mn5_crossval.yaml").read_text()
        )
        config["crossval"] = template["crossval"]
        config["evaluation"] = template["evaluation"]
        config["resources"] = template["resources"]
        config.pop("optuna")
        config.pop("promotion")
    if kind not in {"train", "evaluate", "ablation", "crossval"}:
        return config
    # These kinds take their allocation choices from a template.
    return run_config.derive_resources(config)


@pytest.mark.integration
def test_snakefile_builds_expected_dag(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    config = _workflow_config(run_root, REPO_ROOT)
    _use_repository_sources(config)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)
    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode == 0, result.stderr
    assert "launch_optuna_workers" in result.stdout
    assert "select_best_trial" in result.stdout
    assert "evaluate_model" in result.stdout
    assert "promote_best_model" in result.stdout
    assert "cleanup_losing_checkpoints" in result.stdout
    assert "--workers 4" in result.stdout
    assert "--cpus-per-task 20" in result.stdout
    assert "--gpus-per-task=1" in result.stdout
    assert "training.run_final_evaluation=false" in result.stdout
    assert "complete_workflow" in result.stdout
    assert re.search(r"^total\s+15$", result.stdout, re.MULTILINE)


@pytest.mark.integration
def test_single_training_dag_has_distinct_train_and_evaluate_entities(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    config = _workflow_mode_config("train", run_root)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    train_result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert train_result.returncode == 0, train_result.stdout + train_result.stderr
    assert "train_model" in train_result.stdout
    assert "export_training_provenance" in train_result.stdout
    assert "training_provenance.json" in train_result.stdout
    assert "evaluate_model" not in train_result.stdout
    assert not re.search(
        r"^launch_optuna_workers\s+\d", train_result.stdout, re.MULTILINE
    )
    assert "--ntasks=1" in train_result.stdout
    assert "--gpus-per-task=1" in train_result.stdout
    assert "training.run_final_evaluation=false" in config["training"]["overrides"]
    assert str(REPO_ROOT / "training/epiforecaster_trainer.py") in train_result.stdout
    assert str(REPO_ROOT / "configs/production_only/train_epifor_mn5_full.yaml") in (
        train_result.stdout
    )
    assert re.search(r"^total\s+8$", train_result.stdout, re.MULTILINE)

    config["evaluation"]["enabled"] = True
    config_path.chmod(0o644)
    config_path.write_text(yaml.safe_dump(config))
    composed_result = _run_workflow_dry_run(
        config_path, run_root, tmp_path / "home-composed"
    )
    assert composed_result.returncode == 0, (
        composed_result.stdout + composed_result.stderr
    )
    assert "train_model" in composed_result.stdout
    assert "export_training_provenance" in composed_result.stdout
    assert "evaluate_model" in composed_result.stdout
    assert "test_summary.json" in composed_result.stdout
    assert "evaluation_manifest.json" in composed_result.stdout


@pytest.mark.integration
def test_single_training_smoke_default_dag_reaches_evaluation(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    config = _workflow_mode_config("train", run_root)
    smoke = yaml.safe_load(
        (REPO_ROOT / "workflow/config/mn5_train_smoke.yaml").read_text()
    )
    config["training"] = smoke["training"]
    config["evaluation"] = smoke["evaluation"]
    config["resources"] = smoke["resources"]
    config = run_config.derive_resources(config)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "train_model" in result.stdout
    assert "export_training_provenance" in result.stdout
    assert "evaluate_model" in result.stdout
    assert "test_summary.json" in result.stdout
    assert "evaluation_manifest.json" in result.stdout
    assert "complete_workflow" in result.stdout
    assert re.search(r"^total\s+10$", result.stdout, re.MULTILINE)


def test_profiled_training_dag_retains_one_dvc_evidence_pack(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    config = _workflow_mode_config("train", run_root)
    profiled = run_config.load_template(
        REPO_ROOT / "workflow/config/mn5_train_smoke.yaml"
    )
    profiled["evaluation"]["enabled"] = False
    profiled["provenance"] = {"training_evidence_retention": "dvc"}
    profiled["evaluation"]["granular"] = True
    config["workflow"] = profiled["workflow"]
    config["training"] = profiled["training"]
    config["evaluation"] = profiled["evaluation"]
    config["provenance"] = profiled["provenance"]
    config["resources"] = run_config.derive_resources(profiled)["resources"]
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "export_training_provenance" in result.stdout
    assert "retain_training_evidence" in result.stdout
    assert "dvc push artifacts.dvc" not in result.stdout
    assert "retain-training-evidence" in result.stdout
    retention_commands = [
        line
        for line in result.stdout.splitlines()
        if "Shell command:" in line and "retain-training-evidence" in line
    ]
    assert len(retention_commands) == 1
    assert retention_commands[0].startswith("Shell command: srun ")
    assert "retention.json" in result.stdout
    assert re.search(r"^total\s+9$", result.stdout, re.MULTILINE)


@pytest.mark.integration
def test_preprocessing_publication_launches_a_host_slurm_step(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    config = _workflow_mode_config("preprocess", run_root)
    template = run_config.load_template(
        REPO_ROOT / "workflow/config/mn5_preprocess_real.yaml"
    )
    config["workflow"].update(template["workflow"])
    config["dvc"].update(template["dvc"])
    for key in ["preprocessing", "resources"]:
        config[key] = template[key]
    config = run_config.derive_resources(config)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)
    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")
    assert result.returncode == 0, result.stdout + result.stderr
    publication_commands = [
        line
        for line in result.stdout.splitlines()
        if "Shell command:" in line and "publish-preprocessed" in line
    ]
    assert len(publication_commands) == 1
    assert publication_commands[0].startswith("Shell command: srun ")
    assert "--cpus-per-task=48" in publication_commands[0]
    assert "--gpus-per-task" not in publication_commands[0]


@pytest.mark.integration
def test_ablation_dag_uses_shared_worker_step_and_post_worker_finalizer(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    config = _workflow_mode_config("ablation", run_root)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "launch_ablation_workers" in result.stdout
    assert "scripts.hpo.ablation_worker" in result.stdout
    assert "finalize_ablation" in result.stdout
    assert "ablation_manifest.json" in result.stdout
    assert "seed_coverage_report.csv" in result.stdout
    assert "--workers 4" in result.stdout
    assert re.search(r"^total\s+9$", result.stdout, re.MULTILINE)


def test_ablation_suite_uses_one_four_gpu_allocation_and_one_study_each(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    config = _workflow_config(run_root, REPO_ROOT)
    studies = [
        {
            "study_name": "epiforecaster_ablation_smoke_v1",
            "campaign": "configs/campaigns/ablation_smoke_v1.yaml",
        },
        {
            "study_name": "epiforecaster_ablation_v2",
            "campaign": "configs/campaigns/ablation_default_v2.yaml",
        },
    ]
    load_targets = run_config.load_template(
        REPO_ROOT / "workflow/config/mn5_ablation.yaml"
    )["dvc"]["targets"]
    config["workflow"].update(kind="ablation_suite")
    config["ablation_suite"] = {
        "closeout_signal_seconds": 1200,
        "studies": [
            {
                **study,
                "workers": 4,
                "recover_stale_running": True,
                "sampler_seed": 52,
                "smoketest": False,
                "requeue_running": False,
            }
            for study in studies
        ],
    }
    config["dvc"]["targets"] = load_targets
    config["resources"] = {"allocation": {"qos": "acc_debug", "runtime": 120}}
    config.pop("optuna")
    config.pop("evaluation")
    config.pop("promotion")
    config = run_config.derive_resources(config)
    assert run_config.validate_mn5_allocation(config)["gres"] == "gpu:4"
    assert config["ablation_suite"]["timeout_s"] == 6000
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("rule launch_suite_study_workers:") == len(studies)
    assert result.stdout.count("--workers 4") == len(studies)
    for study in studies:
        assert f"{study['study_name']}.journal" in result.stdout
    assert "suite_manifest.json" in result.stdout


def test_ablation_suite_manifest_requires_both_studies(tmp_path: Path) -> None:
    studies = []
    for name in ("temporal", "spatial"):
        campaign = tmp_path / f"{name}.yaml"
        campaign.write_text(yaml.safe_dump({"campaign_id": name}))
        studies.append({"study_name": name, "campaign": campaign.name})
    config = {
        "run": {"source_root": str(tmp_path)},
        "workflow": {"kind": "ablation_suite"},
        "ablation_suite": {"studies": studies},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    temporal = tmp_path / "outputs/ablation_analysis/temporal/ablation_manifest.json"
    temporal.parent.mkdir(parents=True)
    temporal.write_text(
        json.dumps(
            {
                "study_name": "temporal",
                "campaign_id": "temporal",
                "campaign_sha256": "a" * 64,
            }
        )
    )
    with pytest.raises(FileNotFoundError, match="spatial"):
        run_support.finalize_ablation_suite(config_path, tmp_path)


@pytest.mark.integration
def test_crossval_dag_uses_one_rank_per_fold_and_one_finalizer(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    config = _workflow_mode_config("crossval", run_root)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "train_crossval_fold" in result.stdout
    assert "evaluate_crossval_fold" in result.stdout
    assert "finalize_crossval" in result.stdout
    assert "--worker-group crossval-training" not in result.stdout
    assert "--workers 10" not in result.stdout
    assert "--fold 000" in result.stdout
    assert "--fold 009" in result.stdout
    assert "fold_training_manifest.json" in result.stdout
    assert "best_model.pt" in result.stdout
    assert "gpu=1" in result.stdout
    assert "test_fold_metrics.csv" in result.stdout
    assert "test_aggregate_metrics.csv" in result.stdout
    assert re.search(r"^total\s+28$", result.stdout, re.MULTILINE)


@pytest.mark.integration
def test_evaluation_only_dag_pins_checkpoint_inside_the_run(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    config = _workflow_mode_config("evaluate", run_root)
    checkpoint = Path(config["evaluation"]["checkpoint"])
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    config_path = run_root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "evaluate_model" in result.stdout
    assert "train_model" not in result.stdout
    pinned_checkpoint = run_root / "inputs/evaluation_checkpoint.pt"
    assert str(pinned_checkpoint) in result.stdout
    assert f"--input-path {checkpoint}" not in result.stdout
    assert "test_summary.json" in result.stdout
    assert "evaluation_manifest.json" in result.stdout
    assert re.search(r"^total\s+7$", result.stdout, re.MULTILINE)


def test_scientific_source_inventory_excludes_docs_and_tests() -> None:
    paths = [
        Path("cli.py"),
        Path("constants.py"),
        Path("dataviz/eval_head_plots.py"),
        Path("models/forecaster.py"),
        Path("training/trainer.py"),
        Path("workflow/Snakefile"),
        Path("workflow/config/mn5.yaml"),
        Path("workflow/rules/training.smk"),
        Path("data/processed/data.zarr"),
        Path("docs/architecture.md"),
        Path("tests/test_model.py"),
        Path("tex/paper.py"),
    ]

    assert run_config.scientific_source_files(paths) == [
        Path("cli.py"),
        Path("constants.py"),
        Path("dataviz/eval_head_plots.py"),
        Path("models/forecaster.py"),
        Path("training/trainer.py"),
        Path("workflow/Snakefile"),
        Path("workflow/config/mn5.yaml"),
        Path("workflow/rules/training.smk"),
    ]


def test_every_stage_depends_on_the_complete_scientific_source_bundle() -> None:
    paths = [
        Path("cli.py"),
        Path("models/epiforecaster.py"),
        Path("training/epiforecaster_trainer.py"),
        Path("evaluation/eval_loop.py"),
        Path("plotting/forecast_plots.py"),
        Path("scripts/hpo/hpsearch_worker.py"),
        Path("configs/production_only/train.yaml"),
        Path("workflow/rules/training.smk"),
        Path("workflow/rules/evaluation.smk"),
        Path("workflow/rules/studies.smk"),
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]
    config = {
        "training": {"base_config": "configs/production_only/train.yaml"},
        "evaluation": {"split": "test"},
        "optuna": {"base_config": "configs/production_only/train.yaml"},
    }

    expected = run_config.scientific_source_files(paths)
    for stage in run_config.DEPENDENCY_STAGES:
        assert run_config.stage_source_files(paths, config, stage) == expected


def test_research_role_changes_invalidate_stage_fingerprints(tmp_path: Path) -> None:
    from workflow.common import dependency_sources, source_fingerprint

    roles = Path("roles/research_roles.json")
    folds = Path("configs/crossval/folds.json")
    for relative in [roles, folds]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"version": 1}')
    for stage in ["training", "evaluation"]:
        sources = dependency_sources(tmp_path, [roles, folds], {}, stage)
        assert set(sources) == {str(tmp_path / roles), str(tmp_path / folds)}
        for relative in [roles, folds]:
            before = source_fingerprint(tmp_path, sources)
            path = tmp_path / relative
            path.write_text(path.read_text() + "\n")
            assert source_fingerprint(tmp_path, sources) != before


def test_evaluation_writes_and_hashes_required_artifact_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "best_model.pt"
    checkpoint.write_bytes(b"checkpoint")
    output_dir = tmp_path / "evaluation"

    def fake_run(command, *, cwd=None, env=None):
        summary = Path(command[command.index("--summary-json") + 1])
        node_metrics = Path(command[command.index("--node-metrics-csv") + 1])
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text('{"eval_loss": 0.5}\n')
        node_metrics.write_text("node_id,mae\n0,0.1\n")
        node_metrics.with_name("test_node_metrics_per_head.csv").write_text(
            "target,node_id,mae\ncases,0,0.1\n"
        )
        (summary.parent / "test_granular.parquet").write_bytes(b"parquet")

    monkeypatch.setattr(run_support, "_run", fake_run)

    manifest_path = run_support.evaluate_best(
        checkpoint,
        output_dir,
        "test",
        [],
        True,
    )

    assert manifest_path == output_dir / "evaluation_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["checkpoint_sha256"] == run_support.sha256_file(checkpoint)
    assert [artifact["path"] for artifact in manifest["artifacts"]] == [
        "test_granular.parquet",
        "test_node_metrics.csv",
        "test_node_metrics_per_head.csv",
        "test_summary.json",
    ]
    assert all(artifact["required"] for artifact in manifest["artifacts"])


def test_train_model_records_deterministic_checkpoint(
    monkeypatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    source_root = tmp_path / "source"
    base_config = source_root / "configs/train.yaml"
    base_config.parent.mkdir(parents=True)
    base_config.write_text("env: test\n")
    config = {
        "workflow": {"kind": "train"},
        "evaluation": {"enabled": False},
        "provenance": {"training_evidence_retention": "run"},
        "training": {
            "base_config": "configs/train.yaml",
            "experiment_name": "single",
            "model_id": "model",
            "max_batches": 2,
            "overrides": ["training.epochs=1"],
        },
    }
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    captured: dict[str, object] = {}

    def fake_run(command, *, cwd=None, env=None):
        captured.update(command=command, cwd=cwd, env=env)
        checkpoint, _ = _training_paths(config, run_root)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"trained")
        _complete_training_dynamics(checkpoint.parents[1])

    monkeypatch.setattr(run_support, "_run", fake_run)

    marker = run_support.train_model(config_path, source_root, run_root)

    checkpoint, model_root = _training_paths(config, run_root)
    metadata = json.loads(marker.read_text())
    training_manifest = model_root / "training_manifest.json"
    assert checkpoint == model_root / "checkpoints/best_model.pt"
    assert metadata["checkpoint"] == str(checkpoint)
    assert metadata["training_manifest"] == str(training_manifest)
    assert json.loads(training_manifest.read_text())["checkpoint"] == str(checkpoint)
    assert metadata["checkpoint_sha256"] == run_support.sha256_file(checkpoint)
    assert captured["cwd"] == source_root
    assert captured["env"]["EPIFORECASTER_MODEL_ID"] == "model"
    assert captured["command"][:5] == [
        os.sys.executable,
        "-m",
        "cli",
        "train",
        "epiforecaster",
    ]
    assert captured["command"][captured["command"].index("--max-batches") :][:2] == [
        "--max-batches",
        "2",
    ]


def test_train_model_uses_validated_pinned_initialization_checkpoint(
    monkeypatch,
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    source_root = tmp_path / "source"
    base_config = source_root / "configs/train.yaml"
    base_config.parent.mkdir(parents=True)
    base_config.write_text("env: test\n")
    source = tmp_path / "pretrain/best_model.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"pretrained")
    config = {
        "workflow": {"kind": "train"},
        "evaluation": {"enabled": False},
        "provenance": {"training_evidence_retention": "run"},
        "training": {
            "base_config": "configs/train.yaml",
            "experiment_name": "fine-tune",
            "model_id": "model",
            "init_checkpoint": str(source),
            "overrides": [],
        },
    }
    config_path = run_root / "config.yaml"
    _pin_run_inputs(config, run_root)
    config_path.write_text(yaml.safe_dump(config))
    pinned = run_root / "inputs/training_init_checkpoint.pt"
    captured: dict[str, object] = {}

    def fake_run(command, *, cwd=None, env=None):
        captured["command"] = command
        checkpoint, _ = _training_paths(config, run_root)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"fine-tuned")
        _complete_training_dynamics(checkpoint.parents[1])

    monkeypatch.setattr(run_support, "_run", fake_run)

    run_support.train_model(config_path, source_root, run_root)

    command = captured["command"]
    expected_override = f"training.init_checkpoint_path={pinned}"
    assert expected_override in command


def _pin_run_inputs(config: dict, run_root: Path) -> None:
    """Pin the config's out-of-run checkpoints and write the manifest prepare would."""
    pinned = pinned_inputs.pin_inputs(pinned_inputs.run_inputs(config), run_root)
    (run_root / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": pinned_inputs.RUN_MANIFEST_SCHEMA_VERSION,
                pinned_inputs.MANIFEST_SECTION: pinned.records,
            }
        )
    )


def _resume_training_run(
    tmp_path: Path, **pair_options: object
) -> tuple[dict, Path, Path, Path, Path]:
    run_root = tmp_path / "run"
    source_root = tmp_path / "source"
    base_config = source_root / "configs/train.yaml"
    base_config.parent.mkdir(parents=True)
    base_config.write_text("env: test\n")
    resume, best = _write_resume_pair(tmp_path / "previous", **pair_options)
    config = {
        "workflow": {"kind": "train"},
        "evaluation": {"enabled": False},
        "provenance": {"training_evidence_retention": "run"},
        "training": {
            "base_config": "configs/train.yaml",
            "experiment_name": "pretrain",
            "model_id": "model",
            "resume_checkpoint": str(resume),
            "resume_best_checkpoint": str(best),
            "overrides": [],
        },
    }
    _pin_run_inputs(config, run_root)
    config_path = run_root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    pinned_best = run_root / "inputs/training_resume_best_checkpoint.pt"
    return config, config_path, run_root, source_root, pinned_best


@pytest.mark.parametrize("stale_best", [None, b"stale best from an earlier attempt"])
def test_train_model_resumes_from_pinned_checkpoint_and_seeds_best(
    monkeypatch,
    tmp_path: Path,
    stale_best: bytes | None,
) -> None:
    config, config_path, run_root, source_root, pinned_best = _resume_training_run(
        tmp_path
    )
    checkpoint, model_root = _training_paths(config, run_root)
    if stale_best is not None:
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(stale_best)
    captured: dict[str, object] = {}

    def fake_run(command, *, cwd=None, env=None):
        captured["command"] = command
        captured["best_at_launch"] = checkpoint.read_bytes()
        _complete_training_dynamics(model_root)

    monkeypatch.setattr(run_support, "_run", fake_run)

    run_support.train_model(config_path, source_root, run_root)

    pinned_resume = run_root / "inputs/training_resume_checkpoint.pt"
    assert f"training.resume_checkpoint_path={pinned_resume}" in captured["command"]
    assert not any(
        str(item).startswith("training.init_checkpoint_path=")
        for item in captured["command"]
    )
    assert captured["best_at_launch"] == pinned_best.read_bytes()
    assert checkpoint.stat().st_mode & 0o200


@pytest.mark.parametrize(
    ("pair_options", "message"),
    [
        ({"best_epoch": 3}, "later than the resume checkpoint"),
        ({"best_score": 0.4}, "val_selection_score"),
        ({"best_metric": "mean_target_crps"}, "val_selection_metric"),
    ],
)
def test_train_model_rejects_inconsistent_resume_pair(
    monkeypatch,
    tmp_path: Path,
    pair_options: dict[str, object],
    message: str,
) -> None:
    config, config_path, run_root, source_root, _ = _resume_training_run(
        tmp_path, **pair_options
    )
    checkpoint, _ = _training_paths(config, run_root)

    def fail_run(command, *, cwd=None, env=None):
        raise AssertionError("training must not start for an inconsistent pair")

    monkeypatch.setattr(run_support, "_run", fail_run)

    with pytest.raises(ValueError, match=message):
        run_support.train_model(config_path, source_root, run_root)
    assert not checkpoint.exists()


def test_train_model_rejects_tampered_resume_checkpoint(
    monkeypatch, tmp_path: Path
) -> None:
    config, config_path, run_root, source_root, pinned_best = _resume_training_run(
        tmp_path
    )
    pinned_best.chmod(0o644)
    pinned_best.write_bytes(b"tampered")
    monkeypatch.setattr(run_support, "_run", lambda *a, **k: None)

    with pytest.raises(ValueError, match="training resume best checkpoint"):
        run_support.train_model(config_path, source_root, run_root)


@pytest.mark.parametrize(
    ("resource_name", "resource_value"),
    [
        ("mem_mb", 1024),
        ("mem_mb_per_cpu", 64),
        ("slurm_extra", "--constraint=foo --mem=1024"),
    ],
)
def test_snakefile_rejects_unknown_allocation_fields_during_dag_construction(
    tmp_path: Path,
    resource_name: str,
    resource_value: int | str,
) -> None:
    run_root = tmp_path / "run"
    config = _workflow_config(run_root, REPO_ROOT)
    _use_repository_sources(config)
    config["resources"]["allocation"][resource_name] = resource_value
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_source_inventory(run_root)

    result = _run_workflow_dry_run(config_path, run_root, tmp_path / "home")

    assert result.returncode != 0
    assert "resources.allocation has unknown fields" in result.stdout + result.stderr


def test_promotion_refuses_to_overwrite_existing_run(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    config = _workflow_config(run_root, run_root / "source")
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config))
    destination = Path(config["promotion"]["root"]) / config["run"]["id"]
    destination.mkdir(parents=True)

    try:
        run_support.promote_artifacts(config_path, run_root)
    except FileExistsError as exc:
        assert str(destination) in str(exc)
    else:
        raise AssertionError("Promotion unexpectedly overwrote an existing run")


def _hpo_plan(run_root: Path) -> run_plan.RunPlan:
    return run_plan.plan_run(_workflow_config(run_root, run_root / "source"), run_root)


def _write_promotion_evidence(run_root: Path) -> tuple[Path, Path]:
    source_checkpoint = (
        run_root / "optuna/trials/test-study/trial-000000/checkpoints/best_model.pt"
    )
    source_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    source_checkpoint.write_bytes(b"selected checkpoint")
    checkpoint = run_root / "outputs/best_model.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"selected checkpoint")
    checkpoint_hash = run_support.sha256_file(checkpoint)
    run_support.write_json(
        run_root / "outputs/selection.json",
        {
            "selected_checkpoint": str(checkpoint),
            "selected_checkpoint_sha256": checkpoint_hash,
            "source_checkpoint": str(source_checkpoint),
            "source_checkpoint_sha256": checkpoint_hash,
        },
    )
    evaluation_dir = run_root / "outputs/evaluation"
    summary = evaluation_dir / "test_summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text('{"loss": 0.5}\n')
    run_support.write_json(
        evaluation_dir / "evaluation_manifest.json",
        {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_hash,
            "artifacts": [
                {
                    "path": summary.name,
                    "sha256": run_support.sha256_file(summary),
                    "required": True,
                }
            ],
        },
    )
    return checkpoint, summary


def test_promotion_integrity_rejects_tampered_selected_checkpoint(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    checkpoint, _ = _write_promotion_evidence(run_root)
    checkpoint.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="promotion SHA-256"):
        run_support._promotion_integrity(_hpo_plan(run_root))


def test_promotion_integrity_rejects_tampered_evaluation_artifact(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    _, summary = _write_promotion_evidence(run_root)
    summary.write_text('{"loss": 99}\n')

    with pytest.raises(ValueError, match="Evaluation artifact failed"):
        run_support._promotion_integrity(_hpo_plan(run_root))


def test_promotion_integrity_accepts_selected_and_evaluated_hashes(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    checkpoint, summary = _write_promotion_evidence(run_root)

    assert run_support._promotion_integrity(_hpo_plan(run_root)) == {
        "outputs/best_model.pt": run_support.sha256_file(checkpoint),
        "outputs/evaluation/test_summary.json": run_support.sha256_file(summary),
    }


def test_selection_metadata_is_json_serializable(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.json"
    run_support.write_json(metadata, {"path": Path("checkpoint.pt")})
    assert json.loads(metadata.read_text()) == {"path": "checkpoint.pt"}


def test_source_snapshot_permission_check_uses_mode_bits(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    source.chmod(source.stat().st_mode | stat.S_IWUSR)
    assert source.stat().st_mode & 0o222


def test_container_build_dispatch_dry_run_is_offline() -> None:
    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "containers/runtime/build_sif_on_mn5.sh"),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (
        "no transfer, VPN, SSH, dependency sync, or Slurm command ran" in result.stdout
    )
    assert "network fetch host: wifi-acc" in result.stdout
    assert "dependency key:" in result.stdout


def test_container_build_dry_run_accepts_existing_allocation() -> None:
    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "containers/runtime/build_sif_on_mn5.sh"),
            "--dry-run",
            "--job-id",
            "43720217",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "existing allocation: 43720217" in result.stdout


def test_dependency_groups_keep_runtime_and_workflow_contracts_explicit() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    groups = project["dependency-groups"]

    assert groups["runtime"] == ["dvc==3.67.1"]
    assert "snakemake==9.23.1" in groups["workflow"]
    assert not any("executor-plugin" in dependency for dependency in groups["workflow"])
    assert not any("snakemake" in dependency for dependency in groups["runtime"])


def test_container_build_is_source_independent_and_batch_validated() -> None:
    batch = (REPO_ROOT / "containers/runtime/assemble_sif_on_mn5.sbatch").read_text()
    dispatcher = (REPO_ROOT / "containers/runtime/build_sif_on_mn5.sh").read_text()
    fetch = (REPO_ROOT / "containers/runtime/fetch_runtime_deps_on_wifi.sh").read_text()

    assert "#SBATCH --partition=acc" in batch
    assert 'singularity build --sandbox "$sandbox" "$BASE_SIF"' in batch
    assert 'cp -a "$PREFIX_ROOT/."' in batch
    assert 'chmod -R u+w "$sandbox/opt/epiforecaster"' in batch
    assert 'chmod -R a+rX "$sandbox/opt/epiforecaster"' in batch
    assert 'exec /opt/epiforecaster/.venv/bin/python "$@"' in batch
    assert 'for console_script in "$PREFIX_ROOT/.venv/bin/"*' in batch
    assert '"exec /opt/epiforecaster/.venv/bin/$script_name' in batch
    assert 'exec /opt/epiforecaster/.venv/bin/python -m dvc "$@"' in batch
    assert 'singularity build --force "$scratch_sif" "$sandbox"' in batch
    assert 'test "$(command -v python)" = /usr/local/bin/python' in batch
    assert 'assert sys.prefix == "/opt/epiforecaster/.venv"' in batch
    assert '"/scratch/tmp/${USER:-unknown}"' in batch
    assert 'scratch_leaf="epiforecaster-sif-' in batch
    assert 'scratch_root="${SLURM_TMPDIR:-}"' not in batch
    assert 'chmod -R u+w "$scratch_root"' in batch
    assert 'test -f "$metadata_file"' in batch
    assert 'test -f "$inspect_file"' in batch
    assert 'test -f "$success_marker"' in batch
    assert '-L "$PREFIX_ROOT/.venv/bin/python"' in batch
    assert 'test -x "$PREFIX_ROOT/.venv/bin/python"' not in batch
    assert "import dvc, geopandas, netCDF4" in batch
    assert "torch_geometric, xarray, zarr" in batch
    assert '"$scratch_sif" dvc --version' in batch
    assert '"$scratch_sif" snakemake --version' in batch
    assert "singularity exec --cleanenv --nv" in batch
    assert "torch.cuda.is_available()" in batch
    assert "uv sync" in fetch
    assert "--frozen" in fetch
    assert "--python /usr/local/bin/python3.13" in fetch
    assert "--group workflow" in fetch
    assert "--group runtime" not in fetch
    assert "UV_CONCURRENT_INSTALLS=1" in fetch
    assert "UV_LINK_MODE=copy" in fetch
    assert 'UV_CACHE_ROOT="${UV_CACHE_ROOT:-/scratch/tmp/' in fetch
    assert '"$prefix_root/.venv/bin/python"' in fetch
    assert "sha256sum -c" in dispatcher
    assert "remote_bash" not in dispatcher
    assert 'declare -f "$function_name"' in dispatcher
    assert "remote_container_state()" in dispatcher
    assert "remote_submit_build()" in dispatcher
    assert "remote_build_in_allocation()" in dispatcher
    assert '--jobid="$allocation_id"' in dispatcher
    assert 'UV_CACHE_ROOT="/scratch/tmp/${USER:-unknown}/' in dispatcher
    key_material = dispatcher.split('dependency_key="$({', 1)[1].split(
        '} | sha256_stream)"', 1
    )[0]
    assert '"$REPO_ROOT/pyproject.toml"' not in key_material
    assert '"$REPO_ROOT/uv.lock"' in key_material
    assert 'grep -Fxq "dependency_key=$dependency_key"' in dispatcher
    assert 'mkdir "$request_root/dispatching"' in dispatcher
    assert 'exec 9>"$request_root/submit.lock"' in dispatcher
    assert "build_sif.sbatch" not in dispatcher


def _make_remote_run_staging(
    tmp_path: Path,
    *,
    token: str,
    configure: Callable[[dict], None] | None = None,
) -> tuple[Path, Path, dict[str, str]]:
    """Create a faithful local staging bundle for the transferred runner."""
    run_parent = tmp_path / "runs"
    run_root = run_parent / "test-run"
    staging = run_parent / f".staging-test-run.{token}"
    source_root = staging / "source"
    run_parent.mkdir(exist_ok=True)

    for relative in (
        "scripts/__init__.py",
        "scripts/hpo/__init__.py",
        "scripts/hpo/campaign_init.py",
        "scripts/workflow/__init__.py",
        "scripts/workflow/cluster.py",
        "scripts/workflow/dvc_workspace.py",
        "scripts/workflow/pinned_inputs.py",
        "scripts/workflow/run_config.py",
        "scripts/workflow/remote_run.sh",
        "scripts/workflow/snakemake_coordinator.sh",
        "scripts/workflow/snakemake_coordinator.sbatch",
    ):
        destination = source_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / relative, destination)

    source_paths = sorted(
        (
            path.relative_to(source_root)
            for path in source_root.rglob("*")
            if path.is_file() or path.is_symlink()
        ),
        key=lambda path: path.as_posix(),
    )
    source_digest = run_config.source_snapshot_sha256(source_root, source_paths)
    state = staging / ".state"
    state.mkdir()
    (state / "source-files.bin").write_bytes(
        b"".join(os.fsencode(path.as_posix()) + b"\0" for path in source_paths)
    )

    sif = tmp_path / "containers/runtime.sif"
    sif.parent.mkdir(exist_ok=True)
    sif.write_bytes(b"immutable runtime")
    sif_digest = run_support.sha256_file(sif)
    Path(f"{sif}.sha256").write_text(f"{sif_digest}  {sif.name}\n")

    snakemake_bin = Path("/usr/local/bin/snakemake")
    tooling_python = Path("/usr/local/bin/python")
    config = _workflow_config(run_root, run_root / "source")
    config["source"]["source_snapshot_sha256"] = source_digest
    config["source"]["source_file_count"] = len(source_paths)
    config["container"] = {
        "sif": str(sif),
        "digest_file": f"{sif}.sha256",
    }
    config["workflow"]["snakemake_bin"] = str(snakemake_bin)
    config["workflow"]["snakemake_version"] = version("snakemake")
    if configure is not None:
        configure(config)
    config_path = staging / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    run_config.write_dispatch_request(config_path, state / "dispatch.tsv", source_root)

    request = (state / "dispatch.tsv").read_text()
    expected = f"tooling_python\t{tooling_python}\n"
    assert expected in request

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    singularity = fake_bin / "singularity"
    singularity.write_text(
        f"""#!/bin/bash
set -euo pipefail
test "$1" = exec
shift
working_directory=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --cleanenv|--containall)
      shift
      ;;
    --bind)
      shift 2
      ;;
    --env)
      export "$2"
      shift 2
      ;;
    --pwd)
      working_directory="$2"
      shift 2
      ;;
    *)
      shift
      break
      ;;
  esac
done
cd "$working_directory"
case "$1" in
  /usr/local/bin/python)
    shift
    exec {sys.executable} "$@"
    ;;
  /usr/local/bin/snakemake)
    shift
    exec {Path(sys.executable).parent / "snakemake"} "$@"
    ;;
esac
exec "$@"
"""
    )
    singularity.chmod(0o755)
    env = os.environ | {"PATH": f"{fake_bin}:{os.environ['PATH']}"}
    return staging, run_root, env


def test_transferred_runner_publishes_once_and_reserves_run_id(
    tmp_path: Path,
) -> None:
    staging, run_root, env = _make_remote_run_staging(tmp_path, token="owner")
    runner = staging / "source/scripts/workflow/remote_run.sh"

    result = subprocess.run(
        [str(runner), "publish"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout == f"published:{run_root}"
    assert not staging.exists()
    assert (run_root / ".state/published.done").is_file()
    assert (run_root / ".state/dispatch.tsv").is_file()
    assert not (run_root / "config.yaml").stat().st_mode & 0o222
    assert not (run_root / "source").stat().st_mode & 0o222
    reservation = run_root.parent / ".reservations/test-run"
    assert reservation.is_dir()
    assert (reservation / "owner").read_text() == ".staging-test-run.owner\n"

    competing, _, env = _make_remote_run_staging(tmp_path, token="competitor")
    duplicate = subprocess.run(
        [str(competing / "source/scripts/workflow/remote_run.sh"), "publish"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert duplicate.returncode == 73
    assert "already reserved" in duplicate.stderr
    assert run_root.is_dir()


def test_transferred_runner_rejects_tampered_config_before_reservation(
    tmp_path: Path,
) -> None:
    staging, run_root, env = _make_remote_run_staging(tmp_path, token="tampered")
    config_path = staging / "config.yaml"
    config_path.write_text(config_path.read_text() + "tampered: true\n")

    result = subprocess.run(
        [str(staging / "source/scripts/workflow/remote_run.sh"), "publish"],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "config failed SHA-256" in result.stderr
    assert not run_root.exists()
    assert not (run_root.parent / ".reservations/test-run").exists()


def test_transferred_runner_submission_is_idempotent_and_pinned(
    tmp_path: Path,
) -> None:
    staging, run_root, env = _make_remote_run_staging(tmp_path, token="submit")
    subprocess.run(
        [str(staging / "source/scripts/workflow/remote_run.sh"), "publish"],
        env=env,
        check=True,
    )

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    calls = tmp_path / "sbatch.calls"
    sbatch = fake_bin / "sbatch"
    sbatch.write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$*" >>"$CALLS_FILE"\n'
        "printf '12345;cluster\\n'\n"
    )
    sbatch.chmod(0o755)
    squeue = fake_bin / "squeue"
    squeue.write_text("#!/bin/bash\nprintf 'RUNNING\\n'\n")
    squeue.chmod(0o755)
    env = env | {
        "PATH": f"{fake_bin}:{env['PATH']}",
        "CALLS_FILE": str(calls),
    }
    runner = run_root / "source/scripts/workflow/remote_run.sh"

    first = subprocess.run(
        [str(runner), "submit"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    second = subprocess.run(
        [str(runner), "submit"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert first.stdout == "submitted:12345"
    assert second.stdout == "active:12345:RUNNING"
    call_lines = calls.read_text().splitlines()
    assert len(call_lines) == 1
    assert "--nodes=1" in call_lines[0]
    assert "--ntasks=4" in call_lines[0]
    assert "--cpus-per-task=20" in call_lines[0]
    assert "--gres=gpu:4" in call_lines[0]
    assert "--mem" not in call_lines[0]
    assert "--cores" not in call_lines[0]
    assert (
        str(run_root / "source/scripts/workflow/snakemake_coordinator.sh")
        in call_lines[0]
    )
    assert (run_root / ".state/coordinator.job_id").read_text() == "12345\n"
    attempt_id = (run_root / ".state/active_execution").read_text().strip()
    attempt_root = run_root / ".state/executions" / attempt_id
    binding = attempt_root / "binding.tsv"
    assert "mode\tbatch\n" in binding.read_text()
    assert "allocation_job_id\t12345\n" in binding.read_text()
    assert (
        run_root.parent / "by-slurm" / "12345" / "test-run" / attempt_id
    ).resolve() == run_root


def test_transferred_runner_submits_gpp_preprocessing_without_gpus(
    tmp_path: Path,
) -> None:
    staging, run_root, env = _make_remote_run_staging(
        tmp_path, token="gpp", configure=_gpp_preprocess_allocation
    )
    subprocess.run(
        [str(staging / "source/scripts/workflow/remote_run.sh"), "publish"],
        env=env,
        check=True,
    )
    fake_bin = tmp_path / "bin"
    calls = tmp_path / "sbatch.calls"
    sbatch = fake_bin / "sbatch"
    sbatch.write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$*" >>"$CALLS_FILE"\n'
        "printf '12345;cluster\\n'\n"
    )
    sbatch.chmod(0o755)
    env = env | {"PATH": f"{fake_bin}:{env['PATH']}", "CALLS_FILE": str(calls)}

    subprocess.run(
        [str(run_root / "source/scripts/workflow/remote_run.sh"), "submit"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    call = calls.read_text().splitlines()[0]
    assert "--partition=gpp" in call
    assert "--qos=gp_bscls" in call
    assert "--ntasks=1" in call
    assert "--cpus-per-task=112" in call
    # Overrides the GPU default in the coordinator sbatch header.
    assert "--gres=none" in call
    assert "--mem" not in call


def _nord4_preprocess_allocation(config: dict) -> None:
    _gpp_preprocess_allocation(config)
    config["resources"]["allocation"].update(
        {"partition": "main", "qos": "bsc_ls", "cpus_per_task": 48}
    )


def test_transferred_runner_submits_nord4_preprocessing_without_gpus(
    tmp_path: Path,
) -> None:
    staging, run_root, env = _make_remote_run_staging(
        tmp_path, token="nord4", configure=_nord4_preprocess_allocation
    )
    subprocess.run(
        [str(staging / "source/scripts/workflow/remote_run.sh"), "publish"],
        env=env,
        check=True,
    )
    fake_bin = tmp_path / "bin"
    calls = tmp_path / "sbatch.calls"
    sbatch = fake_bin / "sbatch"
    sbatch.write_text(
        '#!/bin/bash\nprintf \'%s\\n\' "$*" >>"$CALLS_FILE"\n'
        "printf '12345;cluster\\n'\n"
    )
    sbatch.chmod(0o755)
    env = env | {"PATH": f"{fake_bin}:{env['PATH']}", "CALLS_FILE": str(calls)}

    subprocess.run(
        [str(run_root / "source/scripts/workflow/remote_run.sh"), "submit"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    call = calls.read_text().splitlines()[0]
    assert "--partition=main" in call
    assert "--qos=bsc_ls" in call
    assert "--cpus-per-task=48" in call
    assert "--gres=none" in call
    assert "--mem" not in call


def test_transferred_runner_attaches_without_sbatch(
    tmp_path: Path,
) -> None:
    staging, run_root, env = _make_remote_run_staging(tmp_path, token="attach")
    subprocess.run(
        [str(staging / "source/scripts/workflow/remote_run.sh"), "publish"],
        env=env,
        check=True,
    )

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    srun_calls = tmp_path / "srun.calls"
    forbidden_sbatch = fake_bin / "sbatch"
    forbidden_sbatch.write_text("#!/bin/bash\nexit 99\n")
    forbidden_sbatch.chmod(0o755)
    scontrol = fake_bin / "scontrol"
    scontrol.write_text(
        "#!/bin/bash\n"
        'printf "JobId=98765 JobState=RUNNING UserId=%s(1) Account=bsc08 '
        "QOS=acc_interactive Partition=accinteractive NumNodes=1 NumTasks=4 "
        "NumCPUs=80 AllocTRES=cpu=80,gres/gpu=4 "
        'EndTime=2099-01-01T00:00:00\\n" "$USER"\n'
    )
    scontrol.chmod(0o755)
    srun = fake_bin / "srun"
    srun.write_text('#!/bin/bash\nprintf \'%s\\n\' "$*" >>"$SRUN_CALLS"\nexit 0\n')
    srun.chmod(0o755)
    fake_date = fake_bin / "date"
    fake_date.write_text(
        "#!/bin/bash\n"
        'if [ "${1:-}" = "-d" ]; then printf "4070908800\\n"; '
        'else exec /bin/date "$@"; fi\n'
    )
    fake_date.chmod(0o755)
    env = env | {
        "PATH": f"{fake_bin}:{env['PATH']}",
        "SRUN_CALLS": str(srun_calls),
    }
    runner = run_root / "source/scripts/workflow/remote_run.sh"

    result = subprocess.run(
        [str(runner), "attach", "98765"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.startswith("coordinator-finished:0:")
    attempt_id = result.stdout.strip().split(":", 2)[2]
    attempt_root = run_root / ".state/executions" / attempt_id
    for _ in range(100):
        if (attempt_root / "completed.tsv").is_file():
            break
        time.sleep(0.02)
    assert (attempt_root / "completed.tsv").is_file()
    assert "exit_code\t0\n" in (attempt_root / "completed.tsv").read_text()
    assert "mode\texisting-allocation\n" in (attempt_root / "binding.tsv").read_text()
    assert "--jobid=98765" in srun_calls.read_text()
    assert "--job-name=snakemake-coordinator" in srun_calls.read_text()
    assert "--overlap" in srun_calls.read_text()
    assert not (tmp_path / "sbatch.calls").exists()
    assert (
        run_root.parent / "by-slurm" / "98765" / "test-run" / attempt_id
    ).resolve() == run_root


@pytest.mark.parametrize("mode", ["batch", "existing-allocation"])
@pytest.mark.parametrize("exit_code", [0, 17])
def test_container_coordinator_preserves_capacity_and_completion(
    tmp_path: Path, mode: str, exit_code: int
) -> None:
    run_root = tmp_path / "run"
    attempt_root = run_root / ".state/executions/attempt"
    source_root = run_root / "source"
    attempt_root.mkdir(parents=True)
    source_root.mkdir()
    (run_root / "config.yaml").write_text("{}\n")
    checkpoint_dir = tmp_path / "previous-run/checkpoints"
    checkpoint_dir.mkdir(parents=True)
    (run_root / ".state/dispatch.tsv").write_text(
        f"run_id\trun\ncheckpoint_input_dir\t{checkpoint_dir}\n"
    )
    capture = tmp_path / "capacity.txt"
    sif = tmp_path / "runtime.sif"
    sif.touch()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    # Only the container runtime is executable on the host. The in-container
    # Snakemake path deliberately does not exist in this test fixture.
    singularity = fake_bin / "singularity"
    singularity.write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        'if [ "$1" = buildcfg ]; then printf "SESSIONDIR=%s\\n" '
        '"${TMPDIR:-/tmp}/singularity/mnt/session"; exit 0; fi\n'
        'printf "%s\\n" "$@" >"$CAPTURE.container"\n'
        'test "$1" = exec\nshift\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  case "$1" in\n'
        "    --cleanenv|--containall) shift ;;\n"
        "    --bind|--pwd) shift 2 ;;\n"
        '    --env) export "$2"; shift 2 ;;\n'
        "    *) break ;;\n"
        "  esac\ndone\n"
        'test "$1" = "$EXPECTED_SIF"\nshift\n'
        'test "$1" = /usr/local/bin/snakemake\nshift\n'
        'printf "%s\\t%s\\t%s\\n" "$SLURM_JOB_NUM_NODES" "$SLURM_NTASKS" '
        '"$SLURM_CPUS_PER_TASK" >"$CAPTURE"\n'
        'printf "%s\\n" "$@" >"$CAPTURE.args"\n'
        'printf "%s\\n" "$EPIFORECASTER_EXECUTION_MODE" >"$CAPTURE.mode"\n'
        f"exit {exit_code}\n"
    )
    singularity.chmod(0o755)
    coordinator = REPO_ROOT / "scripts/workflow/snakemake_coordinator.sh"
    env = os.environ | {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "EXPECTED_SIF": str(sif),
        "SLURM_JOB_ID": "98765",
        "SLURM_STEP_ID": "7",
        "SLURM_NNODES": "1",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NTASKS": "2" if mode == "batch" else "1",
        "SLURM_CPUS_PER_TASK": "20",
    }
    result = subprocess.run(
        [str(coordinator), str(run_root), str(sif), "2", "20", mode, str(attempt_root)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == exit_code, result.stderr
    assert capture.read_text() == "1\t2\t20\n"
    assert Path(f"{capture}.mode").read_text().strip() == mode
    container_arguments = Path(f"{capture}.container").read_text().splitlines()
    assert f"{sif.parent}:{sif.parent}:ro" in container_arguments
    assert f"{checkpoint_dir}:{checkpoint_dir}:ro" in container_arguments
    arguments = Path(f"{capture}.args").read_text().splitlines()
    assert arguments[arguments.index("--cores") + 1] == "40"
    assert arguments[arguments.index("--jobs") + 1] == "2"
    assert arguments[arguments.index("--resources") + 1] == "gpu=2"
    assert f"exit_code\t{exit_code}\n" in (attempt_root / "completed.tsv").read_text()
    assert (attempt_root / "coordinator.step_id").read_text() == "7\n"


def test_step_builder_disables_cpu_binding_for_existing_allocations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _workflow_config(Path("/runs/test-run"), Path("/source"))
    allocation = run_config.validate_mn5_allocation(config)
    monkeypatch.delenv("EPIFORECASTER_EXECUTION_MODE", raising=False)
    batch_step = StepBuilder.for_run(config, allocation).cpu_step("finalize-crossval")

    monkeypatch.setenv("EPIFORECASTER_EXECUTION_MODE", "existing-allocation")
    interactive_step = StepBuilder.for_run(config, allocation).cpu_step(
        "finalize-crossval"
    )

    assert "--cpu-bind=none" not in batch_step
    assert "--cpu-bind=none" in interactive_step


@pytest.mark.parametrize("command", ["run", "dry-run"])
def test_dispatcher_rejects_submission_time_snakemake_arguments(
    tmp_path: Path,
    command: str,
) -> None:
    program = _workflow_shell_source(tmp_path) + f"main {command} test-run --cores 4\n"

    result = subprocess.run(
        ["bash", "-c", program],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "Usage:" in result.stderr


def test_container_wrapper_preserves_scientific_exit_status(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    source_root = tmp_path / "source"
    fake_bin = tmp_path / "bin"
    scratch = tmp_path / "scratch"
    sif = tmp_path / "runtime.sif"
    run_root.mkdir()
    source_root.mkdir()
    fake_bin.mkdir()
    scratch.mkdir()
    sif.touch()

    singularity = fake_bin / "singularity"
    singularity.write_text("#!/bin/bash\nexit 7\n")
    singularity.chmod(0o755)
    wrapper = REPO_ROOT / "scripts/workflow/mn5_container_exec.sh"
    env = os.environ | {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "TMPDIR": str(scratch),
    }

    result = subprocess.run(
        [
            "bash",
            str(wrapper),
            "--run-root",
            str(run_root),
            "--source-root",
            str(source_root),
            "--sif",
            str(sif),
            "--",
            "scientific-command",
            "argument with spaces",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 7
    assert not (scratch / "epiforecaster" / run_root.name / "local_batch_0").exists()


def test_run_scoped_dvc_push_uses_parent_workspace_bind(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    source_root = tmp_path / "source"
    remote = tmp_path / "remote"
    cache = tmp_path / "cache"
    run_root.mkdir()
    source_root.mkdir()
    remote.mkdir()
    cache.mkdir()

    steps = StepBuilder(
        run_root=run_root,
        source_root=source_root,
        sif=str(tmp_path / "runtime.sif"),
        dvc_remote=str(remote),
        dvc_cache=str(cache),
        cpus_per_task=20,
        mps_clients_per_gpu=1,
        execution_mode=None,
    )

    command = steps.dvc_step(
        "retain-training-evidence",
        mode="push",
        promotion_root=str(run_root / "evidence"),
    )

    assert "--promotion-root" not in shlex.split(command)

    global_promotion_command = steps.dvc_step(
        "promote", mode="push", promotion_root=str(tmp_path / "promoted")
    )

    global_parts = shlex.split(global_promotion_command)
    promotion_index = global_parts.index("--promotion-root")
    assert global_parts[promotion_index + 1] == str(tmp_path / "promoted")


@pytest.mark.parametrize("sidecar", [False, True])
def test_container_wrapper_avoids_run_scoped_child_bind_for_dvc_push(
    tmp_path: Path,
    sidecar: bool,
) -> None:
    run_root = tmp_path / "run"
    source_root = tmp_path / "source"
    remote = tmp_path / "remote"
    cache = tmp_path / "cache"
    fake_bin = tmp_path / "bin"
    scratch = tmp_path / "scratch"
    capture = tmp_path / "singularity-arguments.txt"
    sif = tmp_path / "runtime.sif"
    for directory in (run_root, source_root, remote, cache, fake_bin, scratch):
        directory.mkdir()
    sif.touch()

    if sidecar:
        Path(f"{sif}.sha256").write_text("a" * 64 + "  runtime.sif\n")

    singularity = fake_bin / "singularity"
    singularity.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >"$CAPTURE"\n')
    singularity.chmod(0o755)
    wrapper = REPO_ROOT / "scripts/workflow/mn5_container_exec.sh"
    env = os.environ | {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "TMPDIR": str(scratch),
        "CAPTURE": str(capture),
    }

    subprocess.run(
        [
            "bash",
            str(wrapper),
            "--run-root",
            str(run_root),
            "--source-root",
            str(source_root),
            "--sif",
            str(sif),
            "--dvc-mode",
            "push",
            "--dvc-remote",
            str(remote),
            "--dvc-cache",
            str(cache),
            "--",
            "scientific-command",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    binds = [
        line
        for line in capture.read_text().splitlines()
        if line.startswith(f"{run_root}:")
    ]
    assert binds == [f"{run_root}:/workspace/run:rw"]
    arguments = capture.read_text().splitlines()
    assert "HOME=/tmp" not in arguments
    assert (f"{sif.parent}:{sif.parent}:ro" in arguments) is sidecar
    assert f"{sif}.sha256:{sif}.sha256:ro" not in arguments


def test_workflow_dispatch_enforces_isolation_and_single_coordinator() -> None:
    dispatcher = (REPO_ROOT / "scripts/workflow/mn5_workflow.sh").read_text()
    remote_runner = (REPO_ROOT / "scripts/workflow/remote_run.sh").read_text()
    container_exec = (REPO_ROOT / "scripts/workflow/mn5_container_exec.sh").read_text()
    coordinator = (
        REPO_ROOT / "scripts/workflow/snakemake_coordinator.sbatch"
    ).read_text()
    shared_coordinator = (
        REPO_ROOT / "scripts/workflow/snakemake_coordinator.sh"
    ).read_text()
    launcher = (REPO_ROOT / "scripts/workflow/launch_parallel_workers.sh").read_text()
    worker = (REPO_ROOT / "scripts/workflow/run_parallel_worker.sh").read_text()

    assert "remote_bash" not in dispatcher
    assert "declare -f" not in dispatcher
    assert "remote_function" not in dispatcher
    assert "remote_run.sh" in dispatcher
    assert 'staging_root="$REMOTE_WORKFLOW_RUN_ROOT/.staging-' in dispatcher
    assert "--dispatch-file" in dispatcher
    assert "uv sync" not in dispatcher
    assert "uv sync" not in remote_runner
    assert 'REMOTE_SNAKEMAKE_BIN="/usr/local/bin/snakemake"' in dispatcher
    assert 'TOOLING_KEY="sif-sha256:$observed_sha"' in dispatcher
    assert "executor_commit=" not in dispatcher
    assert "EXECUTOR_SUBMODULE" not in dispatcher
    assert 'exec 9>"$RUN_ROOT/.state/coordinator.launch.lock"' in remote_runner
    assert "workflow/config/mn5_train.yaml" in dispatcher
    assert "$RUN_ROOT/.state/workflow.done" in remote_runner
    assert "sbatch --parsable" in remote_runner
    assert '"--ntasks=$TASKS"' in remote_runner
    assert '"--cpus-per-task=$CPUS_PER_TASK"' in remote_runner
    assert '"--gres=$GRES"' in remote_runner
    assert '"--signal=USR1@$CLOSEOUT_SIGNAL_SECONDS"' in remote_runner
    assert '"$TASKS"' in remote_runner
    assert '"$CPUS_PER_TASK"' in remote_runner
    assert (
        '"$@"'
        not in remote_runner.split("submit_run()", 1)[1].split("show_status()", 1)[0]
    )
    assert "--mem" not in coordinator
    assert "launch_coordinator_step" in remote_runner
    assert "--overlap" in remote_runner
    assert "probe-worker" in remote_runner
    assert "acc_interactive" in remote_runner
    assert "active_attempt_status" in remote_runner
    assert "--dvc-project-root" not in container_exec
    assert "--containall" in container_exec
    assert '"$DVC_REMOTE:$DVC_REMOTE:ro"' in container_exec
    assert '"$DVC_REMOTE:$DVC_REMOTE:rw"' in container_exec
    assert (
        'execution_id="${slurm_job_id}_${slurm_step_id}_${slurm_proc_id}"'
        in container_exec
    )
    assert (
        'allocated_cpus="${REQUESTED_CPUS:-${SLURM_CPUS_PER_TASK:-1}}"'
        in container_exec
    )
    assert "trap - EXIT" in container_exec
    assert 'chmod -R u+w "$SCRATCH_ROOT"' in container_exec
    assert 'exit "$status"' in container_exec
    assert 'exec "$COORDINATOR" "$@"' in coordinator
    assert '"$SOURCE_ROOT/scripts/workflow/snakemake_coordinator.sh"' in remote_runner
    assert 'exec 9>"$RUN_ROOT/.state/coordinator.run.lock"' in shared_coordinator
    assert "EPIFORECASTER_EXECUTION_MODE" in shared_coordinator
    assert "#SBATCH --ntasks=4" in coordinator
    assert "#SBATCH --cpus-per-task=20" in coordinator
    assert "#SBATCH --gres=gpu:4" in coordinator
    assert '--ntasks="$wave_workers"' in launcher
    assert '--worker-offset "$worker_offset"' in launcher
    assert "--gpus-per-task=1" in launcher
    assert "--kill-on-bad-exit=1" in launcher
    assert 'WORKER_INDEX="${SLURM_PROCID:' in worker
    assert "EPIFORECASTER_WORKER_ID=$WORKER_INDEX" in worker


def test_parallel_worker_publishes_continuation_receipt(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    workflow_root = source_root / "scripts/workflow"
    workflow_root.mkdir(parents=True)
    worker_script = workflow_root / "run_parallel_worker.sh"
    shutil.copy2(
        REPO_ROOT / "scripts/workflow/run_parallel_worker.sh",
        worker_script,
    )
    container_exec = workflow_root / "mn5_container_exec.sh"
    container_exec.write_text('#!/bin/bash\nexit "$FAKE_STATUS"\n')
    container_exec.chmod(0o755)
    run_root = tmp_path / "run"
    marker_root = run_root / ".state/workers/ablation"
    marker_root.mkdir(parents=True)

    result = subprocess.run(
        [
            str(worker_script),
            "--run-root",
            str(run_root),
            "--source-root",
            str(source_root),
            "--sif",
            str(tmp_path / "runtime.sif"),
            "--cpus",
            "20",
            "--worker-group",
            "ablation",
            "--worker-offset",
            "0",
            "--",
            "echo",
            "unused",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=os.environ
        | {
            "FAKE_STATUS": "75",
            "SLURM_JOB_ID": "12345",
            "SLURM_STEP_ID": "0",
            "SLURM_PROCID": "0",
        },
    )

    assert result.returncode == 0
    assert not (marker_root / "000.done").exists()
    assert "outcome=continuation" in (marker_root / "000.partial").read_text()


@pytest.mark.parametrize(
    ("journal_status", "expected_exit", "continuation"),
    [(0, 0, False), (75, 75, True), (1, 1, False)],
)
def test_parallel_launcher_uses_journal_after_worker_receipts(
    tmp_path: Path, journal_status: int, expected_exit: int, continuation: bool
) -> None:
    source_root = tmp_path / "source"
    workflow_root = source_root / "scripts/workflow"
    workflow_root.mkdir(parents=True)
    launcher = workflow_root / "launch_parallel_workers.sh"
    shutil.copy2(REPO_ROOT / "scripts/workflow/launch_parallel_workers.sh", launcher)
    checker = workflow_root / "mn5_container_exec.sh"
    checker.write_text('#!/bin/bash\nexit "$FAKE_JOURNAL_STATUS"\n')
    checker.chmod(0o755)
    run_root = tmp_path / "run"
    marker_root = run_root / ".state/workers/ablation_test"
    marker_root.mkdir(parents=True)
    # The launcher clears stale receipts, so the rank publishes a fresh one.
    (workflow_root / "run_parallel_worker.sh").write_text(
        f"#!/bin/bash\necho outcome=continuation >{marker_root}/000.partial\n"
    )
    (workflow_root / "run_parallel_worker.sh").chmod(0o755)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "srun").write_text(
        '#!/bin/bash\nif [[ " $* " == *" --cpus-per-task=1 "* ]]; then\n'
        '  exit "$FAKE_JOURNAL_STATUS"\nfi\n'
        'for a in "$@"; do case "$a" in *run_parallel_worker.sh) "$a";; esac; done\n'
        "exit 0\n"
    )
    (fake_bin / "srun").chmod(0o755)

    result = subprocess.run(
        [
            str(launcher),
            "--run-root",
            str(run_root),
            "--source-root",
            str(source_root),
            "--sif",
            str(tmp_path / "runtime.sif"),
            "--workers",
            "1",
            "--cpus-per-task",
            "20",
            "--worker-group",
            "ablation_test",
            "--",
            "python",
            "-m",
            "scripts.hpo.ablation_worker",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=os.environ
        | {
            "FAKE_JOURNAL_STATUS": str(journal_status),
            "SLURM_JOB_NUM_NODES": "1",
            "SLURM_NTASKS": "1",
            "SLURM_CPUS_PER_TASK": "20",
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
        },
    )

    assert result.returncode == expected_exit
    assert (run_root / ".state/continuation.required").exists() == continuation


def test_snapshot_rejects_dvc_mount_parent_missing_from_inventory(
    tmp_path: Path,
) -> None:
    pointer = tmp_path / "raw.dvc"
    pointer.write_text(
        yaml.safe_dump({"outs": [{"md5": "a.dir", "path": "inputs/raw/data"}]})
    )
    config = {"dvc": {"targets": ["raw.dvc"]}}
    with pytest.raises(ValueError, match="DVC mount parents"):
        run_config.validate_code_data_separation(tmp_path, [Path("raw.dvc")], config)
    parent = tmp_path / "inputs/raw"
    parent.mkdir(parents=True)
    # A directory that only exists locally is not enough for the source bundle.
    with pytest.raises(ValueError, match="DVC mount parents"):
        run_config.validate_code_data_separation(tmp_path, [Path("raw.dvc")], config)
    pointer.rename(parent / "data.dvc")
    (parent / "data.dvc").write_text(
        yaml.safe_dump({"outs": [{"md5": "a.dir", "path": "data"}]})
    )
    relative = Path("inputs/raw/data.dvc")
    assert run_config.validate_code_data_separation(
        tmp_path, [relative], {"dvc": {"targets": [str(relative)]}}
    ) == {relative: Path("inputs/raw/data")}


def _write_init_campaign(
    source_root: Path, checkpoints: dict[str, Path], *, use: dict[str, str | None]
) -> str:
    """Write a campaign declaration subset that carries init checkpoints."""
    relative = "configs/campaigns/transfer.yaml"
    path = source_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(
            {
                "campaign_id": "transfer",
                "init_checkpoints": {name: str(p) for name, p in checkpoints.items()},
                "conditions": [
                    {"name": name, "init_checkpoint": checkpoint}
                    for name, checkpoint in use.items()
                ],
            }
        )
    )
    return relative


def _ablation_init_config(run_root: Path, source_root: Path, campaign: str) -> dict:
    config = _workflow_config(run_root, source_root)
    config["workflow"].update({"kind": "ablation"})
    config["ablation"] = {
        "study_name": "transfer",
        "campaign": campaign,
        "workers": 4,
        "timeout_s": 3000,
        "closeout_signal_seconds": 600,
        "recover_stale_running": True,
    }
    config.pop("optuna")
    config.pop("promotion")
    return config


def test_dispatch_request_lists_campaign_init_checkpoint_directories(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs/test-run"
    source_root = tmp_path / "snapshot"
    campaign = _write_init_campaign(
        source_root,
        {"a": Path("/gpfs/synth/a/best.pt"), "b": Path("/gpfs/synth/b/best.pt")},
        use={"real-only": None, "ft-a": "a", "ft-b": "b"},
    )
    config = _ablation_init_config(run_root, run_root / "source", campaign)
    config["container"] = {
        "sif": "/containers/runtime.sif",
        "digest_file": "/containers/runtime.sif.sha256",
    }
    config_path = tmp_path / "config.yaml"
    dispatch_path = tmp_path / "dispatch.tsv"
    config_path.write_text(yaml.safe_dump(config))

    run_config.write_dispatch_request(config_path, dispatch_path, source_root)

    lines = dispatch_path.read_text().splitlines()
    assert [line for line in lines if line.startswith("checkpoint_input_dir")] == [
        "checkpoint_input_dir\t/gpfs/synth/a",
        "checkpoint_input_dir\t/gpfs/synth/b",
    ]


def test_campaign_init_checkpoint_declarations_fail_before_transfer(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "snapshot"
    run_root = tmp_path / "runs/test-run"
    campaign = _write_init_campaign(
        source_root, {"a": Path("/gpfs/a.pt")}, use={"real-only": None, "ft": "typo"}
    )
    config = _ablation_init_config(run_root, run_root / "source", campaign)

    with pytest.raises(ValueError, match="undeclared init_checkpoint"):
        pinned_inputs.declared_inputs(config, source_root)


def test_prepare_run_pins_campaign_init_checkpoints(tmp_path: Path) -> None:
    run_root = tmp_path / "runs/transfer"
    source_root = run_root / "source"
    _write_pointer(
        source_root,
        "data/files/raw.zarr.dvc",
        md5="raw.dir",
        output_name="raw.zarr",
    )
    _write_pointer(
        source_root,
        "data/processed/processed.zarr.dvc",
        md5="processed.dir",
        output_name="processed.zarr",
    )
    external = tmp_path / "pretrain"
    external.mkdir()
    (external / "a.pt").write_bytes(b"synthetic a")
    (external / "b.pt").write_bytes(b"synthetic b")
    campaign = _write_init_campaign(
        source_root,
        {"a": external / "a.pt", "b": external / "b.pt"},
        use={"real-only": None, "ft-a": "a", "ft-b": "b"},
    )
    config = _ablation_init_config(run_root, source_root, campaign)
    config_path = run_root / "config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config))
    _write_published_run_contract(run_root, config_path, config)
    config_path.chmod(0o444)
    source_root.chmod(0o555)

    try:
        manifest_path = run_support.prepare_run(config_path, source_root, run_root)
    finally:
        source_root.chmod(0o755)

    manifest = yaml.safe_load(manifest_path.read_text())
    for name, payload in (("a", b"synthetic a"), ("b", b"synthetic b")):
        pinned = run_root / f"inputs/campaign_init/transfer/{name}.pt"
        record = manifest["pinned_inputs"][f"campaign_init/transfer/{name}"]
        assert pinned.read_bytes() == payload
        assert not pinned.stat().st_mode & 0o222
        assert record["pinned_checkpoint"] == str(pinned)
        assert record["pinned_checkpoint_relative"] == (
            f"inputs/campaign_init/transfer/{name}.pt"
        )
        assert record["configured_checkpoint"] == str(external / f"{name}.pt")
        assert record["checkpoint_sha256"] == hashlib.sha256(payload).hexdigest()
        assert (
            manifest["identity"]["campaign_init_checkpoint_sha256"]["transfer"][name]
            == hashlib.sha256(payload).hexdigest()
        )
