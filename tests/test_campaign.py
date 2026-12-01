"""The campaign module: one trial config per campaign cell and a light import."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from models.configs import EpiForecasterConfig
from scripts.hpo import ablation_worker as worker
from scripts.hpo.campaign import (
    AblationCampaign,
    bind_pinned_init_checkpoints,
    crossval_manifest_identity_value,
    hydrated_training_config_sha256,
    load_campaign,
    training_config_sha256,
    trial_overrides,
)
from scripts.hpo.campaign_init import init_checkpoint_identity_value
from tests.test_ablation_worker import (
    _init_campaign,
    _write_campaign,
    _write_run_manifest,
)


def _trained_config(
    monkeypatch: pytest.MonkeyPatch,
    campaign: AblationCampaign,
    run_root: Path,
    *,
    condition: str,
    seed: int,
    fold: int | None,
) -> EpiForecasterConfig:
    """Run the objective with a fake trainer and return the config it receives."""
    received: list[EpiForecasterConfig] = []
    cell: dict[str, object] = {"condition": condition, "seed": seed, "fold": fold}

    class Trial:
        number = 0

        def suggest_categorical(self, name, choices):  # noqa: ANN001
            return cell[name]

        def set_user_attr(self, key, value):  # noqa: ANN001
            return None

    class Trainer:
        experiment_dir = None

        def __init__(self, config, model_id):  # noqa: ANN001
            received.append(config)

        def run(self) -> dict[str, object]:
            return {
                "best_val_selection_score": 1.0,
                "best_val_selection_metric": "mean_target_wis",
            }

    monkeypatch.setattr(worker, "EpiForecasterTrainer", Trainer)
    worker.objective(Trial(), campaign=campaign, run_root=run_root)
    return received[0]


def _with_manifest_identity(
    trained: dict[str, Any], campaign: AblationCampaign
) -> dict[str, Any]:
    """Replace the trained manifest path with its identity value."""
    assert campaign.split_manifest is not None
    assert trained["training"]["crossval_manifest_path"] == str(campaign.split_manifest)
    trained["training"]["crossval_manifest_path"] = crossval_manifest_identity_value(
        campaign.split_manifest
    )
    return trained


@pytest.mark.parametrize("condition", ["baseline", "mobility:off"])
def test_identity_hash_is_the_hash_of_the_trained_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, condition: str
) -> None:
    campaign = load_campaign(_write_campaign(tmp_path, folds=[0, 1]))

    trained = _trained_config(
        monkeypatch, campaign, tmp_path, condition=condition, seed=43, fold=1
    )

    assert trained.training.crossval_enabled is True
    identity = _with_manifest_identity(trained.to_dict(), campaign)
    assert training_config_sha256(identity) == (
        hydrated_training_config_sha256(campaign, condition=condition, fold=1, seed=43)
    )


def test_identity_hash_differs_from_the_trained_config_only_in_file_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = _init_campaign(tmp_path, folds=[0, 1])
    manifest = _write_run_manifest(
        tmp_path / "run", campaign, {"synth-a": b"a", "synth-b": b"b"}
    )
    bound = bind_pinned_init_checkpoints(campaign, manifest)
    pin = bound.pinned_init_checkpoints["synth-a"]

    trained = _trained_config(
        monkeypatch, bound, tmp_path, condition="ft-a", seed=42, fold=0
    ).to_dict()
    trained = _with_manifest_identity(trained, bound)

    assert trained["training"]["init_checkpoint_path"] == str(pin.path)
    trained["training"]["init_checkpoint_path"] = init_checkpoint_identity_value(
        pin.sha256
    )
    assert training_config_sha256(trained) == hydrated_training_config_sha256(
        bound, condition="ft-a", fold=0, seed=42
    )


def test_trial_overrides_reject_a_cell_outside_the_campaign(tmp_path: Path) -> None:
    campaign = load_campaign(_write_campaign(tmp_path, folds=[0, 1]))
    cell = {
        "condition": "baseline",
        "crossval_manifest": "splits.json",
        "init_checkpoint": None,
        "smoketest": False,
    }

    with pytest.raises(ValueError, match="paired model seed"):
        trial_overrides(campaign, seed=7, fold=0, **cell)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a fold"):
        trial_overrides(campaign, seed=42, fold=2, **cell)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a fold"):
        trial_overrides(campaign, seed=42, fold=None, **cell)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="declares init checkpoint"):
        trial_overrides(
            campaign,
            condition="baseline",
            seed=42,
            fold=0,
            crossval_manifest="splits.json",
            init_checkpoint="/x.pt",
            smoketest=False,
        )


def _relative_manifest_campaign(directory: Path, manifest_text: str) -> Path:
    """Write a campaign whose split manifest is a path relative to the cwd."""
    directory.mkdir()
    path = _write_campaign(directory, folds=[0, 1])
    (directory / "splits.json").write_text(manifest_text, encoding="utf-8")
    declaration = yaml.safe_load(path.read_text(encoding="utf-8"))
    declaration["cross_validation"]["split_manifest"] = "splits.json"
    path.write_text(yaml.safe_dump(declaration, sort_keys=False), encoding="utf-8")
    return path


def _identity_from(directory: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(directory)
    campaign = load_campaign(directory / "campaign.yaml")
    return hydrated_training_config_sha256(
        campaign, condition="baseline", fold=1, seed=42
    )


def test_identity_hash_names_the_manifest_by_content_not_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = '{"num_folds": 2, "folds": []}\n'
    _relative_manifest_campaign(tmp_path / "one", manifest)
    _relative_manifest_campaign(tmp_path / "two", manifest)
    _relative_manifest_campaign(tmp_path / "three", manifest.replace("[]", "[[]]"))

    first = _identity_from(tmp_path / "one", monkeypatch)

    assert _identity_from(tmp_path / "two", monkeypatch) == first
    assert _identity_from(tmp_path / "three", monkeypatch) != first


def test_trial_overrides_reject_a_fold_without_a_split_manifest(
    tmp_path: Path,
) -> None:
    campaign = load_campaign(_write_campaign(tmp_path, folds=[0, 1]))

    with pytest.raises(ValueError, match="split_manifest"):
        trial_overrides(
            replace(campaign, split_manifest=None),
            condition="baseline",
            seed=42,
            fold=0,
            crossval_manifest=None,
            init_checkpoint=None,
            smoketest=False,
        )


def test_campaign_import_loads_neither_optuna_nor_the_trainer() -> None:
    code = (
        "import sys\n"
        "import scripts.hpo.campaign\n"
        "import evaluation.ablation_probabilistic_analysis\n"
        "loaded = [m for m in sys.modules if m == 'optuna' or m.startswith"
        "(('optuna.', 'training.')) or m == 'training']\n"
        "print(','.join(sorted(loaded)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == ""
