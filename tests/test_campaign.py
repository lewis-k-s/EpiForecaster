"""The campaign module: one trial config per campaign cell and a light import."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from models.configs import EpiForecasterConfig
from scripts.hpo import ablation_worker as worker
from scripts.hpo.campaign import (
    AblationCampaign,
    bind_pinned_init_checkpoints,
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


@pytest.mark.parametrize("condition", ["baseline", "mobility:off"])
def test_identity_hash_is_the_hash_of_the_trained_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, condition: str
) -> None:
    campaign = load_campaign(_write_campaign(tmp_path, folds=[0, 1]))

    trained = _trained_config(
        monkeypatch, campaign, tmp_path, condition=condition, seed=43, fold=1
    )

    assert trained.training.crossval_enabled is True
    assert training_config_sha256(trained.to_dict()) == (
        hydrated_training_config_sha256(campaign, condition=condition, fold=1, seed=43)
    )


def test_identity_hash_differs_from_the_trained_config_only_in_the_init_path(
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

    assert trained["training"]["init_checkpoint_path"] == str(pin.path)
    trained["training"]["init_checkpoint_path"] = init_checkpoint_identity_value(
        pin.sha256
    )
    assert training_config_sha256(trained) == hydrated_training_config_sha256(
        bound, condition="ft-a", fold=0, seed=42
    )


def test_trial_overrides_reject_a_cell_outside_the_campaign(tmp_path: Path) -> None:
    campaign = load_campaign(_write_campaign(tmp_path, folds=[0, 1]))
    cell = {"condition": "baseline", "init_checkpoint": None, "smoketest": False}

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
            init_checkpoint="/x.pt",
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
