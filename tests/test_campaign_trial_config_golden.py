"""One-off characterization: the trained config of every checked-in campaign cell.

Set ``CAMPAIGN_GOLDEN_WRITE=1`` to record the golden file.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts.hpo import ablation_worker as worker

GOLDEN = Path(__file__).parent / "fixtures" / "campaign_trial_config_golden.json"
CAMPAIGNS = (
    ("configs/campaigns/ablation_smoke_v1.yaml", False),
    ("configs/campaigns/ablation_smoke_v1.yaml", True),
    ("configs/campaigns/ablation_default_v2.yaml", False),
    ("configs/campaigns/ablation_default_v2.yaml", True),
)


def _trained_configs(monkeypatch: pytest.MonkeyPatch, run_root: Path) -> dict[str, str]:
    root = str(Path.cwd())
    received: list[dict[str, object]] = []

    class Trainer:
        experiment_dir = None

        def __init__(self, config, model_id):  # noqa: ANN001
            received.append({"config": config.to_dict(), "model_id": model_id})

        def run(self) -> dict[str, object]:
            return {
                "best_val_selection_score": 0.0,
                "best_val_selection_metric": "mean_target_wis",
            }

    monkeypatch.setattr(worker, "EpiForecasterTrainer", Trainer)
    digests: dict[str, str] = {}
    for campaign_path, smoketest in CAMPAIGNS:
        campaign = worker.load_campaign(Path(campaign_path))
        for params in worker.build_trial_queue(campaign, smoketest=smoketest):

            class Trial:
                number = 7

                def suggest_categorical(self, name, choices):  # noqa: ANN001
                    return params[name]

                def set_user_attr(self, key, value):  # noqa: ANN001
                    return None

            worker.objective(
                Trial(), campaign=campaign, run_root=run_root, smoketest=smoketest
            )
            text = json.dumps(received.pop(), sort_keys=True, default=str)
            text = text.replace(str(run_root), "<run_root>").replace(root, "<root>")
            key = (
                f"{campaign.campaign_id}|smoke={smoketest}|{params['condition']}"
                f"|seed={params['seed']}|fold={params.get('fold')}"
            )
            digests[key] = hashlib.sha256(text.encode()).hexdigest()
    return digests


def test_trained_config_of_every_campaign_cell_is_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    digests = _trained_configs(monkeypatch, tmp_path)
    if os.environ.get("CAMPAIGN_GOLDEN_WRITE") == "1":
        GOLDEN.write_text(json.dumps(digests, indent=1, sort_keys=True) + "\n")
    assert digests == json.loads(GOLDEN.read_text())
