"""Golden allocations of every checked-in MN5 workflow template.

For each template under `workflow/config/`, the test derives the allocation
as render does, validates it and compares it and the ablation timeouts with
`tests/golden/workflow_allocations.json`. A refactor of the allocation code
must keep these values.

Regenerate the file with `UPDATE_WORKFLOW_GOLDEN=1` only when a change of the
allocations is intended.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from scripts.workflow import run_config


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = REPO_ROOT / "workflow/config"
GOLDEN = Path(__file__).resolve().parent / "golden/workflow_allocations.json"
# A copy-and-fill template leaves its checkpoint empty. The test fills in the
# value that a person sets before render; it does not change the allocation.
FILLED_CHECKPOINTS = {
    "mn5_evaluate.yaml": ("evaluation", "checkpoint"),
    "mn5_synth_pretrain_finetune.template.yaml": ("training", "init_checkpoint"),
    "mn5_synth_pretrain_finetune_smoke.template.yaml": (
        "training",
        "init_checkpoint",
    ),
}


def _resolved(template_path: Path) -> dict[str, Any]:
    config = run_config.load_template(template_path)
    filled = FILLED_CHECKPOINTS.get(template_path.relative_to(TEMPLATES).as_posix())
    if filled is not None:
        section, field = filled
        config[section][field] = "/gpfs/checkpoints/best_model.pt"
    config = run_config.derive_resources(config)
    record: dict[str, Any] = {"allocation": run_config.validate_mn5_allocation(config)}
    for section in ("ablation", "ablation_suite"):
        if isinstance(config.get(section), dict) and "timeout_s" in config[section]:
            record[f"{section}.timeout_s"] = config[section]["timeout_s"]
    return record


def _all_resolved() -> dict[str, dict[str, Any]]:
    return {
        path.relative_to(TEMPLATES).as_posix(): _resolved(path)
        for path in sorted(TEMPLATES.rglob("*.yaml"))
    }


def test_template_allocations_match_golden() -> None:
    actual = _all_resolved()
    if os.environ.get("UPDATE_WORKFLOW_GOLDEN") == "1":
        GOLDEN.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
    expected = json.loads(GOLDEN.read_text())
    assert sorted(actual) == sorted(expected)
    for name, record in expected.items():
        assert actual[name] == record, name
