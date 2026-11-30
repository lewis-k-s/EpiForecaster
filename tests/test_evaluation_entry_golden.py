"""One-off characterization of the evaluation outputs (refactor/evaluation-entry).

A tiny CPU training writes its final evaluation, then ``eval_checkpoint``
evaluates the best checkpoint. The test records the summary metrics, the
granular rows and the metadata sidecars. After the refactor only the listed
new metadata keys may differ.

Set ``EVAL_GOLDEN_WRITE=1`` to write the golden file.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from evaluation.eval_loop import eval_checkpoint
from models.configs import OutputConfig, TrainingParams
from tests.dataset_test_helpers import (
    make_epi_config,
    make_tiny_epi_dataset,
    write_zarr_dataset,
)
from training.epiforecaster_trainer import EpiForecasterTrainer

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "evaluation_entry_golden.json"
ALLOWED_NEW_METADATA_KEYS = frozenset(
    {
        "node_metrics_target",
        "eval_log_every",
        "eval_num_workers",
        "eval_prefetch_factor",
        "eval_pin_memory",
        "crossval_fold_index",
        "crossval_num_folds",
        "crossval_holdout_role",
        "crossval_region_set",
        "crossval_manifest_path",
        "crossval_manifest_sha256",
    }
)


def _normalize(value: Any, root: str) -> Any:
    if isinstance(value, float):
        return "nan" if math.isnan(value) else repr(value)
    if isinstance(value, str):
        return value.replace(root, "<tmp>")
    if isinstance(value, dict):
        return {key: _normalize(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize(item, root) for item in value]
    return value


def _rows(path: Path) -> dict[str, Any]:
    frame = pd.read_parquet(path)
    text = frame.to_csv(index=False)
    return {
        "row_count": len(frame),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _meta(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(f"{path.suffix}.meta.json")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def _record(tmp_path: Path) -> dict[str, Any]:
    dataset_path = tmp_path / "tiny.zarr"
    write_zarr_dataset(make_tiny_epi_dataset(periods=20, num_nodes=8), dataset_path)
    config = make_epi_config(dataset_path)
    config.training = TrainingParams(
        epochs=1,
        max_batches=1,
        batch_size=2,
        device="cpu",
        enable_mixed_precision=False,
        num_workers=0,
        val_workers=0,
        test_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        plot_forecasts=False,
        early_stopping_patience=None,
        run_final_evaluation=True,
    )
    config.output = OutputConfig(
        log_dir=str(tmp_path / "training"),
        experiment_name="golden",
        checkpoint_frequency=1,
        wandb_mode="disabled",
        write_granular_eval=True,
    )
    EpiForecasterTrainer(config, model_id="model").run()

    run_dir = tmp_path / "training/golden/model"
    summary = json.loads((run_dir / "test_summary.json").read_text())
    record: dict[str, Any] = {
        "trainer_eval_loss": summary["eval_loss"],
        "trainer_metrics": summary["metrics"],
    }
    for split in ("val", "test"):
        path = run_dir / f"{split}_granular.parquet"
        record[f"trainer_{split}_rows"] = _rows(path)
        record[f"trainer_{split}_meta"] = _meta(path)

    eval_dir = tmp_path / "evaluation"
    granular = eval_dir / "test_granular.parquet"
    per_head = eval_dir / "test_node_metrics_per_head.csv"
    result = eval_checkpoint(
        checkpoint_path=run_dir / "checkpoints/best_model.pt",
        split="test",
        device="cpu",
        node_metrics_csv_path=eval_dir / "test_node_metrics.csv",
        per_head_node_metrics_csv_path=per_head,
        granular_output_path=granular,
    )
    record["eval_loss"] = result["eval_loss"]
    record["eval_metrics"] = result["eval_metrics"]
    record["eval_rows"] = _rows(granular)
    record["eval_meta"] = _meta(granular)
    record["eval_per_head_meta"] = _meta(per_head)
    record["eval_node_metrics"] = (eval_dir / "test_node_metrics.csv").read_text()
    record["eval_per_head_rows"] = per_head.read_text()
    return _normalize(record, str(tmp_path))


@pytest.mark.integration
@pytest.mark.epiforecaster
def test_evaluation_outputs_match_golden(tmp_path: Path) -> None:
    record = _record(tmp_path)
    if os.environ.get("EVAL_GOLDEN_WRITE") == "1":
        GOLDEN_PATH.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert record.keys() == golden.keys()
    for name, expected in golden.items():
        actual = record[name]
        if name.endswith("_meta"):
            assert expected.keys() <= actual.keys(), name
            added = actual.keys() - expected.keys()
            assert added <= ALLOWED_NEW_METADATA_KEYS, (name, sorted(added))
            for key, value in expected.items():
                assert actual[key] == value, (name, key)
        else:
            assert actual == expected, name
