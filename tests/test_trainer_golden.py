"""Golden trace of small trainings: the trainer split must not change behaviour.

Each case trains the tiny synthetic dataset on the CPU with a fixed seed and
records the training dynamics, the checkpoints, the evaluation outputs and
the result of ``run()``. Times and paths are removed. The trace must equal the
file under ``tests/golden/trainer/``. Set ``UPDATE_TRAINER_GOLDEN=1`` to write
the files again when a change is intended.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from models.configs import (
    OutputConfig,
    ResidualScheduleConfig,
    TrainingParams,
)
from tests.dataset_test_helpers import (
    make_epi_config,
    make_tiny_epi_dataset,
    write_zarr_dataset,
)
from training.epiforecaster_trainer import EpiForecasterTrainer

GOLDEN_DIR = Path(__file__).parent / "golden" / "trainer"
VOLATILE_KEY_PARTS = (
    "time",
    "sps",
    "_s_",
    "timestamp",
    "created",
    "pid",
    "artifact_sha256",
)
VOLATILE_SUFFIXES = ("_s", "_at")


def _is_volatile(key: str) -> bool:
    return any(part in key for part in VOLATILE_KEY_PARTS) or key.endswith(
        VOLATILE_SUFFIXES
    )


def _number(value: float) -> float | str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return float(f"{value:.9g}")


def _normalize(value: Any, root: Path) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _normalize(item, root)
            for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))
            if not _is_volatile(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize(item, root) for item in value]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return _number(float(value.detach().cpu()))
        return _tensor_digest(value)
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        return value.replace(str(root), "<ROOT>")
    return repr(type(value).__name__)


def _tensor_digest(tensor: torch.Tensor) -> str:
    data = tensor.detach().cpu().contiguous()
    if data.dtype == torch.bfloat16:
        data = data.float()
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()[:16]


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _state_digest(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        value = state[key]
        if isinstance(value, torch.Tensor):
            digest.update(_tensor_digest(value).encode())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()[:16]


def _checkpoint_trace(path: Path, root: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    trace: dict[str, Any] = {"keys": sorted(checkpoint)}
    for key, value in sorted(checkpoint.items()):
        if key == "model_state_dict":
            trace[key] = _state_digest(value)
        elif key in {
            "optimizer_state_dict",
            "scheduler_state_dict",
            "gradnorm_controller_state_dict",
            "gradnorm_optimizer_state_dict",
        }:
            trace[key] = _normalize(value, root)
        elif key == "rng_state":
            trace[key] = {
                "torch": _tensor_digest(value["torch"]),
                "numpy": _tensor_digest(torch.as_tensor(value["numpy"][1])),
                "python": hashlib.sha256(repr(value["python"]).encode()).hexdigest()[
                    :16
                ],
            }
        else:
            trace[key] = _normalize(value, root)
    return trace


def _model_dir_trace(model_dir: Path, root: Path) -> dict[str, Any]:
    trace: dict[str, Any] = {}
    files = sorted(
        str(path.relative_to(model_dir))
        for path in model_dir.rglob("*")
        if path.is_file() and "wandb" not in path.relative_to(model_dir).parts
    )
    trace["files"] = files
    for name in files:
        path = model_dir / name
        if name.endswith(".pt"):
            trace[name] = _checkpoint_trace(path, root)
        elif name.endswith(".jsonl"):
            rows = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            trace[name] = _normalize(rows, root)
        elif name.endswith(".json"):
            payload = _normalize(json.loads(path.read_text()), root)
            trace[name] = (
                _text_digest(json.dumps(payload, sort_keys=True))
                if name.startswith("gradient_debug/")
                else payload
            )
        elif name.endswith((".csv", ".yaml")):
            trace[name] = _text_digest(path.read_text().replace(str(root), "<ROOT>"))
    return trace


def _config(dataset_path: Path, tmp_path: Path, **training: Any):
    config = make_epi_config(
        dataset_path,
        model_options={
            "gnn_module": "gcn",
            "type": {
                "cases": True,
                "regions": False,
                "biomarkers": True,
                "mobility": True,
            },
        },
    )
    params: dict[str, Any] = {
        "epochs": 3,
        "batch_size": 8,
        "device": "cpu",
        "enable_mixed_precision": False,
        "num_workers": 0,
        "val_workers": 0,
        "test_workers": 0,
        "persistent_workers": False,
        "prefetch_factor": None,
        "plot_forecasts": False,
        "early_stopping_patience": 2,
        "run_final_evaluation": True,
        "retain_best_crps_checkpoint": True,
        "grad_norm_log_frequency": 2,
        "progress_log_frequency": 1,
        "gradient_snapshot_frequency": 3,
        "pathway_gradient_frequency": 3,
        "model_diagnostics_frequency": 3,
        "residual_schedule": ResidualScheduleConfig(
            enabled=True,
            schedule=[
                {"start_epoch": 0, "end_epoch": 1, "max_log_location_fraction": 0.0},
                {"start_epoch": 1, "end_epoch": 2, "max_log_location_fraction": 0.5},
            ],
        ),
    }
    params.update(training)
    config.training = TrainingParams(**params)
    config.output = OutputConfig(
        log_dir=str(tmp_path / "training"),
        experiment_name="golden",
        checkpoint_frequency=1,
        wandb_mode="disabled",
    )
    return config


def _train(config, model_id: str, root: Path) -> dict[str, Any]:
    trainer = EpiForecasterTrainer(config, model_id=model_id)
    results = trainer.run()
    model_dir = Path(config.output.log_dir) / config.output.experiment_name / model_id
    return {
        "results": _normalize(results, root),
        "run": _model_dir_trace(model_dir, root),
    }


def _case_trace(case: str, tmp_path: Path) -> dict[str, Any]:
    dataset_path = tmp_path / "tiny.zarr"
    write_zarr_dataset(make_tiny_epi_dataset(periods=16, num_nodes=8), dataset_path)
    if case == "fixed":
        return _train(_config(dataset_path, tmp_path), "fixed", tmp_path)
    if case == "gradnorm":
        config = _config(dataset_path, tmp_path, epochs=2)
        joint = config.training.loss.joint
        joint.adaptive_scheme = "gradnorm"
        joint.observation_loss = "crps"
        joint.gradnorm_warmup_steps = 1
        joint.gradnorm_update_every = 1
        config.training.loss.joint = joint
        return _train(config, "gradnorm", tmp_path)
    if case == "resume":
        first = _config(dataset_path, tmp_path, epochs=1)
        first_trace = _train(first, "first", tmp_path)
        checkpoint = (
            tmp_path / "training/golden/first/checkpoints/checkpoint_epoch_0000.pt"
        )
        second = _config(
            dataset_path,
            tmp_path,
            epochs=3,
            resume_checkpoint_path=str(checkpoint),
        )
        return {"first": first_trace, "resumed": _train(second, "resumed", tmp_path)}
    raise ValueError(case)


# A record longer than this is split into its items, so that the golden file
# has one short line per record and a failure names the record that changed.
LINE_LIMIT = 8000
# Checkpoint entries that repeat in every checkpoint are kept as a digest of
# their normalized content.
DIGESTED_CHECKPOINT_KEYS = {
    "config",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "gradnorm_controller_state_dict",
    "gradnorm_optimizer_state_dict",
}


def _digest_checkpoints(value: Any) -> Any:
    """Replace the repeated checkpoint entries of a trace by their digests."""
    if not isinstance(value, dict):
        return value
    out: dict[str, Any] = {}
    for key, item in value.items():
        if key.endswith(".pt") and isinstance(item, dict):
            item = {
                name: (
                    _text_digest(json.dumps(entry, sort_keys=True))
                    if name in DIGESTED_CHECKPOINT_KEYS
                    else entry
                )
                for name, entry in item.items()
            }
        out[key] = _digest_checkpoints(item)
    return out


def _flatten(value: Any, path: str, out: dict[str, str]) -> None:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
    if len(encoded) <= LINE_LIMIT or not isinstance(value, (dict, list)) or not value:
        out[path] = encoded
        return
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in items:
        _flatten(item, f"{path}/{key}", out)


def _golden_lines(trace: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    _flatten(_digest_checkpoints(trace), "", out)
    return out


@pytest.mark.integration
@pytest.mark.epiforecaster
@pytest.mark.parametrize("case", ["fixed", "gradnorm", "resume"])
def test_trainer_trace_matches_golden(case: str, tmp_path: Path) -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    actual = _golden_lines(_case_trace(case, tmp_path))
    golden = GOLDEN_DIR / f"{case}.tsv"
    if os.environ.get("UPDATE_TRAINER_GOLDEN") == "1":
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(
            "".join(f"{path}\t{value}\n" for path, value in sorted(actual.items()))
        )
    assert golden.is_file(), f"missing golden file {golden}"
    expected = dict(
        line.split("\t", 1) for line in golden.read_text().splitlines() if line
    )
    changed = sorted(
        path
        for path in expected.keys() | actual.keys()
        if expected.get(path) != actual.get(path)
    )
    assert not changed, f"trace records differ from {golden.name}: {changed[:20]}"
