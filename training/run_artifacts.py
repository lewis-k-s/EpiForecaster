"""Files that a training writes into its run directory at setup.

Each function takes the run directory and plain data. A receipt that already
exists must equal the new one: a training that resumes into its own
directory cannot silently change its identity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from torch.utils.data import ConcatDataset

from data.latent_supervision import LatentScaleState

LATENT_SCALE_RECEIPT = "latent_scale_receipt.json"
LATENT_GRADIENT_PROBE = "latent_gradient_probe.json"
MOBILITY_DIAGNOSTICS = "mobility_initialization_diagnostics.json"


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _write_once_json(path: Path, payload: dict[str, Any], mismatch: str) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"{mismatch}: {path}")
        return
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_run_config(run_dir: Path, config: dict[str, Any]) -> None:
    """A readable copy of the config; checkpoints hold the authoritative one."""
    with open(run_dir / "config.yaml", "w") as stream:
        yaml.safe_dump(config, stream, default_flow_style=False, sort_keys=False)


def write_mobility_diagnostics(run_dir: Path, splits: dict[str, Any]) -> None:
    """Mobility graph statistics of each split's datasets, from initialization.

    ``splits`` maps the split name to its dataset or ``ConcatDataset``.
    """

    def collect(dataset: Any) -> list[dict[str, Any]]:
        datasets = (
            list(dataset.datasets) if isinstance(dataset, ConcatDataset) else [dataset]
        )
        return [
            diagnostics
            for item in datasets
            if isinstance(
                diagnostics := getattr(item, "mobility_diagnostics", None), dict
            )
        ]

    payload: dict[str, Any] = {"schema_version": 1}
    payload.update({name: collect(dataset) for name, dataset in splits.items()})
    (run_dir / MOBILITY_DIAGNOSTICS).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def write_latent_scale_receipt(
    run_dir: Path,
    state: LatentScaleState,
    *,
    config: dict[str, Any],
) -> None:
    """The fitted latent scales and the identity of the training split."""
    dataset_path = Path(str(config["data"]["dataset_path"]))
    pointer = Path(f"{dataset_path}.dvc")
    pointer_exists = pointer.is_file()
    payload = {
        "state_hash": state.state_hash,
        "algorithm": "unique_train_node_date_population_std_float64_v1",
        "units": {
            "s": "population_fraction",
            "i": "population_fraction",
            "h": "population_fraction",
            "r": "population_fraction",
            "death_flow": "population_fraction_per_model_step",
        },
        "split_seed": config["training"]["split_seed"],
        "dataset_path": str(dataset_path),
        "dataset_dvc_pointer": str(pointer) if pointer_exists else None,
        "dataset_dvc_pointer_sha256": (
            hashlib.sha256(pointer.read_bytes()).hexdigest() if pointer_exists else None
        ),
        "config_sha256": _sha256_json(config),
        **state.to_dict(),
    }
    payload["receipt_hash"] = _sha256_json(payload)
    _write_once_json(
        run_dir / LATENT_SCALE_RECEIPT,
        payload,
        "Existing latent scale state does not match the current training split",
    )


def write_latent_gradient_probe(run_dir: Path, parameter_names: list[str]) -> None:
    """The exact initial-state and rate parameters that the telemetry probes."""
    names = sorted(parameter_names)
    encoded = json.dumps(names, separators=(",", ":"), ensure_ascii=True)
    payload = {
        "schema_version": 1,
        "selection": "x0_and_rate_projection_parameters",
        "parameter_names": names,
        "parameter_name_hash": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    }
    _write_once_json(
        run_dir / LATENT_GRADIENT_PROBE,
        payload,
        "Existing latent gradient probe does not match the current model",
    )
