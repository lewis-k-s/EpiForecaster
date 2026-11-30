"""Source inventory and fingerprint helpers for the modular Snakemake DAG."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from scripts.workflow.run_config import stage_source_files


def read_source_inventory(run_root: Path) -> list[Path]:
    inventory = run_root / ".state/source-files.bin"
    if not inventory.is_file():
        raise FileNotFoundError(f"Prepared source inventory is missing: {inventory}")
    return [
        Path(os.fsdecode(value))
        for value in inventory.read_bytes().split(b"\0")
        if value
    ]


def dependency_sources(
    source_root: Path,
    inventory: list[Path],
    config: dict[str, Any],
    stage: str,
) -> list[str]:
    selected = stage_source_files(inventory, config, stage)
    if not selected:
        raise ValueError(f"Prepared run has no {stage!r} source dependencies")
    return [str(source_root / relative) for relative in selected]


def source_fingerprint(source_root: Path, source_paths: list[str]) -> str:
    digest = hashlib.sha256()
    for source_value in sorted(source_paths):
        source = Path(source_value)
        relative = source.relative_to(source_root)
        digest.update(relative.as_posix().encode())
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
