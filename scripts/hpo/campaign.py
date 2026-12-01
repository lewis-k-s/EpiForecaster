"""Campaign declaration, condition validation, trial queue and trial config.

The checked-in campaign is the scientific design authority. This module loads
and validates it, compiles its campaign cells, and builds the one override list
that configures the training of a cell. It imports neither Optuna nor the
trainer, so analysis and workflow steps can read a campaign cheaply.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from models.configs import EpiForecasterConfig
from scripts.hpo.campaign_init import (
    INIT_CHECKPOINT_PATH_KEY,
    condition_init_checkpoint,
    init_checkpoint_identity_value,
    parse_init_checkpoints,
    validate_init_checkpoint_references,
)
from scripts.workflow.pinned_inputs import (
    PinnedFile,
    campaign_init_input,
    verified_input,
)

if TYPE_CHECKING:
    import optuna

CAMPAIGN_SCHEMA_VERSION = 1
CAMPAIGN_STAGES = frozenset({"ablation", "ablation_smoke"})


@dataclass(frozen=True)
class CampaignCondition:
    name: str
    hypothesis: str
    overrides: dict[str, Any]
    allowed_difference_paths: tuple[str, ...]
    init_checkpoint: str | None = None


@dataclass(frozen=True)
class EqualBudgetPolicy:
    """Resolved configuration paths that must be equal for every condition."""

    paths: tuple[str, ...]


@dataclass(frozen=True)
class AblationCampaign:
    """Validated immutable scientific design compiled from campaign YAML."""

    path: Path
    sha256: str
    campaign_id: str
    stage: str
    hypothesis: str
    base_config: Path
    baseline_condition: str
    fixed_overrides: dict[str, Any]
    smoke_overrides: dict[str, Any]
    conditions: tuple[CampaignCondition, ...]
    paired_model_seeds: tuple[int, ...]
    split_manifest: Path | None
    fold_indices: tuple[int, ...]
    smoke_fold_indices: tuple[int, ...]
    primary_metric: str
    primary_direction: str
    secondary_metrics: tuple[str, ...]
    crossval_num_folds: int | None
    safety_metrics: tuple[str, ...]
    diagnostic_metrics: tuple[str, ...]
    equal_budget_policy: EqualBudgetPolicy
    completeness_requirements: dict[str, Any]
    provenance_requirements: dict[str, Any]
    allowed_reuse_code_identities: tuple[str, ...] = ()
    init_checkpoints: Mapping[str, Path] = dataclass_field(default_factory=dict)
    pinned_init_checkpoints: Mapping[str, PinnedFile] = dataclass_field(
        default_factory=dict
    )

    @property
    def has_folds(self) -> bool:
        return bool(self.fold_indices)

    @property
    def conditions_by_name(self) -> dict[str, CampaignCondition]:
        return {condition.name: condition for condition in self.conditions}

    def selected_fold_indices(self, *, smoketest: bool) -> tuple[int, ...]:
        """Return all production folds or the declaration-owned smoke subset."""
        if smoketest and self.smoke_fold_indices:
            return self.smoke_fold_indices
        return self.fold_indices


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def require_mapping(value: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    return value


def _string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _string_list(value: Any, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"{field} must be a list of non-empty strings")
    return tuple(value)


def _dot_paths(value: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> set[str]:
    paths: set[str] = set()
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError("override mappings require non-empty string keys")
        path = (*prefix, key)
        if isinstance(item, Mapping):
            paths.update(_dot_paths(item, path))
        else:
            paths.add(".".join(path))
    return paths


def _deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = json.loads(json.dumps(base))
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        elif isinstance(value, Mapping):
            merged[key] = _deep_merge({}, value)
        else:
            merged[key] = value
    return merged


def _normalize_overrides(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Accept nested mappings and explicit dot-path leaves as one structured form."""
    normalized: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not key:
            raise ValueError("override mappings require non-empty string keys")
        parts = key.split(".")
        if any(not part for part in parts):
            raise ValueError(f"invalid dot-path override: {key!r}")
        cursor = normalized
        for part in parts[:-1]:
            existing = cursor.get(part)
            if existing is not None and not isinstance(existing, dict):
                raise ValueError(f"conflicting override path: {key!r}")
            cursor = cursor.setdefault(part, {})
        leaf = parts[-1]
        normalized_value = (
            _normalize_overrides(value) if isinstance(value, Mapping) else value
        )
        if leaf in cursor and cursor[leaf] != normalized_value:
            raise ValueError(f"conflicting override path: {key!r}")
        cursor[leaf] = normalized_value
    return normalized


def _promote_model_params(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Mirror EpiForecasterConfig's ``model.params`` promotion for overrides."""
    normalized = _normalize_overrides(mapping)
    model = normalized.get("model")
    if not isinstance(model, Mapping) or "params" not in model:
        return normalized

    params = model["params"]
    if not isinstance(params, Mapping):
        raise ValueError("model.params override must be a mapping")
    promoted = {key: value for key, value in model.items() if key != "params"}
    conflicts = set(params).intersection(promoted)
    if any(params[key] != promoted[key] for key in conflicts):
        names = ", ".join(f"model.{key}" for key in sorted(conflicts))
        raise ValueError(f"conflicting model.params override paths: {names}")
    normalized["model"] = _deep_merge(params, promoted)
    return normalized


def _flatten(value: Any, prefix: tuple[str, ...] = ()) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {".".join(prefix): value}
    flattened: dict[str, Any] = {}
    for key, item in value.items():
        flattened.update(_flatten(item, (*prefix, str(key))))
    return flattened


def _resolve_source_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else Path.cwd() / path


def _manifest_num_folds(path: Path) -> int:
    """Read the persisted manifest's explicit fold cardinality."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot parse cross-validation split manifest {path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise ValueError(
            f"cross_validation.split_manifest must contain an object: {path}"
        )
    num_folds = manifest.get("num_folds")
    if not isinstance(num_folds, int) or isinstance(num_folds, bool) or num_folds <= 0:
        raise ValueError(
            f"cross_validation.split_manifest has invalid num_folds: {path}"
        )
    return num_folds


def _resolved_value(config: Mapping[str, Any], path: str) -> Any:
    value: Any = config
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f"declared budget path does not resolve: {path}")
        value = value[part]
    return value


def _reject_direct_init_checkpoint_path(
    overrides: Mapping[str, Any], *, field: str
) -> None:
    if INIT_CHECKPOINT_PATH_KEY in _flatten(overrides):
        raise ValueError(
            f"{field} must not set {INIT_CHECKPOINT_PATH_KEY}; declare the "
            "checkpoint in init_checkpoints and reference it with the "
            "condition's init_checkpoint so it is pinned and hashed"
        )


def _validate_conditions(campaign: AblationCampaign) -> None:
    """Hydrate each condition at one cell and check its declared differences.

    Every condition uses the same model seed and fold, so only the condition
    overrides and the init checkpoint can make the configs differ.
    """
    if campaign.baseline_condition not in campaign.conditions_by_name:
        raise ValueError(
            f"baseline_condition {campaign.baseline_condition!r} is not a "
            "declared condition"
        )
    seed = campaign.paired_model_seeds[0]
    fold = campaign.fold_indices[0] if campaign.fold_indices else None
    resolved_by_name: dict[str, dict[str, Any]] = {}
    for condition in campaign.conditions:
        overrides = trial_overrides(
            campaign,
            condition=condition.name,
            seed=seed,
            fold=fold,
            crossval_manifest=None if fold is None else str(campaign.split_manifest),
            init_checkpoint=(
                None
                if condition.init_checkpoint is None
                else str(campaign.init_checkpoints[condition.init_checkpoint])
            ),
            smoketest=False,
        )
        try:
            config = EpiForecasterConfig.load(
                str(campaign.base_config), overrides=overrides
            )
        except Exception as exc:
            raise ValueError(
                f"condition {condition.name!r}: cannot hydrate "
                f"EpiForecasterConfig: {exc}"
            ) from exc
        resolved_by_name[condition.name] = config.to_dict()
    for condition in campaign.conditions:
        if (
            condition.init_checkpoint is None
            and resolved_by_name[condition.name]["training"]["init_checkpoint_path"]
            is not None
        ):
            raise ValueError(
                f"condition {condition.name!r} resolves "
                f"{INIT_CHECKPOINT_PATH_KEY} from the base config; initialization "
                "checkpoints must be declared through init_checkpoints"
            )
    reference = resolved_by_name[campaign.baseline_condition]
    reference_flat = _flatten(reference)
    semantic_identities: dict[str, str] = {}
    for condition in campaign.conditions:
        resolved = resolved_by_name[condition.name]
        resolved_flat = _flatten(resolved)
        changed_paths = {
            path
            for path in reference_flat.keys() | resolved_flat.keys()
            if reference_flat.get(path) != resolved_flat.get(path)
        }
        undeclared = changed_paths - set(condition.allowed_difference_paths)
        if undeclared:
            raise ValueError(
                f"condition {condition.name!r} has undeclared config drift: "
                f"{', '.join(sorted(undeclared))}"
            )
        identity = _canonical_json(resolved)
        if identity in semantic_identities:
            raise ValueError(
                f"conditions {semantic_identities[identity]!r} and "
                f"{condition.name!r} have the same semantic identity"
            )
        semantic_identities[identity] = condition.name

    reference_budget = {
        path: _resolved_value(reference, path)
        for path in campaign.equal_budget_policy.paths
    }
    for condition_name, resolved in resolved_by_name.items():
        for path, reference_value in reference_budget.items():
            value = _resolved_value(resolved, path)
            if value != reference_value:
                raise ValueError(
                    f"condition {condition_name!r} changes equal budget path "
                    f"{path}: {reference_value!r} -> {value!r}"
                )


def _declaration_identity(
    root: Mapping[str, Any], init_checkpoints: Mapping[str, Path]
) -> dict[str, Any]:
    """Return the declaration a campaign hash covers.

    Checkpoint paths are locations, not scientific identity: the hash keeps the
    declared names (conditions reference them) and leaves content identity to
    the pinned SHA-256 each run binds, so moving a checkpoint does not change it.
    """
    identity = {key: value for key, value in root.items() if key != "init_checkpoints"}
    if init_checkpoints:
        identity["init_checkpoint_names"] = sorted(init_checkpoints)
    return identity


def load_campaign(path: Path) -> AblationCampaign:
    """Load and validate a versioned campaign declaration before execution."""
    path = path.resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read campaign {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Cannot parse campaign {path}: {exc}") from exc
    root = require_mapping(raw, field="campaign")
    required = {
        "schema_version",
        "campaign_id",
        "stage",
        "hypothesis",
        "base_config",
        "baseline_condition",
        "fixed_overrides",
        "conditions",
        "paired_model_seeds",
        "metrics",
        "equal_budget_policy",
        "completeness_requirements",
        "provenance_requirements",
    }
    missing = sorted(required - root.keys())
    if missing:
        raise ValueError(f"campaign is missing required fields: {', '.join(missing)}")
    if root["schema_version"] != CAMPAIGN_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported campaign schema_version {root['schema_version']!r}; "
            f"expected {CAMPAIGN_SCHEMA_VERSION}"
        )
    campaign_id = _string(root["campaign_id"], field="campaign_id")
    if Path(campaign_id).name != campaign_id or campaign_id in {".", ".."}:
        raise ValueError("campaign_id must be one safe path component")
    base_config = _resolve_source_path(
        _string(root["base_config"], field="base_config")
    )
    if not base_config.is_file():
        raise ValueError(f"Cannot read base_config {base_config}")
    fixed_overrides = _promote_model_params(
        require_mapping(root["fixed_overrides"], field="fixed_overrides")
    )
    smoke_overrides = _promote_model_params(
        require_mapping(root.get("smoke_overrides", {}), field="smoke_overrides")
    )
    _reject_direct_init_checkpoint_path(fixed_overrides, field="fixed_overrides")
    _reject_direct_init_checkpoint_path(smoke_overrides, field="smoke_overrides")
    init_checkpoints = parse_init_checkpoints(root.get("init_checkpoints"))
    raw_conditions = root["conditions"]
    if not isinstance(raw_conditions, list) or not raw_conditions:
        raise ValueError("conditions must be a non-empty list")
    conditions: list[CampaignCondition] = []
    names: set[str] = set()
    for index, raw_condition in enumerate(raw_conditions):
        item = require_mapping(raw_condition, field=f"conditions[{index}]")
        for field in ("name", "hypothesis", "overrides", "allowed_difference_paths"):
            if field not in item:
                raise ValueError(f"conditions[{index}] is missing {field}")
        name = _string(item["name"], field=f"conditions[{index}].name")
        if name in names:
            raise ValueError(f"duplicate condition name: {name}")
        names.add(name)
        condition_overrides = _promote_model_params(
            require_mapping(item["overrides"], field=f"conditions[{index}].overrides")
        )
        _reject_direct_init_checkpoint_path(
            condition_overrides, field=f"condition {name!r} overrides"
        )
        conditions.append(
            CampaignCondition(
                name=name,
                hypothesis=_string(
                    item["hypothesis"], field=f"conditions[{index}].hypothesis"
                ),
                overrides=condition_overrides,
                allowed_difference_paths=_string_list(
                    item["allowed_difference_paths"],
                    field=f"conditions[{index}].allowed_difference_paths",
                ),
                init_checkpoint=condition_init_checkpoint(
                    item.get("init_checkpoint"),
                    field=f"conditions[{index}].init_checkpoint",
                ),
            )
        )
    validate_init_checkpoint_references(
        init_checkpoints,
        {condition.name: condition.init_checkpoint for condition in conditions},
    )
    seeds_raw = root["paired_model_seeds"]
    if (
        not isinstance(seeds_raw, list)
        or not seeds_raw
        or any(
            not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds_raw
        )
    ):
        raise ValueError("paired_model_seeds must be a non-empty list of integers")
    seeds = tuple(seeds_raw)
    if len(set(seeds)) != len(seeds):
        raise ValueError("paired_model_seeds must be unique")
    split_manifest: Path | None = None
    smoke_fold_indices: tuple[int, ...] = ()
    fold_indices: tuple[int, ...] = ()
    crossval_num_folds: int | None = None
    if root.get("cross_validation") is not None:
        cv = require_mapping(root["cross_validation"], field="cross_validation")
        folds_raw = cv.get("fold_indices", [])
        if not isinstance(folds_raw, list) or any(
            not isinstance(fold, int) or isinstance(fold, bool) or fold < 0
            for fold in folds_raw
        ):
            raise ValueError(
                "cross_validation.fold_indices must be non-negative integers"
            )
        fold_indices = tuple(folds_raw)
        if len(set(fold_indices)) != len(fold_indices):
            raise ValueError("cross_validation.fold_indices must be unique")
        smoke_folds_raw = cv.get("smoke_fold_indices", [])
        if not isinstance(smoke_folds_raw, list) or any(
            not isinstance(fold, int) or isinstance(fold, bool) or fold < 0
            for fold in smoke_folds_raw
        ):
            raise ValueError(
                "cross_validation.smoke_fold_indices must be non-negative integers"
            )
        smoke_fold_indices = tuple(smoke_folds_raw)
        if len(set(smoke_fold_indices)) != len(smoke_fold_indices):
            raise ValueError("cross_validation.smoke_fold_indices must be unique")
        if set(smoke_fold_indices).difference(fold_indices):
            raise ValueError(
                "cross_validation.smoke_fold_indices must be a subset of fold_indices"
            )
        manifest_raw = cv.get("split_manifest")
        if fold_indices and not isinstance(manifest_raw, str):
            raise ValueError(
                "cross_validation.split_manifest is required when folds are configured"
            )
        if manifest_raw is not None:
            split_manifest = _resolve_source_path(
                _string(manifest_raw, field="cross_validation.split_manifest")
            )
            if not split_manifest.is_file():
                raise ValueError(
                    f"cross_validation.split_manifest does not exist: {split_manifest}"
                )
            crossval_num_folds = _manifest_num_folds(split_manifest)
            invalid_folds = [
                fold for fold in fold_indices if fold >= crossval_num_folds
            ]
            if invalid_folds:
                raise ValueError(
                    "cross_validation.fold_indices exceed manifest num_folds "
                    f"{crossval_num_folds}: {invalid_folds}"
                )
    metrics = require_mapping(root["metrics"], field="metrics")
    primary = require_mapping(metrics.get("primary"), field="metrics.primary")
    completeness_requirements = require_mapping(
        root["completeness_requirements"], field="completeness_requirements"
    )
    provenance_requirements = require_mapping(
        root["provenance_requirements"], field="provenance_requirements"
    )
    required_completeness = {
        "require_exact_identity_matrix",
        "require_terminal_trials",
        "require_finite_primary_metric",
    }
    required_provenance = {"require_campaign_sha256", "require_output_identity"}
    for field, requirements in (
        ("completeness_requirements", required_completeness),
        ("provenance_requirements", required_provenance),
    ):
        mapping = (
            completeness_requirements
            if field == "completeness_requirements"
            else provenance_requirements
        )
        missing_requirements = requirements - mapping.keys()
        if missing_requirements or any(
            not isinstance(mapping.get(key), bool) for key in requirements
        ):
            requirement_names = ", ".join(sorted(missing_requirements or requirements))
            raise ValueError(
                f"{field} must declare boolean requirements: {requirement_names}"
            )
    require_full_manifest_folds = completeness_requirements.get(
        "require_full_manifest_folds", False
    )
    if not isinstance(require_full_manifest_folds, bool):
        raise ValueError(
            "completeness_requirements.require_full_manifest_folds must be boolean"
        )
    if require_full_manifest_folds:
        if crossval_num_folds is None:
            raise ValueError(
                "full manifest fold coverage requires cross_validation.split_manifest"
            )
        expected_folds = tuple(range(crossval_num_folds))
        if fold_indices != expected_folds:
            raise ValueError(
                "full manifest fold coverage requires ordered fold_indices "
                f"{list(expected_folds)}, got {list(fold_indices)}"
            )

    stage = _string(root["stage"], field="stage")
    if stage not in CAMPAIGN_STAGES:
        raise ValueError(
            f"stage must be one of {sorted(CAMPAIGN_STAGES)}, got {stage!r}"
        )
    if stage == "ablation":
        if fold_indices and not require_full_manifest_folds:
            raise ValueError(
                "stage 'ablation' with folds requires "
                "completeness_requirements.require_full_manifest_folds: true; "
                "use stage 'ablation_smoke' for bounded fold subsets"
            )
        if len(conditions) < 2:
            raise ValueError("stage 'ablation' requires at least two conditions")
        if len(seeds) < 2:
            raise ValueError("stage 'ablation' requires at least two paired seeds")
    allowed_reuse_code_identities: tuple[str, ...] = ()
    if root.get("reuse") is not None:
        reuse = require_mapping(root["reuse"], field="reuse")
        if set(reuse) != {"allow_code_identities"}:
            raise ValueError("reuse must contain only allow_code_identities")
        allowed_reuse_code_identities = _string_list(
            reuse["allow_code_identities"], field="reuse.allow_code_identities"
        )
        if any(
            re.fullmatch(r"[0-9a-f]{64}", value) is None
            for value in allowed_reuse_code_identities
        ):
            raise ValueError(
                "reuse.allow_code_identities must be source bundle SHA-256 digests"
            )

    primary_name = _string(primary.get("name"), field="metrics.primary.name")
    primary_direction = _string(
        primary.get("direction"), field="metrics.primary.direction"
    )
    if primary_direction not in {"minimize", "maximize"}:
        raise ValueError("metrics.primary.direction must be 'minimize' or 'maximize'")
    raw_budget_policy = require_mapping(
        root["equal_budget_policy"], field="equal_budget_policy"
    )
    if set(raw_budget_policy) != {"paths"}:
        raise ValueError("equal_budget_policy must contain only non-empty paths")
    budget_paths = _string_list(
        raw_budget_policy["paths"], field="equal_budget_policy.paths"
    )
    if not budget_paths or len(set(budget_paths)) != len(budget_paths):
        raise ValueError("equal_budget_policy.paths must be unique and non-empty")
    if any(
        any(not part for part in budget_path.split(".")) for budget_path in budget_paths
    ):
        raise ValueError("equal_budget_policy.paths must contain valid dot paths")
    campaign = AblationCampaign(
        path=path,
        sha256=hashlib.sha256(
            _canonical_json(_declaration_identity(root, init_checkpoints)).encode(
                "utf-8"
            )
        ).hexdigest(),
        campaign_id=campaign_id,
        stage=stage,
        hypothesis=_string(root["hypothesis"], field="hypothesis"),
        base_config=base_config,
        baseline_condition=_string(
            root["baseline_condition"], field="baseline_condition"
        ),
        smoke_fold_indices=smoke_fold_indices,
        fixed_overrides=fixed_overrides,
        smoke_overrides=smoke_overrides,
        conditions=tuple(conditions),
        paired_model_seeds=seeds,
        split_manifest=split_manifest,
        fold_indices=fold_indices,
        crossval_num_folds=crossval_num_folds,
        primary_metric=primary_name,
        primary_direction=primary_direction,
        secondary_metrics=_string_list(
            metrics.get("secondary", []), field="metrics.secondary"
        ),
        safety_metrics=_string_list(metrics.get("safety", []), field="metrics.safety"),
        diagnostic_metrics=_string_list(
            metrics.get("diagnostic", []), field="metrics.diagnostic"
        ),
        equal_budget_policy=EqualBudgetPolicy(paths=budget_paths),
        completeness_requirements=require_mapping(
            root["completeness_requirements"], field="completeness_requirements"
        ),
        provenance_requirements=require_mapping(
            root["provenance_requirements"], field="provenance_requirements"
        ),
        allowed_reuse_code_identities=allowed_reuse_code_identities,
        init_checkpoints=init_checkpoints,
    )
    _validate_conditions(campaign)
    return campaign


def load_pinned_init_checkpoints(
    manifest_path: Path, campaign: AblationCampaign
) -> dict[str, PinnedFile]:
    """Resolve and verify the run-pinned copies of the campaign's init checkpoints.

    Every pinned file is re-hashed against the SHA-256 that prepare recorded,
    so a tampered or substituted file is rejected before it can initialize a
    model. Paths are anchored at the manifest's run root, which is the
    in-container run root for workers.
    """
    return {
        name: verified_input(
            manifest_path, campaign_init_input(campaign.campaign_id, name, declared)
        )
        for name, declared in campaign.init_checkpoints.items()
    }


def bind_pinned_init_checkpoints(
    campaign: AblationCampaign, manifest_path: Path
) -> AblationCampaign:
    """Return the campaign bound to its verified run-pinned init checkpoints."""
    return replace(
        campaign,
        pinned_init_checkpoints=load_pinned_init_checkpoints(manifest_path, campaign),
    )


def require_pinned_init_checkpoints(campaign: AblationCampaign) -> None:
    if set(campaign.pinned_init_checkpoints) != set(campaign.init_checkpoints):
        raise ValueError(
            "campaign init_checkpoints are not bound to run-pinned copies; "
            "call bind_pinned_init_checkpoints with the run manifest"
        )


def _as_cli_overrides(
    mapping: Mapping[str, Any], prefix: tuple[str, ...] = ()
) -> list[str]:
    overrides: list[str] = []
    for key, value in mapping.items():
        path = (*prefix, key)
        if isinstance(value, Mapping):
            overrides.extend(_as_cli_overrides(value, path))
        else:
            rendered = json.dumps(value, separators=(",", ":"))
            overrides.append(f"{'.'.join(path)}={rendered}")
    return overrides


def build_trial_queue(
    campaign: AblationCampaign, *, smoketest: bool = False
) -> list[dict[str, int | str]]:
    """Compile stable condition × fold × paired-model-seed identities."""
    folds: tuple[int | None, ...] = campaign.selected_fold_indices(
        smoketest=smoketest
    ) or (None,)
    queue: list[dict[str, int | str]] = []
    for condition in campaign.conditions:
        for fold in folds:
            for seed in campaign.paired_model_seeds:
                params: dict[str, int | str] = {
                    "condition": condition.name,
                    "seed": seed,
                }
                if fold is not None:
                    params["fold"] = fold
                queue.append(params)
    return queue


def trial_identity_from_params(
    params: Mapping[str, object],
) -> tuple[str, int, int | None] | None:
    condition, seed, fold = (
        params.get("condition"),
        params.get("seed"),
        params.get("fold"),
    )
    if not isinstance(condition, str) or not isinstance(seed, int):
        return None
    if fold is not None and not isinstance(fold, int):
        return None
    return condition, seed, fold


def trial_identity(
    trial: optuna.trial.FrozenTrial,
) -> tuple[str, int, int | None] | None:
    identity = trial_identity_from_params(trial.params)
    if identity is not None:
        return identity
    fixed = trial.system_attrs.get("fixed_params", {})
    return trial_identity_from_params(fixed) if isinstance(fixed, Mapping) else None


def expected_trial_identities(
    campaign: AblationCampaign, *, smoketest: bool = False
) -> set[tuple[str, int, int | None]]:
    return {
        identity
        for params in build_trial_queue(campaign, smoketest=smoketest)
        if (identity := trial_identity_from_params(params)) is not None
    }


def trial_overrides(
    campaign: AblationCampaign,
    *,
    condition: str,
    seed: int,
    fold: int | None,
    crossval_manifest: str | None,
    init_checkpoint: str | None,
    smoketest: bool,
) -> list[str]:
    """Return the config overrides that train one campaign cell.

    Condition validation, the identity hash and the trial all configure a cell
    with this list. ``init_checkpoint`` is the value of
    ``training.init_checkpoint_path``: the declared path for validation,
    ``sha256:<hex>`` for the identity hash and the run-pinned path for a trial.
    Give it exactly when the condition declares an init checkpoint.
    ``crossval_manifest`` is the value of ``training.crossval_manifest_path``:
    the campaign split manifest path for validation and a trial, and
    ``sha256:<hex>`` of its content for the identity hash. Give it exactly when
    ``fold`` is given. An unknown
    condition raises ``KeyError``; a seed or fold outside the campaign raises
    ``ValueError``. A trial
    adds only run labels (``output.*``) and ``output.log_dir`` to this list.
    """
    spec = campaign.conditions_by_name[condition]
    if seed not in campaign.paired_model_seeds:
        raise ValueError(f"seed {seed} is not a paired model seed of the campaign")
    if (fold is None) == campaign.has_folds or (
        fold is not None and fold not in campaign.fold_indices
    ):
        raise ValueError(f"fold {fold!r} is not a fold of the campaign")
    if fold is not None and (
        campaign.split_manifest is None or campaign.crossval_num_folds is None
    ):
        raise ValueError(
            "a campaign with folds must declare cross_validation.split_manifest"
        )
    if (fold is None) != (crossval_manifest is None):
        raise ValueError(
            f"fold {fold!r} needs crossval_manifest exactly when it is a fold; "
            f"got crossval_manifest={crossval_manifest!r}"
        )
    if (spec.init_checkpoint is None) != (init_checkpoint is None):
        raise ValueError(
            f"condition {condition!r} declares init checkpoint "
            f"{spec.init_checkpoint!r}; got init_checkpoint={init_checkpoint!r}"
        )
    merged = _deep_merge(campaign.fixed_overrides, spec.overrides)
    if init_checkpoint is not None:
        merged = _deep_merge(
            merged, {"training": {"init_checkpoint_path": init_checkpoint}}
        )
    overrides = _as_cli_overrides(merged)
    overrides += [
        f"training.seed={seed}",
        "training.plot_forecasts=false",
        "output.write_granular_eval=true",
    ]
    if fold is not None:
        overrides += [
            "training.crossval_enabled=true",
            f"training.crossval_num_folds={campaign.crossval_num_folds}",
            f"training.crossval_fold_index={fold}",
            f"training.crossval_manifest_path={crossval_manifest}",
        ]
    if smoketest:
        overrides += _as_cli_overrides(campaign.smoke_overrides)
        smoke_training = campaign.smoke_overrides.get("training", {})
        if "max_batches" not in smoke_training:
            overrides.append("training.max_batches=2")
        if "epochs" not in smoke_training:
            overrides.append("training.epochs=1")
    return overrides


# The identity hash covers the full trial overrides, crossval keys included,
# since version 2. Reuse records of version 1 hashed a config without
# crossval_enabled, crossval_num_folds and crossval_manifest_path. In version 2
# crossval_manifest_path is the SHA-256 of the manifest content, so the hash
# does not depend on the working directory or the manifest location.
TRAINING_CONFIG_IDENTITY_VERSION = 2
TRAINING_ONLY_EXCLUSIONS = (
    ("output",),
    ("training", "run_final_evaluation"),
    ("training", "plot_forecasts"),
)


def _without_evaluation_controls(config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = json.loads(json.dumps(config))
    for path in TRAINING_ONLY_EXCLUSIONS:
        cursor: Any = normalized
        for part in path[:-1]:
            if not isinstance(cursor, dict):
                break
            cursor = cursor.get(part)
        if isinstance(cursor, dict):
            cursor.pop(path[-1], None)
    return normalized


def crossval_manifest_identity_value(path: Path) -> str:
    """Path-independent stand-in for ``training.crossval_manifest_path``."""
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def hydrated_training_config(
    campaign: AblationCampaign, *, condition: str, fold: int | None, seed: int
) -> dict[str, Any]:
    """Resolve the training config of one campaign cell (reuse identity).

    This is the config a production trial trains, with two declared
    differences. A fine-tuning condition's ``training.init_checkpoint_path`` is
    the pinned checkpoint's SHA-256, and ``training.crossval_manifest_path`` is
    the split manifest's SHA-256. The identity thus follows file content and is
    independent of any path string and of the working directory.
    """
    crossval_manifest = (
        None
        if fold is None or campaign.split_manifest is None
        else crossval_manifest_identity_value(campaign.split_manifest)
    )
    init_name = campaign.conditions_by_name[condition].init_checkpoint
    init_checkpoint: str | None = None
    if init_name is not None:
        require_pinned_init_checkpoints(campaign)
        init_checkpoint = init_checkpoint_identity_value(
            campaign.pinned_init_checkpoints[init_name].sha256
        )
    overrides = trial_overrides(
        campaign,
        condition=condition,
        seed=seed,
        fold=fold,
        crossval_manifest=crossval_manifest,
        init_checkpoint=init_checkpoint,
        smoketest=False,
    )
    return EpiForecasterConfig.load(
        str(campaign.base_config), overrides=overrides
    ).to_dict()


def training_config_sha256(config: Mapping[str, Any]) -> str:
    """Hash the training-relevant part of a config; evaluation controls excluded."""
    identity = _without_evaluation_controls(config)
    return hashlib.sha256(_canonical_json(identity).encode()).hexdigest()


def hydrated_training_config_sha256(
    campaign: AblationCampaign, *, condition: str, fold: int | None, seed: int
) -> str:
    """Hash the training config of one campaign cell."""
    return training_config_sha256(
        hydrated_training_config(campaign, condition=condition, fold=fold, seed=seed)
    )
