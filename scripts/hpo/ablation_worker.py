"""Declarative ablation-campaign worker coordinated by Optuna JournalStorage.

The checked-in campaign is the scientific design authority. Optuna only owns
exactly-once queue coordination; it neither samples nor defines conditions.
"""

from __future__ import annotations

import json
import logging
import signal
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any

import click
import optuna
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.distributions import CategoricalDistribution
from optuna.trial import create_trial

from models.configs import EpiForecasterConfig
from scripts.hpo.campaign import (
    TRAINING_CONFIG_IDENTITY_VERSION,
    AblationCampaign,
    require_mapping,
    require_pinned_init_checkpoints,
    trial_identity_from_params,
    bind_pinned_init_checkpoints,
    build_trial_queue,
    expected_trial_identities,
    hydrated_training_config,
    load_campaign,
    training_config_sha256,
    trial_identity,
    trial_overrides,
)
from scripts.hpo.file_lock import file_lock
from scripts.hpo.worker_identity import compute_worker_seed as _compute_worker_seed
from scripts.workflow.pinned_inputs import PinnedFile, verify_file
from training.epiforecaster_trainer import EpiForecasterTrainer
from utils.logging import setup_logging

logger = logging.getLogger(__name__)

QUEUE_INITIALIZED_ATTR = "ablation_queue_initialized"
TERMINAL_TRIAL_STATES = {
    optuna.trial.TrialState.COMPLETE,
    optuna.trial.TrialState.FAIL,
    optuna.trial.TrialState.PRUNED,
}

CLOSEOUT_EXIT_CODE = 75
STALE_RECOVERED_ATTR = "ablation_stale_recovered_trials"
# Attempts killed with their allocation (wall time, node loss) are not model
# failures. They stop consuming nothing only up to this bound per identity, so
# a trial that always kills its worker still ends in a retry-budget error.
STALE_RECOVERY_BUDGET = 3
INIT_CHECKPOINT_SHA256_ATTR = "campaign_init_checkpoint_sha256"


def _mark_running_attempt_failed(study: optuna.Study, trial_number: int) -> None:
    """Terminalize a stale attempt through Optuna's supported public API."""
    study.tell(trial_number, state=optuna.trial.TrialState.FAIL)


def _terminalize_stale_attempt(study: optuna.Study, trial_number: int) -> None:
    """Fail a RUNNING attempt left by a dead allocation and mark it as infrastructure.

    The mark keeps wall-time kills out of the model-failure retry budget.
    """
    recorded = {int(value) for value in study.user_attrs.get(STALE_RECOVERED_ATTR, [])}
    recorded.add(trial_number)
    study.set_user_attr(STALE_RECOVERED_ATTR, sorted(recorded))
    _mark_running_attempt_failed(study, trial_number)


def _budgeted_failures(
    study: optuna.Study, attempts: list[optuna.trial.FrozenTrial]
) -> int:
    """Count failed attempts that consume the retry budget of one identity."""
    stale = {int(value) for value in study.user_attrs.get(STALE_RECOVERED_ATTR, [])}
    failed = [
        trial
        for trial in attempts
        if trial.state in {optuna.trial.TrialState.FAIL, optuna.trial.TrialState.PRUNED}
    ]
    if not stale:
        return len(failed)
    infrastructure = sum(trial.number in stale for trial in failed)
    return len(failed) - infrastructure + max(0, infrastructure - STALE_RECOVERY_BUDGET)


def _bare_sha256(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value.removeprefix("sha256:") or None


@dataclass(frozen=True)
class ExecutionIdentity:
    """Code, container and input identities of the executing immutable run."""

    source_bundle_sha256: str
    container_digest: str
    dvc_md5_by_output: Mapping[str, str]


def load_execution_identity(manifest_path: Path) -> ExecutionIdentity:
    """Read the identities that prepare wrote into the run manifest."""
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    identity = require_mapping(manifest.get("identity"), field="manifest.identity")
    targets = require_mapping(
        require_mapping(manifest.get("dvc"), field="manifest.dvc").get("targets"),
        field="manifest.dvc.targets",
    )
    source = _bare_sha256(identity.get("source_snapshot_sha256"))
    container = _bare_sha256(identity.get("container_digest"))
    if source is None or container is None:
        raise ValueError(
            "run manifest lacks source_snapshot_sha256 or container_digest identity"
        )
    return ExecutionIdentity(
        source_bundle_sha256=source,
        container_digest=container,
        dvc_md5_by_output={
            Path(str(target["output"])).as_posix(): str(target["md5"])
            for target in targets.values()
            if isinstance(target, Mapping) and "output" in target and "md5" in target
        },
    )


def reuse_rejection_reasons(
    record: Mapping[str, Any],
    *,
    campaign: AblationCampaign,
    execution: ExecutionIdentity,
) -> list[str]:
    """Return why a reuse record is not valid for this run; empty means accepted."""
    reasons: list[str] = []
    if record.get("status") != "reusable":
        reasons.append("audit_status_not_reusable")
    try:
        condition, seed, fold = (
            str(record["condition"]),
            int(record["seed"]),
            int(record["fold"]),
        )
        hydrated = hydrated_training_config(
            campaign, condition=condition, fold=fold, seed=seed
        )
    except (KeyError, TypeError, ValueError) as exc:
        return [*reasons, f"identity_unresolvable:{type(exc).__name__}"]
    if (
        record.get("training_config_identity_version")
        != TRAINING_CONFIG_IDENTITY_VERSION
    ):
        reasons.append("training_config_identity_version_mismatch")
    if record.get("hydrated_training_config_sha256") != training_config_sha256(
        hydrated
    ):
        reasons.append("hydrated_training_config_mismatch")
    init_name = campaign.conditions_by_name[condition].init_checkpoint
    expected_init_sha256 = (
        None
        if init_name is None
        else campaign.pinned_init_checkpoints[init_name].sha256
    )
    if record.get("init_checkpoint_sha256") != expected_init_sha256:
        reasons.append("init_checkpoint_sha256_mismatch")
    for field, config_key in (
        ("dataset_dvc_md5", "dataset_path"),
        ("region2vec_dvc_md5", "region2vec_path"),
    ):
        path = hydrated.get("data", {}).get(config_key)
        executing = (
            execution.dvc_md5_by_output.get(Path(str(path)).as_posix())
            if path is not None
            else None
        )
        if field == "region2vec_dvc_md5" and record.get(field) is None:
            continue
        if executing is None or record.get(field) != executing:
            reasons.append(f"{field}_mismatch")
    if _bare_sha256(record.get("container_digest")) != execution.container_digest:
        reasons.append("container_digest_mismatch")
    code = _bare_sha256(record.get("source_bundle_sha256"))
    if code != execution.source_bundle_sha256 and (
        code is None or code not in campaign.allowed_reuse_code_identities
    ):
        reasons.append("source_bundle_not_allowed")
    return reasons


def _write_reuse_acceptance(
    path: Path,
    *,
    campaign: AblationCampaign,
    execution: ExecutionIdentity,
    accepted: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
) -> None:
    """Persist the acceptance decision; identical for every worker rank."""
    document = {
        "schema_version": 1,
        "campaign_id": campaign.campaign_id,
        "campaign_sha256": campaign.sha256,
        "execution_source_bundle_sha256": execution.source_bundle_sha256,
        "execution_container_digest": execution.container_digest,
        "allowed_code_identities": list(campaign.allowed_reuse_code_identities),
        "training_config_identity_version": TRAINING_CONFIG_IDENTITY_VERSION,
        "accepted": accepted,
        "rejected": rejected,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def load_reuse_identities(
    receipt_path: Path | None,
    campaign: AblationCampaign,
    execution: ExecutionIdentity | None = None,
    acceptance_path: Path | None = None,
) -> set[tuple[str, int, int | None]]:
    """Accept only historical identities that match this run's code and inputs.

    Records that fail any identity check are logged, written to the acceptance
    receipt, and left out so the campaign trains them again.
    """
    if receipt_path is None:
        return set()
    if execution is None:
        raise ValueError("checkpoint reuse requires the executing run identity")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (
        receipt.get("campaign_id") != campaign.campaign_id
        or receipt.get("campaign_sha256") != campaign.sha256
    ):
        raise ValueError("checkpoint reuse receipt does not match campaign identity")
    expected = expected_trial_identities(campaign)
    identities: set[tuple[str, int, int | None]] = set()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for item in receipt.get("records", []):
        identity = (str(item["condition"]), int(item["seed"]), int(item["fold"]))
        if identity not in expected:
            raise ValueError("checkpoint reuse receipt contains undeclared identities")
        reasons = reuse_rejection_reasons(item, campaign=campaign, execution=execution)
        entry = {
            "condition": identity[0],
            "seed": identity[1],
            "fold": identity[2],
        }
        if reasons:
            rejected.append({**entry, "reasons": reasons})
        else:
            identities.add(identity)
            accepted.append(entry)
    if rejected:
        logger.warning(
            "Rejected %d of %d checkpoint reuse records; they will be retrained: %s",
            len(rejected),
            len(rejected) + len(accepted),
            json.dumps(rejected, sort_keys=True),
        )
    logger.info("Accepted %d checkpoint reuse records", len(accepted))
    if acceptance_path is not None:
        _write_reuse_acceptance(
            acceptance_path,
            campaign=campaign,
            execution=execution,
            accepted=accepted,
            rejected=rejected,
        )
    return identities


def _record_reused_trials(
    study: optuna.Study,
    campaign: AblationCampaign,
    identities: set[tuple[str, int, int | None]],
) -> None:
    """Mark receipt-backed identities complete without staging checkpoints."""
    existing = {trial_identity(trial) for trial in study.trials}
    for condition, seed, fold in sorted(identities):
        identity = (condition, seed, fold)
        if identity in existing:
            continue
        params: dict[str, int | str] = {"condition": condition, "seed": seed}
        distributions: dict[str, CategoricalDistribution] = {
            "condition": CategoricalDistribution(
                [item.name for item in campaign.conditions]
            ),
            "seed": CategoricalDistribution(list(campaign.paired_model_seeds)),
        }
        if fold is not None:
            params["fold"] = fold
            distributions["fold"] = CategoricalDistribution(list(campaign.fold_indices))
        study.add_trial(
            create_trial(
                params=params,
                distributions=distributions,
                value=0.0,
                user_attrs={
                    "campaign_sha256": campaign.sha256,
                    "campaign_id": campaign.campaign_id,
                    "campaign_condition": condition,
                    "campaign_seed": seed,
                    "campaign_fold": fold,
                    "optuna_value_purpose": "provenance_verified_checkpoint_reuse",
                    "best_val_selection_metric": "mean_target_wis",
                    "best_val_selection_value": 0.0,
                },
            )
        )


def initialize_study_queue(
    *,
    study: optuna.Study,
    campaign: AblationCampaign,
    lock_path: Path,
    smoketest: bool = False,
    requeue_running: bool = False,
    reuse_identities: set[tuple[str, int, int | None]] | None = None,
    recover_stale_running: bool = False,
    active_allocation_id: str | None = None,
) -> None:
    """Fill uncompleted identities, optionally replacing stale running attempts."""
    expected_params = build_trial_queue(campaign, smoketest=smoketest)
    expected = expected_trial_identities(campaign, smoketest=smoketest)
    with file_lock(lock_path):
        recorded_hash = study.user_attrs.get("campaign_sha256")
        if recorded_hash is not None and recorded_hash != campaign.sha256:
            raise ValueError(
                "Study campaign_sha256 does not match the requested campaign declaration"
            )
        init_hashes = {
            name: pin.sha256
            for name, pin in sorted(campaign.pinned_init_checkpoints.items())
        }
        require_pinned_init_checkpoints(campaign)
        recorded_init_hashes = study.user_attrs.get(INIT_CHECKPOINT_SHA256_ATTR)
        if recorded_init_hashes is not None and recorded_init_hashes != init_hashes:
            raise ValueError(
                "Study init checkpoint SHA-256 identities do not match the run's "
                "pinned campaign init checkpoints"
            )
        if recover_stale_running:
            if active_allocation_id is None:
                raise ValueError("stale-trial recovery requires an allocation id")
            for trial in tuple(study.trials):
                allocation_id = trial.user_attrs.get("slurm_allocation_id")
                if (
                    trial_identity(trial) in expected
                    and trial.state == optuna.trial.TrialState.RUNNING
                    and allocation_id != active_allocation_id
                ):
                    _terminalize_stale_attempt(study, trial.number)
        elif requeue_running:
            for trial in tuple(study.trials):
                if (
                    trial_identity(trial) in expected
                    and trial.state == optuna.trial.TrialState.RUNNING
                ):
                    _terminalize_stale_attempt(study, trial.number)
        if reuse_identities:
            _record_reused_trials(study, campaign, reuse_identities)
        attempts_by_identity: dict[
            tuple[str, int, int | None], list[optuna.trial.FrozenTrial]
        ] = {}
        for trial in study.trials:
            identity = trial_identity(trial)
            if identity in expected:
                attempts_by_identity.setdefault(identity, []).append(trial)

        replacements = []
        for params in expected_params:
            identity = trial_identity_from_params(params)
            assert identity is not None
            attempts = attempts_by_identity.get(identity, [])
            if any(
                attempt.state == optuna.trial.TrialState.COMPLETE
                for attempt in attempts
            ):
                continue
            if any(attempt.state not in TERMINAL_TRIAL_STATES for attempt in attempts):
                continue
            if _budgeted_failures(study, attempts) >= FAILED_ATTEMPT_BUDGET:
                continue
            replacements.append(params)
        for params in replacements:
            study.enqueue_trial(params)
        if replacements or not study.user_attrs.get(QUEUE_INITIALIZED_ATTR, False):
            study.set_user_attr(QUEUE_INITIALIZED_ATTR, True)
        study.set_user_attr("campaign_sha256", campaign.sha256)
        study.set_user_attr("campaign_id", campaign.campaign_id)
        if init_hashes:
            study.set_user_attr(INIT_CHECKPOINT_SHA256_ATTR, init_hashes)


def is_study_complete(
    study: optuna.Study, campaign: AblationCampaign, *, smoketest: bool = False
) -> bool:
    """Require one successful attempt per identity and no live campaign attempts."""
    expected = expected_trial_identities(campaign, smoketest=smoketest)
    complete_counts: dict[tuple[str, int, int | None], int] = {}
    for trial in study.trials:
        identity = trial_identity(trial)
        if identity not in expected or trial.state not in TERMINAL_TRIAL_STATES:
            return False
        if trial.state == optuna.trial.TrialState.COMPLETE:
            complete_counts[identity] = complete_counts.get(identity, 0) + 1
    return set(complete_counts) == expected and all(
        count == 1 for count in complete_counts.values()
    )


def study_completion_status(
    study: optuna.Study, campaign: AblationCampaign, *, smoketest: bool = False
) -> str:
    """Classify the journal after all worker ranks have stopped."""
    expected = expected_trial_identities(campaign, smoketest=smoketest)
    attempts_by_identity: dict[
        tuple[str, int, int | None], list[optuna.trial.FrozenTrial]
    ] = {identity: [] for identity in expected}
    for trial in study.trials:
        identity = trial_identity(trial)
        if identity not in expected:
            raise ValueError(f"Journal has an unexpected trial identity: {identity}")
        attempts_by_identity[identity].append(trial)

    pending = False
    for identity, attempts in attempts_by_identity.items():
        complete = sum(
            trial.state == optuna.trial.TrialState.COMPLETE for trial in attempts
        )
        active = sum(trial.state not in TERMINAL_TRIAL_STATES for trial in attempts)
        failed = _budgeted_failures(study, attempts)
        if complete > 1 or active > 1 or (complete and active):
            raise ValueError(f"Journal has duplicate attempts for {identity}")
        if not complete:
            if failed >= FAILED_ATTEMPT_BUDGET and not active:
                raise ValueError(f"Identity {identity} exhausted its retry budget")
            pending = True
    return "pending" if pending else "complete"


def _has_waiting_trials(
    study: optuna.Study,
    expected: set[tuple[str, int, int | None]],
) -> bool:
    return any(
        trial.state == optuna.trial.TrialState.WAITING
        and trial_identity(trial) in expected
        for trial in study.trials
    )


@contextmanager
def closeout_signal_event() -> Iterator[Event]:
    """Expose Slurm's pre-time-limit signal as a stop-claiming request."""
    closeout_requested = Event()
    previous_handler = signal.getsignal(signal.SIGUSR1)

    def request_closeout(signum: int, frame: object) -> None:
        del signum, frame
        closeout_requested.set()
        logger.warning("Received Slurm pre-time-limit signal; stopping new claims")

    signal.signal(signal.SIGUSR1, request_closeout)
    try:
        yield closeout_requested
    finally:
        signal.signal(signal.SIGUSR1, previous_handler)


def _identity_params(identity: tuple[str, int, int | None]) -> dict[str, int | str]:
    params: dict[str, int | str] = {
        "condition": identity[0],
        "seed": identity[1],
    }
    if identity[2] is not None:
        params["fold"] = identity[2]
    return params


def _reenqueue_incomplete_identities(
    study: optuna.Study,
    campaign: AblationCampaign,
    expected: set[tuple[str, int, int | None]],
    *,
    attempts_budget: int,
) -> bool:
    """Requeue incomplete identities on drain so a session never ends early.

    Returns whether any identity was re-enqueued, i.e. whether work remains.
    Identities whose failed attempts exhausted the budget stay failed so the
    finalizer can reject the campaign loudly instead of retrying forever.
    """
    del campaign
    attempts_by_identity: dict[
        tuple[str, int, int | None], list[optuna.trial.FrozenTrial]
    ] = {}
    for trial in study.trials:
        identity = trial_identity(trial)
        if identity in expected:
            attempts_by_identity.setdefault(identity, []).append(trial)
    requeued = False
    for identity in sorted(expected):
        attempts = attempts_by_identity.get(identity, [])
        if any(trial.state == optuna.trial.TrialState.COMPLETE for trial in attempts):
            continue
        if any(trial.state not in TERMINAL_TRIAL_STATES for trial in attempts):
            continue
        failed = _budgeted_failures(study, attempts)
        if failed >= attempts_budget:
            logger.warning(
                "Identity %s exhausted its %d-attempt budget; leaving it failed",
                identity,
                attempts_budget,
            )
            continue
        study.enqueue_trial(_identity_params(identity))
        requeued = True
    if requeued:
        logger.warning(
            "Queue drained with incomplete identities; re-enqueued them for retry"
        )
    return requeued


FAILED_ATTEMPT_BUDGET = 3


def _reenqueue_failed_identity(
    study: optuna.Study,
    identity: tuple[str, int, int | None],
    *,
    attempts_budget: int,
) -> None:
    """Requeue a transiently failed identity so the session does not drain early."""
    attempts = [trial for trial in study.trials if trial_identity(trial) == identity]
    failed = _budgeted_failures(study, attempts)
    has_complete = any(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
        if trial_identity(trial) == identity
    )
    if has_complete or failed >= attempts_budget:
        logger.warning(
            "Identity %s has %d failed attempts; leaving it failed",
            identity,
            failed,
        )
        return
    if any(
        trial_identity(trial) == identity and trial.state not in TERMINAL_TRIAL_STATES
        for trial in study.trials
    ):
        return
    study.enqueue_trial(_identity_params(identity))
    logger.warning(
        "Re-enqueued failed identity %s (attempt %d of %d)",
        identity,
        failed + 1,
        attempts_budget,
    )


def run_queued_trials(
    *,
    study: optuna.Study,
    campaign: AblationCampaign,
    lock_path: Path,
    run_root: Path,
    n_trials: int | None,
    timeout_s: int | None,
    smoketest: bool,
    closeout_requested: Event | None = None,
) -> bool:
    """Execute queued entries and report whether another allocation is required."""
    expected = expected_trial_identities(campaign, smoketest=smoketest)
    started = time.monotonic()
    completed = 0
    while n_trials is None or completed < n_trials:
        stop_claiming = (
            closeout_requested is not None and closeout_requested.is_set()
        ) or (timeout_s is not None and time.monotonic() - started >= timeout_s)
        if stop_claiming:
            with file_lock(lock_path):
                return _has_waiting_trials(study, expected)
        with file_lock(lock_path):
            waiting = [
                trial
                for trial in study.trials
                if trial.state == optuna.trial.TrialState.WAITING
                and trial_identity(trial) in expected
            ]
            if not waiting:
                requeued = _reenqueue_incomplete_identities(
                    study, campaign, expected, attempts_budget=FAILED_ATTEMPT_BUDGET
                )
                if not requeued:
                    return False
                continue
            trial = study.ask()
            identity = trial_identity_from_params(
                trial.system_attrs.get("fixed_params", {})
            )
            if identity not in expected:
                raise RuntimeError(
                    "JournalStorage returned an identity outside the campaign queue"
                )
            allocation_id = os.environ.get("SLURM_JOB_ID")
            if allocation_id is not None:
                trial.set_user_attr("slurm_allocation_id", allocation_id)
        try:
            value = objective(
                trial,
                campaign=campaign,
                run_root=run_root,
                smoketest=smoketest,
            )
        except optuna.TrialPruned:
            with file_lock(lock_path):
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                _reenqueue_failed_identity(
                    study, identity, attempts_budget=FAILED_ATTEMPT_BUDGET
                )
        except Exception:
            logger.exception("Campaign trial %d failed", trial.number)
            with file_lock(lock_path):
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                _reenqueue_failed_identity(
                    study, identity, attempts_budget=FAILED_ATTEMPT_BUDGET
                )
        else:
            with file_lock(lock_path):
                study.tell(trial, value)
        completed += 1
    with file_lock(lock_path):
        return _has_waiting_trials(study, expected)


def _set_campaign_trial_attrs(
    trial: optuna.Trial,
    campaign: AblationCampaign,
    condition: str,
    seed: int,
    fold: int | None,
) -> None:
    for key, value in {
        "campaign_sha256": campaign.sha256,
        "campaign_id": campaign.campaign_id,
        "campaign_condition": condition,
        "campaign_seed": seed,
        "campaign_fold": fold,
        "campaign_path": str(campaign.path),
        "optuna_value_purpose": "validation_selection_coordination",
    }.items():
        trial.set_user_attr(key, value)


def objective(
    trial: optuna.Trial,
    *,
    campaign: AblationCampaign,
    run_root: Path,
    smoketest: bool = False,
) -> float:
    condition_name = trial.suggest_categorical(
        "condition", [item.name for item in campaign.conditions]
    )
    seed = int(trial.suggest_categorical("seed", list(campaign.paired_model_seeds)))
    fold = (
        int(trial.suggest_categorical("fold", list(campaign.fold_indices)))
        if campaign.has_folds
        else None
    )
    condition = campaign.conditions_by_name[condition_name]
    _set_campaign_trial_attrs(trial, campaign, condition_name, seed, fold)
    init_pin: PinnedFile | None = None
    if condition.init_checkpoint is not None:
        require_pinned_init_checkpoints(campaign)
        init_pin = campaign.pinned_init_checkpoints[condition.init_checkpoint]
        verify_file(
            init_pin,
            label=(
                f"campaign {campaign.campaign_id} init checkpoint "
                f"{condition.init_checkpoint}"
            ),
        )
        trial.set_user_attr("campaign_init_checkpoint", condition.init_checkpoint)
        trial.set_user_attr("campaign_init_checkpoint_sha256", init_pin.sha256)
    overrides = trial_overrides(
        campaign,
        condition=condition_name,
        seed=seed,
        fold=fold,
        crossval_manifest=None if fold is None else str(campaign.split_manifest),
        init_checkpoint=None if init_pin is None else str(init_pin.path),
        smoketest=smoketest,
    )
    experiment_name = f"mn5_ablation__{campaign.campaign_id}__{condition_name}"
    tags = [
        "mn5",
        "ablation",
        f"campaign_{campaign.campaign_id}",
        f"condition_{condition_name}",
        f"seed_{seed}",
        f"campaign_sha256_{campaign.sha256[:48]}",
    ]
    if fold is not None:
        tags.append(f"fold_{fold}")
    # Run labels only: the identity hash excludes ``output``.
    overrides += [
        f"output.experiment_name={experiment_name}",
        f"output.wandb_group=ablation_{campaign.campaign_id}",
        f"output.wandb_tags={json.dumps(tags, separators=(',', ':'))}",
    ]
    cfg = EpiForecasterConfig.load(str(campaign.base_config), overrides=overrides)
    cfg.output.log_dir = str(run_root / campaign.campaign_id)
    model_id = (
        f"ablation_t{trial.number}_f{fold if fold is not None else 'none'}_s{seed}"
    )
    trainer = EpiForecasterTrainer(cfg, model_id=model_id)
    results = trainer.run()
    if trainer.experiment_dir is not None:
        output_identity = trainer.experiment_dir / "campaign_identity.json"
        output_identity.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "campaign_sha256": campaign.sha256,
                    "campaign_id": campaign.campaign_id,
                    "condition": condition_name,
                    "seed": seed,
                    "fold": fold,
                    **(
                        {
                            "init_checkpoint": condition.init_checkpoint,
                            "init_checkpoint_sha256": init_pin.sha256,
                        }
                        if init_pin is not None
                        else {}
                    ),
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        trial.set_user_attr("campaign_output_identity", str(output_identity))
    selection_value = float(results["best_val_selection_score"])
    trial.set_user_attr("best_val_selection_value", selection_value)
    trial.set_user_attr(
        "best_val_selection_metric", str(results["best_val_selection_metric"])
    )
    return selection_value


@click.command()
@click.option("--campaign", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--study-name", type=str, required=True)
@click.option("--journal-file", type=click.Path(path_type=Path), default=None)
@click.option(
    "--run-root",
    type=click.Path(path_type=Path),
    default=Path("outputs/training"),
    show_default=True,
)
@click.option("--n-trials", type=int, default=None)
@click.option("--timeout-s", type=int, default=None)
@click.option(
    "--seed",
    type=int,
    default=42,
    show_default=True,
    help="Worker coordination seed; not a design variable.",
)
@click.option("--smoketest", is_flag=True, default=False)
@click.option("--requeue-running", is_flag=True, default=False)
@click.option("--check-complete", is_flag=True, default=False)
@click.option(
    "--reuse-receipt", type=click.Path(exists=True, path_type=Path), default=None
)
@click.option("--recover-stale-running", is_flag=True, default=False)
@click.option(
    "--run-manifest",
    type=click.Path(path_type=Path),
    default=None,
    help="Run manifest.yaml; defaults to <run-root>/../../manifest.yaml.",
)
def main(
    campaign: Path,
    study_name: str,
    journal_file: Path | None,
    run_root: Path,
    n_trials: int | None,
    timeout_s: int | None,
    seed: int,
    smoketest: bool,
    requeue_running: bool,
    check_complete: bool,
    reuse_receipt: Path | None,
    recover_stale_running: bool,
    run_manifest: Path | None,
) -> None:
    if check_complete:
        declaration = load_campaign(campaign)
        if journal_file is None:
            journal_file = Path("outputs/ablation_studies") / f"{study_name}.journal"
        study = optuna.load_study(
            study_name=study_name,
            storage=JournalStorage(JournalFileBackend(str(journal_file))),
        )
        status = study_completion_status(study, declaration, smoketest=smoketest)
        if status == "pending":
            raise click.exceptions.Exit(CLOSEOUT_EXIT_CODE)
        return
    active_allocation_id = os.environ.get("SLURM_JOB_ID")
    if recover_stale_running and active_allocation_id is None:
        raise click.UsageError("--recover-stale-running requires SLURM_JOB_ID")
    setup_logging()
    declaration = load_campaign(campaign)
    manifest_path = (
        run_manifest
        if run_manifest is not None
        else run_root.parent.parent / "manifest.yaml"
    )
    declaration = bind_pinned_init_checkpoints(declaration, manifest_path)
    run_root.mkdir(parents=True, exist_ok=True)
    if journal_file is None:
        journal_file = Path("outputs/ablation_studies") / f"{study_name}.journal"
    journal_file.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=study_name,
        storage=JournalStorage(JournalFileBackend(str(journal_file))),
        sampler=optuna.samplers.RandomSampler(seed=_compute_worker_seed(seed)),
        direction="minimize",
        load_if_exists=True,
    )
    if study.direction != optuna.study.StudyDirection.MINIMIZE:
        raise ValueError(
            "Ablation Optuna study direction must minimize validation-selection "
            "coordination values"
        )
    queue_lock_path = journal_file.with_suffix(f"{journal_file.suffix}.queue.lock")
    execution: ExecutionIdentity | None = None
    acceptance_path: Path | None = None
    if reuse_receipt is not None:
        execution = load_execution_identity(manifest_path)
        acceptance_path = run_root / "reuse_acceptance.json"
    initialize_study_queue(
        study=study,
        campaign=declaration,
        lock_path=queue_lock_path,
        smoketest=smoketest,
        requeue_running=requeue_running,
        reuse_identities=load_reuse_identities(
            reuse_receipt, declaration, execution, acceptance_path
        ),
        recover_stale_running=recover_stale_running,
        active_allocation_id=active_allocation_id,
    )
    with closeout_signal_event() as closeout_requested:
        continuation_required = run_queued_trials(
            study=study,
            campaign=declaration,
            lock_path=queue_lock_path,
            run_root=run_root,
            n_trials=n_trials,
            timeout_s=timeout_s,
            smoketest=smoketest,
            closeout_requested=closeout_requested,
        )
    if continuation_required:
        logger.warning(
            "Ablation worker stopped before the queue drained; continuation is required"
        )
        raise click.exceptions.Exit(CLOSEOUT_EXIT_CODE)


if __name__ == "__main__":
    main()
