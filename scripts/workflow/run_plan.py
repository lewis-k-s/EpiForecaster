"""The run plan: the stages, the terminal artifact and the paths of one run.

`plan_run` turns a rendered workflow config and a run root into a `RunPlan`.
The Snakefile builds the plan with the host run root, and `run_support` builds
it with the run root that it gets (`/workspace/run` in the container). The
relative layout is the same for both.

The plan reads only the config and the campaign files that the config names.
It does not touch the run root. It must not import the scientific stack
(numpy, pandas, torch or `evaluation`), because the Snakefile loads it at parse
time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from scripts.workflow.pinned_inputs import run_inputs
from scripts.workflow.run_config import (
    ABLATION_SUITE_WORKERS,
    RESEARCH_OUTPUT_FILES,
    preprocessing_dataset_name,
    workflow_kind,
)


# The dependency-contract stages that each workflow kind runs.
ACTIVE_STAGES = {
    "train": ("data", "training", "evaluation"),
    "evaluate": ("data", "evaluation"),
    "hpo": ("data", "hpo", "selection", "evaluation", "promotion"),
    "ablation": ("data", "ablation"),
    "ablation_suite": ("data", "ablation"),
    "crossval": ("data", "crossval", "evaluation"),
    "preprocess": ("data", "preprocessing"),
}
# A cross-validation fold trains one model under these fixed names.
FOLD_EXPERIMENT_NAME = "training"
FOLD_MODEL_ID = "model"
PROCESSED_DATASET_SUFFIX = ".zarr.zip"


def safe_component(value: object, *, field: str) -> str:
    """Return `value` as one path component, or raise."""
    component = str(value)
    if not component or component in {".", ".."} or Path(component).name != component:
        raise ValueError(f"{field} must be one safe path component: {component!r}")
    return component


@dataclass(frozen=True)
class RunPaths:
    """Paths that every run has."""

    root: Path
    config: Path
    source_file_list: Path
    dispatch_request: Path
    dispatch_digest: Path
    published: Path
    prepared: Path
    manifest: Path
    data_staged: Path
    data_manifest: Path
    dependencies: Path
    workflow_complete: Path

    @classmethod
    def under(cls, root: Path) -> RunPaths:
        state = root / ".state"
        return cls(
            root=root,
            config=root / "config.yaml",
            source_file_list=state / "source-files.bin",
            dispatch_request=state / "dispatch.tsv",
            dispatch_digest=state / "dispatch.tsv.sha256",
            published=state / "published.done",
            prepared=state / "prepared.done",
            manifest=root / "manifest.yaml",
            data_staged=state / "data_staged.done",
            data_manifest=state / "data_manifest.json",
            dependencies=state / "dependencies",
            workflow_complete=state / "workflow.done",
        )


@dataclass(frozen=True)
class TrainingPaths:
    """One trained model and its evidence."""

    model_root: Path
    checkpoint: Path
    manifest: Path
    provenance: Path
    evidence_root: Path
    evidence_record: Path
    evidence_retention: str
    done: Path

    @property
    def evidence_terminal(self) -> Path:
        """The last training artifact: the DVC record or the provenance."""
        if self.evidence_retention == "dvc":
            return self.evidence_record
        return self.provenance


def training_paths(
    run_root: Path,
    experiment_name: object,
    model_id: object,
    *,
    evidence_retention: str = "run",
) -> TrainingPaths:
    experiment = safe_component(experiment_name, field="training.experiment_name")
    model = safe_component(model_id, field="training.model_id")
    model_root = run_root / "outputs/training" / experiment / model
    evidence_root = run_root / "evidence/training" / experiment / model
    return TrainingPaths(
        model_root=model_root,
        checkpoint=model_root / "checkpoints/best_model.pt",
        manifest=model_root / "training_manifest.json",
        provenance=model_root / "training_provenance.json",
        evidence_root=evidence_root,
        evidence_record=evidence_root / "retention.json",
        evidence_retention=evidence_retention,
        done=run_root / ".state/training.done",
    )


@dataclass(frozen=True)
class EvaluationPaths:
    """The artifacts of one evaluation directory.

    `required` are the files that one evaluation pass must write. `artifacts`
    adds the research outputs. `checkpoint` and `prerequisites` are set only
    for the evaluation stage of a run.
    """

    directory: Path
    split: str
    summary: Path
    node_metrics: Path
    per_head_metrics: Path
    granular: Path
    manifest: Path
    done: Path
    required: tuple[Path, ...]
    artifacts: tuple[Path, ...]
    checkpoint: Path | None = None
    prerequisites: tuple[Path, ...] = ()


def evaluation_paths(
    directory: Path,
    split: str,
    *,
    granular: bool,
    research_outputs: bool = False,
    checkpoint: Path | None = None,
    prerequisites: tuple[Path, ...] = (),
) -> EvaluationPaths:
    summary = directory / f"{split}_summary.json"
    node_metrics = directory / f"{split}_node_metrics.csv"
    per_head_metrics = directory / f"{split}_node_metrics_per_head.csv"
    granular_path = directory / f"{split}_granular.parquet"
    required = (
        summary,
        node_metrics,
        per_head_metrics,
        *((granular_path,) if granular else ()),
    )
    research = (
        tuple(directory / name for name in RESEARCH_OUTPUT_FILES)
        if research_outputs
        else ()
    )
    return EvaluationPaths(
        directory=directory,
        split=split,
        summary=summary,
        node_metrics=node_metrics,
        per_head_metrics=per_head_metrics,
        granular=granular_path,
        manifest=directory / "evaluation_manifest.json",
        done=directory / ".done",
        required=required,
        artifacts=(*required, *research),
        checkpoint=checkpoint,
        prerequisites=prerequisites,
    )


def _configured_evaluation(
    config: dict[str, Any],
    directory: Path,
    *,
    checkpoint: Path | None = None,
    prerequisites: tuple[Path, ...] = (),
) -> EvaluationPaths:
    evaluation = config["evaluation"]
    return evaluation_paths(
        directory,
        str(evaluation.get("split", "test")),
        granular=bool(evaluation.get("granular", False)),
        research_outputs=bool(evaluation.get("research_outputs", False)),
        checkpoint=checkpoint,
        prerequisites=prerequisites,
    )


@dataclass(frozen=True)
class HpoPaths:
    """The Optuna study, the selected model and its promotion."""

    study_name: str
    workers: int
    journal: Path
    workers_complete: Path
    trials_root: Path
    study_trials_root: Path
    study_summary: Path
    best_config: Path
    best_model: Path
    selection: Path
    promoted: Path
    checkpoints_cleaned: Path
    promotion_root: Path


@dataclass(frozen=True)
class AblationStudyPaths:
    """One ablation study: its journal, its analysis and its markers."""

    name: str
    campaign: str
    journal: Path
    workers_done: Path
    output_dir: Path
    manifest: Path
    required: tuple[Path, ...]
    done: Path


def ablation_required_outputs(output_dir: Path, *, analysis: bool) -> tuple[Path, ...]:
    """The analysis files that a finished ablation study must have.

    A campaign that declares `analysis` gets the probabilistic full-coverage
    outputs. `finalize-ablation` validates the declaration itself.
    """
    if analysis:
        names = ("campaign_completeness_manifest.csv", "condition_scorecard.csv")
    else:
        names = (
            "seed_coverage_report.csv",
            "ablation_run_context.csv",
            "ablation_metrics_aggregated.csv",
        )
    return tuple(output_dir / name for name in names)


def suite_study_paths(
    run_root: Path,
    name: str,
    campaign: str = "",
    required: tuple[Path, ...] = (),
) -> AblationStudyPaths:
    """The paths of one ablation suite study.

    The Snakefile calls this with the name `{study}` to get the wildcard
    patterns of the suite rules.
    """
    output_dir = run_root / "outputs/ablation_analysis" / name
    return AblationStudyPaths(
        name=name,
        campaign=campaign,
        journal=run_root / "optuna" / f"{name}.journal",
        workers_done=run_root / ".state/ablation_suite" / f"{name}.workers.done",
        output_dir=output_dir,
        manifest=output_dir / "ablation_manifest.json",
        required=required,
        done=run_root / ".state/ablation_suite" / f"{name}.done",
    )


@dataclass(frozen=True)
class AblationPaths:
    """The studies of an ablation run, or of an ablation suite."""

    workers: int
    studies: tuple[AblationStudyPaths, ...]
    suite_manifest: Path | None

    def study(self, name: str | None = None) -> AblationStudyPaths:
        """Return the named suite study, or the one study of an ablation run."""
        if name is None:
            if self.suite_manifest is not None:
                raise ValueError("An ablation suite study needs a study name")
            return self.studies[0]
        for study in self.studies:
            if study.name == name:
                return study
        raise ValueError(f"Unknown ablation suite study: {name}")


@dataclass(frozen=True)
class CrossvalFoldPaths:
    """The training and evaluation artifacts of one fold."""

    root: Path
    config: Path
    training: TrainingPaths
    training_fold_manifest: Path
    evaluation: EvaluationPaths
    fold_manifest: Path


@dataclass(frozen=True)
class CrossvalPaths:
    """The folds and the aggregate of a cross-validation run."""

    campaign_id: str
    fold_ids: tuple[str, ...]
    output_dir: Path
    fold_metrics: Path
    aggregate_metrics: Path
    manifest: Path
    done: Path
    split: str
    granular: bool
    research_outputs: bool

    def fold(self, fold_id: str) -> CrossvalFoldPaths:
        """Return the paths of one fold; `fold_id` may be the `{fold}` pattern."""
        root = self.output_dir / f"fold-{fold_id}"
        training = training_paths(root, FOLD_EXPERIMENT_NAME, FOLD_MODEL_ID)
        return CrossvalFoldPaths(
            root=root,
            config=root / "config.yaml",
            training=training,
            training_fold_manifest=root / "fold_training_manifest.json",
            evaluation=evaluation_paths(
                root / "outputs/evaluation",
                self.split,
                granular=self.granular,
                research_outputs=self.research_outputs,
                checkpoint=training.checkpoint,
            ),
            fold_manifest=root / "fold_manifest.json",
        )


@dataclass(frozen=True)
class PreprocessingPaths:
    """The processed dataset, its QA and its DVC promotion."""

    dataset_name: str
    root: Path
    effective_config: Path
    dataset: Path
    qa: Path
    done: Path
    promotion_dir: Path
    pointer: Path
    receipt: Path
    promoted: Path


@dataclass(frozen=True)
class RunPlan:
    """The stages, the terminal artifact and the paths of one run.

    A path group that does not apply to the workflow kind is `None`.
    """

    kind: str
    stages: tuple[str, ...]
    terminal: Path
    run: RunPaths
    dependency_contracts: dict[str, Path]
    training: TrainingPaths | None = None
    evaluation: EvaluationPaths | None = None
    hpo: HpoPaths | None = None
    ablation: AblationPaths | None = None
    crossval: CrossvalPaths | None = None
    preprocessing: PreprocessingPaths | None = None


def _campaign_declares_analysis(source_root: Path, campaign: str) -> bool:
    document = yaml.safe_load((source_root / campaign).read_text(encoding="utf-8"))
    return isinstance(document, dict) and document.get("analysis") is not None


def _hpo_paths(config: dict[str, Any], run_root: Path) -> HpoPaths:
    options = config["optuna"]
    study_name = str(options["study_name"])
    return HpoPaths(
        study_name=study_name,
        workers=int(options["workers"]),
        journal=run_root / "optuna" / f"{study_name}.journal",
        workers_complete=run_root / ".state/workers_complete.done",
        trials_root=run_root / "optuna/trials",
        study_trials_root=run_root / "optuna/trials" / study_name,
        study_summary=run_root / "optuna/study_summary.json",
        best_config=run_root / "optuna/best_config.yaml",
        best_model=run_root / "outputs/best_model.pt",
        selection=run_root / "outputs/selection.json",
        promoted=run_root / ".state/promoted.done",
        checkpoints_cleaned=run_root / ".state/checkpoints_cleaned.done",
        promotion_root=Path(str(config["promotion"]["root"])),
    )


def _ablation_paths(
    config: dict[str, Any], run_root: Path, source_root: Path
) -> AblationPaths:
    options = config["ablation"]
    name = str(options["study_name"])
    campaign = str(options["campaign"])
    output_dir = run_root / "outputs/ablation_analysis"
    study = AblationStudyPaths(
        name=name,
        campaign=campaign,
        journal=run_root / "optuna" / f"{name}.journal",
        workers_done=run_root / ".state/workers_complete.done",
        output_dir=output_dir,
        manifest=output_dir / "ablation_manifest.json",
        required=ablation_required_outputs(
            output_dir,
            analysis=_campaign_declares_analysis(source_root, campaign),
        ),
        done=run_root / ".state/ablation.done",
    )
    return AblationPaths(
        workers=int(options["workers"]), studies=(study,), suite_manifest=None
    )


def _ablation_suite_paths(
    config: dict[str, Any], run_root: Path, source_root: Path
) -> AblationPaths:
    studies = []
    for options in config["ablation_suite"]["studies"]:
        name = str(options["study_name"])
        campaign = str(options["campaign"])
        document = yaml.safe_load((source_root / campaign).read_text(encoding="utf-8"))
        if document.get("campaign_id") != name:
            raise ValueError(f"Ablation suite study {name} must match its campaign_id")
        output_dir = run_root / "outputs/ablation_analysis" / name
        studies.append(
            suite_study_paths(
                run_root,
                name,
                campaign,
                ablation_required_outputs(
                    output_dir, analysis=document.get("analysis") is not None
                ),
            )
        )
    return AblationPaths(
        workers=ABLATION_SUITE_WORKERS,
        studies=tuple(studies),
        suite_manifest=run_root / "outputs/ablation_analysis/suite_manifest.json",
    )


def _crossval_paths(config: dict[str, Any], run_root: Path) -> CrossvalPaths:
    options = config["crossval"]
    evaluation = config["evaluation"]
    campaign_id = safe_component(options["campaign_id"], field="crossval.campaign_id")
    split = str(evaluation.get("split", "test"))
    output_dir = run_root / "outputs/crossval" / campaign_id
    return CrossvalPaths(
        campaign_id=campaign_id,
        fold_ids=tuple(f"{fold:03d}" for fold in range(int(options["folds"]))),
        output_dir=output_dir,
        fold_metrics=output_dir / f"{split}_fold_metrics.csv",
        aggregate_metrics=output_dir / f"{split}_aggregate_metrics.csv",
        manifest=output_dir / "crossval_manifest.json",
        done=run_root / ".state/crossval.done",
        split=split,
        granular=bool(evaluation.get("granular", False)),
        research_outputs=bool(evaluation.get("research_outputs", False)),
    )


def _preprocessing_paths(config: dict[str, Any], run_root: Path) -> PreprocessingPaths:
    name = preprocessing_dataset_name(config)
    root = run_root / "outputs/preprocessing"
    # The on-disk names `publication/` and `preprocessed_published.done` are
    # part of the run layout of earlier runs; they mean the promotion.
    promotion_dir = root / "publication"
    return PreprocessingPaths(
        dataset_name=name,
        root=root,
        effective_config=root / "effective_config.yaml",
        dataset=root / f"{name}{PROCESSED_DATASET_SUFFIX}",
        qa=root / "qa.json",
        done=root / ".preprocessed.done",
        promotion_dir=promotion_dir,
        pointer=promotion_dir / f"{name}{PROCESSED_DATASET_SUFFIX}.dvc",
        receipt=promotion_dir / "receipt.json",
        promoted=run_root / ".state/preprocessed_published.done",
    )


def _source_root(config: dict[str, Any], source_root: Path | None) -> Path:
    return Path(config["run"]["source_root"]) if source_root is None else source_root


def plan_run(
    config: dict[str, Any], run_root: Path, *, source_root: Path | None = None
) -> RunPlan:
    """Return the plan of the run that `config` describes, rooted at `run_root`.

    `source_root` is where the campaign files of an ablation run are read. It
    is the source root of the rendered config unless the caller gives another
    one, for example a container step that runs in `/workspace/source`.
    """
    kind = workflow_kind(config)
    run = RunPaths.under(run_root)
    stages = ACTIVE_STAGES[kind]
    groups: dict[str, Any] = {}

    if kind == "train":
        training = config["training"]
        groups["training"] = training_paths(
            run_root,
            training["experiment_name"],
            training["model_id"],
            evidence_retention=str(
                config.get("provenance", {}).get("training_evidence_retention", "run")
            ),
        )
        if config["evaluation"]["enabled"]:
            groups["evaluation"] = _configured_evaluation(
                config,
                run_root / "outputs/evaluation",
                checkpoint=groups["training"].checkpoint,
                prerequisites=(groups["training"].evidence_terminal,),
            )
            terminal = groups["evaluation"].manifest
        else:
            stages = tuple(stage for stage in stages if stage != "evaluation")
            terminal = groups["training"].evidence_terminal
    elif kind == "evaluate":
        (pinned,) = run_inputs(config)
        groups["evaluation"] = _configured_evaluation(
            config,
            run_root / "outputs/evaluation",
            checkpoint=run_root / pinned.relative,
        )
        terminal = groups["evaluation"].manifest
    elif kind == "hpo":
        groups["hpo"] = _hpo_paths(config, run_root)
        groups["evaluation"] = _configured_evaluation(
            config,
            run_root / "outputs/evaluation",
            checkpoint=groups["hpo"].best_model,
            prerequisites=(groups["hpo"].selection,),
        )
        terminal = groups["hpo"].checkpoints_cleaned
    elif kind == "ablation":
        groups["ablation"] = _ablation_paths(
            config, run_root, _source_root(config, source_root)
        )
        terminal = groups["ablation"].study().manifest
    elif kind == "ablation_suite":
        groups["ablation"] = _ablation_suite_paths(
            config, run_root, _source_root(config, source_root)
        )
        terminal = groups["ablation"].suite_manifest
    elif kind == "crossval":
        groups["crossval"] = _crossval_paths(config, run_root)
        terminal = groups["crossval"].manifest
    else:
        groups["preprocessing"] = _preprocessing_paths(config, run_root)
        terminal = (
            groups["preprocessing"].receipt
            if config["preprocessing"]["promote"]
            else groups["preprocessing"].done
        )

    return RunPlan(
        kind=kind,
        stages=stages,
        terminal=terminal,
        run=run,
        dependency_contracts={
            stage: run.dependencies / f"{stage}.json" for stage in stages
        },
        **groups,
    )
