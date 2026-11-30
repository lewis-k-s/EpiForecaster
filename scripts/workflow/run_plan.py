"""The run plan: the stages, the terminal artifact and the paths of one run.

`plan_run` turns a rendered workflow config and a run root into a `RunPlan`.
The Snakefile builds the plan with the host run root, and `run_support` builds
it with the run root that it gets (`/workspace/run` in the container). The
relative layout is the same for both.

The plan reads only the config and the campaign files that the config names.
It does not touch the run root. It must not import the scientific stack
(numpy, pandas, torch or `evaluation`), because the Snakefile loads it at parse
time. Render writes every default that the plan reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from scripts.workflow.pinned_inputs import run_inputs
from scripts.workflow.run_config import (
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
    # The marker that the bundle is installed (`.state/published.done`).
    bundle_ready: Path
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
            bundle_ready=state / "published.done",
            prepared=state / "prepared.done",
            manifest=root / "manifest.yaml",
            data_staged=state / "data_staged.done",
            data_manifest=state / "data_manifest.json",
            dependencies=state / "dependencies",
            workflow_complete=state / "workflow.done",
        )


@dataclass(frozen=True)
class TrainingPaths:
    """One trained model and its evidence.

    `evidence_record` is `None` unless the run retains its training evidence
    in DVC. The DVC push then has its root at `evidence_root`.
    """

    model_root: Path
    checkpoint: Path
    manifest: Path
    provenance: Path
    evidence_root: Path
    evidence_record: Path | None
    done: Path


def training_paths(
    run_root: Path,
    experiment_name: object,
    model_id: object,
    *,
    retain_evidence: bool,
) -> TrainingPaths:
    experiment = safe_component(experiment_name, field="training.experiment_name")
    model = safe_component(model_id, field="training.model_id")
    model_root = run_root / "outputs/training" / experiment / model
    evidence_root = run_root / "evidence"
    return TrainingPaths(
        model_root=model_root,
        checkpoint=model_root / "checkpoints/best_model.pt",
        manifest=model_root / "training_manifest.json",
        provenance=model_root / "training_provenance.json",
        evidence_root=evidence_root,
        evidence_record=(
            evidence_root / "training" / experiment / model / "retention.json"
            if retain_evidence
            else None
        ),
        done=run_root / ".state/training.done",
    )


@dataclass(frozen=True)
class EvaluationOptions:
    """The evaluation settings that decide the evaluation artifacts."""

    split: str
    granular: bool
    research_outputs: bool


def _evaluation_options(config: dict[str, Any]) -> EvaluationOptions:
    evaluation = config["evaluation"]
    return EvaluationOptions(
        split=str(evaluation["split"]),
        granular=bool(evaluation["granular"]),
        research_outputs=bool(evaluation["research_outputs"]),
    )


@dataclass(frozen=True)
class EvaluationPaths:
    """The artifacts of one evaluation directory.

    `required` are the files that one evaluation pass must write. `artifacts`
    adds the research outputs. `checkpoint` and `prerequisites` are set only
    for the evaluation stage of a run.
    """

    directory: Path
    summary: Path
    node_metrics: Path
    manifest: Path
    done: Path
    required: tuple[Path, ...]
    artifacts: tuple[Path, ...]
    checkpoint: Path | None = None
    prerequisites: tuple[Path, ...] = ()


def evaluation_paths(
    directory: Path,
    options: EvaluationOptions,
    *,
    checkpoint: Path | None = None,
    prerequisites: tuple[Path, ...] = (),
) -> EvaluationPaths:
    split = options.split
    summary = directory / f"{split}_summary.json"
    node_metrics = directory / f"{split}_node_metrics.csv"
    required = (
        summary,
        node_metrics,
        directory / f"{split}_node_metrics_per_head.csv",
        *((directory / f"{split}_granular.parquet",) if options.granular else ()),
    )
    research = (
        tuple(directory / name for name in RESEARCH_OUTPUT_FILES)
        if options.research_outputs
        else ()
    )
    return EvaluationPaths(
        directory=directory,
        summary=summary,
        node_metrics=node_metrics,
        manifest=directory / "evaluation_manifest.json",
        done=directory / ".done",
        required=required,
        artifacts=(*required, *research),
        checkpoint=checkpoint,
        prerequisites=prerequisites,
    )


@dataclass(frozen=True)
class HpoPaths:
    """The Optuna study, the selected model and its promotion."""

    journal: Path
    workers_complete: Path
    trials_root: Path
    study_summary: Path
    best_config: Path
    best_model: Path
    selection: Path
    promoted: Path
    checkpoints_cleaned: Path


@dataclass(frozen=True)
class AblationStudyPaths:
    """One ablation study: its journal, its analysis and its markers."""

    name: str
    journal: Path
    workers_done: Path
    output_dir: Path
    manifest: Path
    required: tuple[Path, ...]
    done: Path


def ablation_study_paths(
    run_root: Path, name: str, *, suite: bool, analysis: bool = False
) -> AblationStudyPaths:
    """The paths of one ablation study.

    A study of an ablation suite has its own output directory and markers.
    The Snakefile calls this with the name `{study}` to get the wildcard
    patterns of the suite rules. A campaign that declares `analysis` gets the
    probabilistic full-coverage outputs; `finalize-ablation` validates the
    declaration itself.
    """
    output_dir = run_root / "outputs/ablation_analysis"
    if suite:
        output_dir = output_dir / name
        workers_done = run_root / ".state/ablation_suite" / f"{name}.workers.done"
        done = run_root / ".state/ablation_suite" / f"{name}.done"
    else:
        workers_done = run_root / ".state/workers_complete.done"
        done = run_root / ".state/ablation.done"
    if analysis:
        required = ("campaign_completeness_manifest.csv", "condition_scorecard.csv")
    else:
        required = (
            "seed_coverage_report.csv",
            "ablation_run_context.csv",
            "ablation_metrics_aggregated.csv",
        )
    return AblationStudyPaths(
        name=name,
        journal=run_root / "optuna" / f"{name}.journal",
        workers_done=workers_done,
        output_dir=output_dir,
        manifest=output_dir / "ablation_manifest.json",
        required=tuple(output_dir / file_name for file_name in required),
        done=done,
    )


@dataclass(frozen=True)
class AblationPaths:
    """The studies of an ablation run, or of an ablation suite."""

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

    fold_ids: tuple[str, ...]
    output_dir: Path
    fold_metrics: Path
    aggregate_metrics: Path
    manifest: Path
    done: Path
    evaluation: EvaluationOptions

    def fold(self, fold_id: str) -> CrossvalFoldPaths:
        """Return the paths of one fold; `fold_id` may be the `{fold}` pattern."""
        root = self.output_dir / f"fold-{fold_id}"
        training = training_paths(
            root, FOLD_EXPERIMENT_NAME, FOLD_MODEL_ID, retain_evidence=False
        )
        return CrossvalFoldPaths(
            root=root,
            config=root / "config.yaml",
            training=training,
            training_fold_manifest=root / "fold_training_manifest.json",
            evaluation=evaluation_paths(
                root / "outputs/evaluation",
                self.evaluation,
                checkpoint=training.checkpoint,
            ),
            fold_manifest=root / "fold_manifest.json",
        )


@dataclass(frozen=True)
class PreprocessingPaths:
    """The processed dataset, its QA and its DVC promotion.

    The on-disk names `publication/` and `preprocessed_published.done` belong
    to the run layout of earlier runs; they mean the promotion.
    """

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
    `study_journal` is the journal of an `hpo` or `ablation` run.
    """

    kind: str
    stages: tuple[str, ...]
    terminal: Path
    run: RunPaths
    dependency_contracts: dict[str, Path]
    study_journal: Path | None = None
    training: TrainingPaths | None = None
    evaluation: EvaluationPaths | None = None
    hpo: HpoPaths | None = None
    ablation: AblationPaths | None = None
    crossval: CrossvalPaths | None = None
    preprocessing: PreprocessingPaths | None = None


def _campaign(source_root: Path, campaign: object) -> dict[str, Any]:
    path = source_root / str(campaign)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Campaign document must be a mapping: {path}")
    return document


def _hpo_paths(config: dict[str, Any], run_root: Path) -> HpoPaths:
    study_name = str(config["optuna"]["study_name"])
    return HpoPaths(
        journal=run_root / "optuna" / f"{study_name}.journal",
        workers_complete=run_root / ".state/workers_complete.done",
        trials_root=run_root / "optuna/trials",
        study_summary=run_root / "optuna/study_summary.json",
        best_config=run_root / "optuna/best_config.yaml",
        best_model=run_root / "outputs/best_model.pt",
        selection=run_root / "outputs/selection.json",
        promoted=run_root / ".state/promoted.done",
        checkpoints_cleaned=run_root / ".state/checkpoints_cleaned.done",
    )


def _ablation_paths(
    config: dict[str, Any], kind: str, run_root: Path, source_root: Path
) -> AblationPaths:
    suite = kind == "ablation_suite"
    studies = config["ablation_suite"]["studies"] if suite else [config["ablation"]]
    planned = []
    for options in studies:
        name = str(options["study_name"])
        document = _campaign(source_root, options["campaign"])
        if suite and document.get("campaign_id") != name:
            raise ValueError(f"Ablation suite study {name} must match its campaign_id")
        planned.append(
            ablation_study_paths(
                run_root,
                name,
                suite=suite,
                analysis=document.get("analysis") is not None,
            )
        )
    return AblationPaths(
        studies=tuple(planned),
        suite_manifest=(
            run_root / "outputs/ablation_analysis/suite_manifest.json"
            if suite
            else None
        ),
    )


def _crossval_paths(config: dict[str, Any], run_root: Path) -> CrossvalPaths:
    options = config["crossval"]
    evaluation = _evaluation_options(config)
    campaign_id = safe_component(options["campaign_id"], field="crossval.campaign_id")
    output_dir = run_root / "outputs/crossval" / campaign_id
    return CrossvalPaths(
        fold_ids=tuple(f"{fold:03d}" for fold in range(int(options["folds"]))),
        output_dir=output_dir,
        fold_metrics=output_dir / f"{evaluation.split}_fold_metrics.csv",
        aggregate_metrics=output_dir / f"{evaluation.split}_aggregate_metrics.csv",
        manifest=output_dir / "crossval_manifest.json",
        done=run_root / ".state/crossval.done",
        evaluation=evaluation,
    )


def _preprocessing_paths(config: dict[str, Any], run_root: Path) -> PreprocessingPaths:
    dataset = f"{preprocessing_dataset_name(config)}{PROCESSED_DATASET_SUFFIX}"
    root = run_root / "outputs/preprocessing"
    promotion_dir = root / "publication"
    return PreprocessingPaths(
        root=root,
        effective_config=root / "effective_config.yaml",
        dataset=root / dataset,
        qa=root / "qa.json",
        done=root / ".preprocessed.done",
        promotion_dir=promotion_dir,
        pointer=promotion_dir / f"{dataset}.dvc",
        receipt=promotion_dir / "receipt.json",
        promoted=run_root / ".state/preprocessed_published.done",
    )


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
    study_journal: Path | None = None
    training: TrainingPaths | None = None
    evaluation: EvaluationPaths | None = None
    hpo: HpoPaths | None = None
    ablation: AblationPaths | None = None
    crossval: CrossvalPaths | None = None
    preprocessing: PreprocessingPaths | None = None
    evaluation_dir = run_root / "outputs/evaluation"

    if kind == "train":
        retention = config["provenance"]["training_evidence_retention"]
        training = training_paths(
            run_root,
            config["training"]["experiment_name"],
            config["training"]["model_id"],
            retain_evidence=retention == "dvc",
        )
        evidence = training.evidence_record or training.provenance
        if config["evaluation"]["enabled"]:
            evaluation = evaluation_paths(
                evaluation_dir,
                _evaluation_options(config),
                checkpoint=training.checkpoint,
                prerequisites=(evidence,),
            )
            terminal = evaluation.manifest
        else:
            stages = tuple(stage for stage in stages if stage != "evaluation")
            terminal = evidence
    elif kind == "evaluate":
        (pinned,) = run_inputs(config)
        evaluation = evaluation_paths(
            evaluation_dir,
            _evaluation_options(config),
            checkpoint=run_root / pinned.relative,
        )
        terminal = evaluation.manifest
    elif kind == "hpo":
        hpo = _hpo_paths(config, run_root)
        study_journal = hpo.journal
        evaluation = evaluation_paths(
            evaluation_dir,
            _evaluation_options(config),
            checkpoint=hpo.best_model,
            prerequisites=(hpo.selection,),
        )
        terminal = hpo.checkpoints_cleaned
    elif kind in {"ablation", "ablation_suite"}:
        ablation = _ablation_paths(
            config,
            kind,
            run_root,
            Path(config["run"]["source_root"]) if source_root is None else source_root,
        )
        if ablation.suite_manifest is None:
            study_journal = ablation.study().journal
            terminal = ablation.study().manifest
        else:
            terminal = ablation.suite_manifest
    elif kind == "crossval":
        crossval = _crossval_paths(config, run_root)
        terminal = crossval.manifest
    else:
        preprocessing = _preprocessing_paths(config, run_root)
        terminal = (
            preprocessing.receipt
            if config["preprocessing"]["promote"]
            else preprocessing.done
        )

    return RunPlan(
        kind=kind,
        stages=stages,
        terminal=terminal,
        run=run,
        dependency_contracts={
            stage: run.dependencies / f"{stage}.json" for stage in stages
        },
        study_journal=study_journal,
        training=training,
        evaluation=evaluation,
        hpo=hpo,
        ablation=ablation,
        crossval=crossval,
        preprocessing=preprocessing,
    )
