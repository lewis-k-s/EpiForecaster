"""The run plan: active stages, terminal artifact and paths of each kind."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from scripts.workflow import dvc_workspace, run_config
from scripts.workflow.run_plan import (
    RunPlan,
    ablation_study_paths,
    plan_run,
)
from tests.test_workflow_support import REPO_ROOT, _workflow_config


TEMPLATES = REPO_ROOT / "workflow/config"


def _template_config(name: str, tmp_path: Path) -> dict:
    """Return the template with the run values of a render, before derivation."""
    run_root = tmp_path / "run"
    base = _workflow_config(run_root, REPO_ROOT)
    config = run_config.load_template(TEMPLATES / name)
    config["run"] = base["run"]
    config["source"] = base["source"]
    config["container"] = base["container"]
    config["workflow"] = {
        **{k: v for k, v in base["workflow"].items() if k != "kind"},
        **config["workflow"],
    }
    config["dvc"] = {
        "remote": base["dvc"]["remote"],
        "cache": base["dvc"]["cache"],
        **config["dvc"],
    }
    return config


def _evaluate_checkpoint(config: dict, tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint/best_model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    config["evaluation"]["checkpoint"] = str(checkpoint)


def _ablation_suite(tmp_path: Path) -> dict:
    config = _template_config("mn5_ablation.yaml", tmp_path)
    config.pop("ablation")
    config["workflow"].update(kind="ablation_suite")
    config["ablation_suite"] = {
        "closeout_signal_seconds": 1200,
        "studies": [
            {
                "study_name": study_name,
                "campaign": campaign,
                "workers": 4,
                "recover_stale_running": True,
                "sampler_seed": 52,
                "smoketest": False,
                "requeue_running": False,
            }
            for study_name, campaign in [
                (
                    "epiforecaster_ablation_smoke_v1",
                    "configs/campaigns/ablation_smoke_v1.yaml",
                ),
                (
                    "epiforecaster_ablation_v2",
                    "configs/campaigns/ablation_default_v2.yaml",
                ),
            ]
        ],
    }
    config["resources"]["allocation"].update(qos="acc_debug", runtime=120)
    return run_config.derive_resources(config)


def _rendered(
    name: str, edit: Callable[[dict, Path], None] | None = None
) -> Callable[[Path], dict]:
    def build(tmp_path: Path) -> dict:
        config = _template_config(name, tmp_path)
        if edit is not None:
            edit(config, tmp_path)
        return run_config.derive_resources(config)

    return build


def _plan(build: Callable[[Path], dict], tmp_path: Path) -> tuple[RunPlan, Path]:
    run_root = tmp_path / "run"
    return plan_run(build(tmp_path), run_root), run_root


def test_train_with_evaluation_ends_at_the_evaluation_manifest(tmp_path: Path) -> None:
    plan, run = _plan(_rendered("mn5_train_smoke.yaml"), tmp_path)

    assert plan.kind == "train"
    assert plan.stages == ("data", "training", "evaluation")
    assert plan.terminal == run / "outputs/evaluation/evaluation_manifest.json"
    assert plan.training is not None and plan.evaluation is not None
    assert plan.training.model_root.parent.parent == run / "outputs/training"
    assert plan.training.checkpoint == (
        plan.training.model_root / "checkpoints/best_model.pt"
    )
    assert plan.evaluation.checkpoint == plan.training.checkpoint
    assert plan.evaluation.prerequisites == (plan.training.provenance,)
    assert plan.hpo is plan.ablation is plan.crossval is plan.preprocessing is None


def test_train_without_evaluation_ends_at_the_training_evidence(
    tmp_path: Path,
) -> None:
    plan, run = _plan(_rendered("mn5_train.yaml"), tmp_path)

    assert plan.stages == ("data", "training")
    assert plan.evaluation is None
    assert plan.training is not None
    assert plan.terminal == plan.training.provenance
    assert plan.training.evidence_record is None
    assert set(plan.dependency_contracts) == {"data", "training"}


def test_retained_training_evidence_is_the_terminal_without_evaluation(
    tmp_path: Path,
) -> None:
    def retain(config: dict, tmp_path: Path) -> None:
        config["provenance"] = {"training_evidence_retention": "dvc"}

    plan, run = _plan(_rendered("mn5_train.yaml", retain), tmp_path)

    assert plan.training is not None
    assert plan.terminal == plan.training.evidence_record
    assert plan.training.evidence_root == run / "evidence"
    assert plan.terminal.relative_to(run).parts[:2] == ("evidence", "training")
    assert plan.terminal.name == "retention.json"


def test_evaluate_reads_the_pinned_checkpoint(tmp_path: Path) -> None:
    plan, run = _plan(_rendered("mn5_evaluate.yaml", _evaluate_checkpoint), tmp_path)

    assert plan.stages == ("data", "evaluation")
    assert plan.evaluation is not None
    assert plan.evaluation.checkpoint == run / "inputs/evaluation_checkpoint.pt"
    assert plan.terminal == plan.evaluation.manifest


def test_hpo_ends_after_checkpoint_cleanup(tmp_path: Path) -> None:
    config = _rendered("mn5.yaml")(tmp_path)
    plan = plan_run(config, tmp_path / "run")
    run = tmp_path / "run"
    study = str(config["optuna"]["study_name"])

    assert plan.stages == ("data", "hpo", "selection", "evaluation", "promotion")
    assert plan.hpo is not None and plan.evaluation is not None
    assert plan.terminal == run / ".state/checkpoints_cleaned.done"
    assert plan.hpo.journal == run / "optuna" / f"{study}.journal"
    assert plan.hpo.trials_root == run / "optuna/trials"
    assert plan.study_journal == plan.hpo.journal
    assert plan.evaluation.checkpoint == run / "outputs/best_model.pt"
    assert plan.evaluation.prerequisites == (run / "outputs/selection.json",)


def _analysis_campaign(config: dict, tmp_path: Path) -> None:
    source = REPO_ROOT / config["ablation"]["campaign"]
    campaign = tmp_path / "campaign_with_analysis.yaml"
    campaign.write_text(source.read_text() + "\nanalysis: {}\n")
    config["ablation"]["campaign"] = str(campaign)


@pytest.mark.parametrize("analysis", [False, True])
def test_ablation_outputs_follow_the_campaign_analysis(
    tmp_path: Path, analysis: bool
) -> None:
    edit = _analysis_campaign if analysis else None
    plan, run = _plan(_rendered("mn5_ablation.yaml", edit), tmp_path)

    assert plan.stages == ("data", "ablation")
    assert plan.ablation is not None
    study = plan.ablation.study()
    output_dir = run / "outputs/ablation_analysis"
    assert (
        study.required
        == ablation_study_paths(
            run, study.name, suite=False, analysis=analysis
        ).required
    )
    assert study.required[0].parent == output_dir
    assert ("condition_scorecard.csv" in {path.name for path in study.required}) is (
        analysis
    )
    assert study.workers_done == run / ".state/workers_complete.done"
    assert plan.terminal == study.manifest == output_dir / "ablation_manifest.json"
    assert plan.study_journal == study.journal


def test_ablation_suite_ends_at_the_suite_manifest(tmp_path: Path) -> None:
    plan, run = _plan(_ablation_suite, tmp_path)

    assert plan.ablation is not None
    names = [study.name for study in plan.ablation.studies]
    assert names == ["epiforecaster_ablation_smoke_v1", "epiforecaster_ablation_v2"]
    second = plan.ablation.study(names[1])
    assert second.manifest == (
        run / "outputs/ablation_analysis" / names[1] / "ablation_manifest.json"
    )
    assert second.journal == run / "optuna" / f"{names[1]}.journal"
    assert plan.terminal == run / "outputs/ablation_analysis/suite_manifest.json"
    with pytest.raises(ValueError, match="study name"):
        plan.ablation.study()


def test_crossval_fold_paths(tmp_path: Path) -> None:
    config = _rendered("mn5_crossval.yaml")(tmp_path)
    plan = plan_run(config, tmp_path / "run")
    run = tmp_path / "run"

    assert plan.stages == ("data", "crossval", "evaluation")
    assert plan.crossval is not None
    assert len(plan.crossval.fold_ids) == config["crossval"]["folds"]
    fold = plan.crossval.fold("003")
    assert fold.root == plan.crossval.output_dir / "fold-003"
    assert fold.training.checkpoint == (
        fold.root / "outputs/training/training/model/checkpoints/best_model.pt"
    )
    assert fold.evaluation.manifest == (
        fold.root / "outputs/evaluation/evaluation_manifest.json"
    )
    assert plan.terminal == plan.crossval.manifest
    assert plan.crossval.output_dir.parent == run / "outputs/crossval"


@pytest.mark.parametrize("promote", [True, False])
def test_preprocessing_promotion_flag_selects_the_terminal(
    tmp_path: Path, promote: bool
) -> None:
    def flag(config: dict, tmp_path: Path) -> None:
        if not promote:
            config["preprocessing"]["promote"] = False

    plan, run = _plan(_rendered("mn5_preprocess_real.yaml", flag), tmp_path)

    assert plan.stages == ("data", "preprocessing")
    assert plan.preprocessing is not None
    root = run / "outputs/preprocessing"
    expected = (
        root / "publication/receipt.json" if promote else root / ".preprocessed.done"
    )
    assert plan.terminal == expected


def test_shared_paths_match_the_dvc_workspace(tmp_path: Path) -> None:
    plan, run = _plan(_rendered("mn5.yaml"), tmp_path)

    assert plan.run.data_manifest == run / dvc_workspace.DATA_MANIFEST
    assert plan.dependency_contracts == {
        stage: run / ".state/dependencies" / f"{stage}.json" for stage in plan.stages
    }


@pytest.mark.parametrize("template", ["mn5_train_smoke.yaml", "mn5_crossval.yaml"])
def test_container_and_host_plans_share_one_layout(
    tmp_path: Path, template: str
) -> None:
    config = _rendered(template)(tmp_path)
    host = plan_run(config, tmp_path / "run")
    container = plan_run(config, Path("/workspace/run"))

    assert host.terminal.relative_to(
        tmp_path / "run"
    ) == container.terminal.relative_to(Path("/workspace/run"))


def test_render_writes_the_flag_defaults(tmp_path: Path) -> None:
    hpo = _rendered("mn5.yaml")(tmp_path)
    preprocess = _rendered("mn5_preprocess_real.yaml")(tmp_path)
    ablation = _rendered("mn5_ablation.yaml")(tmp_path)

    assert hpo["evaluation"]["enabled"] is True
    assert preprocess["preprocessing"]["promote"] is True
    assert "enabled" not in ablation.get("evaluation", {})
    assert hpo["evaluation"]["split"] == "test"
    assert hpo["evaluation"]["research_outputs"] is False
    assert hpo["provenance"]["training_evidence_retention"] == "run"


def test_only_train_may_disable_evaluation(tmp_path: Path) -> None:
    config = _template_config("mn5.yaml", tmp_path)
    config["evaluation"]["enabled"] = False

    with pytest.raises(ValueError, match="Only workflow.kind='train'"):
        run_config.derive_resources(config)


def test_workflow_target_is_rejected(tmp_path: Path) -> None:
    config = _template_config("mn5_train.yaml", tmp_path)
    config["workflow"]["target"] = "train"

    with pytest.raises(ValueError, match="workflow.target was removed"):
        run_config.derive_resources(config)


def test_no_template_sets_a_workflow_target() -> None:
    for path in sorted((REPO_ROOT / "workflow/config").rglob("*.yaml")):
        workflow = run_config.load_template(path).get("workflow", {})
        assert "target" not in workflow, path
