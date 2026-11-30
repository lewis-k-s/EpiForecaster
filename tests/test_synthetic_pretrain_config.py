from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from models.configs import EpiForecasterConfig
from scripts.workflow.run_config import load_template, validate_workflow_contract


N400_RAW_POINTER = (
    "data/files/epiforecaster_sirhd_v1_zarr_5a2262d_reactive_n400.zarr.zip.dvc"
)
N400_PROCESSED_PATH = (
    "data/processed/synthetic_sirhd_v1_5a2262d_reactive_n400_holt_damped.zarr.zip"
)
N400_TRAIN_CONFIG = (
    "configs/production_only/train_epifor_mn5_synth_pretrain_reactive_n400.yaml"
)
N400_WORKFLOW = "workflow/config/mn5_synth_pretrain_reactive_n400.yaml"


def test_synthetic_pretraining_keeps_fractional_mobility_edges() -> None:
    config = EpiForecasterConfig.load(Path(N400_TRAIN_CONFIG))

    assert config.data.mobility_min_flow_raw == 0.0
    assert config.model.max_neighbors == 20
    assert config.data.dataset_path == N400_PROCESSED_PATH
    assert config.model.observation_heads.relevant_source_mapping() == {
        "hosp": "hospitalization_flow",
        "ww": "I",
        "cases": "I",
        "deaths": "death_flow",
    }


def test_synthetic_pretrain_production_emits_evaluation_diagnostics() -> None:
    config = yaml.safe_load(Path(N400_WORKFLOW).read_text())
    training = EpiForecasterConfig.load(Path(N400_TRAIN_CONFIG))

    # Render writes evaluation.enabled: true unless the template sets false.
    assert config["evaluation"].get("enabled", True) is True
    assert config["evaluation"]["granular"] is True
    assert training.training.pathway_gradient_frequency == 500


def test_synthetic_pretrain_control_matches_real_training_contract() -> None:
    control = yaml.safe_load(
        Path("workflow/config/mn5_synth_pretrain_control.yaml").read_text()
    )
    canonical = yaml.safe_load(Path("workflow/config/mn5_train.yaml").read_text())

    assert control["evaluation"].get("enabled", True) is True
    assert control["training"]["base_config"] == canonical["training"]["base_config"]
    assert control["training"]["max_batches"] is None
    assert control["training"]["overrides"] == canonical["training"]["overrides"]
    assert control["dvc"] == canonical["dvc"]
    # The canonical template trains only; the control also evaluates.
    assert canonical["evaluation"].pop("enabled") is False
    assert control["evaluation"] == canonical["evaluation"]
    assert control["resources"] == canonical["resources"]


def test_reactive_finetune_matches_from_scratch_control() -> None:
    control = yaml.safe_load(
        Path("workflow/config/mn5_synth_pretrain_control.yaml").read_text()
    )
    fine_tune = yaml.safe_load(
        Path("workflow/config/mn5_synth_pretrain_finetune.template.yaml").read_text()
    )

    assert fine_tune["workflow"] == control["workflow"]
    assert fine_tune["dvc"] == control["dvc"]
    assert fine_tune["evaluation"] == control["evaluation"]
    assert fine_tune["resources"] == control["resources"]
    for field in ("base_config", "model_id", "max_batches", "overrides"):
        assert fine_tune["training"][field] == control["training"][field]
    assert fine_tune["training"]["require_init_checkpoint"] is True
    assert fine_tune["training"]["init_checkpoint"] is None

    with pytest.raises(
        ValueError,
        match="training.init_checkpoint is required",
    ):
        validate_workflow_contract(fine_tune)

    rendered = deepcopy(fine_tune)
    rendered["training"]["init_checkpoint"] = (
        "/gpfs/projects/bsc08/shared_projects/MePreCiSa/EpiForecaster/"
        "EpiForecaster-DVC/runs/pretrain/outputs/training/pretrain/model/"
        "checkpoints/best_model.pt"
    )
    assert validate_workflow_contract(rendered) == "train"


def test_reactive_finetune_smoke_matches_from_scratch_smoke() -> None:
    control = yaml.safe_load(
        Path("workflow/config/mn5_synth_pretrain_control_smoke.yaml").read_text()
    )
    fine_tune = yaml.safe_load(
        Path(
            "workflow/config/mn5_synth_pretrain_finetune_smoke.template.yaml"
        ).read_text()
    )

    assert validate_workflow_contract(control) == "train"
    assert fine_tune["workflow"] == control["workflow"]
    assert fine_tune["dvc"] == control["dvc"]
    assert fine_tune["evaluation"] == control["evaluation"]
    assert fine_tune["resources"] == control["resources"]
    for field in ("base_config", "model_id", "max_batches", "overrides"):
        assert fine_tune["training"][field] == control["training"][field]
    assert fine_tune["training"]["require_init_checkpoint"] is True
    assert fine_tune["training"]["init_checkpoint"] is None

    with pytest.raises(
        ValueError,
        match="training.init_checkpoint is required",
    ):
        validate_workflow_contract(fine_tune)


def test_n400_pretraining_consumes_the_n400_corpus() -> None:
    workflow = load_template(Path(N400_WORKFLOW))
    training = EpiForecasterConfig.load(
        Path(workflow["training"]["base_config"]),
        overrides=workflow["training"]["overrides"],
    )

    assert validate_workflow_contract(workflow) == "train"
    assert f"{N400_PROCESSED_PATH}.dvc" in workflow["dvc"]["targets"]
    assert workflow["dvc"]["provenance_targets"] == [N400_RAW_POINTER]
    assert training.data.dataset_path == N400_PROCESSED_PATH
    assert training.data.mobility_min_flow_raw == 0.0
    assert training.training.loss.joint.latent.total_weight > 0.0
    (phase,) = training.training.curriculum.schedule
    assert phase.end_epoch == training.training.epochs


def test_n400_raw_pointer_pins_the_published_corpus() -> None:
    pointer = yaml.safe_load(Path(N400_RAW_POINTER).read_text())

    (dependency,) = pointer["deps"]
    assert dependency["repo"]["url"] == "../EpiSim.jl"
    assert dependency["repo"]["rev_lock"] == "2d05b2d1fdae9c42825fbb196694cb9a7de2267a"
    (output,) = pointer["outs"]
    assert output["md5"] == "afda29837a0e7c77b48e86a5429f6812"
    assert output["size"] == 239065027536
    assert not Path(N400_RAW_POINTER.removesuffix(".dvc")).exists()
