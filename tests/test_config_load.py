"""Tests for OmegaConf-based config loading with overrides."""

from operator import attrgetter
from pathlib import Path

import pytest
import yaml
from omegaconf import errors

from models.configs import EpiForecasterConfig

BASE_LOCAL_CONFIG = "configs/train_epifor_smoke.yaml"
REPOSITORY_CONFIGS = sorted(
    path
    for path in Path("configs").rglob("*.yaml")
    if {"model", "training"} <= set(yaml.safe_load(path.read_text()) or {})
)


OVERRIDE_CASES = [
    {"training.learning_rate": 0.0005, "data.mobility_min_flow_raw": 2.5},
    {
        "model.type.cases": True,
        "model.type.regions": False,
        "model.type.biomarkers": True,
    },
    {"training.plot_forecasts": False, "data.use_valid_targets": True},
    {
        "model.type.cases": True,
        "model.type.regions": True,
        "model.type.biomarkers": True,
        "model.type.mobility": True,
    },
    {"model.gnn_depth": 3},
    {
        "training.learning_rate": 0.0001,
        "training.batch_size": 64,
        "training.epochs": 50,
        "training.early_stopping_patience": 15,
    },
    {
        "training.node_split_strategy": "random",
        "training.node_split_population_bins": 4,
    },
    {
        "training.node_split_strategy": "crossval",
        "training.crossval_enabled": True,
        "training.crossval_num_folds": 4,
        "training.crossval_fold_index": 2,
        "training.split_seed": 7,
        "training.node_split_biomarker_bins": 2,
    },
]


@pytest.mark.epiforecaster
@pytest.mark.parametrize(
    "expected",
    OVERRIDE_CASES,
    ids=[
        "simple",
        "nested-model-type",
        "booleans",
        "all-model-types",
        "gnn-depth",
        "training-section",
        "node-split",
        "crossval-node-split",
    ],
)
def test_load_config_overrides(expected):
    """Dotted overrides should update their typed config fields."""
    overrides = [
        f"{path}={str(value).lower() if isinstance(value, bool) else value}"
        for path, value in expected.items()
    ]
    cfg = EpiForecasterConfig.load(BASE_LOCAL_CONFIG, overrides=overrides)

    for path, value in expected.items():
        assert attrgetter(path)(cfg) == value


@pytest.mark.epiforecaster
def test_load_config_without_overrides():
    """Test that config loads correctly without overrides."""
    cfg = EpiForecasterConfig.load(BASE_LOCAL_CONFIG)

    assert cfg.training.learning_rate == 0.0001
    assert cfg.output.write_granular_eval is False
    assert cfg.output.granular_eval_format == "parquet"
    assert (
        cfg.output.resolve_granular_eval_filename(split="test")
        == "test_granular.parquet"
    )
    assert cfg.training.node_split_strategy == "stratified"
    assert cfg.training.node_split_population_bins == 5
    assert cfg.training.max_batches == 10
    assert cfg.training.num_workers == 1
    assert cfg.training.val_workers == 1
    assert cfg.training.test_workers == 1
    assert cfg.training.loss.joint.observation_loss == "wis"
    assert cfg.training.loss.joint.distribution_family == "normal"
    assert cfg.model.observation_heads.censored_location is True


@pytest.mark.epiforecaster
def test_production_training_config_defaults_to_censored_wis() -> None:
    cfg = EpiForecasterConfig.load("configs/production_only/train_epifor_mn5_full.yaml")

    assert cfg.data.dataset_path == "data/processed/real_with_id_v2.zarr.zip"
    assert cfg.training.loss.joint.observation_loss == "wis"
    assert cfg.training.loss.joint.distribution_family == "normal"
    assert cfg.model.observation_heads.censored_location is True


@pytest.mark.epiforecaster
def test_synthetic_pretraining_config_defaults_to_normal_nll() -> None:
    cfg = EpiForecasterConfig.load(
        "configs/production_only/train_epifor_mn5_synth_pretrain_reactive_n400.yaml"
    )

    assert cfg.training.loss.joint.observation_loss == "nll"
    assert cfg.training.loss.joint.distribution_family == "normal"
    assert cfg.model.observation_heads.censored_location is False


@pytest.mark.epiforecaster
def test_load_config_rejects_unknown_keys(tmp_path):
    """Unknown keys in an override or in the YAML file are errors."""
    with pytest.raises(errors.ConfigKeyError):
        EpiForecasterConfig.load(
            BASE_LOCAL_CONFIG,
            overrides=["training.unknown_field=123"],
        )
    raw = yaml.safe_load(Path(BASE_LOCAL_CONFIG).read_text())
    raw["model"]["params"]["unknown_field"] = 1
    path = tmp_path / "unknown.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(errors.ConfigKeyError):
        EpiForecasterConfig.load(path)


@pytest.mark.epiforecaster
def test_load_config_names_an_unknown_top_level_key(tmp_path):
    """An unknown top-level YAML key is an error that names the key."""
    raw = yaml.safe_load(Path(BASE_LOCAL_CONFIG).read_text())
    raw["not_a_config_block"] = {"value": 1}
    path = tmp_path / "unknown_top_level.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(errors.ConfigKeyError, match="not_a_config_block"):
        EpiForecasterConfig.load(path)


@pytest.mark.epiforecaster
def test_load_config_promotes_model_params_overrides():
    """A ``model.params.*`` override sets the promoted model field."""
    cfg = EpiForecasterConfig.load(
        BASE_LOCAL_CONFIG,
        overrides=["model.params.gnn_depth=5", "model.head_dropout=0.3"],
    )

    assert cfg.model.gnn_depth == 5
    assert cfg.model.head_dropout == 0.3


@pytest.mark.epiforecaster
@pytest.mark.parametrize("config_path", REPOSITORY_CONFIGS, ids=str)
def test_repository_config_round_trips_through_to_dict(config_path):
    """Every EpiForecaster YAML in ``configs/`` survives to_dict -> from_dict."""
    cfg = EpiForecasterConfig.load(config_path)

    rebuilt = EpiForecasterConfig.from_dict(cfg.to_dict())

    assert rebuilt == cfg
    assert rebuilt.to_dict() == cfg.to_dict()


@pytest.mark.epiforecaster
def test_load_config_rejects_invalid_node_split_strategy():
    """Test that invalid node split strategy is rejected."""
    with pytest.raises(ValueError, match="Invalid node_split_strategy"):
        EpiForecasterConfig.load(
            BASE_LOCAL_CONFIG,
            overrides=["training.node_split_strategy=not_a_strategy"],
        )


@pytest.mark.epiforecaster
def test_backward_compatibility_from_file():
    """Test that from_file() method still works."""
    cfg = EpiForecasterConfig.from_file(BASE_LOCAL_CONFIG)

    assert cfg.training.learning_rate == 0.0001


@pytest.mark.epiforecaster
def test_from_dict_reconstructs_config():
    """Test that from_dict() correctly reconstructs a config from to_dict()."""
    # Load a config and convert to dict (as would be saved in checkpoint)
    original = EpiForecasterConfig.load(BASE_LOCAL_CONFIG)
    config_dict = original.to_dict()

    # Reconstruct from dict (as would be loaded from checkpoint)
    reconstructed = EpiForecasterConfig.from_dict(config_dict)

    # Verify all top-level fields match
    assert reconstructed.model.type == original.model.type
    assert reconstructed.model.gnn_depth == original.model.gnn_depth
    assert reconstructed.data.dataset_path == original.data.dataset_path
    assert reconstructed.training.learning_rate == original.training.learning_rate
    assert reconstructed.training.batch_size == original.training.batch_size
    assert reconstructed.output.log_dir == original.output.log_dir
    assert (
        reconstructed.output.write_granular_eval == original.output.write_granular_eval
    )
