import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from evaluation.selection_scores import (
    compute_mean_target_crps,
    compute_mean_target_mae,
    compute_mean_target_nll,
    compute_validation_selection_score,
)
from training.checkpoints import check_checkpoint_contract
from training.epiforecaster_trainer import EpiForecasterTrainer
from training.progress import early_stopping_patience, normalize_training_history
from training.run_artifacts import (
    write_latent_gradient_probe,
    write_latent_scale_receipt,
    write_mobility_diagnostics,
)
from training.run_setup import fit_latent_scales
from tests.dataset_test_helpers import (
    make_epi_config,
    make_tiny_epi_dataset,
    write_zarr_dataset,
)
from models.configs import (
    EpiForecasterConfig,
    ModelConfig,
    DataConfig,
    TrainingParams,
    OutputConfig,
    ModelVariant,
    SIRPhysicsConfig,
    ObservationHeadConfig,
    LossConfig,
    CurriculumConfig,
)
from data.latent_supervision import LATENT_SCALE_TASKS, LatentScaleState


def _latent_scale_state() -> LatentScaleState:
    return LatentScaleState(
        schema_version=1,
        scales={name: np.float32(0.5) for name in LATENT_SCALE_TASKS},
        std={name: 0.5 for name in LATENT_SCALE_TASKS},
        count={name: 10 for name in LATENT_SCALE_TASKS},
        zero_count={name: 0 for name in LATENT_SCALE_TASKS},
        floors={name: 1.0e-8 for name in LATENT_SCALE_TASKS},
        run_ids=("synthetic-a",),
        target_node_hash="nodes",
        supervised_date_hash="dates",
        membership_hash="membership",
    )


def _mock_canonical_region_coordinate(
    mock_dataset_class: MagicMock,
    *,
    total_regions: int = 10,
) -> None:
    aligned_dataset = MagicMock()
    region_coordinate = MagicMock()
    region_coordinate.size = total_regions
    region_coordinate.values = np.asarray(
        [f"{index:03d}" for index in range(total_regions)],
        dtype=object,
    )
    aligned_dataset.__getitem__.side_effect = (
        lambda key: region_coordinate if key == "region_id" else MagicMock()
    )
    aligned_dataset.__contains__.return_value = False
    aligned_dataset.data_vars = {}
    mock_dataset_class.load_canonical_dataset.return_value = aligned_dataset


def test_mobility_diagnostics_written_for_all_splits(tmp_path) -> None:
    write_mobility_diagnostics(
        tmp_path,
        {
            name: SimpleNamespace(
                mobility_diagnostics={"run_id": name, "positive_edge_count": count}
            )
            for name, count in (("train", 3), ("validation", 2), ("test", 1))
        },
    )

    payload = json.loads(
        (tmp_path / "mobility_initialization_diagnostics.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["train"][0]["positive_edge_count"] == 3
    assert payload["validation"][0]["positive_edge_count"] == 2
    assert payload["test"][0]["positive_edge_count"] == 1


def test_latent_scale_receipt_refuses_identity_change(tmp_path) -> None:
    state = _latent_scale_state()
    config = {
        "data": {"dataset_path": str(tmp_path / "dataset.zarr")},
        "training": {"split_seed": 42},
    }

    write_latent_scale_receipt(tmp_path, state, config=config)

    receipt = tmp_path / "latent_scale_receipt.json"
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload["state_hash"] == state.state_hash
    assert len(payload["receipt_hash"]) == 64
    write_latent_scale_receipt(tmp_path, state, config=config)
    payload["scales"]["i"] = 1.0
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        write_latent_scale_receipt(tmp_path, state, config=config)


def test_checkpoint_latent_scale_state_must_match_current_fit() -> None:
    state = _latent_scale_state()
    config = SimpleNamespace(training=TrainingParams())
    checkpoint = {
        "config": {"training": {"residual_schedule": None}},
        "latent_scale_state": state.to_dict(),
        "latent_scale_state_hash": state.state_hash,
    }

    check_checkpoint_contract(checkpoint, config, state, resume=False)

    checkpoint["latent_scale_state_hash"] = "wrong"
    with pytest.raises(ValueError, match="does not match"):
        check_checkpoint_contract(checkpoint, config, state, resume=False)


def test_latent_gradient_probe_records_sorted_parameter_identity(
    tmp_path,
) -> None:
    write_latent_gradient_probe(tmp_path, ["rate.z", "initial_states.a"])

    payload = json.loads(
        (tmp_path / "latent_gradient_probe.json").read_text(encoding="utf-8")
    )
    assert payload["parameter_names"] == ["initial_states.a", "rate.z"]
    assert len(payload["parameter_name_hash"]) == 64
    with pytest.raises(ValueError, match="does not match the current model"):
        write_latent_gradient_probe(tmp_path, ["rate.z"])


def test_compute_mean_target_mae_averages_finite_available_targets() -> None:
    metrics = {
        "mae_ww_log1p_per_100k": 1.0,
        "mae_hosp_log1p_per_100k": 2.0,
        "mae_cases_log1p_per_100k": float("nan"),
        "mae_deaths_log1p_per_100k": None,
        "rmse_ww_log1p_per_100k": 100.0,
    }

    assert compute_mean_target_mae(metrics) == pytest.approx(1.5)


def test_compute_mean_target_mae_returns_inf_when_no_finite_targets() -> None:
    metrics = {
        "mae_ww_log1p_per_100k": float("nan"),
        "mae_hosp_log1p_per_100k": float("inf"),
    }

    assert compute_mean_target_mae(metrics) == float("inf")


def test_compute_mean_target_crps_averages_finite_available_targets() -> None:
    metrics = {
        "crps_ww_log1p_per_100k": 0.5,
        "crps_hosp_log1p_per_100k": 1.5,
        "crps_cases_log1p_per_100k": float("nan"),
        "crps_deaths_log1p_per_100k": None,
        "mae_hosp_log1p_per_100k": 100.0,
    }

    assert compute_mean_target_crps(metrics) == pytest.approx(1.0)


def test_compute_mean_target_nll_averages_finite_available_targets() -> None:
    metrics = {
        "nll_ww_log1p_per_100k": -0.5,
        "nll_hosp_log1p_per_100k": 1.5,
        "nll_cases_log1p_per_100k": float("nan"),
        "nll_deaths_log1p_per_100k": None,
    }

    assert compute_mean_target_nll(metrics) == pytest.approx(0.5)


def test_compute_validation_selection_score_prefers_crps_for_distributional_loss() -> (
    None
):
    metrics = {
        "mae_ww_log1p_per_100k": 10.0,
        "mae_hosp_log1p_per_100k": 12.0,
        "crps_ww_log1p_per_100k": 0.5,
        "crps_hosp_log1p_per_100k": 1.5,
    }

    score, metric_name = compute_validation_selection_score(
        metrics,
        observation_loss="nll",
    )

    assert score == pytest.approx(1.0)
    assert metric_name == "mean_target_crps"


def test_compute_validation_selection_score_keeps_mae_for_point_loss() -> None:
    metrics = {
        "mae_ww_log1p_per_100k": 10.0,
        "mae_hosp_log1p_per_100k": 12.0,
        "crps_ww_log1p_per_100k": 0.5,
        "crps_hosp_log1p_per_100k": 1.5,
    }

    score, metric_name = compute_validation_selection_score(
        metrics,
        observation_loss="mse",
    )

    assert score == pytest.approx(11.0)
    assert metric_name == "mean_target_mae"


def test_compute_validation_selection_score_uses_nll_when_crps_unavailable() -> None:
    metrics = {
        "mae_ww_log1p_per_100k": 10.0,
        "nll_ww_log1p_per_100k": -0.5,
        "nll_hosp_log1p_per_100k": 1.5,
        "crps_ww_log1p_per_100k": float("nan"),
    }

    score, metric_name = compute_validation_selection_score(
        metrics,
        observation_loss="nll",
    )

    assert score == pytest.approx(0.5)
    assert metric_name == "mean_target_nll"


def test_normalize_training_history_migrates_legacy_selection_series() -> None:
    history = normalize_training_history(
        {
            "train_loss": [1.0],
            "val_mae": [0.4],
        },
        default_selection_metric="mean_target_mae",
    )

    assert "val_mae" not in history
    assert history["val_selection_score"] == [0.4]
    assert history["val_selection_metric"] == ["mean_target_mae"]


def _tiny_training_config(tmp_path: Path) -> EpiForecasterConfig:
    dataset_path = tmp_path / "tiny.zarr"
    write_zarr_dataset(make_tiny_epi_dataset(periods=16, num_nodes=8), dataset_path)
    config = make_epi_config(dataset_path)
    config.training = TrainingParams(
        epochs=2,
        batch_size=8,
        device="cpu",
        enable_mixed_precision=False,
        num_workers=0,
        val_workers=0,
        test_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        plot_forecasts=False,
        early_stopping_patience=None,
        run_final_evaluation=False,
        selection_metric="mean_target_mae",
    )
    config.output = OutputConfig(
        log_dir=str(tmp_path / "training"),
        experiment_name="selection",
        wandb_mode="disabled",
    )
    return config


def test_run_reports_selection_score_to_optuna(tmp_path) -> None:
    reports: list[tuple[float, int]] = []

    class _Trial:
        def report(self, value: float, step: int) -> None:
            reports.append((value, step))

        def should_prune(self) -> bool:
            return False

    trainer = EpiForecasterTrainer(
        _tiny_training_config(tmp_path),
        trial=_Trial(),
        pruning_start_epoch=0,
        model_id="model",
    )
    results = trainer.run()

    history = trainer.progress.history
    assert [score for score, _ in reports] == history["val_selection_score"]
    assert [epoch for _, epoch in reports] == [0, 1]
    assert history["val_selection_metric"] == ["mean_target_mae"] * 2
    assert results["best_val_selection_score"] == min(history["val_selection_score"])
    assert results["best_val_loss"] == results["best_val_selection_score"]
    # Workflow-managed training defers the final evaluation.
    run_dir = tmp_path / "training/selection/model"
    assert (run_dir / "checkpoints/best_model.pt").is_file()
    assert not (run_dir / "test_summary.json").exists()


def test_persistent_nonfinite_loss_halts_training(tmp_path, monkeypatch) -> None:
    from evaluation.losses import JointInferenceLoss

    original = JointInferenceLoss.forward

    def nonfinite(self, *args, **kwargs):
        return original(self, *args, **kwargs) * float("nan")

    monkeypatch.setattr(JointInferenceLoss, "forward", nonfinite)
    config = _tiny_training_config(tmp_path)
    config.training.nan_loss_patience = 2
    config.training.progress_log_frequency = 1
    trainer = EpiForecasterTrainer(config, model_id="model")

    trainer.run()

    run_dir = tmp_path / "training/selection/model"
    manifest = json.loads((run_dir / "training_dynamics_manifest.json").read_text())
    assert manifest["status"] == "nonfinite_halt"
    rows = [
        json.loads(line)
        for line in (run_dir / "training_dynamics.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in rows] == [0, 1]
    assert trainer.progress.history["val_loss"] == []
    assert not (run_dir / "checkpoints/final_model.pt").exists()


def test_run_raises_trial_pruned_and_finalizes_dynamics(tmp_path) -> None:
    optuna = pytest.importorskip("optuna")

    class _Trial:
        def report(self, value: float, step: int) -> None:
            pass

        def should_prune(self) -> bool:
            return True

    trainer = EpiForecasterTrainer(
        _tiny_training_config(tmp_path),
        trial=_Trial(),
        pruning_start_epoch=0,
        model_id="model",
    )
    with pytest.raises(optuna.TrialPruned):
        trainer.run()
    manifest = json.loads(
        (
            tmp_path / "training/selection/model/training_dynamics_manifest.json"
        ).read_text()
    )
    assert manifest["status"] == "pruned"
    assert trainer.train_loader is None


class TestEpiForecasterTrainer:
    @pytest.fixture
    def minimal_config(self, tmp_path):
        return EpiForecasterConfig(
            model=ModelConfig(
                type=ModelVariant(cases=True),
                mobility_embedding_dim=8,
                region_embedding_dim=8,
                input_window_length=14,
                forecast_horizon=7,
                max_neighbors=5,
                sir_physics=SIRPhysicsConfig(),
                observation_heads=ObservationHeadConfig(),
            ),
            data=DataConfig(
                dataset_path="dummy_dataset.zarr",
                run_id="real",
                run_id_chunk_size=1,
            ),
            training=TrainingParams(
                epochs=1,
                selection_metric="auto",
                retain_best_crps_checkpoint=False,
                selection_required_heads=["ww", "hosp", "cases", "deaths"],
                batch_size=4,
                loss=LossConfig(name="joint_inference"),
                curriculum=CurriculumConfig(enabled=False),
                enable_mixed_precision=False,
            ),
            output=OutputConfig(log_dir=str(tmp_path), experiment_name="test_exp"),
        )

    def test_early_stopping_disabled_during_synth_only_curriculum(self):
        assert early_stopping_patience(5, synth_ratio=1.0, has_real_data=True) is None

    def test_early_stopping_enabled_once_curriculum_mixes_real_data(self):
        assert early_stopping_patience(5, synth_ratio=0.8, has_real_data=True) == 5
        assert early_stopping_patience(5, synth_ratio=1.0, has_real_data=False) == 5
        assert early_stopping_patience(5, synth_ratio=None, has_real_data=True) == 5
        assert (
            early_stopping_patience(None, synth_ratio=None, has_real_data=True) is None
        )

    @patch("data.dataset_factory.EpiDataset")
    @patch("training.epiforecaster_trainer.build_model")
    @patch("training.epiforecaster_trainer.wandb")
    @patch("training.dataloader_factory.DataLoader")
    def test_standard_split_reuses_sparse_topology_and_releases(
        self,
        mock_dataloader,
        mock_wandb,
        mock_model_cls,
        mock_dataset_cls,
        minimal_config,
    ):
        """Val/test should reuse train full sparse topology and release references."""
        mock_model_instance = MagicMock()
        param = torch.nn.Parameter(torch.randn(1))
        mock_model_instance.parameters.return_value = [param]
        mock_model_instance.named_parameters.return_value = [("backbone.mock", param)]
        mock_model_instance.to.side_effect = lambda *args, **kwargs: mock_model_instance
        mock_model_instance.dtype = torch.float32
        mock_model_cls.return_value = mock_model_instance

        shared_mobility = object()
        shared_mobility_mask = object()
        shared_sparse_topology = object()

        train_ds = MagicMock()
        train_ds.cases_output_dim = minimal_config.model.cases_dim
        train_ds.biomarkers_output_dim = minimal_config.model.biomarkers_dim
        train_ds.temporal_covariates_dim = 0
        train_ds.target_nodes = [0, 1]
        train_ds.__len__.return_value = 16
        train_ds.preloaded_mobility = shared_mobility
        train_ds.mobility_mask = shared_mobility_mask
        train_ds.shared_sparse_topology = shared_sparse_topology
        train_ds.biomarker_preprocessor = object()
        train_ds.mobility_preprocessor = object()
        train_ds.region_embeddings = None

        val_ds = MagicMock()
        val_ds.target_nodes = [2]
        val_ds.__len__.return_value = 8
        val_ds.cases_output_dim = 1
        val_ds.biomarkers_output_dim = 1

        test_ds = MagicMock()
        test_ds.target_nodes = [3]
        test_ds.__len__.return_value = 8
        test_ds.cases_output_dim = 1
        test_ds.biomarkers_output_dim = 1

        mock_dataset_cls.side_effect = [train_ds, val_ds, test_ds]

        with patch(
            "data.dataset_factory.split_nodes_by_ratio",
            return_value=([0, 1], [2], [3]),
        ):
            _ = EpiForecasterTrainer(minimal_config)

        val_call = mock_dataset_cls.call_args_list[1]
        test_call = mock_dataset_cls.call_args_list[2]
        assert val_call.kwargs["shared_sparse_topology"] is shared_sparse_topology
        assert test_call.kwargs["shared_sparse_topology"] is shared_sparse_topology
        assert val_call.kwargs["preloaded_mobility"] is shared_mobility
        assert test_call.kwargs["preloaded_mobility"] is shared_mobility
        train_ds.release_shared_sparse_topology.assert_called_once()
        val_ds.release_shared_sparse_topology.assert_called_once()
        test_ds.release_shared_sparse_topology.assert_called_once()

    @patch("data.dataset_factory.EpiDataset")
    @patch("training.epiforecaster_trainer.build_model")
    @patch("training.epiforecaster_trainer.wandb")
    @patch("training.dataloader_factory.DataLoader")
    def test_gradnorm_compiles_adaptive_backward_step(
        self, mock_dataloader, mock_wandb, mock_model_cls, mock_dataset, minimal_config
    ):
        mock_model_instance = MagicMock()
        param = torch.nn.Parameter(torch.randn(1))
        mock_model_instance.parameters.return_value = [param]
        mock_model_instance.named_parameters.return_value = [("backbone.mock", param)]
        mock_model_instance.to.side_effect = lambda *args, **kwargs: mock_model_instance
        mock_model_instance.dtype = torch.float32
        mock_model_cls.return_value = mock_model_instance

        mock_dataset_instance = MagicMock()
        mock_dataset_instance.cases_output_dim = minimal_config.model.cases_dim
        mock_dataset_instance.biomarkers_output_dim = (
            minimal_config.model.biomarkers_dim
        )
        mock_dataset_instance.temporal_covariates_dim = 0
        mock_dataset_instance.__len__.return_value = 16
        mock_dataset_instance.target_nodes = [0, 1]
        mock_dataset.return_value = mock_dataset_instance
        _mock_canonical_region_coordinate(mock_dataset)

        minimal_config.training.compile_backward = True
        minimal_config.training.loss.joint.observation_loss = "crps"
        minimal_config.training.loss.joint.adaptive_scheme = "gradnorm"
        trainer = EpiForecasterTrainer(minimal_config)
        assert trainer._compiled_training_step is not None
        assert trainer.gradnorm is not None

    @patch("data.dataset_factory.EpiDataset")
    @patch("training.epiforecaster_trainer.build_model")
    @patch("training.epiforecaster_trainer.wandb")
    @patch("training.dataloader_factory.DataLoader")
    def test_checkpoint_includes_gradnorm_state(
        self,
        mock_dataloader,
        mock_wandb,
        mock_model_cls,
        mock_dataset,
        minimal_config,
        tmp_path,
    ):
        mock_model_instance = MagicMock()
        param = torch.nn.Parameter(torch.randn(1))
        mock_model_instance.parameters.return_value = [param]
        mock_model_instance.named_parameters.return_value = [("backbone.mock", param)]
        mock_model_instance.to.side_effect = lambda *args, **kwargs: mock_model_instance
        mock_model_instance.state_dict.return_value = {"backbone.mock": param.detach()}
        mock_model_instance.dtype = torch.float32
        mock_model_cls.return_value = mock_model_instance

        mock_dataset_instance = MagicMock()
        mock_dataset_instance.cases_output_dim = minimal_config.model.cases_dim
        mock_dataset_instance.biomarkers_output_dim = (
            minimal_config.model.biomarkers_dim
        )
        mock_dataset_instance.temporal_covariates_dim = 0
        mock_dataset_instance.__len__.return_value = 16
        mock_dataset_instance.target_nodes = [0, 1]
        mock_dataset.return_value = mock_dataset_instance
        _mock_canonical_region_coordinate(mock_dataset)

        minimal_config.output.log_dir = str(tmp_path)
        minimal_config.output.experiment_name = "gradnorm_ckpt"
        minimal_config.training.loss.joint.observation_loss = "crps"
        minimal_config.training.loss.joint.adaptive_scheme = "gradnorm"
        trainer = EpiForecasterTrainer(minimal_config)
        trainer._save_checkpoint(epoch=0, val_loss=1.0, kind="epoch")

        ckpt_files = list(trainer.checkpoints.directory.glob("checkpoint_epoch_*.pt"))
        assert ckpt_files
        checkpoint = torch.load(ckpt_files[0], map_location="cpu", weights_only=False)
        assert "gradnorm_controller_state_dict" in checkpoint
        assert "gradnorm_optimizer_state_dict" in checkpoint
        assert checkpoint["val_selection_metric"] == "mean_target_mae"


def test_explicit_selection_resume_rejects_policy_or_distribution_changes():
    import copy
    from dataclasses import asdict

    config = SimpleNamespace(
        training=TrainingParams(selection_metric="mean_target_wis")
    )
    checkpoint = {
        "config": {"training": asdict(config.training)},
        "latent_scale_state": None,
        "latent_scale_state_hash": None,
    }
    check_checkpoint_contract(checkpoint, config, None, resume=True)
    for field, value in [
        ("selection_metric", "mean_target_crps"),
        ("selection_required_heads", ["cases"]),
    ]:
        changed = copy.deepcopy(checkpoint)
        changed["config"]["training"][field] = value
        with pytest.raises(ValueError, match="selection contract"):
            check_checkpoint_contract(changed, config, None, resume=True)
        # The load for final evaluation does not continue the selection.
        check_checkpoint_contract(changed, config, None, resume=False)
    changed = copy.deepcopy(checkpoint)
    changed["config"]["training"]["loss"]["joint"]["distribution_family"] = "student_t"
    with pytest.raises(ValueError, match="observation contract"):
        check_checkpoint_contract(changed, config, None, resume=True)


def _latent_config(scaling: str, *, require_complete_targets: bool = True):
    return SimpleNamespace(
        total_weight=0.01,
        scaling=scaling,
        require_complete_targets=require_complete_targets,
        scale_floors={name: 1.0e-6 for name in LATENT_SCALE_TASKS},
    )


def test_latent_scale_fit_is_skipped_when_scaling_is_none() -> None:
    splits = (object(), object(), None)
    with (
        patch("training.run_setup.validate_complete_latent_targets") as validate,
        patch("training.run_setup.fit_latent_scale_state") as fit,
    ):
        assert (
            fit_latent_scales(_latent_config("none"), splits, dataset_identity="d")
            is None
        )

    # Completeness is still enforced on every present split; the fit is not run.
    assert [call.args[0] for call in validate.call_args_list] == list(splits[:2])
    fit.assert_not_called()


@pytest.mark.parametrize("scaling", ["std", "asinh"])
def test_latent_scale_fit_runs_for_scaled_losses(scaling: str) -> None:
    splits = (object(), object(), None)
    state = _latent_scale_state()
    with (
        patch("training.run_setup.validate_complete_latent_targets") as validate,
        patch("training.run_setup.fit_latent_scale_state", return_value=state) as fit,
    ):
        assert (
            fit_latent_scales(
                _latent_config(scaling, require_complete_targets=False),
                splits,
                dataset_identity="data.zarr",
            )
            is state
        )

    validate.assert_not_called()
    assert fit.call_args.args[0] is splits[0]
    assert fit.call_args.kwargs["dataset_identity"] == "data.zarr"


def test_latent_scale_fit_is_skipped_without_latent_weight() -> None:
    config = _latent_config("std")
    config.total_weight = 0.0
    assert (
        fit_latent_scales(config, (object(), None, None), dataset_identity="d") is None
    )
