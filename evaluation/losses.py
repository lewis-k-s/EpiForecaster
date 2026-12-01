from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn

from evaluation.distribution_scores import (
    censored_normal_crps,
    censored_normal_nll,
    distribution_wis,
    standard_wis_half_widths,
    student_t_crps,
)

from models.configs import (
    DataConfig,
    JointLossConfig,
    LossConfig,
    ObservationHeadConfig,
)
from utils.device import sync_to_device
from utils.targets import TARGET_NAMES, TARGETS, TARGETS_BY_NAME
from utils.training_utils import drop_nowcast

if TYPE_CHECKING:
    from data.epi_batch import EpiBatch

_LOSS_VALUE_CLAMP = 1.0e6
_RMSE_EPS = 1.0e-8
_LOG_TWO_PI = math.log(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def get_loss_from_config(
    loss_config: LossConfig | None,
    *,
    observation_heads_config: ObservationHeadConfig,
    latent_scales: dict[str, float] | None = None,
    data_config: DataConfig | None = None,
    input_window_length: int | None = None,
    forecast_horizon: int | None = None,
) -> JointInferenceLoss:
    """Build the only supported EpiForecaster loss: JointInferenceLoss.

    Predictive-scale parameterization belongs to the model observation heads, so
    their scale floor is also the canonical floor used for scoring.
    """
    if loss_config is None:
        joint_cfg = JointLossConfig()
    else:
        name_lower = (loss_config.name or "").lower()
        if name_lower != "joint_inference":
            raise ValueError(
                "Only training.loss.name='joint_inference' is supported for "
                f"EpiForecaster, got {loss_config.name!r}."
            )
        joint_cfg = loss_config.joint
    if joint_cfg.adaptive_scheme == "gradnorm" and joint_cfg.observation_loss == "nll":
        raise ValueError(
            "adaptive_scheme='gradnorm' requires a non-negative observation "
            "loss; observation_loss='nll' is signed. Use fixed weighting or "
            "a non-negative objective such as 'crps'."
        )

    min_history_obs: dict[str, int] | None = None
    min_horizon_obs: dict[str, int] | None = None
    if (
        data_config is not None
        and input_window_length is not None
        and forecast_horizon is not None
    ):
        history_counts = data_config.resolve_min_history_observed_map(
            input_window_length=int(input_window_length)
        )
        horizon_counts = data_config.resolve_min_horizon_observed_map(
            forecast_horizon=int(forecast_horizon)
        )
        min_history_obs = {t.name: history_counts[t.canonical_name] for t in TARGETS}
        min_horizon_obs = {t.name: horizon_counts[t.canonical_name] for t in TARGETS}
    disabled_flags = (
        joint_cfg.disable_ww,
        joint_cfg.disable_hosp,
        joint_cfg.disable_cases,
        joint_cfg.disable_deaths,
    )

    return JointInferenceLoss(
        observation_loss=joint_cfg.observation_loss,
        distribution_family=joint_cfg.distribution_family,
        distribution_df=joint_cfg.distribution_df,
        distribution_scale_floor=observation_heads_config.distribution_scale_floor,
        censored=observation_heads_config.censored_location,
        interval_levels=joint_cfg.interval_levels,
        obs_weight_sum=joint_cfg.gradnorm_obs_weight_sum,
        latent_total_weight=joint_cfg.latent.total_weight,
        latent_scaling=joint_cfg.latent.scaling,
        latent_component_weights=joint_cfg.latent.component_weights,
        latent_asinh_scale_fraction=joint_cfg.latent.asinh_scale_fraction,
        latent_scales=latent_scales,
        latent_require_complete_targets=joint_cfg.latent.require_complete_targets,
        history_reconstruction_weight=joint_cfg.history_reconstruction_weight,
        residual_penalty_weight=joint_cfg.residual_penalty_weight,
        beta_smoothness_weight=joint_cfg.beta_smoothness_weight,
        disabled_targets=[
            name
            for name, disabled in zip(TARGET_NAMES, disabled_flags, strict=True)
            if disabled
        ],
        mask_input_ww=joint_cfg.mask_input_ww,
        mask_input_hosp=joint_cfg.mask_input_hosp,
        mask_input_cases=joint_cfg.mask_input_cases,
        mask_input_deaths=joint_cfg.mask_input_deaths,
        min_history_observed=min_history_obs,
        min_horizon_observed=min_horizon_obs,
    )


class JointInferenceLoss(nn.Module):
    """
    Joint inference loss combining observation and latent SIRHD supervision losses.

    This loss is designed for the joint inference framework where the model outputs
    latent SIR states and observation predictions rather than direct forecasts.
    """

    _LATENT_COMPONENTS = (
        ("latent_s", "s", "S_trajectory", "S_target"),
        ("latent_i", "i", "I_trajectory", "I_target"),
        ("latent_h", "h", "H_trajectory", "H_target"),
        ("latent_r", "r", "R_trajectory", "R_target"),
        (
            "latent_death_flow",
            "death_flow",
            "death_flow",
            "death_flow_target",
        ),
    )
    _LATENT_TASKS = ("s", "i", "h", "r", "death_flow")

    def __init__(
        self,
        observation_loss: str = "mse",
        distribution_family: str = "normal",
        distribution_df: float = 5.0,
        distribution_scale_floor: float = 1.0e-3,
        censored: bool = False,
        interval_levels: list[float] | tuple[float, ...] | None = None,
        obs_weight_sum: float = 0.95,
        latent_total_weight: float = 0.0,
        latent_scaling: str = "none",
        latent_component_weights: dict[str, float] | None = None,
        latent_scales: dict[str, float] | None = None,
        latent_asinh_scale_fraction: float = 1.0,
        latent_require_complete_targets: bool = False,
        sir_residual_clip: float | None = None,
        disabled_targets: Collection[str] = (),
        mask_input_ww: bool = False,
        mask_input_hosp: bool = False,
        mask_input_cases: bool = False,
        mask_input_deaths: bool = False,
        history_reconstruction_weight: float = 0.0,
        residual_penalty_weight: float = 0.0,
        beta_smoothness_weight: float = 0.0,
        min_history_observed: Mapping[str, int] | None = None,
        min_horizon_observed: Mapping[str, int] | None = None,
    ):
        super().__init__()
        self.observation_loss = observation_loss.lower()
        self.distribution_family = distribution_family.lower()
        self.distribution_df = float(distribution_df)
        self.distribution_scale_floor = float(distribution_scale_floor)
        self.censored = censored
        self.interval_levels = tuple(
            float(v) for v in (interval_levels or (0.5, 0.8, 0.95))
        )
        self.obs_weight_sum = float(obs_weight_sum)
        del sir_residual_clip
        self.latent_total_weight = float(latent_total_weight)
        self.latent_scaling = latent_scaling.lower()
        self.latent_require_complete_targets = bool(latent_require_complete_targets)
        self.history_reconstruction_weight = float(history_reconstruction_weight)
        self.residual_penalty_weight = float(residual_penalty_weight)
        self.beta_smoothness_weight = float(beta_smoothness_weight)
        for name, value in [
            ("history_reconstruction_weight", self.history_reconstruction_weight),
            ("residual_penalty_weight", self.residual_penalty_weight),
            ("beta_smoothness_weight", self.beta_smoothness_weight),
        ]:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        self.latent_component_weights = {
            name: float(value)
            for name, value in (
                latent_component_weights or {name: 0.2 for name in self._LATENT_TASKS}
            ).items()
        }
        self.latent_scales = (
            None
            if latent_scales is None
            else {name: float(value) for name, value in latent_scales.items()}
        )
        self.latent_asinh_scale_fraction = float(latent_asinh_scale_fraction)
        for label, names in (
            ("disabled_targets", disabled_targets),
            ("min_history_observed", min_history_observed or {}),
            ("min_horizon_observed", min_horizon_observed or {}),
        ):
            unknown = sorted(set(names) - set(TARGET_NAMES))
            if unknown:
                raise ValueError(f"{label} has unknown targets {unknown}")
        self.disabled_targets = frozenset(disabled_targets)
        self.min_history_observed = {
            name: int((min_history_observed or {}).get(name, 0))
            for name in TARGET_NAMES
        }
        self.min_horizon_observed = {
            name: int((min_horizon_observed or {}).get(name, 0))
            for name in TARGET_NAMES
        }
        self.mask_input_ww = bool(mask_input_ww)
        self.mask_input_hosp = bool(mask_input_hosp)
        self.mask_input_cases = bool(mask_input_cases)
        self.mask_input_deaths = bool(mask_input_deaths)
        if self.obs_weight_sum <= 0:
            raise ValueError(
                f"obs_weight_sum must be positive, got {self.obs_weight_sum}"
            )
        if self.observation_loss not in {"mse", "rmse", "mae", "nll", "crps", "wis"}:
            raise ValueError(
                "observation_loss must be one of "
                "['crps', 'mae', 'mse', 'nll', 'rmse', 'wis'], "
                f"got {self.observation_loss!r}"
            )
        if self.distribution_family not in {"normal", "student_t"}:
            raise ValueError(
                "distribution_family must be one of ['normal', 'student_t'], "
                f"got {self.distribution_family!r}"
            )
        if self.distribution_scale_floor <= 0:
            raise ValueError(
                "distribution_scale_floor must be positive, "
                f"got {self.distribution_scale_floor}"
            )
        if self.distribution_family == "student_t" and self.distribution_df <= 2.0:
            raise ValueError(
                f"distribution_df must be > 2 for student_t, got {self.distribution_df}"
            )
        if not math.isfinite(self.distribution_df):
            raise ValueError("distribution_df must be finite")
        if self.censored and self.distribution_family != "normal":
            raise ValueError(
                "model.observation_heads.censored_location requires "
                f"distribution_family='normal', got {self.distribution_family!r}"
            )
        self.register_buffer(
            "wis_half_widths",
            torch.tensor(
                standard_wis_half_widths(self.distribution_family, self.distribution_df)
            ),
            persistent=False,
        )
        if not self.interval_levels:
            raise ValueError("interval_levels must not be empty")
        for level in self.interval_levels:
            if not 0.0 < level < 1.0:
                raise ValueError(
                    f"interval_levels values must be in (0, 1), got {level}"
                )
        if not math.isfinite(self.latent_total_weight) or self.latent_total_weight < 0:
            raise ValueError(
                "latent_total_weight must be finite and non-negative, "
                f"got {self.latent_total_weight}"
            )
        if self.latent_scaling not in {"none", "std", "asinh"}:
            raise ValueError(
                "latent_scaling must be one of ['asinh', 'none', 'std'], "
                f"got {self.latent_scaling!r}"
            )
        if (
            not math.isfinite(self.latent_asinh_scale_fraction)
            or self.latent_asinh_scale_fraction <= 0
        ):
            raise ValueError(
                "latent_asinh_scale_fraction must be finite and positive, "
                f"got {self.latent_asinh_scale_fraction}"
            )
        expected_latent_tasks = set(self._LATENT_TASKS)
        if set(self.latent_component_weights) != expected_latent_tasks:
            raise ValueError(
                "latent_component_weights must contain exactly "
                f"{sorted(expected_latent_tasks)}"
            )
        latent_weight_sum = sum(self.latent_component_weights.values())
        if any(
            not math.isfinite(value) or value < 0
            for value in self.latent_component_weights.values()
        ) or not math.isclose(latent_weight_sum, 1.0, rel_tol=0.0, abs_tol=1.0e-8):
            raise ValueError(
                "latent_component_weights must be finite, non-negative, and sum to 1.0"
            )
        if self.latent_total_weight > 0 and self.latent_scaling != "none":
            if self.latent_scales is None:
                raise ValueError(
                    f"latent_scales are required for latent_scaling={self.latent_scaling!r}"
                )
            if set(self.latent_scales) != expected_latent_tasks:
                raise ValueError(
                    "latent_scales must contain exactly "
                    f"{sorted(expected_latent_tasks)}"
                )
            if any(
                not math.isfinite(value) or value <= 0
                for value in self.latent_scales.values()
            ):
                raise ValueError("latent_scales values must be finite and positive")

    @staticmethod
    def fixed_obs_weights(
        *,
        active_mask: torch.Tensor,
        obs_weight_sum: float,
    ) -> torch.Tensor:
        active_mask = active_mask.to(dtype=torch.bool)
        active_f32 = active_mask.to(dtype=torch.float32)
        num_active = active_f32.sum()
        safe_num_active = num_active.clamp_min(1.0)
        equal_weight = (
            torch.as_tensor(
                float(obs_weight_sum),
                dtype=torch.float32,
                device=active_mask.device,
            )
            / safe_num_active
        )
        weights = active_f32 * equal_weight
        return torch.where(num_active > 0, weights, torch.zeros_like(weights))

    def compose_total_loss(
        self,
        *,
        components: dict[str, torch.Tensor],
        obs_active_mask: torch.Tensor,
        obs_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compose total loss from raw components with fixed or provided obs weights."""
        obs_losses = torch.stack([components[name].float() for name in TARGET_NAMES])

        if obs_weights is None:
            obs_weights = self.fixed_obs_weights(
                active_mask=obs_active_mask, obs_weight_sum=self.obs_weight_sum
            ).to(obs_losses.device)
        else:
            obs_weights = obs_weights.float().to(obs_losses.device)

        obs_weighted = obs_weights * obs_losses
        obs_total = obs_weighted.sum()
        sird_supervision_weighted = (
            self.latent_total_weight * components["sird_supervision"]
        )
        # Regularizers enter only with a positive weight, so an unused term
        # cannot inject a non-finite value into the total.
        regularization_weighted = torch.zeros_like(obs_total)
        for weight, component_name in (
            (self.history_reconstruction_weight, "history_reconstruction"),
            (self.residual_penalty_weight, "residual_penalty"),
            (self.beta_smoothness_weight, "beta_smoothness"),
        ):
            if weight > 0:
                regularization_weighted = (
                    regularization_weighted + weight * components[component_name]
                )
        total = obs_total + sird_supervision_weighted + regularization_weighted
        return {
            "obs_weights": obs_weights,
            "obs_total": obs_total,
            "total": total,
            **{
                f"{name}_weighted": obs_weighted[index]
                for index, name in enumerate(TARGET_NAMES)
            },
            "sird_supervision_weighted": sird_supervision_weighted,
            "regularization_weighted": regularization_weighted,
        }

    @staticmethod
    def _build_supervision_weights(
        *,
        target: torch.Tensor,
        observed_mask: torch.Tensor | None,
        history_observed_mask: torch.Tensor | None = None,
        min_history_observed: int = 0,
        min_horizon_observed: int = 0,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Build effective per-point supervision weights for a head using strict hard masking."""
        target, observed_mask = sync_to_device(target, observed_mask, device=device)

        target_f32 = target.float()
        finite_mask = torch.isfinite(target_f32).to(dtype=torch.float32)
        if observed_mask is None:
            observed = finite_mask
        else:
            observed = torch.nan_to_num(
                observed_mask.float(),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(min=0.0, max=1.0)

        # STRICT HARD MASK: Only supervise where observed_mask > 0.5
        observed_binary = (observed > 0.5).to(dtype=torch.float32) * finite_mask

        if min_horizon_observed > 0:
            observed_counts = observed_binary.sum(dim=1, keepdim=True)
            eligible = (observed_counts >= float(min_horizon_observed)).to(
                observed_binary.dtype
            )
            observed_binary = observed_binary * eligible

        if min_history_observed > 0:
            if history_observed_mask is None:
                raise ValueError(
                    "History observation mask is required when "
                    "min_history_observed is positive"
                )
            history_mask = history_observed_mask.to(device=device).float()
            history_binary = (
                torch.nan_to_num(
                    history_mask,
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                )
                > 0.5
            ).to(observed_binary.dtype)
            history_counts = history_binary.sum(dim=1, keepdim=True)
            history_eligible = (history_counts >= float(min_history_observed)).to(
                observed_binary.dtype
            )
            observed_binary = observed_binary * history_eligible

        n_eff = observed_binary.sum()
        return {
            "target": target_f32,
            "weights": observed_binary,  # Weights are strictly the binary mask
            "observed_binary": observed_binary,
            "n_eff": n_eff,
            "active": n_eff > 0,
        }

    @staticmethod
    def _weighted_masked_error_from_weights(
        *,
        prediction: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
        loss_type: str,
    ) -> torch.Tensor:
        """Compute weighted masked error from precomputed effective weights."""
        prediction_f32 = prediction.float()
        target_f32 = target.float()
        weights_f32 = weights.float()
        active = weights_f32 > 0

        prediction_clean = torch.nan_to_num(
            prediction_f32,
            nan=0.0,
            posinf=_LOSS_VALUE_CLAMP,
            neginf=-_LOSS_VALUE_CLAMP,
        ).clamp(min=-_LOSS_VALUE_CLAMP, max=_LOSS_VALUE_CLAMP)
        target_clean = torch.nan_to_num(
            target_f32,
            nan=0.0,
            posinf=_LOSS_VALUE_CLAMP,
            neginf=-_LOSS_VALUE_CLAMP,
        ).clamp(min=-_LOSS_VALUE_CLAMP, max=_LOSS_VALUE_CLAMP)
        prediction_safe = torch.where(
            active, prediction_clean, torch.zeros_like(prediction_clean)
        )
        target_safe = torch.where(active, target_clean, torch.zeros_like(target_clean))

        abs_error = (prediction_safe - target_safe).abs()
        if loss_type == "mae":
            point_loss = abs_error
        else:
            point_loss = abs_error**2

        mean_loss = (point_loss * weights_f32).sum() / weights_f32.sum().clamp_min(1e-8)
        if loss_type == "rmse":
            return torch.sqrt(mean_loss + _RMSE_EPS) - torch.sqrt(
                torch.as_tensor(
                    _RMSE_EPS, dtype=mean_loss.dtype, device=mean_loss.device
                )
            )
        return mean_loss

    def _weighted_masked_observation_loss_from_weights(
        self,
        *,
        prediction: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        return self._weighted_masked_error_from_weights(
            prediction=prediction,
            target=target,
            weights=weights,
            loss_type=self.observation_loss,
        )

    @staticmethod
    def _sanitize_distribution_loc(loc: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(
            loc.float(),
            nan=0.0,
            posinf=_LOSS_VALUE_CLAMP,
            neginf=-_LOSS_VALUE_CLAMP,
        ).clamp(min=-_LOSS_VALUE_CLAMP, max=_LOSS_VALUE_CLAMP)

    def _sanitize_distribution_scale(self, scale: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(
            scale.float(),
            nan=self.distribution_scale_floor,
            posinf=_LOSS_VALUE_CLAMP,
            neginf=self.distribution_scale_floor,
        ).clamp(min=self.distribution_scale_floor, max=_LOSS_VALUE_CLAMP)

    @staticmethod
    def _normal_crps(
        *,
        loc: torch.Tensor,
        scale: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        z = (target - loc) / scale
        cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        pdf = torch.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
        crps = scale * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - _INV_SQRT_PI)
        return crps.clamp_min(0.0)

    def _distribution_point_loss(
        self,
        *,
        loc: torch.Tensor,
        scale: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if self.observation_loss == "nll":
            if self.censored:
                return censored_normal_nll(loc, scale, target)
            if self.distribution_family == "normal":
                z = (target - loc) / scale
                return 0.5 * z**2 + torch.log(scale) + 0.5 * _LOG_TWO_PI

            df = torch.as_tensor(
                self.distribution_df,
                dtype=loc.dtype,
                device=loc.device,
            )
            dist = torch.distributions.StudentT(df, loc=loc, scale=scale)
            return -dist.log_prob(target)

        if self.observation_loss == "crps":
            if self.censored:
                return censored_normal_crps(loc, scale, target)
            if self.distribution_family == "student_t":
                return student_t_crps(loc, scale, target, self.distribution_df)
            return self._normal_crps(loc=loc, scale=scale, target=target)

        if self.observation_loss == "wis":
            return distribution_wis(loc, scale, target, self.wis_half_widths.to(loc))

        raise ValueError(
            "distribution loss requested for unsupported observation_loss "
            f"{self.observation_loss!r}"
        )

    def _weighted_masked_distribution_loss_from_weights(
        self,
        *,
        loc: torch.Tensor,
        scale: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked NLL/CRPS from distribution parameters."""
        loc_clean = self._sanitize_distribution_loc(loc)
        scale_clean = self._sanitize_distribution_scale(scale)
        target_f32 = target.float()
        weights_f32 = weights.float()
        active = weights_f32 > 0
        target_clean = torch.nan_to_num(
            target_f32,
            nan=0.0,
            posinf=_LOSS_VALUE_CLAMP,
            neginf=-_LOSS_VALUE_CLAMP,
        ).clamp(min=-_LOSS_VALUE_CLAMP, max=_LOSS_VALUE_CLAMP)

        point_loss = self._distribution_point_loss(
            loc=loc_clean,
            scale=scale_clean,
            target=target_clean,
        )
        if self.observation_loss == "nll":
            point_loss = torch.nan_to_num(
                point_loss,
                nan=_LOSS_VALUE_CLAMP,
                posinf=_LOSS_VALUE_CLAMP,
                neginf=-_LOSS_VALUE_CLAMP,
            ).clamp(min=-_LOSS_VALUE_CLAMP, max=_LOSS_VALUE_CLAMP)
        else:
            point_loss = torch.nan_to_num(
                point_loss,
                nan=_LOSS_VALUE_CLAMP,
                posinf=_LOSS_VALUE_CLAMP,
                neginf=0.0,
            ).clamp(min=0.0, max=_LOSS_VALUE_CLAMP)
        point_loss = torch.where(active, point_loss, torch.zeros_like(point_loss))
        return (point_loss * weights_f32).sum() / weights_f32.sum().clamp_min(1e-8)

    @staticmethod
    def _align_head_tensor(
        tensor: torch.Tensor,
        *,
        head_name: str,
        horizon: int,
    ) -> torch.Tensor:
        if TARGETS_BY_NAME[head_name].has_nowcast:
            return drop_nowcast(tensor, horizon)
        return tensor

    def head_distribution(
        self,
        model_outputs: dict[str, torch.Tensor],
        *,
        head_name: str,
        horizon: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forecast-aligned location and scale of the distribution the loss scores."""
        pred_key = TARGETS_BY_NAME[head_name].prediction_key
        loc = model_outputs.get(f"dist_{head_name}_loc", model_outputs[pred_key])
        scale = model_outputs.get(f"dist_{head_name}_scale")
        loc = self._align_head_tensor(loc, head_name=head_name, horizon=horizon)
        if scale is None:
            scale = torch.ones_like(loc)
        else:
            scale = self._align_head_tensor(scale, head_name=head_name, horizon=horizon)
        return loc, scale

    def _compute_head_observation_loss(
        self,
        model_outputs: dict[str, torch.Tensor],
        *,
        head_name: str,
        target: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        horizon = int(target.shape[1])
        loc, scale = self.head_distribution(
            model_outputs, head_name=head_name, horizon=horizon
        )
        if self.observation_loss in {"nll", "crps", "wis"}:
            return self._weighted_masked_distribution_loss_from_weights(
                loc=loc,
                scale=scale,
                target=target,
                weights=weights,
            )

        return self._weighted_masked_observation_loss_from_weights(
            prediction=loc,
            target=target,
            weights=weights,
        )

    @classmethod
    def _weighted_masked_mse_from_weights(
        cls,
        *,
        prediction: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted masked MSE from precomputed effective weights."""
        return cls._weighted_masked_error_from_weights(
            prediction=prediction,
            target=target,
            weights=weights,
            loss_type="mse",
        )

    def _transform_latent_pair(
        self,
        *,
        task_name: str,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform one latent prediction-target pair in FP32."""
        prediction_f32 = prediction.float()
        target_f32 = target.float()
        if self.latent_scaling == "none":
            return prediction_f32, target_f32

        assert self.latent_scales is not None
        scale_value = self.latent_scales[task_name]
        if self.latent_scaling == "asinh" and task_name not in {"s", "r"}:
            scale_value *= self.latent_asinh_scale_fraction
        scale = torch.as_tensor(
            scale_value,
            dtype=torch.float32,
            device=prediction_f32.device,
        )
        prediction_scaled = prediction_f32 / scale
        target_scaled = target_f32 / scale
        if self.latent_scaling == "std" or task_name in {"s", "r"}:
            return prediction_scaled, target_scaled
        return torch.asinh(prediction_scaled), torch.asinh(target_scaled)

    def compute_observation_supervision(
        self,
        targets: dict[str, torch.Tensor | None],
        *,
        device: torch.device,
        batch_data: EpiBatch | None = None,
    ) -> dict[str, dict[str, torch.Tensor | None]]:
        """Single source of truth for per-head active status and effective weights."""
        out: dict[str, dict[str, torch.Tensor | None]] = {}
        zero = torch.tensor(0.0, device=device)
        inactive = torch.tensor(False, device=device, dtype=torch.bool)

        for observation_target in TARGETS:
            head_name = observation_target.name
            target = targets.get(head_name)
            if head_name in self.disabled_targets or target is None:
                out[head_name] = {
                    "target": None,
                    "weights": None,
                    "observed_binary": None,
                    "n_eff": zero,
                    "active": inactive,
                }
                continue

            out[head_name] = self._build_supervision_weights(
                target=target,
                observed_mask=targets.get(observation_target.mask_key),
                history_observed_mask=self._get_history_observed_mask(
                    batch_data, head_name
                ),
                min_history_observed=self.min_history_observed[head_name],
                min_horizon_observed=self.min_horizon_observed[head_name],
                device=device,
            )

        return out

    @staticmethod
    def _get_history_observed_mask(
        batch_data: EpiBatch | None,
        head_name: str,
    ) -> torch.Tensor | None:
        if batch_data is None:
            return None
        if head_name == "ww":
            return getattr(batch_data, "ww_hist_mask", None)
        history = getattr(batch_data, TARGETS_BY_NAME[head_name].history_field, None)
        if history is None:
            return None
        return history[..., 1]

    @staticmethod
    def _get_history_observation(
        batch_data: EpiBatch,
        head_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """History values and observed mask of a head, [B, L] each."""
        if head_name == "ww":
            return batch_data.ww_hist, batch_data.ww_hist_mask
        history = getattr(batch_data, TARGETS_BY_NAME[head_name].history_field)
        return history[..., 0], history[..., 1]

    def _history_reconstruction_loss(
        self,
        model_outputs: dict[str, torch.Tensor],
        batch_data: EpiBatch | None,
        zero_anchor: torch.Tensor,
    ) -> torch.Tensor:
        """Mean over heads of the masked MSE between the mechanistic location
        over the rolled history and the observed history.

        ``mechanistic_history_<head>`` ends on the last history day, so it is
        compared with the same number of trailing history days.
        """
        total = zero_anchor
        active_heads = zero_anchor
        if batch_data is None:
            return total
        for head_name in TARGET_NAMES:
            mechanistic = model_outputs.get(f"mechanistic_history_{head_name}")
            if mechanistic is None or head_name in self.disabled_targets:
                continue
            value, mask = self._get_history_observation(batch_data, head_name)
            steps = int(mechanistic.shape[1])
            target = value[:, -steps:].to(mechanistic.device).float()
            weights = (mask[:, -steps:].to(mechanistic.device).float() > 0.5).float()
            weights = weights * torch.isfinite(target).float()
            head_loss = self._weighted_masked_mse_from_weights(
                prediction=mechanistic,
                target=target,
                weights=weights,
            )
            active = (weights.sum() > 0).float()
            total = total + active * head_loss
            active_heads = active_heads + active
        return total / active_heads.clamp_min(1.0)

    def _residual_penalty(
        self,
        model_outputs: dict[str, torch.Tensor],
        obs_supervision: dict[str, dict[str, torch.Tensor | None]],
        zero_anchor: torch.Tensor,
    ) -> torch.Tensor:
        """Mean over heads of the mean squared residual contribution to the
        forecast location over supervised points."""
        total = zero_anchor
        active_heads = zero_anchor
        for head_name in TARGET_NAMES:
            residual = model_outputs.get(f"residual_{head_name}")
            weights = obs_supervision[head_name]["weights"]
            if residual is None or weights is None:
                continue
            residual = self._align_head_tensor(
                residual, head_name=head_name, horizon=int(weights.shape[1])
            )
            head_penalty = self._weighted_masked_mse_from_weights(
                prediction=residual,
                target=torch.zeros_like(residual),
                weights=weights,
            )
            active = (weights.sum() > 0).float()
            total = total + active * head_penalty
            active_heads = active_heads + active
        return total / active_heads.clamp_min(1.0)

    @staticmethod
    def _beta_smoothness(
        model_outputs: dict[str, torch.Tensor],
        zero_anchor: torch.Tensor,
    ) -> torch.Tensor:
        """Mean squared first difference of log(beta) along the roll-forward."""
        beta = model_outputs.get("beta_rollforward")
        if beta is None or beta.shape[1] < 2:
            return zero_anchor
        log_beta = torch.log(beta.float().clamp_min(1.0e-8))
        return (log_beta[:, 1:] - log_beta[:, :-1]).square().mean()

    def forward(
        self,
        model_outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor | None],
        batch_data: EpiBatch | None = None,
    ) -> torch.Tensor:
        components = self.compute_components(model_outputs, targets, batch_data)
        return components["total"]

    def compute_components(
        self,
        model_outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor | None],
        batch_data: EpiBatch | None = None,
        *,
        observation_supervision: dict[str, dict[str, torch.Tensor | None]]
        | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute joint inference loss components.

        Args:
            model_outputs: Dict from EpiForecaster.forward() containing:
                - pred_ww: [B, H+1] predicted wastewater (includes t=0 nowcast)
                - pred_hosp: [B, H+1] predicted hospitalizations (includes t=0 nowcast)
                - pred_cases: [B, H+1] predicted reported cases (includes t=0 nowcast)
                - pred_deaths: [B, H] predicted deaths (no nowcast needed)
                - S_trajectory/I_trajectory/H_trajectory/R_trajectory/D_trajectory: [B, H+1]
            targets: Dict containing target tensors:
                - ww: [B, H] wastewater targets (optional)
                - hosp: [B, H] hospitalization targets (optional)
                - cases: [B, H] reported cases targets (optional)
                - deaths: [B, H] deaths targets (optional)
                - S_target/I_target/H_target/R_target: [B, H+1] state targets (optional)
                - death_flow_target: [B, H] destination-dated flow target (optional)
            batch_data: Batch history masks used for per-head window eligibility.
            observation_supervision: Result of ``compute_observation_supervision``
                for the same targets and batch, when the caller already has it.

        Returns:
            Dict with unweighted and weighted component losses plus total:
                - ww, hosp, cases, deaths, latent_s, latent_i, latent_h,
                  latent_r, latent_death_flow, sird_supervision
                - ww_weighted, hosp_weighted, cases_weighted, deaths_weighted,
                  sird_supervision_weighted
                - total
        """
        # Keep losses attached to graph while avoiding NaN propagation from non-finite preds.
        zero_anchor = (
            torch.nan_to_num(
                model_outputs["pred_ww"].float(), nan=0.0, posinf=0.0, neginf=0.0
            ).sum()
            * 0.0
        )
        obs_losses = {name: zero_anchor for name in TARGET_NAMES}
        latent_losses = {
            component_name: zero_anchor
            for component_name, _task_name, _output_key, _target_key in self._LATENT_COMPONENTS
        }
        latent_raw_losses = dict(latent_losses)
        latent_weighted_losses = dict(latent_losses)
        sird_supervision_raw_loss = zero_anchor
        sird_supervision_loss = zero_anchor
        obs_supervision = observation_supervision
        if obs_supervision is None:
            obs_supervision = self.compute_observation_supervision(
                targets,
                device=zero_anchor.device,
                batch_data=batch_data,
            )
        obs_active_mask = torch.stack(
            [
                cast(torch.Tensor, obs_supervision[name]["active"])
                for name in TARGET_NAMES
            ]
        ).to(dtype=torch.bool)
        obs_n_eff = {
            f"{name}_n_eff": cast(torch.Tensor, obs_supervision[name]["n_eff"]).float()
            for name in TARGET_NAMES
        }
        for name in TARGET_NAMES:
            target = obs_supervision[name]["target"]
            weights = obs_supervision[name]["weights"]
            if target is not None and weights is not None:
                obs_losses[name] = self._compute_head_observation_loss(
                    model_outputs,
                    head_name=name,
                    target=target,
                    weights=weights,
                )

        if self.latent_total_weight > 0:
            missing_targets = [
                target_key
                for _component_name, _task_name, _output_key, target_key in self._LATENT_COMPONENTS
                if targets.get(target_key) is None
            ]
            # Target values are validated once per split by
            # data.latent_supervision.validate_complete_latent_targets; a
            # value-dependent branch here would break the compiled graph.
            if self.latent_require_complete_targets and missing_targets:
                raise ValueError(
                    "Complete latent supervision requires all five targets; "
                    f"missing {missing_targets}"
                )

            active_components: list[tuple[str, str]] = []
            for (
                component_name,
                task_name,
                output_key,
                target_key,
            ) in self._LATENT_COMPONENTS:
                target = targets.get(target_key)
                if target is None:
                    continue
                supervision = self._build_supervision_weights(
                    target=target,
                    observed_mask=None,
                    min_horizon_observed=0,
                    device=zero_anchor.device,
                )
                latent_target = supervision["target"]
                latent_weights = supervision["weights"]
                if latent_target is None or latent_weights is None:
                    continue
                raw_loss = self._weighted_masked_mse_from_weights(
                    prediction=model_outputs[output_key],
                    target=latent_target,
                    weights=latent_weights,
                )
                transformed_prediction, transformed_target = (
                    self._transform_latent_pair(
                        task_name=task_name,
                        prediction=model_outputs[output_key],
                        target=latent_target,
                    )
                )
                transformed_loss = self._weighted_masked_mse_from_weights(
                    prediction=transformed_prediction,
                    target=transformed_target,
                    weights=latent_weights,
                )
                latent_raw_losses[component_name] = raw_loss
                latent_losses[component_name] = transformed_loss
                active_components.append((component_name, task_name))

            active_weight_sum = sum(
                self.latent_component_weights[task_name]
                for _component_name, task_name in active_components
            )
            if active_weight_sum > 0:
                for component_name, task_name in active_components:
                    normalized_weight = (
                        self.latent_component_weights[task_name] / active_weight_sum
                    )
                    latent_weighted_losses[component_name] = (
                        normalized_weight * latent_losses[component_name]
                    )
                    sird_supervision_raw_loss = (
                        sird_supervision_raw_loss
                        + normalized_weight * latent_raw_losses[component_name]
                    )
                    sird_supervision_loss = (
                        sird_supervision_loss + latent_weighted_losses[component_name]
                    )

        regularizers = {
            "history_reconstruction": self._history_reconstruction_loss(
                model_outputs, batch_data, zero_anchor
            ),
            "residual_penalty": self._residual_penalty(
                model_outputs, obs_supervision, zero_anchor
            ),
            "beta_smoothness": self._beta_smoothness(model_outputs, zero_anchor),
        }
        components = {
            **obs_losses,
            **latent_losses,
            **{f"{name}_raw": value for name, value in latent_raw_losses.items()},
            **{
                f"{name}_weighted": value
                for name, value in latent_weighted_losses.items()
            },
            "sird_supervision_raw": sird_supervision_raw_loss,
            "sird_supervision": sird_supervision_loss,
            **regularizers,
        }
        totals = self.compose_total_loss(
            components=components,
            obs_active_mask=obs_active_mask,
        )

        return {
            **obs_losses,
            **latent_losses,
            **{f"{name}_raw": value for name, value in latent_raw_losses.items()},
            **{
                f"{name}_weighted": value
                for name, value in latent_weighted_losses.items()
            },
            "sird_supervision_raw": sird_supervision_raw_loss,
            "sird_supervision": sird_supervision_loss,
            **regularizers,
            "regularization_weighted": totals["regularization_weighted"],
            **{f"{name}_weighted": totals[f"{name}_weighted"] for name in TARGET_NAMES},
            "sird_supervision_weighted": totals["sird_supervision_weighted"],
            **obs_n_eff,
            "obs_weights": totals["obs_weights"],
            "obs_active_mask": obs_active_mask,
            "obs_total": totals["obs_total"],
            "total": totals["total"],
        }

    def compute_components_train(
        self,
        model_outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor | None],
        batch_data: EpiBatch | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compile-safe train path (kept separate to avoid eval-path regressions)."""
        return self.compute_components(model_outputs, targets, batch_data)
