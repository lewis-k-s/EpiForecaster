"""
Observation Heads for Joint Inference-Observation Framework.

Implements the differentiable observation head that maps a latent source to
one target. ``ObservationHead`` reads the source through an
``ObservationKernel``: a delay kernel for a clinical target or a shedding
kernel for wastewater viral load.

These are the emission models (Stage 3) of the Joint Inference architecture.
Learnable kernels and rates are constrained to be positive (softplus/exp) and
kernels are normalized to sum to 1 for probabilistic interpretation.
"""

import logging
import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.precision_policy import MODEL_PARAM_DTYPE, model_scalar

logger = logging.getLogger(__name__)


_KERNEL_EPS = 1e-8
_EXP_CLAMP_MIN = -20.0
_EXP_CLAMP_MAX = 20.0
_OBS_CLAMP_MAX = 1.0e12
# Safety clamp for unconstrained kernel logits prior to softplus.
# If we ever see many logits pinned at these bounds, add boundary-hit logging
# to track whether this stabilization starts constraining learned kernels.
_KERNEL_LOGIT_CLAMP_MIN = -30.0
_KERNEL_LOGIT_CLAMP_MAX = 30.0
_GAMMA_RAW_SANITIZE_LIMIT = 15.0


def _sanitize_free_kernel_weights(weights: torch.Tensor) -> torch.Tensor:
    """Sanitize unconstrained kernel weights before applying them directly."""
    return torch.nan_to_num(
        weights.float(),
        nan=0.0,
        posinf=_KERNEL_LOGIT_CLAMP_MAX,
        neginf=_KERNEL_LOGIT_CLAMP_MIN,
    ).clamp(min=_KERNEL_LOGIT_CLAMP_MIN, max=_KERNEL_LOGIT_CLAMP_MAX)


def _autocast_disabled_for(tensor: torch.Tensor):
    """Disable autocast for numerically sensitive blocks on supported devices."""
    if tensor.device.type in {"cpu", "cuda", "mps"}:
        return torch.autocast(device_type=tensor.device.type, enabled=False)
    return nullcontext()


def _safe_exp_from_log(log_param: torch.Tensor) -> torch.Tensor:
    """Exponentiate log-parameter with clamping to avoid overflow."""
    sanitized = torch.nan_to_num(
        log_param.float(),
        nan=0.0,
        posinf=_EXP_CLAMP_MAX,
        neginf=_EXP_CLAMP_MIN,
    )
    clamped = torch.clamp(sanitized, min=_EXP_CLAMP_MIN, max=_EXP_CLAMP_MAX)
    return torch.exp(clamped).clamp_min(_KERNEL_EPS)


def _sanitize_kernel_logits(logits: torch.Tensor) -> torch.Tensor:
    """Sanitize unconstrained kernel logits before softplus."""
    sanitized = torch.nan_to_num(
        logits.float(),
        nan=0.0,
        posinf=_KERNEL_LOGIT_CLAMP_MAX,
        neginf=_KERNEL_LOGIT_CLAMP_MIN,
    )
    return torch.clamp(
        sanitized, min=_KERNEL_LOGIT_CLAMP_MIN, max=_KERNEL_LOGIT_CLAMP_MAX
    )


def _safe_normalize(weights: torch.Tensor) -> torch.Tensor:
    """Normalize positive weights with clamped denominator for stability."""
    weights_f32 = torch.nan_to_num(
        weights.float(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    denom = weights_f32.sum().clamp_min(_KERNEL_EPS)
    return weights_f32 / denom


def _inverse_softplus(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Inverse softplus transform for positive tensors."""
    x = torch.clamp(x, min=eps)
    return torch.log(torch.expm1(x).clamp_min(eps))


def _small_xavier_linear(layer: nn.Linear, gain: float = 0.1) -> None:
    """Initialize a linear layer with small non-zero Xavier weights."""
    nn.init.xavier_normal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


def _inverse_softplus_scalar(value: float, eps: float = 1e-8) -> float:
    """Scalar inverse softplus used for positive projection biases."""
    return float(_inverse_softplus(model_scalar(value), eps=eps).item())


def _sanitize_gamma_raw(raw: torch.Tensor) -> torch.Tensor:
    """Bound Gamma coordinates while retaining finite-coordinate recovery gradients."""
    finite_raw = torch.nan_to_num(
        raw.float(),
        nan=0.0,
        posinf=_GAMMA_RAW_SANITIZE_LIMIT,
        neginf=-_GAMMA_RAW_SANITIZE_LIMIT,
    )
    bounded_raw = finite_raw.clamp(
        min=-_GAMMA_RAW_SANITIZE_LIMIT,
        max=_GAMMA_RAW_SANITIZE_LIMIT,
    )
    # Keep forward values in the range where sigmoid is representable in
    # float32. The straight-through derivative lets optimization recover a
    # finite coordinate that was loaded beyond this safety limit.
    return finite_raw + (bounded_raw - finite_raw).detach()


def _bounded_sigmoid(raw: torch.Tensor, *, lower: float, upper: float) -> torch.Tensor:
    """Map a finite raw coordinate smoothly into the open interval ``(lower, upper)``."""
    return lower + (upper - lower) * torch.sigmoid(_sanitize_gamma_raw(raw))


def _inverse_bounded_sigmoid(value: float, *, lower: float, upper: float) -> float:
    """Return the raw coordinate whose bounded sigmoid is exactly ``value``."""
    if not math.isfinite(value) or not lower < value < upper:
        raise ValueError(
            f"Gamma prior must be finite and strictly inside ({lower}, {upper}), "
            f"got {value}"
        )
    fraction = (value - lower) / (upper - lower)
    return math.log(fraction) - math.log1p(-fraction)


def _causal_conv1d(
    trajectory: torch.Tensor, kernel_weights: torch.Tensor
) -> torch.Tensor:
    """Causal convolution [B, T] × [K] → [B, T] float32."""
    time_steps = trajectory.size(1)
    flipped = torch.flip(kernel_weights, dims=[0])
    out = F.conv1d(
        torch.nan_to_num(trajectory.float(), nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(
            1
        ),
        flipped.view(1, 1, -1),
        padding=kernel_weights.numel() - 1,
    )
    return out[:, :, :time_steps].squeeze(1)


def _normalized_gamma_pdf_kernel(
    shape: torch.Tensor, scale: torch.Tensor, length: int
) -> torch.Tensor:
    """Compute the normalized Gamma PDF kernel at integer lags ``0..length-1``.

    Differentiable with respect to ``shape`` and ``scale`` so the
    two-parameter Gamma kernel trains end to end.
    """
    x = torch.arange(length, device=shape.device, dtype=torch.float32)

    # Gamma PDF: x^(shape-1) * exp(-x/scale) / (scale^shape * Gamma(shape))
    # Softmax normalizes its log PDF without a hard cutoff, preserving
    # gradients when the finite support catches only a distribution tail.
    log_gamma_pdf = (
        (shape - 1) * torch.log(x + _KERNEL_EPS)  # avoid log(0)
        - x / scale  # exp(-x/scale)
        - shape * torch.log(scale)  # scale^shape
        - torch.lgamma(shape)  # Gamma(shape)
    )
    return torch.softmax(
        torch.nan_to_num(
            log_gamma_pdf,
            nan=0.0,
            posinf=_EXP_CLAMP_MAX,
            neginf=_EXP_CLAMP_MIN,
        ),
        dim=0,
    )


def _init_distribution_scale_proj(
    layer: nn.Linear,
    *,
    scale_init: float,
    scale_floor: float,
) -> None:
    """Initialize a positive scale projection to emit ``scale_init`` at startup."""
    margin = max(float(scale_init) - float(scale_floor), _KERNEL_EPS)
    nn.init.zeros_(layer.weight)
    with torch.no_grad():
        layer.bias.fill_(_inverse_softplus_scalar(margin))


# Sentinel stored in the residual-log-location budget buffer: the runtime
# schedule is inactive and the legacy unrestricted residual path applies.
_RESIDUAL_LOG_LOCATION_FRACTION_UNBOUNDED = -1.0


def _apply_residual_log_location_fraction_bound(
    residual_log_location: torch.Tensor,
    mechanistic_log_location: torch.Tensor,
    max_log_location_fraction_buffer: torch.Tensor,
) -> torch.Tensor:
    """Bound residual log location relative to mechanistic log location.

    ``max_log_location_fraction_buffer`` is a scalar runtime buffer: the
    unbounded sentinel restores the unrestricted legacy residual, ``0.0`` is
    an exact residual lockout, and values in ``(0, 1]`` cap the contribution
    at ``max_log_location_fraction * |mechanistic_log_location|`` through a
    tanh squash. The limit is detached, so the bound never trades
    mechanistic-path gradients for residual headroom. A strict relative bound
    means a zero mechanistic log location admits no residual correction.
    Clinical log locations use log1p(per-100k) units.
    """
    fraction = max_log_location_fraction_buffer.clamp_min(0.0)
    limit = fraction * mechanistic_log_location.detach().abs()
    safe_limit = torch.where(limit > 0.0, limit, torch.ones_like(limit))
    bounded = limit * torch.tanh(residual_log_location / safe_limit)
    budgeted = torch.where(
        fraction == 0.0,
        torch.zeros_like(residual_log_location),
        bounded,
    )
    return torch.where(
        max_log_location_fraction_buffer < 0.0,
        residual_log_location,
        budgeted,
    )


def _bound_composed_residual(
    components: dict[str, torch.Tensor],
    max_log_location_fraction_buffer: torch.Tensor,
) -> None:
    """Bound the composed residual contribution to the prediction log location.

    Applies the same detached relative bound to the actual anchored residual
    contribution in ``residual_loc`` and recomposes ``loc`` so the exact
    decomposition ``loc = mechanistic_loc + residual_loc`` is preserved. The
    unbounded sentinel keeps the original composition bit-identical; the
    branch is a tensor select so compiled graphs never specialize on the
    runtime budget value.
    """
    mechanistic_log_location = components["mechanistic_loc"]
    with _autocast_disabled_for(mechanistic_log_location):
        bounded = _apply_residual_log_location_fraction_bound(
            residual_log_location=components["residual_loc"],
            mechanistic_log_location=mechanistic_log_location,
            max_log_location_fraction_buffer=max_log_location_fraction_buffer,
        )
        recomposed_loc = mechanistic_log_location + bounded
    unbounded = max_log_location_fraction_buffer < 0.0
    components["loc"] = torch.where(unbounded, components["loc"], recomposed_loc)
    components["residual_loc"] = torch.where(
        unbounded, components["residual_loc"], bounded
    )


def _compose_observation_prediction(
    *,
    mechanistic_raw: torch.Tensor,
    residual_raw: torch.Tensor,
    delta_forecasting: bool,
    anchor_mode: str,
    last_observed: torch.Tensor | None,
    last_observed_mask: torch.Tensor | None,
    censored_location: bool,
) -> dict[str, torch.Tensor]:
    """Compose an exact mechanistic-plus-residual observation decomposition.

    For anchored delta forecasts, the mechanistic output is the prediction obtained
    with the residual path disabled. The residual contribution is defined as the
    exact difference between the full and residual-disabled predictions, including
    interactions with the non-negativity clamp. A censored head leaves the
    anchored location unclamped; ``_split_distribution_location`` clips it.
    """
    full_raw = mechanistic_raw + residual_raw
    full = full_raw
    mechanistic = mechanistic_raw

    if (
        delta_forecasting
        and anchor_mode != "disabled"
        and last_observed is not None
        and last_observed_mask is not None
    ):
        valid_mask = (last_observed_mask > 0.5).unsqueeze(1)
        last_obs_safe = torch.nan_to_num(
            last_observed,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).unsqueeze(1)
        full_anchored = last_obs_safe + full_raw - full_raw[:, 0:1]
        mechanistic_anchored = last_obs_safe + mechanistic_raw - mechanistic_raw[:, 0:1]
        if not censored_location:
            full_anchored = full_anchored.clamp(min=0.0)
            mechanistic_anchored = mechanistic_anchored.clamp(min=0.0)
        full = torch.where(valid_mask, full_anchored, full_raw)
        mechanistic = torch.where(
            valid_mask,
            mechanistic_anchored,
            mechanistic_raw,
        )

    residual = full - mechanistic
    return {
        "loc": full,
        "mechanistic_loc": mechanistic,
        "residual_loc": residual,
    }


def _split_distribution_location(
    components: dict[str, torch.Tensor], censored_location: bool
) -> None:
    """Add ``distribution_loc``, the location of the predictive distribution.

    A censored head keeps the composed location as that of a Normal censored at
    zero, which may be negative, and reports the censored median
    ``max(location, 0)`` as the point prediction ``loc``. The mechanistic
    component is clipped likewise, so the residual stays the exact difference
    between the full and residual-disabled predictions.
    """
    components["distribution_loc"] = components["loc"]
    if censored_location:
        components["loc"] = components["loc"].clamp_min(0.0)
        components["mechanistic_loc"] = components["mechanistic_loc"].clamp_min(0.0)
        components["residual_loc"] = components["loc"] - components["mechanistic_loc"]


@dataclass(frozen=True)
class KernelFamily:
    """The facts that make an observation kernel a delay or a shedding kernel.

    Attributes:
        module_name: Name of the kernel in its observation head. It is part of
            the checkpoint keys.
        gamma_shape_bounds: Open interval of the Gamma shape.
        gamma_scale_bounds: Open interval of the Gamma scale in days.
        shedding_profile: When true, a "simplex" or "free" kernel starts from
            the fixed Gamma(3, 2) shedding profile, not from the Gamma prior.
        mlp_constant_input: When true, an MLP kernel reads one more input that
            is always one. It keeps the checkpoint shape of the former
            population input.
        sensitivity_buffer: When true, the kernel keeps an unused constant
            ``sensitivity_scale`` buffer of one. It keeps the checkpoint keys
            of the former dilution path.
    """

    module_name: str
    gamma_shape_bounds: tuple[float, float]
    gamma_scale_bounds: tuple[float, float]
    shedding_profile: bool
    mlp_constant_input: bool
    sensitivity_buffer: bool


# Conservative bounds for the two-parameter Gamma delay kernel. They keep the
# reported-delay family epidemiologically plausible (mean 3-150 days at these
# extremes) while preventing runaway shapes.
DELAY_KERNEL = KernelFamily(
    module_name="delay_kernel",
    gamma_shape_bounds=(1.0, 30.0),
    gamma_scale_bounds=(0.1, 5.0),
    shedding_profile=False,
    mlp_constant_input=False,
    sensitivity_buffer=False,
)
# Wastewater shedding priors need a longer scale box than clinical reporting
# delays: the SARS-CoV-2 shedding literature anchors near a mean of 12 days
# with CV ~0.7 (shape ~2, scale ~6). Shape shares the clinical [1, 30] box so
# the shedding density stays zero at the moment of infection.
SHEDDING_KERNEL = KernelFamily(
    module_name="shedding_conv",
    gamma_shape_bounds=(1.0, 30.0),
    gamma_scale_bounds=(0.2, 15.0),
    shedding_profile=True,
    mlp_constant_input=True,
    sensitivity_buffer=True,
)


def _shedding_profile(length: int) -> torch.Tensor:
    """Return the normalized Gamma(3, 2) viral shedding profile.

    The profile rises over days 0-2, peaks over days 3-7 and declines after
    day 8.
    """
    x = torch.arange(length, dtype=MODEL_PARAM_DTYPE)
    shape = 3.0
    scale = 2.0
    log_gamma_pdf = (
        (shape - 1) * torch.log(x + 1e-8)
        - x / scale
        - shape * math.log(scale)
        - math.lgamma(shape)
    )
    return _safe_normalize(torch.exp(log_gamma_pdf))


class ObservationKernel(nn.Module):
    """Causal, normalized kernel from a latent source to one target.

    The kernel is the delay kernel of a clinical target or the shedding kernel
    of wastewater viral load. ``family`` gives the Gamma bounds and the
    checkpoint facts of each.

    Physics:
        - Causal: output at time t depends only on the source at t-k..t.
        - Normalized: "simplex" and "gamma" kernels sum to 1.

    Args:
        family: ``DELAY_KERNEL`` or ``SHEDDING_KERNEL``.
        kernel_length: Number of lags, 0..kernel_length-1.
        gamma_shape: Gamma shape prior.
        gamma_scale: Gamma scale prior in days.
        learnable: If True, the kernel is trainable; if False, it is frozen.
        parameterization: "simplex" learns positive weights that sum to one;
            "free" learns signed weights; "gamma" learns a bounded
            Gamma(shape, scale) distribution that is normalized over the kernel
            support at every forward pass.
    """

    def __init__(
        self,
        family: KernelFamily = DELAY_KERNEL,
        kernel_length: int = 21,
        gamma_shape: float = 5.0,
        gamma_scale: float = 2.0,
        learnable: bool = True,
        parameterization: str = "simplex",
    ):
        super().__init__()
        self.family = family
        self.kernel_length = kernel_length
        self.gamma_shape = gamma_shape
        self.gamma_scale = gamma_scale
        self.learnable = learnable
        self.parameterization = parameterization

        if self.parameterization not in {"simplex", "free", "gamma"}:
            raise ValueError(
                "parameterization must be one of {'simplex', 'free', 'gamma'}, "
                f"got {self.parameterization!r}"
            )

        if learnable and self.parameterization == "gamma":
            # Two raw coordinates transform smoothly into the bounded Gamma
            # family. The logit inverse preserves the configured prior exactly.
            shape_lower, shape_upper = family.gamma_shape_bounds
            scale_lower, scale_upper = family.gamma_scale_bounds
            self.gamma_shape_raw = nn.Parameter(
                model_scalar(
                    _inverse_bounded_sigmoid(
                        gamma_shape, lower=shape_lower, upper=shape_upper
                    )
                )
            )
            self.gamma_scale_raw = nn.Parameter(
                model_scalar(
                    _inverse_bounded_sigmoid(
                        gamma_scale, lower=scale_lower, upper=scale_upper
                    )
                )
            )
        else:
            if self.parameterization != "gamma" and family.shedding_profile:
                kernel_weights = _shedding_profile(kernel_length)
            else:
                kernel_weights = _normalized_gamma_pdf_kernel(
                    model_scalar(gamma_shape), model_scalar(gamma_scale), kernel_length
                )

            if learnable:
                if self.parameterization == "simplex":
                    kernel_param = _inverse_softplus(kernel_weights)
                else:
                    kernel_param = kernel_weights
                self.kernel = nn.Parameter(kernel_param)
            elif self.parameterization == "gamma":
                self.register_buffer("gamma_kernel", kernel_weights)
                self.register_buffer("gamma_shape_value", model_scalar(gamma_shape))
                self.register_buffer("gamma_scale_value", model_scalar(gamma_scale))
            else:
                self.register_buffer("kernel", kernel_weights)

        if family.sensitivity_buffer:
            self.register_buffer("sensitivity_scale", model_scalar(1.0))

    def _current_gamma_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return finite Gamma parameters strictly inside the family bounds."""
        shape_lower, shape_upper = self.family.gamma_shape_bounds
        scale_lower, scale_upper = self.family.gamma_scale_bounds
        shape = _bounded_sigmoid(
            self.gamma_shape_raw, lower=shape_lower, upper=shape_upper
        )
        scale = _bounded_sigmoid(
            self.gamma_scale_raw, lower=scale_lower, upper=scale_upper
        )
        return shape, scale

    def _weights(self) -> torch.Tensor:
        """Return the kernel weights that the convolution applies."""
        if self.learnable and self.parameterization == "gamma":
            shape, scale = self._current_gamma_parameters()
            return _normalized_gamma_pdf_kernel(shape, scale, self.kernel_length)
        if self.learnable and self.parameterization == "simplex":
            return _safe_normalize(F.softplus(_sanitize_kernel_logits(self.kernel)))
        if self.learnable:
            return _sanitize_free_kernel_weights(self.kernel)
        if self.parameterization == "gamma":
            return self.get_buffer("gamma_kernel")
        return self.get_buffer("kernel")

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        """Convolve a latent source ``[B, T]`` causally with the kernel.

        Output at time t is the kernel-weighted sum of the source at times
        t-kernel_length+1..t. The first kernel_length-1 outputs use partial
        history.
        """
        with _autocast_disabled_for(source):
            output = _causal_conv1d(source, self._weights())
        return output.to(source.dtype)

    def get_kernel_weights(self) -> torch.Tensor:
        """Get current kernel weights in forward-space order."""
        weights = self._weights()
        if self.learnable:
            return weights.to(next(self.parameters()).dtype)
        return weights

    def get_mean_delay(self) -> float:
        """Compute mean delay in days based on current kernel."""
        if self.parameterization not in {"simplex", "gamma"}:
            raise ValueError("mean delay is only defined for normalized kernels")
        weights = self.get_kernel_weights()
        positions = torch.arange(
            len(weights), device=weights.device, dtype=torch.float32
        )
        return (weights.float() * positions).sum().item()

    def get_delay_std(self) -> float:
        """Compute the delay standard deviation in days of the current kernel."""
        if self.parameterization not in {"simplex", "gamma"}:
            raise ValueError("delay std is only defined for normalized kernels")
        weights = self.get_kernel_weights().float()
        positions = torch.arange(len(weights), device=weights.device)
        mean = (weights * positions).sum()
        return (weights * (positions - mean).square()).sum().sqrt().item()

    def get_gamma_parameters(self) -> tuple[float, float]:
        """Return the current (shape, scale) of a gamma-parameterized kernel."""
        if self.parameterization != "gamma":
            raise ValueError("gamma parameters are only defined for gamma kernels")
        if not self.learnable:
            return (
                float(self.get_buffer("gamma_shape_value").item()),
                float(self.get_buffer("gamma_scale_value").item()),
            )
        shape, scale = self._current_gamma_parameters()
        return float(shape.item()), float(scale.item())

    def get_gamma_boundary_hits(self, *, atol: float = 1.0e-6) -> dict[str, bool]:
        """Report Gamma boundary proximity in normalized open-interval coordinates.

        Learnable Gamma parameters use an open-interior transform, so they never
        exactly equal a closed epidemiological bound. The legacy ``*_bound_hit``
        metric names therefore mean that the normalized coordinate is within
        ``atol`` of zero or one; this gives the same scale-independent definition
        for shape and scale.
        """
        if self.parameterization != "gamma":
            raise ValueError("boundary hits are only defined for gamma kernels")
        if not math.isfinite(atol) or not 0.0 <= atol < 0.5:
            raise ValueError(f"atol must be finite and in [0, 0.5), got {atol}")
        shape, scale = self.get_gamma_parameters()
        shape_lower, shape_upper = self.family.gamma_shape_bounds
        scale_lower, scale_upper = self.family.gamma_scale_bounds
        shape_coordinate = (shape - shape_lower) / (shape_upper - shape_lower)
        scale_coordinate = (scale - scale_lower) / (scale_upper - scale_lower)
        return {
            "shape_lower": shape_coordinate <= atol,
            "shape_upper": shape_coordinate >= 1.0 - atol,
            "scale_lower": scale_coordinate <= atol,
            "scale_upper": scale_coordinate >= 1.0 - atol,
        }

    def __repr__(self) -> str:
        return (
            f"ObservationKernel({self.family.module_name}, "
            f"length={self.kernel_length}, "
            f"gamma({self.gamma_shape}, {self.gamma_scale}), "
            f"learnable={self.learnable}, parameterization={self.parameterization})"
        )


class MLPKernel(nn.Module):
    """MLP over causal [B, T, K] windows of a latent source.

    With ``constant_input`` each window also has one input that is always one.
    """

    def __init__(
        self,
        kernel_length: int = 21,
        hidden_dim: int = 32,
        constant_input: bool = False,
    ):
        super().__init__()
        self.kernel_length = kernel_length
        self.constant_input = constant_input
        in_dim = kernel_length + (1 if constant_input else 0)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        _small_xavier_linear(self.mlp[0], gain=0.1)  # type: ignore[arg-type]
        # Zero-init final layer for conservative startup
        nn.init.zeros_(self.mlp[-1].weight)  # type: ignore[union-attr]
        nn.init.zeros_(self.mlp[-1].bias)  # type: ignore[union-attr]

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        with _autocast_disabled_for(source):
            padded = F.pad(source.float(), (self.kernel_length - 1, 0))
            windows = padded.unfold(1, self.kernel_length, 1)  # [B, T, K]
            if self.constant_input:
                ones = windows.new_ones(*windows.shape[:2], 1)
                windows = torch.cat([windows, ones], dim=-1)
            output = self.mlp(windows).squeeze(-1)
        return output.to(source.dtype)  # [B, T]


class ObservationHead(nn.Module):
    """Observation head of one target, in log1p(per-100k) target space.

    The head reads a latent source as population fractions (N = 1) through
    its kernel, a learnable positive scale and log1p. That is the mechanistic
    path. An optional residual from the observation context adds to it:

        pred = log1p(sum_window(kernel(source) × 100,000 × scale))
               + alpha × residual(obs_context)

    A clinical target uses ``DELAY_KERNEL``; wastewater viral load uses
    ``SHEDDING_KERNEL``.

    Args:
        kernel_family: ``DELAY_KERNEL`` or ``SHEDDING_KERNEL``.
        kernel_length: Length of the kernel.
        gamma_shape: Gamma shape prior of the kernel.
        gamma_scale: Gamma scale prior of the kernel.
        learnable_kernel: If True, the kernel is trainable.
        kernel_parameterization: "simplex", "free" or "gamma"; see
            ``ObservationKernel``.
        kernel_mlp: If True, an MLP over causal windows replaces the kernel.
        scale_init: Initial scale of the per-100k conversion.
        learnable_scale: If True, the scale is trainable.
        residual_dim: Dimension of the observation context for the residual.
        alpha_init: Initial weight of the residual.
        residual_enabled: When False, keep the residual projection but freeze
            its contribution at zero.
        mechanistic_enabled: When False, the mechanistic log location is an
            exact zero, so the prediction is the (anchored) residual alone. The
            kernel and scale stay present but receive no gradient.
        delta_forecasting: Anchor the forecast on the last observed value.
        anchor_mode: Anchor mode; "disabled" turns anchoring off.
        distribution_scale_init: Initial predictive scale.
        distribution_scale_floor: Constant floor of the predictive scale.
        count_step_scale_floor: Fraction of the log1p(per-100k) value of one
            count in the target region used as a population-dependent floor of
            the predictive scale. Zero keeps the constant floor.
        censored_location: The predictive distribution is a Normal censored at
            zero.
        aggregation_window: Output k is the scaled source summed over steps
            k..k+window-1, so the source must extend window-1 steps past the
            last output.
    """

    def __init__(
        self,
        kernel_family: KernelFamily = DELAY_KERNEL,
        kernel_length: int = 21,
        gamma_shape: float = 5.0,
        gamma_scale: float = 2.0,
        learnable_kernel: bool = True,
        kernel_parameterization: str = "simplex",
        kernel_mlp: bool = False,
        scale_init: float = 1.0,
        learnable_scale: bool = True,
        residual_dim: int = 0,
        alpha_init: float = 0.1,
        residual_enabled: bool = True,
        mechanistic_enabled: bool = True,
        delta_forecasting: bool = False,
        anchor_mode: str = "last_valid_step",
        distribution_scale_init: float = 0.3,
        distribution_scale_floor: float = 1.0e-3,
        count_step_scale_floor: float = 0.0,
        censored_location: bool = False,
        aggregation_window: int = 1,
    ):
        super().__init__()

        if aggregation_window < 1:
            raise ValueError(
                f"aggregation_window must be >= 1, got {aggregation_window}"
            )
        self.aggregation_window = aggregation_window
        self.delta_forecasting = delta_forecasting
        self.anchor_mode = anchor_mode
        self.distribution_scale_floor = float(distribution_scale_floor)
        self.count_step_scale_floor = float(count_step_scale_floor)
        self.censored_location = censored_location
        if distribution_scale_init <= 0:
            raise ValueError("distribution_scale_init must be positive")
        if distribution_scale_floor <= 0:
            raise ValueError("distribution_scale_floor must be positive")
        if not math.isfinite(self.count_step_scale_floor) or (
            self.count_step_scale_floor < 0
        ):
            raise ValueError("count_step_scale_floor must be finite and non-negative")

        # The kernel name is part of the checkpoint keys: "delay_kernel" or
        # "shedding_conv".
        self._kernel_name = kernel_family.module_name
        kernel: ObservationKernel | MLPKernel
        if kernel_mlp:
            kernel = MLPKernel(
                kernel_length=kernel_length,
                hidden_dim=32,
                constant_input=kernel_family.mlp_constant_input,
            )
        else:
            kernel = ObservationKernel(
                family=kernel_family,
                kernel_length=kernel_length,
                gamma_shape=gamma_shape,
                gamma_scale=gamma_scale,
                learnable=learnable_kernel,
                parameterization=kernel_parameterization,
            )
        self.add_module(self._kernel_name, kernel)

        # Learnable scale for per-100k conversion (constrained positive)
        if learnable_scale:
            self.scale = nn.Parameter(torch.log(model_scalar(scale_init)))
        else:
            self.register_buffer("scale", model_scalar(scale_init))
        self.learnable_scale = learnable_scale

        # Residual projections always exist when context is available. Disabling a
        # head freezes its zero-valued contribution without changing downstream
        # parameter initialization or predictive-scale conditioning.
        self.use_residual = residual_dim > 0
        if self.use_residual:
            self.residual_proj = nn.Linear(residual_dim, 1)
            _small_xavier_linear(self.residual_proj, gain=0.1)
            if learnable_scale and residual_enabled:
                self.alpha = nn.Parameter(model_scalar(alpha_init))
            else:
                self.register_buffer(
                    "alpha", model_scalar(alpha_init if residual_enabled else 0.0)
                )
        else:
            self.residual_proj = None
            self.alpha = None
        # Immutable static disable: survives checkpoint alpha state loading.
        self._residual_location_enabled = residual_enabled
        self._mechanistic_enabled = mechanistic_enabled
        self.register_buffer(
            "_residual_max_log_location_fraction",
            model_scalar(_RESIDUAL_LOG_LOCATION_FRACTION_UNBOUNDED),
            persistent=False,
        )

        self.log_distribution_scale = nn.Parameter(
            torch.log(
                model_scalar(
                    max(distribution_scale_init - distribution_scale_floor, _KERNEL_EPS)
                )
            )
        )
        if residual_dim > 0:
            self.distribution_scale_proj = nn.Linear(residual_dim, 1)
            _init_distribution_scale_proj(
                self.distribution_scale_proj,
                scale_init=distribution_scale_init,
                scale_floor=distribution_scale_floor,
            )
        else:
            self.distribution_scale_proj = None

        logger.info(
            f"Initialized ObservationHead({self._kernel_name}): "
            f"scale_init={scale_init}, learnable_scale={learnable_scale}, "
            f"residual_location_enabled={self._residual_location_enabled}, "
            f"residual_projection_present={self.residual_proj is not None}, "
            f"delta_forecasting={self.delta_forecasting}, anchor_mode={self.anchor_mode}"
        )

    @property
    def kernel(self) -> ObservationKernel | MLPKernel:
        """The delay or shedding kernel, or the MLP that replaces it."""
        kernel = self._modules[self._kernel_name]
        assert isinstance(kernel, ObservationKernel | MLPKernel)
        return kernel

    def forward(
        self,
        I_trajectory: torch.Tensor,
        obs_context: torch.Tensor | None = None,
        last_observed: torch.Tensor | None = None,
        last_observed_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the predicted log1p(per-100k) location ``[B, T]``."""
        return self.forward_components(
            I_trajectory=I_trajectory,
            obs_context=obs_context,
            last_observed=last_observed,
            last_observed_mask=last_observed_mask,
        )["loc"]

    def forward_components(
        self,
        I_trajectory: torch.Tensor,
        obs_context: torch.Tensor | None = None,
        last_observed: torch.Tensor | None = None,
        last_observed_mask: torch.Tensor | None = None,
        origin_index: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Return the full, mechanistic-only, and residual prediction components.

        ``I_trajectory`` is the latent source. It may start ``origin_index``
        steps before the forecast origin. The prediction covers the steps from
        the origin on; ``mechanistic_rollforward`` is the unanchored mechanistic
        log location of every step.
        """
        out_dtype = I_trajectory.dtype
        with _autocast_disabled_for(I_trajectory):
            convolved = self.kernel(I_trajectory.to(torch.float32))
            per_100k = convolved * 100_000.0
            scale = self.get_scale()
            if scale.dtype != per_100k.dtype:
                scale = scale.to(per_100k.dtype)
            scaled = per_100k * scale
            if self.aggregation_window > 1:
                scaled = scaled.unfold(1, self.aggregation_window, 1).sum(dim=-1)
            scaled = torch.nan_to_num(
                scaled,
                nan=0.0,
                posinf=_OBS_CLAMP_MAX,
                neginf=0.0,
            ).clamp(min=0.0, max=_OBS_CLAMP_MAX)
            mechanistic_rollforward = torch.log1p(scaled)
            if not self._mechanistic_enabled:
                mechanistic_rollforward = torch.zeros_like(mechanistic_rollforward)
        mechanistic_raw = mechanistic_rollforward[:, origin_index:]

        # Pre-bound residual raw: the parameter-side intermediate probed by
        # pathway-gradient telemetry. A statically disabled head contributes
        # an exact zero regardless of any loaded alpha state.
        residual_raw = torch.zeros_like(mechanistic_raw)
        if (
            self._residual_location_enabled
            and self.use_residual
            and obs_context is not None
            and self.residual_proj is not None
        ):
            residual = self.residual_proj(obs_context).squeeze(-1)
            if residual.dtype != mechanistic_raw.dtype:
                residual = residual.to(mechanistic_raw.dtype)
            alpha = self.get_alpha()
            if alpha is not None:
                if alpha.dtype != mechanistic_raw.dtype:
                    alpha = alpha.to(mechanistic_raw.dtype)
                residual_raw = alpha * residual

        components = _compose_observation_prediction(
            mechanistic_raw=mechanistic_raw,
            residual_raw=residual_raw,
            delta_forecasting=self.delta_forecasting,
            anchor_mode=self.anchor_mode,
            last_observed=last_observed,
            last_observed_mask=last_observed_mask,
            censored_location=self.censored_location,
        )
        _bound_composed_residual(
            components,
            self.get_buffer("_residual_max_log_location_fraction"),
        )
        _split_distribution_location(components, self.censored_location)
        output_components = {
            key: value if value.dtype == out_dtype else value.to(out_dtype)
            for key, value in components.items()
        }
        output_components["residual_input"] = residual_raw
        output_components["mechanistic_rollforward"] = mechanistic_rollforward
        return output_components

    def forward_distribution(
        self,
        I_trajectory: torch.Tensor,
        obs_context: torch.Tensor | None = None,
        last_observed: torch.Tensor | None = None,
        last_observed_mask: torch.Tensor | None = None,
        origin_index: int = 0,
        population: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return predictive distribution parameters in log1p(per-100k) space."""
        components = self.forward_components(
            I_trajectory=I_trajectory,
            obs_context=obs_context,
            last_observed=last_observed,
            last_observed_mask=last_observed_mask,
            origin_index=origin_index,
        )
        loc = components["distribution_loc"]
        scale = self.get_distribution_scale(
            obs_context=obs_context, like=loc, population=population
        )
        return {**components, "scale": scale}

    def get_scale(self) -> torch.Tensor:
        """Get positive scale parameter."""
        if self.learnable_scale:
            return _safe_exp_from_log(self.scale)
        return self.scale.clamp_min(_KERNEL_EPS)

    def get_alpha(self) -> torch.Tensor | None:
        """Get residual weight alpha."""
        if self.alpha is not None and isinstance(self.alpha, nn.Parameter):
            return torch.nan_to_num(
                self.alpha,
                nan=0.0,
                posinf=1.0,
                neginf=-1.0,
            )
        return self.alpha

    def set_residual_max_log_location_fraction(
        self,
        max_log_location_fraction: float | None,
    ) -> None:
        """Set this head's residual log-location budget.

        ``None`` restores the unrestricted legacy residual, ``0.0`` is an
        exact lockout, and values in ``(0, 1]`` cap the residual contribution
        relative to the mechanistic log-location magnitude. This does not
        change ``residual_disabled_heads`` semantics: a statically disabled
        head keeps its exact zero contribution even though its projection
        module remains present for structural compatibility.

        The budget is relative to the mechanistic log location, so a head
        without the mechanistic path rejects a budget: any finite budget would
        silence its prediction.
        """
        if max_log_location_fraction is None:
            value = _RESIDUAL_LOG_LOCATION_FRACTION_UNBOUNDED
        else:
            if not self._mechanistic_enabled:
                raise ValueError(
                    "A residual log-location budget requires the mechanistic "
                    f"path; ObservationHead({self._kernel_name}) has it disabled."
                )
            if (
                not math.isfinite(max_log_location_fraction)
                or not 0.0 <= max_log_location_fraction <= 1.0
            ):
                raise ValueError(
                    "residual max_log_location_fraction must be a finite value in "
                    f"[0, 1] or None, got {max_log_location_fraction!r}"
                )
            value = float(max_log_location_fraction)
        buffer = self.get_buffer("_residual_max_log_location_fraction")
        with torch.no_grad():
            buffer.fill_(value)

    def get_distribution_scale(
        self,
        *,
        obs_context: torch.Tensor | None,
        like: torch.Tensor,
        population: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get positive predictive scale aligned to ``like``."""
        floor = self._scale_floor(population)
        if self.distribution_scale_proj is not None and obs_context is not None:
            raw_scale = self.distribution_scale_proj(obs_context).squeeze(-1)
            scale = F.softplus(raw_scale.float()) + floor
        else:
            base = _safe_exp_from_log(self.log_distribution_scale).to(like.dtype)
            scale = (base + floor).expand_as(like)
        return scale.to(like.dtype)

    def _scale_floor(self, population: torch.Tensor | None) -> torch.Tensor | float:
        """Scale floor: the constant floor, or one per sample ``[B, 1]``.

        A count of one in a region of ``N`` residents is ``log1p(100000 / N)`` in
        target space, so a forecast sitting on zero with a collapsed scale misses
        the next single count by that distance. Flooring the scale at a fraction
        ``f`` of the count step bounds that miss at ``1 / f`` standard deviations
        for every population.
        """
        if self.count_step_scale_floor == 0.0:
            return self.distribution_scale_floor
        if population is None:
            raise ValueError("count_step_scale_floor requires the target population")
        count_step = torch.log1p(100_000.0 / population.float().clamp_min(1.0))
        floor = (self.count_step_scale_floor * count_step).clamp_min(
            self.distribution_scale_floor
        )
        return floor.unsqueeze(-1)

    def __repr__(self) -> str:
        return (
            f"ObservationHead(kernel={self.kernel}, "
            f"scale={self.get_scale().item():.4f}, learnable_scale={self.learnable_scale})"
        )
