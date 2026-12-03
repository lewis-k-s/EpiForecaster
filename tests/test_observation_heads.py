"""
Tests for the observation kernel (delay and shedding) and the observation head.

These isolated checks cover mathematical behavior and edge cases that the
bounded training and evaluation test cannot resolve precisely.
"""

import math

import pytest
import torch

from models.configs import ModelVariant, ObservationHeadConfig, SIRPhysicsConfig
from models.epiforecaster import EpiForecaster
from models.kernel_families import DELAY_KERNEL, SHEDDING_KERNEL, KernelFamily
from models.observation_heads import (
    ObservationHead,
    ObservationKernel,
    _inverse_bounded_sigmoid,
)

# The kernel family of each target's observation head.
TARGET_FAMILIES = {
    "ww": SHEDDING_KERNEL,
    "hosp": DELAY_KERNEL,
    "cases": DELAY_KERNEL,
    "deaths": DELAY_KERNEL,
}
TARGETS = list(TARGET_FAMILIES)
FAMILIES = pytest.mark.parametrize(
    "family", [DELAY_KERNEL, SHEDDING_KERNEL], ids=["delay", "shedding"]
)


def _head(target: str, **kwargs: object) -> ObservationHead:
    """Build the observation head of ``target`` with test settings."""
    return ObservationHead(kernel_family=TARGET_FAMILIES[target], **kwargs)  # type: ignore[arg-type]


def _rand_tensor(*shape):
    """Create random tensor with model dtype."""
    return torch.rand(*shape, dtype=torch.float32)


def _zeros_tensor(*shape):
    """Create zeros tensor with model dtype."""
    return torch.zeros(*shape, dtype=torch.float32)


def _ones_tensor(*shape):
    """Create ones tensor with model dtype."""
    return torch.ones(*shape, dtype=torch.float32)


class TestKernelBasics:
    """Basic functionality tests for ObservationKernel."""

    @FAMILIES
    def test_free_parameterization_preserves_signed_weights(self, family):
        """Free kernels should expose raw signed weights instead of simplex weights."""
        kernel = ObservationKernel(
            family, kernel_length=3, learnable=True, parameterization="free"
        )

        with torch.no_grad():
            kernel.kernel.copy_(
                torch.tensor([-0.5, 0.25, 1.5], dtype=kernel.kernel.dtype)
            )

        weights = kernel.get_kernel_weights()
        expected = torch.tensor([-0.5, 0.25, 1.5], dtype=weights.dtype)

        assert torch.allclose(weights, expected)

    @FAMILIES
    def test_mean_delay_requires_simplex_kernel(self, family):
        """Mean delay is only well-defined for normalized positive kernels."""
        kernel = ObservationKernel(
            family, kernel_length=5, learnable=True, parameterization="free"
        )

        with pytest.raises(ValueError, match="only defined for normalized kernels"):
            kernel.get_mean_delay()

    def test_shedding_kernel_starts_from_fixed_profile(self):
        """Non-Gamma shedding kernels ignore the prior; delay kernels use it."""
        shedding = ObservationKernel(
            SHEDDING_KERNEL,
            kernel_length=14,
            gamma_shape=2.0,
            gamma_scale=6.0,
            learnable=False,
        )
        other_prior = ObservationKernel(
            SHEDDING_KERNEL,
            kernel_length=14,
            gamma_shape=9.0,
            gamma_scale=1.0,
            learnable=False,
        )
        delay = ObservationKernel(
            DELAY_KERNEL,
            kernel_length=14,
            gamma_shape=3.0,
            gamma_scale=2.0,
            learnable=False,
        )

        weights = shedding.get_kernel_weights()
        assert torch.equal(weights, other_prior.get_kernel_weights())
        # The fixed profile is Gamma(3, 2): its mode is lag 4.
        assert int(torch.argmax(weights)) == 4
        assert torch.allclose(weights, delay.get_kernel_weights(), atol=1e-6)

    @pytest.mark.parametrize(
        ("family", "expected"),
        [(DELAY_KERNEL, False), (SHEDDING_KERNEL, True)],
        ids=["delay", "shedding"],
    )
    def test_sensitivity_buffer_follows_family(self, family, expected):
        """Only the shedding kernel keeps the constant checkpoint buffer."""
        kernel = ObservationKernel(family, kernel_length=5, learnable=False)

        assert ("sensitivity_scale" in kernel.state_dict()) is expected
        if expected:
            assert kernel.get_buffer("sensitivity_scale").item() == 1.0


class TestKernelCausality:
    """Tests for causal properties (no future leakage)."""

    @FAMILIES
    def test_causality_zero_initial_conditions(self, family):
        """Test that output at t=0 only depends on I_0 (no future info)."""
        kernel = ObservationKernel(family, kernel_length=5, learnable=False)

        # Create trajectory with all zeros except at position 5
        source = _zeros_tensor(1, 10)
        source[0, 5] = 100.0

        output = kernel(source)

        # The impulse at t=5 should only affect outputs t >= 5
        assert torch.all(output[0, 0:5] < 1e-6)
        assert output[0, 5:].sum() > 1e-3

    @FAMILIES
    def test_impulse_response_matches_forward_kernel_order(self, family):
        """An impulse should reproduce the kernel in increasing lag order."""
        kernel = ObservationKernel(
            family,
            kernel_length=7,
            gamma_shape=3.0,
            gamma_scale=1.0,
            learnable=False,
        )

        source = _zeros_tensor(1, 20)
        source[0, 5] = 1.0

        output = kernel(source)
        weights = kernel.get_kernel_weights()

        assert torch.allclose(
            output[0, 5 : 5 + kernel.kernel_length],
            weights,
            atol=1e-6,
        )


class TestKernelGradients:
    """Tests for gradient flow."""

    @FAMILIES
    def test_learnable_kernel_sanitizes_non_finite_logits(self, family):
        """NaN/Inf kernel logits should not create non-finite forward/backward values."""
        kernel = ObservationKernel(family, kernel_length=7, learnable=True)
        with torch.no_grad():
            kernel.kernel[0] = torch.tensor(float("nan"), dtype=kernel.kernel.dtype)
            kernel.kernel[1] = torch.tensor(float("inf"), dtype=kernel.kernel.dtype)
            kernel.kernel[2] = torch.tensor(float("-inf"), dtype=kernel.kernel.dtype)

        source = _rand_tensor(2, 10).requires_grad_(True)
        output = kernel(source)
        assert torch.isfinite(output).all()

        loss = output.sum()
        loss.backward()
        assert kernel.kernel.grad is not None
        assert torch.isfinite(kernel.kernel.grad).all()
        assert not torch.all(kernel.kernel.grad == 0)

    @FAMILIES
    def test_frozen_kernel_has_no_parameters(self, family):
        """A frozen kernel is a buffer; its input still receives gradients."""
        kernel = ObservationKernel(family, kernel_length=5, learnable=False)

        source = (_rand_tensor(2, 10) * 100).requires_grad_(True)
        kernel(source).sum().backward()

        assert not isinstance(kernel.kernel, torch.nn.Parameter)
        assert list(kernel.parameters()) == []
        assert source.grad is not None


# Per family: Gamma prior, kernel length, and the expected mean and std delay.
_GAMMA_PRIORS = {
    "delay": (DELAY_KERNEL, 12.25, 4.0 / 7.0, 21, 7.0, 2.0),
    # Literature anchor: mean 12 d, CV 0.7 -> std 8.4 d.
    "shedding": (SHEDDING_KERNEL, 2.0, 6.0, 35, 12.0, 8.4),
}
GAMMA_PRIORS = pytest.mark.parametrize("prior", list(_GAMMA_PRIORS))


def _gamma_kernel(
    family: KernelFamily, *, learnable: bool = True, **kwargs: object
) -> ObservationKernel:
    return ObservationKernel(
        family,
        learnable=learnable,
        parameterization="gamma",
        **kwargs,  # type: ignore[arg-type]
    )


class TestKernelGamma:
    """Two-parameter learnable Gamma delay and shedding kernels."""

    @GAMMA_PRIORS
    def test_gamma_learns_exactly_two_parameters(self, prior):
        family, shape, scale, length, _, _ = _GAMMA_PRIORS[prior]
        kernel = _gamma_kernel(
            family, kernel_length=length, gamma_shape=shape, gamma_scale=scale
        )

        named = dict(kernel.named_parameters())
        assert set(named) == {"gamma_shape_raw", "gamma_scale_raw"}
        assert all(parameter.numel() == 1 for parameter in named.values())

    @GAMMA_PRIORS
    def test_gamma_kernel_normalized_and_prior_matched(self, prior):
        family, shape, scale, length, mean, std = _GAMMA_PRIORS[prior]
        kernel = _gamma_kernel(
            family, kernel_length=length, gamma_shape=shape, gamma_scale=scale
        )

        weights = kernel.get_kernel_weights()
        assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)
        assert (weights >= 0).all()

        assert kernel.get_gamma_parameters() == (
            pytest.approx(shape),
            pytest.approx(scale),
        )
        assert kernel.get_mean_delay() == pytest.approx(mean, abs=1.5)
        assert kernel.get_delay_std() == pytest.approx(std, abs=2.0)

    @GAMMA_PRIORS
    def test_gamma_frozen_buffer_matches_learnable_initialization(self, prior):
        family, shape, scale, length, _, _ = _GAMMA_PRIORS[prior]
        settings = {"kernel_length": length, "gamma_shape": shape, "gamma_scale": scale}
        frozen = _gamma_kernel(family, learnable=False, **settings)
        learnable = _gamma_kernel(family, **settings)

        assert not hasattr(frozen, "gamma_shape_raw")
        assert not hasattr(frozen, "kernel")
        assert "gamma_kernel" in frozen.state_dict()
        assert torch.allclose(
            frozen.get_kernel_weights(), learnable.get_kernel_weights()
        )
        assert frozen.get_gamma_parameters() == (
            pytest.approx(shape),
            pytest.approx(scale),
        )

    @GAMMA_PRIORS
    def test_frozen_gamma_rejects_simplex_checkpoint_state(self, prior):
        family, shape, scale, length, _, _ = _GAMMA_PRIORS[prior]
        simplex = ObservationKernel(family, kernel_length=length, learnable=False)
        gamma = _gamma_kernel(
            family,
            learnable=False,
            kernel_length=length,
            gamma_shape=shape,
            gamma_scale=scale,
        )

        with pytest.raises(RuntimeError, match="Missing key"):
            gamma.load_state_dict(simplex.state_dict())

    @GAMMA_PRIORS
    def test_gamma_causality_no_future_leakage(self, prior):
        family, shape, scale, _, _, _ = _GAMMA_PRIORS[prior]
        kernel = _gamma_kernel(
            family, kernel_length=5, gamma_shape=shape, gamma_scale=scale
        )

        base = _rand_tensor(1, 12)
        perturbed = base.clone()
        perturbed[0, -1] += 10.0

        out_base = kernel(base)
        out_perturbed = kernel(perturbed)

        assert out_base.shape == base.shape
        assert torch.allclose(out_base[0, :-1], out_perturbed[0, :-1])

    @GAMMA_PRIORS
    def test_gamma_gradient_flows_to_both_parameters(self, prior):
        family, shape, scale, _, _, _ = _GAMMA_PRIORS[prior]
        kernel = _gamma_kernel(
            family, kernel_length=7, gamma_shape=shape, gamma_scale=scale
        )

        source = _rand_tensor(2, 10).requires_grad_(True)
        kernel(source).sum().backward()

        assert kernel.gamma_shape_raw.grad is not None
        assert kernel.gamma_scale_raw.grad is not None
        assert torch.isfinite(kernel.gamma_shape_raw.grad).all()
        assert torch.isfinite(kernel.gamma_scale_raw.grad).all()
        assert source.grad is not None
        assert torch.isfinite(source.grad).all()

    @GAMMA_PRIORS
    def test_gamma_smooth_bounds_remain_open_at_extreme_coordinates(self, prior):
        family, shape, scale, length, _, _ = _GAMMA_PRIORS[prior]
        for raw_value in (-20.0, 20.0):
            kernel = _gamma_kernel(
                family, kernel_length=length, gamma_shape=shape, gamma_scale=scale
            )
            with torch.no_grad():
                kernel.gamma_shape_raw.fill_(raw_value)
                kernel.gamma_scale_raw.fill_(raw_value)

            shape_value, scale_value = kernel.get_gamma_parameters()
            assert (
                family.gamma_shape_bounds[0]
                < shape_value
                < family.gamma_shape_bounds[1]
            )
            assert (
                family.gamma_scale_bounds[0]
                < scale_value
                < family.gamma_scale_bounds[1]
            )
            weights = kernel.get_kernel_weights()
            assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)
            output = kernel(_rand_tensor(1, 40))
            assert torch.isfinite(output).all()

    @GAMMA_PRIORS
    def test_gamma_sanitizes_non_finite_parameters(self, prior):
        family, shape, scale, _, _, _ = _GAMMA_PRIORS[prior]
        kernel = _gamma_kernel(
            family, kernel_length=7, gamma_shape=shape, gamma_scale=scale
        )
        with torch.no_grad():
            kernel.gamma_shape_raw.fill_(float("nan"))
            kernel.gamma_scale_raw.fill_(float("inf"))

        weights = kernel.get_kernel_weights()
        assert torch.isfinite(weights).all()
        assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-6)

        source = _rand_tensor(2, 10).requires_grad_(True)
        output = kernel(source)
        assert torch.isfinite(output).all()
        output.sum().backward()
        assert torch.isfinite(kernel.gamma_shape_raw.grad).all()
        assert torch.isfinite(kernel.gamma_scale_raw.grad).all()

    @GAMMA_PRIORS
    @pytest.mark.parametrize("raw_value", [-12.0, 12.0])
    def test_gamma_gradients_remain_nonzero_near_both_limits(self, prior, raw_value):
        family, shape, scale, length, _, _ = _GAMMA_PRIORS[prior]
        kernel = _gamma_kernel(
            family, kernel_length=length, gamma_shape=shape, gamma_scale=scale
        )
        with torch.no_grad():
            kernel.gamma_shape_raw.fill_(raw_value)
            kernel.gamma_scale_raw.fill_(raw_value)

        positions = torch.arange(length, dtype=torch.float32)
        loss = (kernel.get_kernel_weights() * positions.square()).sum()
        loss.backward()

        for parameter in (kernel.gamma_shape_raw, kernel.gamma_scale_raw):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().item() > 0.0

    @FAMILIES
    def test_gamma_diagnostics_reject_other_parameterizations(self, family):
        kernel = ObservationKernel(family, kernel_length=5, learnable=True)

        with pytest.raises(ValueError, match="only defined for gamma kernels"):
            kernel.get_gamma_parameters()
        with pytest.raises(ValueError, match="only defined for gamma kernels"):
            kernel.get_gamma_boundary_hits()

    @GAMMA_PRIORS
    def test_gamma_boundary_hits_report_open_interval_proximity(self, prior):
        family, shape, scale, length, _, _ = _GAMMA_PRIORS[prior]
        cases = [
            ("gamma_shape_raw", -12.0, "shape_lower"),
            ("gamma_shape_raw", 12.0, "shape_upper"),
            ("gamma_scale_raw", -12.0, "scale_lower"),
            ("gamma_scale_raw", 12.0, "scale_upper"),
        ]
        for raw_name, raw_value, expected_key in cases:
            kernel = _gamma_kernel(
                family, kernel_length=length, gamma_shape=shape, gamma_scale=scale
            )
            with torch.no_grad():
                getattr(kernel, raw_name).fill_(raw_value)
            hits = kernel.get_gamma_boundary_hits(atol=1.0e-5)
            assert hits[expected_key] is True, (raw_name, expected_key)
            assert sum(hits.values()) == 1

    def test_gamma_boundary_hits_use_wastewater_scale_box(self):
        kernel = _gamma_kernel(SHEDDING_KERNEL, kernel_length=21)

        # A clinical-scale prior is far inside the wider wastewater scale box.
        with torch.no_grad():
            kernel.gamma_scale_raw.fill_(
                _inverse_bounded_sigmoid(1.0, lower=0.2, upper=15.0)
            )
        assert not any(kernel.get_gamma_boundary_hits(atol=1.0e-5).values())


@pytest.mark.parametrize("target", TARGETS)
class TestObservationHead:
    """Tests for the observation head of each target."""

    def test_kernel_has_the_target_checkpoint_name(self, target):
        head = _head(target, kernel_length=5, learnable_kernel=False)
        family = TARGET_FAMILIES[target]

        assert head.kernel is head.get_submodule(family.module_name)
        assert any(
            key.startswith(f"{family.module_name}.") for key in head.state_dict()
        )

    def test_mlp_kernel_output_matches_source_length(self, target):
        head = _head(target, kernel_mlp=True, kernel_length=7)
        infections = _rand_tensor(3, 29) * 0.1

        output = head(infections)

        assert output.shape == infections.shape
        assert torch.isfinite(output).all()
        expected_inputs = 8 if TARGET_FAMILIES[target].mlp_constant_input else 7
        assert head.kernel.mlp[0].in_features == expected_inputs

    def test_scale_effect(self, target):
        """Test that scale parameter scales output correctly."""
        heads = [
            _head(
                target,
                kernel_length=7,
                learnable_kernel=False,
                scale_init=scale_init,
                learnable_scale=False,
            )
            for scale_init in (0.5, 2.0)
        ]
        source = _rand_tensor(1, 10) * 0.1  # Fractions

        output_low, output_high = (head(source) for head in heads)

        assert output_high.sum() > output_low.sum()

    def test_log1p_output_range(self, target):
        """Test that output is in log1p space (non-negative)."""
        head = _head(target)

        output = head(_rand_tensor(2, 10) * 0.1)

        assert torch.all(output >= 0)

    def test_residual_path_starts_neutral(self, target):
        """Zero-initialized residual projection should not affect startup output."""
        head = _head(target, residual_dim=4, alpha_init=0.2)

        source = _ones_tensor(2, 12) * 0.001
        obs_context = torch.ones(2, 12, 4, dtype=torch.float32) * 0.1

        no_context = head(source, obs_context=None)
        with_context = head(source, obs_context=obs_context)
        # Relaxed tolerance for small random init in residual_proj
        assert torch.allclose(no_context, with_context, atol=1e-2)

    @pytest.mark.device
    def test_forward_on_accelerator_after_module_transfer(
        self, target, accelerator_device
    ):
        """Observation head params/buffers follow module transfer to accelerator."""
        head = _head(
            target,
            learnable_kernel=False,
            learnable_scale=False,
            residual_dim=4,
        ).to(accelerator_device)

        assert head.scale.device.type == accelerator_device.type
        assert head.alpha is not None
        assert head.alpha.device.type == accelerator_device.type
        for buffer in head.kernel.buffers():
            assert buffer.device.type == accelerator_device.type

        source = _rand_tensor(2, 12).to(accelerator_device) * 0.1
        obs_context = _rand_tensor(2, 12, 4).to(accelerator_device)

        output = head(source, obs_context)

        assert output.device.type == accelerator_device.type
        assert torch.isfinite(output).all()

    def test_delta_forecasting_uses_explicit_mask(self, target):
        """Anchoring should follow the provided mask rather than value finiteness."""
        head = _head(
            target,
            learnable_kernel=False,
            learnable_scale=False,
            delta_forecasting=True,
        )
        source = _ones_tensor(1, 6) * 0.001

        anchored = head(
            source,
            last_observed=torch.tensor([2.0]),
            last_observed_mask=torch.tensor([1.0]),
        )
        unanchored = head(
            source,
            last_observed=torch.tensor([2.0]),
            last_observed_mask=torch.tensor([0.0]),
        )

        assert anchored[0, 0].item() == pytest.approx(2.0, abs=1e-6)
        assert torch.allclose(unanchored, head(source))

    def test_delta_forecasting_can_be_disabled_even_with_anchor_inputs(self, target):
        head = _head(
            target,
            learnable_kernel=False,
            learnable_scale=False,
            delta_forecasting=True,
            anchor_mode="disabled",
        )
        source = _ones_tensor(1, 6) * 0.001
        output = head(
            source,
            last_observed=torch.tensor([5.0]),
            last_observed_mask=torch.tensor([1.0]),
        )
        assert torch.allclose(output, head(source))

    def test_distribution_exposes_exact_anchored_path_decomposition(self, target):
        head = _head(
            target,
            kernel_length=3,
            learnable_kernel=False,
            residual_dim=1,
            alpha_init=1.0,
            delta_forecasting=True,
        )
        assert head.residual_proj is not None
        with torch.no_grad():
            head.residual_proj.weight.fill_(1.0)
            head.residual_proj.bias.zero_()

        trajectory = torch.tensor([[0.001, 0.002, 0.004, 0.003]])
        context = torch.tensor([[[0.0], [0.5], [-0.25], [1.0]]])
        anchor = torch.tensor([2.0])
        anchor_mask = torch.tensor([1.0])
        distribution = head.forward_distribution(
            trajectory,
            obs_context=context,
            last_observed=anchor,
            last_observed_mask=anchor_mask,
        )
        residual_disabled = head(
            trajectory,
            obs_context=None,
            last_observed=anchor,
            last_observed_mask=anchor_mask,
        )

        assert torch.allclose(
            distribution["loc"],
            distribution["mechanistic_loc"] + distribution["residual_loc"],
        )
        assert distribution["residual_input"].shape == distribution["loc"].shape
        assert torch.allclose(distribution["mechanistic_loc"], residual_disabled)
        assert torch.allclose(
            head(
                trajectory,
                obs_context=context,
                last_observed=anchor,
                last_observed_mask=anchor_mask,
            ),
            distribution["loc"],
        )

    def test_censored_location_keeps_the_latent_below_zero(self, target):
        def build(censored_location: bool) -> ObservationHead:
            head = _head(
                target,
                kernel_length=3,
                learnable_kernel=False,
                residual_dim=1,
                alpha_init=1.0,
                delta_forecasting=True,
                censored_location=censored_location,
            )
            assert head.residual_proj is not None
            with torch.no_grad():
                head.residual_proj.weight.fill_(1.0)
                head.residual_proj.bias.zero_()
            return head

        trajectory = torch.tensor([[0.001, 0.002, 0.004, 0.003]])
        kwargs = {
            "obs_context": torch.tensor([[[0.0], [-30.0], [-50.0], [1.0]]]),
            "last_observed": torch.tensor([0.2]),
            "last_observed_mask": torch.tensor([1.0]),
        }
        plain = build(False).forward_distribution(trajectory, **kwargs)
        censored = build(True).forward_distribution(trajectory, **kwargs)

        assert torch.equal(plain["distribution_loc"], plain["loc"])
        assert (censored["distribution_loc"][0, 1:3] < 0).all()
        assert torch.equal(censored["loc"], censored["distribution_loc"].clamp_min(0.0))
        # The point prediction and its decomposition are those of the clamped head.
        for key in ("loc", "mechanistic_loc", "residual_loc"):
            assert torch.allclose(censored[key], plain[key])

    def test_count_step_scale_floor_follows_population(self, target):
        trajectory = torch.full((3, 4), 0.001)
        context = torch.zeros(3, 4, 1)
        population = torch.tensor([3_000.0, 100_000.0, 1.0e9])

        def collapsed_scale(count_step_scale_floor: float) -> torch.Tensor:
            head = _head(
                target,
                kernel_length=3,
                learnable_kernel=False,
                residual_dim=1,
                distribution_scale_floor=0.05,
                count_step_scale_floor=count_step_scale_floor,
            )
            assert head.distribution_scale_proj is not None
            with torch.no_grad():
                head.distribution_scale_proj.weight.zero_()
                head.distribution_scale_proj.bias.fill_(-40.0)
            return head.forward_distribution(
                trajectory, obs_context=context, population=population
            )["scale"]

        constant = collapsed_scale(0.0)
        assert torch.allclose(constant, torch.full_like(constant, 0.05))

        scaled = collapsed_scale(0.1)
        # One count is log1p(100000 / N); the largest region falls back to the
        # constant floor.
        expected = torch.tensor(
            [0.1 * math.log1p(100_000 / 3_000), 0.1 * math.log1p(1.0), 0.05]
        )
        assert torch.allclose(scaled, expected.unsqueeze(-1).expand_as(scaled))

    def test_count_step_scale_floor_requires_population(self, target):
        head = _head(target, kernel_length=3, count_step_scale_floor=0.1)
        with pytest.raises(ValueError, match="requires the target population"):
            head.forward_distribution(torch.full((2, 4), 0.001))
        with pytest.raises(ValueError, match="finite and non-negative"):
            _head(target, kernel_length=3, count_step_scale_floor=-0.1)

    def test_zero_infections(self, target):
        """Zero infections give log1p(0) = 0."""
        head = _head(target, learnable_kernel=False, learnable_scale=False)

        output = head(_zeros_tensor(1, 10))

        assert torch.allclose(output, torch.zeros_like(output))

    def test_short_trajectory(self, target):
        """Test with trajectory shorter than kernel length."""
        head = _head(
            target, kernel_length=21, learnable_kernel=False, learnable_scale=False
        )

        output = head(_rand_tensor(1, 5) * 0.1)

        assert output.shape == (1, 5)
        assert torch.isfinite(output).all()


# The settings that differ between targets, as the model gives them with
# anchoring, hosp_week_total and every count-step floor turned on (see
# ``_wired_model``). Deaths are not anchored; wastewater has no count-step
# floor and reads its source through the shedding kernel.
TARGET_SETTINGS: dict[str, dict[str, object]] = {
    "ww": {"delta_forecasting": True, "aggregation_window": 1},
    "hosp": {
        "delta_forecasting": True,
        "aggregation_window": 7,
        "count_step_scale_floor": 0.1,
    },
    "cases": {
        "delta_forecasting": True,
        "aggregation_window": 1,
        "count_step_scale_floor": 0.2,
    },
    "deaths": {
        "delta_forecasting": False,
        "aggregation_window": 1,
        "count_step_scale_floor": 0.3,
    },
}


def _wired_model() -> EpiForecaster:
    """Build a model that turns on every per-target observation head setting."""
    torch.manual_seed(0)
    return EpiForecaster(
        variant_type=ModelVariant(
            cases=True, mobility=False, regions=False, biomarkers=False
        ),
        sir_physics=SIRPhysicsConfig(),
        observation_heads=ObservationHeadConfig(
            delta_forecasting=True,
            hosp_week_total=True,
            count_step_scale_floor_hosp=0.1,
            count_step_scale_floor_cases=0.2,
            count_step_scale_floor_deaths=0.3,
        ),
        temporal_input_dim=9,
        forecast_horizon=7,
        sequence_length=14,
        head_d_model=8,
    )


@pytest.mark.parametrize("target", TARGETS)
class TestPerTargetSettings:
    """The observation head of each target with the settings of that target."""

    def _target_head(self, target: str, **kwargs: object) -> ObservationHead:
        return _head(
            target,
            kernel_length=3,
            learnable_kernel=False,
            residual_dim=1,
            distribution_scale_floor=0.05,
            **{**TARGET_SETTINGS[target], **kwargs},
        )

    def test_model_gives_each_target_its_settings(self, target):
        head = getattr(_wired_model(), f"{target}_head")
        settings = TARGET_SETTINGS[target]

        assert isinstance(head.kernel, ObservationKernel)
        assert head.kernel.family is TARGET_FAMILIES[target]
        assert head.delta_forecasting is settings["delta_forecasting"]
        assert head.aggregation_window == settings["aggregation_window"]
        assert head.count_step_scale_floor == settings.get(
            "count_step_scale_floor", 0.0
        )

    def test_anchor_follows_the_target(self, target):
        head = self._target_head(target)
        window = head.aggregation_window
        source = _ones_tensor(1, 6 + window - 1) * 0.001

        output = head(
            source,
            last_observed=torch.tensor([2.0]),
            last_observed_mask=torch.tensor([1.0]),
        )

        assert output.shape == (1, 6)
        if TARGET_SETTINGS[target]["delta_forecasting"]:
            assert output[0, 0].item() == pytest.approx(2.0, abs=1e-6)
        else:
            assert torch.equal(output, head(source))

    def test_aggregation_window_sums_the_scaled_source(self, target):
        head = self._target_head(target, learnable_scale=False)
        daily = self._target_head(target, learnable_scale=False, aggregation_window=1)
        daily.load_state_dict(head.state_dict())
        window = head.aggregation_window
        source = _rand_tensor(2, 10 + window - 1) * 1e-4

        aggregated = torch.expm1(head.forward_components(source)["mechanistic_loc"])
        per_step = torch.expm1(daily.forward_components(source)["mechanistic_loc"])

        assert aggregated.shape == (2, 10)
        assert torch.allclose(
            aggregated, per_step.unfold(1, window, 1).sum(dim=-1), rtol=1e-4
        )

    def test_count_step_floor_follows_the_target(self, target):
        head = self._target_head(target)
        assert head.distribution_scale_proj is not None
        with torch.no_grad():
            head.distribution_scale_proj.weight.zero_()
            head.distribution_scale_proj.bias.fill_(-40.0)
        window = head.aggregation_window
        population = torch.tensor([3_000.0])

        scale = head.forward_distribution(
            _ones_tensor(1, 4 + window - 1) * 0.001,
            obs_context=torch.zeros(1, 4, 1),
            population=population,
        )["scale"]

        fraction = float(TARGET_SETTINGS[target].get("count_step_scale_floor", 0.0))
        expected = max(0.05, fraction * math.log1p(100_000 / 3_000))
        assert torch.allclose(scale, torch.full_like(scale, expected))


class TestIntegration:
    """Integration tests with realistic scenarios."""

    def test_epidemic_wave_observation(self):
        """Test observing a full epidemic wave."""
        # Simulate SIR-like epidemic wave (fractions, not counts)
        t = torch.arange(60, dtype=torch.float32)
        source = (0.01 * torch.exp(-((t - 30) ** 2) / 200)).unsqueeze(0)

        settings = {
            "kernel_length": 14,
            "scale_init": 1.0,
            "learnable_kernel": False,
            "learnable_scale": False,
        }
        hosp_obs = _head("hosp", **settings)(source)
        ww_obs = _head("ww", **settings)(source)

        hosp_peak = torch.argmax(hosp_obs[0])
        ww_peak = torch.argmax(ww_obs[0])
        infection_peak = torch.argmax(source[0])

        # Hospitalizations should peak later than infections (delay)
        assert hosp_peak > infection_peak
        # Wastewater tracks infections more closely, with some shedding delay.
        assert ww_peak >= infection_peak
