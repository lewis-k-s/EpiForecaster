"""One-off characterization of the four observation heads inside the model.

The test builds small seeded models for several observation-head settings and
compares the state_dict keys and shapes, the parameter order, the output keys,
the outputs and the gradients with a stored golden. It proves that the
observation-head refactor keeps checkpoints and behaviour identical.

Set ``UPDATE_OBSERVATION_HEAD_GOLDEN=1`` to write the golden again.
"""

import os
from pathlib import Path
from typing import Any

import pytest
import torch

from models.configs import ModelVariant, ObservationHeadConfig, SIRPhysicsConfig
from models.epiforecaster import EpiForecaster

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "observation_head_golden.pt"

_SHORT_KERNELS = {
    "kernel_length_ww": 5,
    "kernel_length_hosp": 5,
    "kernel_length_cases": 5,
    "kernel_length_deaths": 5,
}

CASES: dict[str, dict[str, Any]] = {
    "default": {"heads": {}},
    "anchored": {"heads": {"delta_forecasting": True}},
    "incidence": {
        "heads": {
            "delta_forecasting": True,
            "ww_source": "infection_flow",
            "relevant_source_ww": "infection_flow",
            "cases_source": "infection_flow",
            "relevant_source_cases": "infection_flow",
        }
    },
    "censored": {"heads": {"delta_forecasting": True, "censored_location": True}},
    "mechanistic_disabled": {
        "heads": {
            "mechanistic_disabled_heads": ["ww", "deaths"],
            "residual_disabled_heads": ["hosp"],
        }
    },
    "week_total": {"heads": {"delta_forecasting": True, "hosp_week_total": True}},
    "count_floor": {
        "heads": {
            "count_step_scale_floor_hosp": 0.5,
            "count_step_scale_floor_cases": 0.5,
            "count_step_scale_floor_deaths": 0.5,
        }
    },
    "gamma": {
        "heads": {
            "kernel_parameterization_ww": "gamma",
            "learnable_kernel_ww": True,
            "kernel_parameterization_hosp": "gamma",
            "kernel_parameterization_cases": "gamma",
            "kernel_parameterization_deaths": "gamma",
        }
    },
    "frozen_gamma_ww": {
        "heads": {
            "kernel_parameterization_ww": "gamma",
            "learnable_kernel_ww": False,
        }
    },
    "free": {
        "heads": {
            "kernel_parameterization_ww": "free",
            "learnable_kernel_ww": True,
            "kernel_parameterization_hosp": "free",
            "learnable_kernel_hosp": True,
            "kernel_parameterization_cases": "free",
            "kernel_parameterization_deaths": "free",
        }
    },
    "simplex_learnable_ww": {"heads": {"learnable_kernel_ww": True}},
    "mlp": {
        "heads": {
            "kernel_mlp_ww": True,
            "kernel_mlp_hosp": True,
            "kernel_mlp_cases": True,
            "kernel_mlp_deaths": True,
        }
    },
    "frozen_scale": {
        "heads": {
            "learnable_scale_ww": False,
            "learnable_scale_hosp": False,
            "learnable_scale_cases": False,
            "learnable_scale_deaths": False,
        }
    },
    "history_budget": {
        "heads": {"delta_forecasting": True, **_SHORT_KERNELS},
        "history_steps": 7,
        "budget": 0.3,
    },
}


def _run_case(case: dict[str, Any]) -> dict[str, Any]:
    torch.manual_seed(1234)
    model = EpiForecaster(
        variant_type=ModelVariant(
            cases=True, mobility=False, regions=False, biomarkers=True
        ),
        sir_physics=SIRPhysicsConfig(
            rollforward_history_steps=case.get("history_steps", 0)
        ),
        observation_heads=ObservationHeadConfig(obs_context_dim=8, **case["heads"]),
        temporal_input_dim=9,
        biomarkers_dim=5,
        forecast_horizon=7,
        sequence_length=14,
        head_d_model=16,
    )
    model.eval()
    if "budget" in case:
        model.set_observation_residual_max_log_location_fraction(case["budget"])

    generator = torch.Generator().manual_seed(99)
    B, T = 3, 14

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator)

    def history() -> torch.Tensor:
        values = rand(B, T, 3)
        values[:, :, 1] = (values[:, :, 1] > 0.3).float()
        return values

    ww_mask = (rand(B, T) > 0.4).float()
    out = model(
        hosp_hist=history(),
        deaths_hist=history(),
        cases_hist=history(),
        biomarkers_hist=rand(B, T, 5),
        mob_graphs=None,
        target_nodes=torch.zeros(B, dtype=torch.long),
        population=torch.tensor([2500.0, 40000.0, 900000.0]),
        ww_hist=rand(B, T) * 3.0,
        ww_hist_mask=ww_mask,
    )
    loss = sum(
        value.float().square().mean()
        for key, value in out.items()
        if key.startswith(("pred_", "dist_", "mechanistic_", "residual_"))
    )
    assert isinstance(loss, torch.Tensor)
    loss.backward()
    state = model.state_dict()
    return {
        "state_keys": [(key, tuple(value.shape)) for key, value in state.items()],
        "parameter_names": [name for name, _ in model.named_parameters()],
        "output_keys": list(out),
        "outputs": {key: value.detach().clone() for key, value in out.items()},
        "grads": {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and "_head." in name
        },
        "backbone_grad_norm": torch.stack(
            [
                parameter.grad.detach().float().norm()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None and "_head." not in name
            ]
        ),
    }


def _write_golden() -> None:
    golden = {name: _run_case(case) for name, case in CASES.items()}
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(golden, GOLDEN_PATH)


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    if os.environ.get("UPDATE_OBSERVATION_HEAD_GOLDEN") == "1":
        _write_golden()
    return torch.load(GOLDEN_PATH, weights_only=False)


@pytest.mark.epiforecaster
@pytest.mark.parametrize("name", list(CASES))
def test_observation_heads_match_golden(name: str, golden: dict[str, Any]) -> None:
    expected = golden[name]
    actual = _run_case(CASES[name])
    assert actual["state_keys"] == expected["state_keys"]
    assert actual["parameter_names"] == expected["parameter_names"]
    assert actual["output_keys"] == expected["output_keys"]
    for key, value in expected["outputs"].items():
        torch.testing.assert_close(
            actual["outputs"][key], value, rtol=1e-6, atol=1e-7, msg=key
        )
    torch.testing.assert_close(
        actual["backbone_grad_norm"], expected["backbone_grad_norm"], rtol=1e-5, atol=0
    )
    assert set(actual["grads"]) == set(expected["grads"])
    for key, value in expected["grads"].items():
        torch.testing.assert_close(
            actual["grads"][key], value, rtol=1e-5, atol=1e-7, msg=key
        )
