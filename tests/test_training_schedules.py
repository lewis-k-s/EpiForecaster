"""Per-epoch schedules of a training and the startup report."""

from types import SimpleNamespace

import pytest
import torch

from models.configs import ResidualScheduleConfig, TrainingParams
from tests.dataset_test_helpers import make_epi_config
from training.run_setup import startup_report
from training.schedulers import (
    TransitionWarmup,
    curriculum_phase_index,
    residual_schedule_state,
)


def _phases(*bounds: tuple[int, int]) -> list[SimpleNamespace]:
    return [SimpleNamespace(start_epoch=a, end_epoch=b) for a, b in bounds]


def test_curriculum_phase_index() -> None:
    schedule = _phases((0, 2), (2, 5))
    assert [curriculum_phase_index(schedule, epoch) for epoch in range(6)] == [
        0,
        0,
        1,
        1,
        1,
        None,
    ]


def test_transition_warmup_halves_then_restores_the_rate() -> None:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.4)
    warmup = TransitionWarmup(steps=2)

    assert not warmup.start_epoch(optimizer, 0)
    assert not warmup.start_epoch(optimizer, 0)
    # An epoch outside every phase does not change the last phase.
    assert not warmup.start_epoch(optimizer, None)
    optimizer.param_groups[0]["lr"] = 0.2  # decayed by the scheduler
    assert warmup.start_epoch(optimizer, 1)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    warmup.step(optimizer)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    warmup.step(optimizer)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.2)
    warmup.step(optimizer)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.2)


def test_disabled_residual_schedule_is_unrestricted() -> None:
    state = residual_schedule_state(ResidualScheduleConfig(), 3)
    assert state == {
        "enabled": False,
        "phase_index": None,
        "phase_start_epoch": None,
        "phase_end_epoch": None,
        "effective_max_log_location_fraction": None,
    }


def test_enabled_residual_schedule_follows_epochs() -> None:
    schedule = ResidualScheduleConfig(
        enabled=True,
        schedule=[
            {"start_epoch": 0, "end_epoch": 2, "max_log_location_fraction": 0.0},
            {"start_epoch": 2, "end_epoch": 4, "max_log_location_fraction": 0.5},
        ],
    )
    states = [residual_schedule_state(schedule, epoch) for epoch in (0, 2, 9)]
    assert [s["phase_index"] for s in states] == [0, 1, 1]
    assert [s["effective_max_log_location_fraction"] for s in states] == [
        0.0,
        0.5,
        0.5,
    ]
    assert states[1]["phase_start_epoch"] == 2
    assert states[1]["phase_end_epoch"] == 4


def test_startup_report_aligns_labels() -> None:
    config = make_epi_config("data.zarr")
    config.training = TrainingParams()
    lines = startup_report(
        config,
        model_id="m",
        device=torch.device("cpu"),
        split_sizes={"train": (10, 4), "val": (5, 2), "test": (3, 1)},
        cases_dim=3,
        biomarkers_dim=4,
        train_batches=7,
        curriculum=False,
    )
    assert "  Train samples: 10 (4 nodes)" in lines
    assert "  Val samples:   5 (2 nodes)" in lines
    assert "  Test samples:  3 (1 nodes)" in lines
    assert any(line.startswith("    - Hospital:   kernel=") for line in lines)
    assert any(
        line.startswith("    - Deaths:     kernel=") and "gamma=" in line
        for line in lines
    )
    assert lines[0] == lines[-1] == "=" * 60
