"""The four targets and their facts.

Each target is defined here once: its short and canonical names, its reporting
cadence, whether it has a nowcast and can have an anchor, and its permitted
latent sources. The default latent source is a field of
``ObservationHeadConfig``, not of this table. The batch fields,
supervision keys and model output keys follow from the short name.

This module imports nothing from the project, so every package can use it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObservationTarget:
    """One target that an observation head forecasts and that is scored."""

    # Short name: the observation head, the loss component, GradNorm task and
    # metric keys such as ``mae_hosp_log1p_per_100k``.
    name: str
    # Canonical name: node metrics, granular rows and the aggregate table.
    canonical_name: str
    # Expected interval between observed points, in days.
    cadence_days: int
    # The head forecasts the origin as well as the horizon ([B, H+1]).
    has_nowcast: bool
    # The observation head can anchor its forecast locations to the last
    # observed history value. This is a property of the target, not the
    # effective anchor state: a head anchors only when this value and
    # ``ObservationHeadConfig.delta_forecasting`` are both true.
    anchorable: bool
    # The latent sources that ``relevant_source_<name>`` can select.
    latent_sources: frozenset[str]

    @property
    def history_field(self) -> str:
        """Batch field of the history: [B, L, 3] (value, mask, age), or [B, L]."""
        return f"{self.name}_hist"

    @property
    def target_field(self) -> str:
        """Batch field of the horizon values, [B, H]."""
        return f"{self.name}_target"

    @property
    def target_mask_field(self) -> str:
        """Batch field of the horizon observed mask, [B, H]."""
        return f"{self.name}_target_mask"

    @property
    def mask_key(self) -> str:
        """Key of the observed mask in the supervision targets."""
        return f"{self.name}_mask"

    @property
    def prediction_key(self) -> str:
        """Model output key of the point forecast."""
        return f"pred_{self.name}"


TARGETS: tuple[ObservationTarget, ...] = (
    ObservationTarget(
        name="ww",
        canonical_name="wastewater",
        cadence_days=7,
        has_nowcast=True,
        anchorable=True,
        latent_sources=frozenset({"I", "infection_flow"}),
    ),
    ObservationTarget(
        name="hosp",
        canonical_name="hospitalizations",
        cadence_days=7,
        has_nowcast=True,
        anchorable=True,
        latent_sources=frozenset({"hospitalization_flow", "H"}),
    ),
    ObservationTarget(
        name="cases",
        canonical_name="cases",
        cadence_days=1,
        has_nowcast=True,
        anchorable=True,
        latent_sources=frozenset({"I", "infection_flow"}),
    ),
    # The death flow has no origin step, so deaths have no nowcast and cannot be
    # anchored.
    ObservationTarget(
        name="deaths",
        canonical_name="deaths",
        cadence_days=1,
        has_nowcast=False,
        anchorable=False,
        latent_sources=frozenset({"death_flow", "D"}),
    ),
)
"""The targets in model order: loss components, GradNorm tasks (saved in
checkpoints), log keys."""

TARGET_NAMES: tuple[str, ...] = tuple(target.name for target in TARGETS)

TARGETS_BY_NAME: dict[str, ObservationTarget] = {
    target.name: target for target in TARGETS
}
TARGETS_BY_CANONICAL_NAME: dict[str, ObservationTarget] = {
    target.canonical_name: target for target in TARGETS
}

EVALUATION_TARGETS: tuple[ObservationTarget, ...] = tuple(
    TARGETS_BY_NAME[name] for name in ("hosp", "ww", "cases", "deaths")
)
"""The targets in evaluation order. The node metrics, granular rows, latent
information and aggregate rows keep this order of their earlier outputs."""
