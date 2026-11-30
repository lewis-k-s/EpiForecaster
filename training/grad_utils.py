"""Gradient computation and clipping utilities for training."""

from __future__ import annotations

import torch

from utils.log_keys import (
    OBSERVATION_HEADS,
    build_gradnorm_obs_key,
    infer_observation_head_from_name,
)


def should_log_gradnorm_components(step: int, frequency: int) -> bool:
    """Return whether component gradnorm diagnostics should run for this step."""
    return frequency > 0 and (step % frequency == 0 or step == 0)


def compute_gradient_norms_and_clip(
    *,
    grad_norm_groups: dict[str, list[torch.nn.Parameter]],
    model: torch.nn.Module,
    device: torch.device,
    step: int,
    frequency: int,
    clip_value: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute component grad norms and apply clipping in one pass."""
    should_log = should_log_gradnorm_components(step, frequency)

    gnn_sq_sum = torch.tensor(0.0, device=device)
    head_sq_sums = {
        head: torch.tensor(0.0, device=device) for head in OBSERVATION_HEADS
    }
    sird_sq_sum = torch.tensor(0.0, device=device)
    encoder_sq_sum = torch.tensor(0.0, device=device)
    other_sq_sum = torch.tensor(0.0, device=device)
    global_sq_sum = torch.tensor(0.0, device=device)

    for group_name, params in grad_norm_groups.items():
        for param in params:
            if param.grad is None:
                continue

            sq_norm = param.grad.detach().pow(2).sum()
            global_sq_sum += sq_norm

            if should_log:
                if group_name == "mobility_gnn":
                    gnn_sq_sum += sq_norm
                elif group_name.startswith("observation_head_"):
                    head_name = group_name.removeprefix("observation_head_")
                    if head_name in head_sq_sums:
                        head_sq_sums[head_name] += sq_norm
                    else:
                        other_sq_sum += sq_norm
                elif group_name == "sird":
                    sird_sq_sum += sq_norm
                elif group_name == "backbone":
                    encoder_sq_sum += sq_norm
                else:
                    other_sq_sum += sq_norm

    global_norm = global_sq_sum.sqrt()

    if global_norm > clip_value:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=clip_value, foreach=True
        )

    norms_dict: dict[str, float] = {}
    if should_log:
        norms_dict = {
            "gradnorm_sird_physics": float(sird_sq_sum.sqrt().item()),
            "gradnorm_backbone_encoder": float(encoder_sq_sum.sqrt().item()),
            "gradnorm_mobility_gnn": float(gnn_sq_sum.sqrt().item()),
            "gradnorm_other": float(other_sq_sum.sqrt().item()),
            build_gradnorm_obs_key("ww"): float(head_sq_sums["ww"].sqrt().item()),
            build_gradnorm_obs_key("hosp"): float(head_sq_sums["hosp"].sqrt().item()),
            build_gradnorm_obs_key("cases"): float(head_sq_sums["cases"].sqrt().item()),
            build_gradnorm_obs_key("deaths"): float(
                head_sq_sums["deaths"].sqrt().item()
            ),
        }

    return global_norm, norms_dict


_SIRD_PROJECTIONS = (
    "beta_projection",
    "gamma_projection",
    "mortality_projection",
    "hospitalization_projection",
    "hospital_recovery_projection",
    "hospital_mortality_projection",
    "initial_states_projection",
)


def group_parameters_by_component(
    model: torch.nn.Module,
) -> tuple[dict[str, list[torch.nn.Parameter]], list[str]]:
    """Group trainable parameters by model component, once per training.

    Returns the groups and the names of the SIRHD rate and initial-state
    parameters that the latent gradient probe reads. ``torch.compile``
    prefixes names with ``_orig_mod.``; the probe names drop the prefix so
    their identity is stable.
    """
    groups: dict[str, list[torch.nn.Parameter]] = {
        "mobility_gnn": [],
        "sird": [],
        "backbone": [],
        "other": [],
        **{f"observation_head_{head}": [] for head in OBSERVATION_HEADS},
    }
    probe_names: list[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        head = infer_observation_head_from_name(name)
        if "mobility_gnn" in name:
            groups["mobility_gnn"].append(param)
        elif any(projection in name for projection in _SIRD_PROJECTIONS):
            groups["sird"].append(param)
            probe_names.append(name.replace("_orig_mod.", ""))
        elif head is not None:
            groups[f"observation_head_{head}"].append(param)
        elif "backbone" in name:
            groups["backbone"].append(param)
        else:
            groups["other"].append(param)
    return groups, probe_names
