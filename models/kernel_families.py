"""Kernel families of the observation kernel.

This module does not import torch, so the config module can validate the Gamma
priors against the same bounds that the kernel applies.
"""

from dataclasses import dataclass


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
