"""Experimental axial mode frequencies (Hz), shared by Python simulations."""

from math import pi, sqrt

COM_FREQUENCY_HZ = 1.801e6
STRETCH_FREQUENCY_HZ = 3**0.5 * COM_FREQUENCY_HZ


def lamb_dicke_parameter(wavelength_m=860e-9, *, n_ions=2, wavevector_factor=sqrt(2)):
    """COM coupling with the same mass and ℏ convention as the Julia model."""
    mass = 39.96259085022 * 1.6605390689252e-27
    hbar = 6.626e-34 / (2 * pi)
    z0 = sqrt(hbar / (2 * n_ions * mass * 2 * pi * COM_FREQUENCY_HZ))
    return z0 * (2 * pi / wavelength_m) * wavevector_factor
