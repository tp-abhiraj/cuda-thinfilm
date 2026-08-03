"""Tests for thermal emissivity — specifically the @300K = 0 bug fix."""
import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack


def test_emissivity_300K_nonzero_absorbing_layer():
    """
    A stack with a lossy metal layer must give non-zero emissivity at 300 K.
    Previously the mismatch between visible stack wavelengths and the 2500–25000 nm
    thermal grid caused spectral_emissivity() to extrapolate to ~0, returning 0.0.
    """
    # Visible-range stack — intentionally does NOT cover the thermal range
    wls = np.linspace(400.0, 800.0, 50)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate=1.5)
    stack.add_layer(3.0 - 4.0j, thickness_nm=50.0)   # lossy metal-like layer

    eps = stack.emissivity(temperature_K=300.0, wavelength_range=(2500.0, 25000.0),
                           samples=50)

    assert isinstance(eps, float)
    # The fix re-evaluates absorptivity on the thermal grid, so eps must be > 0
    assert eps > 0.0, (
        f"Emissivity was {eps:.6f} — thermal/visible mismatch bug not fixed"
    )
    assert eps <= 1.0


def test_emissivity_blackbody_limit():
    """A perfectly absorbing layer (matched real part and high thickness) should have emissivity ≈ 1."""
    wls = np.linspace(2500.0, 25000.0, 80)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate=1.0)
    # Perfect absorber: matched real part, moderate k, high thickness to absorb all light
    stack.add_layer(1.0 - 0.2j, thickness_nm=40000.0)

    eps = stack.emissivity(temperature_K=300.0, wavelength_range=(2500.0, 25000.0),
                           samples=80)
    assert eps > 0.8, f"Near-blackbody emissivity too low: {eps:.4f}"


def test_emissivity_at_different_temperatures():
    """Planck-weighted emissivity should be the same material property at any T > 0."""
    wls = np.linspace(2500.0, 10000.0, 60)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate=1.5)
    stack.add_layer(2.0 - 1.0j, thickness_nm=200.0)

    eps_300  = stack.emissivity(temperature_K=300.0,  wavelength_range=(2500.0, 10000.0), samples=60)
    eps_1000 = stack.emissivity(temperature_K=1000.0, wavelength_range=(2500.0, 10000.0), samples=60)

    # Both should be finite positive numbers
    assert np.isfinite(eps_300)  and eps_300  > 0.0
    assert np.isfinite(eps_1000) and eps_1000 > 0.0
