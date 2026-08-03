import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack

def test_ellipsometry_shape_and_values():
    """Verify shape and verify no NaNs for ellipsometry on simple stack."""
    wavelengths = np.linspace(400, 800, 50)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=70.0,
        polarization="unpolarized"
    )
    stack.add_layer("TiO2", thickness_nm=80)
    
    # 1. Degrees
    psi, delta = stack.ellipsometry(degrees=True)
    assert psi.shape == (50,)
    assert delta.shape == (50,)
    assert not np.any(np.isnan(psi))
    assert not np.any(np.isnan(delta))
    # In degrees, check bounds
    assert np.all(psi >= 0.0) and np.all(psi <= 90.0)
    assert np.all(delta >= -180.0) and np.all(delta <= 180.0)
    
    # 2. Radians
    psi_rad, delta_rad = stack.ellipsometry(degrees=False)
    assert psi_rad.shape == (50,)
    assert delta_rad.shape == (50,)
    assert not np.any(np.isnan(psi_rad))
    assert not np.any(np.isnan(delta_rad))
    # In radians, check bounds
    assert np.all(psi_rad >= 0.0) and np.all(psi_rad <= np.pi/2)
    assert np.all(delta_rad >= -np.pi) and np.all(delta_rad <= np.pi)
