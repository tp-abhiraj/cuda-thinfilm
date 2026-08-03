import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack

def test_field_distribution_arrays():
    """Verify shapes and non-negativity of standing wave electric field intensity."""
    stack = ThinFilmStack(
        wavelengths=np.array([600.0]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="s"
    )
    stack.add_layer("TiO2", thickness_nm=65)
    stack.add_layer("SiO2", thickness_nm=103)
    
    # Sample points_per_layer = 50. Total layers: 2. Incident & sub: 100 points each
    # Expected points: 100 (med) + 50 (TiO2) + 50 (SiO2) + 100 (sub) = 300 points
    z, field = stack.field_distribution(600.0, polarization="s", points_per_layer=50)
    
    assert len(z) == 300
    assert len(field) == 300
    assert np.all(field >= 0.0)

def test_field_s_p_polarization_oblique():
    """Verify S and P fields are not identical at oblique incidence."""
    stack = ThinFilmStack(
        wavelengths=np.array([600.0]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=45.0,  # oblique incidence
        polarization="unpolarized"
    )
    stack.add_layer("TiO2", thickness_nm=80)
    
    _, field_s = stack.field_distribution(600.0, polarization="s")
    _, field_p = stack.field_distribution(600.0, polarization="p")
    
    # S and P boundary conditions and indices are different at 45 deg, so profiles must differ
    assert not np.allclose(field_s, field_p, rtol=1e-3)

def test_field_array_wavelength_raises_error():
    """Verify passing an array to field_distribution raises ValueError."""
    stack = ThinFilmStack(
        wavelengths=np.linspace(400, 700, 10),
        incident_medium="Air",
        substrate=1.52
    )
    stack.add_layer("TiO2", thickness_nm=80)
    
    # Passing array instead of scalar wavelength should raise ValueError
    with pytest.raises(ValueError):
        stack.field_distribution(np.array([550.0, 600.0]))
