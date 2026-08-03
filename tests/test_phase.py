import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack

def test_phase_gd_gdd_shapes():
    """Verify shapes of phase, GD, and GDD calculations."""
    wavelengths = np.linspace(500, 650, 100)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="s"
    )
    stack.add_layer("TiO2", thickness_nm=65)
    stack.add_layer("SiO2", thickness_nm=103)
    
    r_phase = stack.reflection_phase(unwrap=True)
    t_phase = stack.transmission_phase(unwrap=True)
    gd = stack.group_delay()
    gdd = stack.gdd()
    
    assert r_phase.shape == (100,)
    assert t_phase.shape == (100,)
    assert gd.shape == (100,)
    assert gdd.shape == (100,)

def test_phase_continuity():
    """Verify that unwrap=True results in reflection phase differences < pi between adjacent points."""
    # Using a dense grid
    wavelengths = np.linspace(400, 800, 1000)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="s"
    )
    # 5 periods of TiO2/SiO2
    for _ in range(5):
        stack.add_layer("TiO2", thickness_nm=65)
        stack.add_layer("SiO2", thickness_nm=103)
        
    phase = stack.reflection_phase(polarization="s", unwrap=True)
    
    # Maximum difference between adjacent wavelength points must be less than pi
    max_diff = np.max(np.abs(np.diff(phase)))
    assert max_diff < np.pi
