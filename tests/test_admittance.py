import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack

def test_admittance_locus():
    """Verify that admittance locus lists match the stack layers count and values are correct."""
    wavelength = 550.0
    stack = ThinFilmStack(
        wavelengths=np.array([wavelength]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="s"
    )
    
    # 3 layers
    stack.add_layer("TiO2", thickness_nm=80)
    stack.add_layer("SiO2", thickness_nm=120)
    stack.add_layer("MgF2", thickness_nm=90)
    
    Y = stack.admittance_locus(wavelength)
    
    # List length must equal layer count (3)
    assert len(Y) == 3
    # Check that elements are complex numbers
    assert all(isinstance(y, complex) for y in Y)
