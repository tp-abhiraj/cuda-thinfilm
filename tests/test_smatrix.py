import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack

def test_smatrix_vs_tmm():
    """Verify that S-matrix and TMM solvers agree within numerical tolerances for non-pathological stacks."""
    wavelengths = np.linspace(400, 800, 100)
    
    # 1. TMM Stack
    stack_tmm = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=30.0,
        polarization="unpolarized",
        method="tmm"
    )
    # Define a non-pathological stack:
    # - |k| < 5 for all layers (here k is 0 or 0.1)
    # - total physical thickness < 50 µm (here thickness is 430 nm)
    # - number of layers < 200 (here 4 layers)
    # - no layer thickness larger than 5 µm (here layers <= 120 nm)
    stack_tmm.add_layer("TiO2", thickness_nm=80.0)
    stack_tmm.add_layer(1.8 - 1j * 0.1, thickness_nm=50.0)  # absorbing layer
    stack_tmm.add_layer("SiO2", thickness_nm=120.0)
    stack_tmm.add_layer("TiO2", thickness_nm=100.0)
    
    R_tmm, T_tmm, _ = stack_tmm.calculate()
    
    # 2. S-matrix Stack
    stack_smat = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=30.0,
        polarization="unpolarized",
        method="smatrix"
    )
    stack_smat.add_layer("TiO2", thickness_nm=80.0)
    stack_smat.add_layer(1.8 - 1j * 0.1, thickness_nm=50.0)
    stack_smat.add_layer("SiO2", thickness_nm=120.0)
    stack_smat.add_layer("TiO2", thickness_nm=100.0)
    
    R_smat, T_smat, _ = stack_smat.calculate()
    
    # Check that they match within rtol=1e-4, atol=1e-6
    # (Note: R and T returned are in %, so we divide by 100 to check absolute values)
    np.testing.assert_allclose(R_tmm / 100.0, R_smat / 100.0, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(T_tmm / 100.0, T_smat / 100.0, rtol=1e-4, atol=1e-6)
