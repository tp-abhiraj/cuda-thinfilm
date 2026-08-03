import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack

def test_energy_conservation_all_cases():
    """Verify R + T + A = 100% for both TMM and S-matrix backends under oblique angles."""
    wavelengths = np.linspace(400, 800, 30)
    
    for method in ["tmm", "smatrix"]:
        for pol in ["s", "p", "unpolarized"]:
            for angle in [0.0, 30.0, 60.0]:
                stack = ThinFilmStack(
                    wavelengths=wavelengths,
                    incident_medium="Air",
                    substrate=1.52,
                    angle_deg=angle,
                    polarization=pol,
                    method=method
                )
                
                # Stack with absorbing metal and dielectric layers
                stack.add_layer("TiO2", thickness_nm=60.0)
                stack.add_layer(1.8 - 1j * 0.4, thickness_nm=30.0)  # absorbing layer
                stack.add_layer("SiO2", thickness_nm=90.0)
                
                R, T, A = stack.calculate()
                
                # Check sum at all wavelengths
                np.testing.assert_allclose(R + T + A, 100.0, rtol=1e-5)
                assert np.all(R >= 0.0)
                assert np.all(T >= 0.0)
                assert np.all(A >= 0.0)
