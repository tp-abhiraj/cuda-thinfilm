import numpy as np
import pytest
from cuda_thinfilm.engine import ThinFilmStack

def test_single_substrate_incoherent_glass_plate():
    wavelengths = np.linspace(500, 700, 5)
    n_air = 1.00027
    n_glass = 1.5

    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium=n_air,
        substrate=n_glass,
        angle_deg=0,
        polarization="unpolarized",
        backend="cpu",
    )

    R, T, A = stack.calculate(
        coherence="single_substrate_incoherent",
        substrate_thickness_um=1000,
        backside_medium=n_air,
    )

    R01 = ((n_air - n_glass) / (n_air + n_glass)) ** 2
    R12 = ((n_glass - n_air) / (n_glass + n_air)) ** 2
    R_expected = R01 + ((1 - R01) ** 2 * R12) / (1 - R01 * R12)
    # Expected reflection should be ~7.68%
    R_expected_val = R_expected * 100.0

    assert np.allclose(R, R_expected_val, rtol=1e-5, atol=1e-5)
    assert np.allclose(A, 0.0, atol=1e-5)
    assert np.allclose(R + T + A, 100.0, atol=1e-5)

def test_coherent_incoherent_difference():
    # Coherent stack with thick layer exhibits rapid interference oscillations (fringes),
    # whereas the incoherent model calculates the average smooth intensity response.
    wavelengths = np.linspace(500, 800, 100)
    
    # 1. Coherent calculation (Air / Glass / Air)
    stack_coh = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate="Air",
        angle_deg=0
    )
    # A single thick layer of glass to see oscillations
    stack_coh.add_layer(1.5, thickness_nm=10000.0)
    R_coh, _, _ = stack_coh.calculate(coherence="coherent")
    
    # 2. Incoherent calculation (Air / Glass / Air)
    stack_inco = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.5,
        angle_deg=0,
        backside_medium="Air",
        substrate_thickness_um=10.0
    )
    R_inco, _, _ = stack_inco.calculate(coherence="single_substrate_incoherent")
    
    # Coherent should fluctuate heavily, so standard deviation is non-zero
    assert np.std(R_coh) > 1.0
    # Incoherent should be completely flat since normal incidence / no coatings has no phase effects
    assert np.std(R_inco) < 1e-10
    assert not np.allclose(R_coh, R_inco, atol=0.1)

def test_full_incoherent_not_implemented():
    wavelengths = np.linspace(500, 700, 5)
    stack = ThinFilmStack(wavelengths=wavelengths)
    with pytest.raises(NotImplementedError):
        stack.calculate(coherence="incoherent")

def test_oblique_single_substrate_incoherent_not_implemented_if_unsupported():
    wavelengths = np.linspace(500, 700, 5)
    stack = ThinFilmStack(wavelengths=wavelengths, angle_deg=45)
    with pytest.raises(NotImplementedError):
        stack.calculate(coherence="single_substrate_incoherent", substrate_thickness_um=1000)
