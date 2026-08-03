import numpy as np
import pytest
from cuda_thinfilm.dispersion import cauchy, sellmeier, drude

def test_cauchy_model():
    """Verify Cauchy dispersion calculations."""
    wavelengths = np.array([400.0, 500.0, 600.0])
    # n(λ) = A + B/λ² + C/λ⁴ where λ is in micrometers
    # A=1.5, B=0.01, C=0.001
    # For λ = 500nm = 0.5µm: n = 1.5 + 0.01/0.25 + 0.001/0.0625 = 1.5 + 0.04 + 0.016 = 1.556
    n, k = cauchy(wavelengths, A=1.5, B=0.01, C=0.001)
    
    assert len(n) == 3
    assert np.allclose(n[1], 1.556, rtol=1e-5)
    assert np.all(k == 0.0)

def test_sellmeier_model():
    """Verify Sellmeier dispersion calculations."""
    wavelengths = np.array([500.0])  # 0.5 µm
    # n² = 1 + B1 * λ² / (λ² - C1)
    # Let B1 = 1.2, C1 = 0.05
    # For λ = 0.5µm (λ² = 0.25): n² = 1 + 1.2 * 0.25 / (0.25 - 0.05) = 1 + 0.3 / 0.2 = 1.0 + 1.5 = 2.5
    # n = sqrt(2.5) ≈ 1.58113883
    n, k = sellmeier(wavelengths, B=[1.2], C=[0.05])
    
    assert len(n) == 1
    assert np.allclose(n[0], np.sqrt(2.5), rtol=1e-5)
    assert np.all(k == 0.0)

def test_drude_model():
    """Verify Drude model permittivity conversion to n and k."""
    wavelengths = np.array([500.0])
    # Choose values for eps_inf, plasma_freq, and gamma
    # We check that output is non-negative and shape is correct
    n, k = drude(wavelengths, eps_inf=1.0, plasma_frequency=1e15, gamma=1e13)
    
    assert len(n) == 1
    assert len(k) == 1
    assert n[0] >= 0.0
    assert k[0] >= 0.0
