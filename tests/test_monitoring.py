import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack, simulate_growth_curve, simulate_broadband_growth, detect_turning_points

def test_single_wavelength_and_broadband_growth():
    stack = ThinFilmStack(wavelengths=[500.0])
    stack.add_layer(1.45, 50.0)
    stack.add_layer(2.10, 40.0)
    
    # 1. Single wavelength growth curve
    res = simulate_growth_curve(stack, monitoring_wavelength=550.0, step_nm=5.0)
    assert "cumulative_thickness" in res
    assert "reflectance" in res
    assert "transmittance" in res
    assert "layer_boundaries" in res
    
    # Check dimensions
    # Total thickness is 90 nm, step is 5 nm. Should have around 19 points (initial + 10 + 8)
    assert len(res["cumulative_thickness"]) > 10
    
    # 2. Broadband growth curve
    wls = [500.0, 600.0, 700.0]
    res_bb = simulate_broadband_growth(stack, monitoring_wavelengths=wls, step_nm=10.0)
    assert res_bb["reflectance"].shape == (len(res_bb["cumulative_thickness"]), len(wls))
    
def test_turning_points_detection():
    # Make a cosine signal
    thickness = np.linspace(0, 100, 101)
    # Cosine has peaks/valleys
    signal = np.cos(2 * np.pi * thickness / 50.0)
    
    tp = detect_turning_points(thickness, signal)
    # 100 nm thick with 50 nm period -> should see extrema at 25, 50, 75
    # Let's check the detected thicknesses are close to 25, 50, 75
    detected = tp["thicknesses"]
    assert len(detected) >= 3
    assert np.allclose(detected[:3], [25, 50, 75], atol=1.0)
