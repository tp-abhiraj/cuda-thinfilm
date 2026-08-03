import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm import calculate_sensitivity, run_tolerance_analysis, run_monte_carlo_tolerance

def test_public_exports():
    """Verify that sensitivity and tolerance functions are correctly exported in __init__."""
    assert calculate_sensitivity is not None
    assert run_tolerance_analysis is not None
    assert run_monte_carlo_tolerance is not None

def test_monte_carlo_reproducibility():
    """Verify that run_monte_carlo_tolerance is reproducible when a seed is provided."""
    wavelengths = np.linspace(400, 800, 20)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52
    )
    stack.add_layer("TiO2", thickness_nm=80.0)
    stack.add_layer("SiO2", thickness_nm=120.0)
    
    # Run with seed 42
    res1 = run_monte_carlo_tolerance(
        stack,
        thickness_std_nm=0.5,
        index_std=0.005,
        samples=10,
        quantity="R",
        seed=42
    )
    
    # Run again with seed 42
    res2 = run_monte_carlo_tolerance(
        stack,
        thickness_std_nm=0.5,
        index_std=0.005,
        samples=10,
        quantity="R",
        seed=42
    )
    
    # Run with seed 43
    res3 = run_monte_carlo_tolerance(
        stack,
        thickness_std_nm=0.5,
        index_std=0.005,
        samples=10,
        quantity="R",
        seed=43
    )
    
    np.testing.assert_allclose(res1["mean"], res2["mean"])
    np.testing.assert_allclose(res1["std"], res2["std"])
    
    # With a different seed, results should differ
    assert not np.allclose(res1["mean"], res3["mean"])

def test_sensitivity_calculation():
    """Verify calculate_sensitivity and run_tolerance_analysis run without errors."""
    wavelengths = np.linspace(400, 800, 20)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52
    )
    stack.add_layer("TiO2", thickness_nm=80.0)
    stack.add_layer("SiO2", thickness_nm=120.0)
    
    # Calculate sensitivity of layer 0
    deriv = calculate_sensitivity(stack, layer_index=0, quantity="R", step_nm=0.1)
    assert len(deriv) == 20
    
    # Run tolerance analysis (thickness-only)
    res = run_tolerance_analysis(stack, thickness_sigma_nm=0.5, samples=10, quantity="R")
    assert "nominal" in res
    assert "mean" in res
    assert "std" in res
    assert "sensitive_layer_ranking" in res
