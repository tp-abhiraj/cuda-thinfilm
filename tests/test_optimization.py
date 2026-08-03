import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.exceptions import OptimizationTargetError

def test_optimization_reduces_error():
    """Verify that stack.optimize reduces reflectance error for single layer AR."""
    wavelengths = np.linspace(500, 600, 10)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52
    )
    # Start with a bad thickness (e.g. 10 nm instead of ~100 nm for AR)
    stack.add_layer("MgF2", thickness_nm=10.0)
    
    # Run optimization
    result = stack.optimize(
        target="anti_reflection",
        wavelength_range=(500, 600),
        bounds=[(10.0, 200.0)],
        method="differential_evolution",
        metric="mse"
    )
    
    assert result["success"]
    assert result["final_error"] < result["initial_error"]
    assert len(result["optimized_thicknesses"]) == 1
    # Optimized thickness should be close to ~100nm
    assert 80.0 <= result["optimized_thicknesses"][0] <= 120.0

def test_optimization_argument_priority_and_errors():
    """Verify error checking and priorities in optimize arguments."""
    stack = ThinFilmStack(wavelengths=[550.0], incident_medium="Air", substrate=1.52)
    stack.add_layer("MgF2", thickness_nm=100.0)
    
    # 1. Missing both raises OptimizationTargetError
    with pytest.raises(OptimizationTargetError):
        stack.optimize(wavelength_range=(500, 600))
        
    # 2. Both target and target_spectrum passed -> target takes priority (no crash)
    # We can inspect if it works
    result = stack.optimize(
        target="anti_reflection",
        target_spectrum=np.array([0.5]),
        bounds=[(10, 200)]
    )
    assert result["success"]
