import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack

from cuda_thinfilm.engine import CUDA_AVAILABLE

def test_cpu_gpu_match_within_tolerance():
    """Verify that CPU and GPU backend outputs match within numerical tolerances."""
    if not CUDA_AVAILABLE:
        pytest.skip("CuPy/CUDA is not available; skipping CPU/GPU equivalency test.")
        
    wavelengths = np.linspace(400, 900, 100)
    
    # 1. CPU stack
    stack_cpu = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=45.0,
        polarization="unpolarized",
        backend="cpu"
    )
    stack_cpu.add_layer("TiO2", thickness_nm=65.0)
    stack_cpu.add_layer("SiO2", thickness_nm=103.0)
    R_cpu, T_cpu, A_cpu = stack_cpu.calculate()
    
    # 2. GPU stack
    stack_gpu = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=45.0,
        polarization="unpolarized",
        backend="cuda"
    )
    stack_gpu.add_layer("TiO2", thickness_nm=65.0)
    stack_gpu.add_layer("SiO2", thickness_nm=103.0)
    R_gpu, T_gpu, A_gpu = stack_gpu.calculate()
    
    # S-matrix TMM comparison as well
    # Let's compare CPU vs GPU R, T, A
    np.testing.assert_allclose(R_cpu, R_gpu, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(T_cpu, T_gpu, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(A_cpu, A_gpu, rtol=1e-3, atol=1e-4)
