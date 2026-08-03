import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack, Material, slice_graded_layer, slice_rugate_layer

def test_graded_layer_slicing():
    mat_start = Material.constant("M1", 1.5)
    mat_end = Material.constant("M2", 2.5)
    
    slices = slice_graded_layer(mat_start, mat_end, thickness=100.0, num_slices=10, profile_type="linear")
    assert len(slices) == 10
    
    stack = ThinFilmStack(wavelengths=[500.0])
    stack.add_graded_layer(mat_start, mat_end, thickness_nm=100.0, num_slices=10)
    assert len(stack.layers) == 10
    
    # Check index distribution
    R, T, A = stack.calculate()
    assert R.shape == (1,)

def test_rugate_layer_slicing():
    n_mean = Material.constant("Mean", 1.8)
    delta_n = Material.constant("Delta", 0.4)
    
    slices = slice_rugate_layer(n_mean, delta_n, thickness=200.0, num_slices=20, num_periods=2)
    assert len(slices) == 20
    
    stack = ThinFilmStack(wavelengths=[500.0])
    stack.add_rugate_layer(n_mean, delta_n, thickness_nm=200.0, num_slices=20, num_periods=2)
    assert len(stack.layers) == 20
    
    R, T, A = stack.calculate()
    assert R.shape == (1,)
