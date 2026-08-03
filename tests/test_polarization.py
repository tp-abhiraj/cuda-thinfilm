import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack, jones_matrix, mueller_matrix

def test_jones_mueller_constructors():
    # Test scalar case
    rp = 0.8j
    rs = -0.5
    
    J = jones_matrix(rp, rs)
    assert J.shape == (2, 2)
    assert J[0, 0] == rp
    assert J[1, 1] == rs
    
    M = mueller_matrix(rp, rs)
    assert M.shape == (4, 4)
    # R_p = |rp|^2 = 0.64, R_s = |rs|^2 = 0.25
    # M00 = 0.5 * (R_p + R_s) = 0.445
    assert np.allclose(M[0, 0], 0.445)

def test_stack_polarization_delegator():
    stack = ThinFilmStack(wavelengths=[500.0, 600.0])
    stack.add_layer("Air", 100.0) # dummy layer
    
    J_ref = stack.jones_matrix(mode="reflection")
    assert J_ref.shape == (2, 2, 2)
    
    M_ref = stack.mueller_matrix(mode="reflection")
    assert M_ref.shape == (2, 4, 4)
