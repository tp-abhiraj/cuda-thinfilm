import numpy as np
import pytest
from cuda_thinfilm.emt import apply_lorentz_lorenz, apply_bruggeman, apply_emt

def test_emt_extremes():
    """Verify LL and Bruggeman models at P=1 (bulk) and P=0 (void)."""
    n_bulk = np.array([2.3, 1.46])
    k_bulk = np.array([0.1, 0.0])
    
    # 1. P = 1.0 (should return exact bulk arrays)
    n_ll_1, k_ll_1 = apply_lorentz_lorenz(n_bulk, k_bulk, P=1.0, n_void=1.0)
    n_br_1, k_br_1 = apply_bruggeman(n_bulk, k_bulk, P=1.0, n_void=1.0)
    
    np.testing.assert_array_equal(n_ll_1, n_bulk)
    np.testing.assert_array_equal(k_ll_1, k_bulk)
    np.testing.assert_array_equal(n_br_1, n_bulk)
    np.testing.assert_array_equal(k_br_1, k_bulk)
    
    # 2. P = 0.0 (should return void medium: n=n_void, k=0)
    n_ll_0, k_ll_0 = apply_lorentz_lorenz(n_bulk, k_bulk, P=0.0, n_void=1.33)
    n_br_0, k_br_0 = apply_bruggeman(n_bulk, k_bulk, P=0.0, n_void=1.33)
    
    np.testing.assert_allclose(n_ll_0, 1.33)
    np.testing.assert_allclose(k_ll_0, 0.0)
    np.testing.assert_allclose(n_br_0, 1.33)
    np.testing.assert_allclose(k_br_0, 0.0)

def test_emt_positivity():
    """Verify that k_eff is clamped to be non-negative for mixed media."""
    # Test with highly absorbing material
    n_bulk = np.array([3.0])
    k_bulk = np.array([2.0])
    
    for P in [0.2, 0.5, 0.8]:
        n_ll, k_ll = apply_lorentz_lorenz(n_bulk, k_bulk, P=P)
        n_br, k_br = apply_bruggeman(n_bulk, k_bulk, P=P)
        
        assert np.all(n_ll >= 1.0)
        assert np.all(k_ll >= 0.0)
        assert np.all(n_br >= 1.0)
        assert np.all(k_br >= 0.0)

def test_emt_dispatcher():
    """Verify emt dispatcher calls LL and Bruggeman appropriately."""
    n = np.array([2.0])
    k = np.array([0.0])
    
    n_ll, _ = apply_emt(n, k, P=0.5, model="Lorentz-Lorenz")
    n_br, _ = apply_emt(n, k, P=0.5, model="Bruggeman")
    
    # LL and Bruggeman must not be equal at P=0.5
    assert not np.allclose(n_ll, n_br)


def test_emt_complex_void():
    """Verify that apply_emt handles a complex-valued n_void successfully."""
    n_bulk = np.array([2.5, 2.0])
    k_bulk = np.array([0.5, 0.2])
    n_void = np.array([1.5 - 0.1j, 1.8 - 0.2j])
    
    # 1. Lorentz-Lorenz model
    n_ll, k_ll = apply_emt(n_bulk, k_bulk, P=0.5, model="Lorentz-Lorenz", n_void=n_void)
    assert n_ll.shape == (2,)
    assert k_ll.shape == (2,)
    assert np.all(n_ll >= 1.0)
    assert np.all(k_ll >= 0.0)
    
    # 2. Bruggeman model
    n_br, k_br = apply_emt(n_bulk, k_bulk, P=0.5, model="Bruggeman", n_void=n_void)
    assert n_br.shape == (2,)
    assert k_br.shape == (2,)
    assert np.all(n_br >= 1.0)
    assert np.all(k_br >= 0.0)
    
    # 3. P = 0 should return the void medium's index parts
    n_br_0, k_br_0 = apply_emt(n_bulk, k_bulk, P=0.0, model="Bruggeman", n_void=n_void)
    np.testing.assert_allclose(n_br_0, np.real(n_void))
    np.testing.assert_allclose(k_br_0, np.maximum(-np.imag(n_void), 0.0))
