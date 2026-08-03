import numpy as np
import pytest
from cuda_thinfilm import list_materials, load_material, get_nk, Material
from cuda_thinfilm.exceptions import MaterialNotFoundError

def test_json_database_loads():
    """Verify that the JSON material database loads successfully and has items."""
    materials = list_materials()
    assert len(materials) > 0
    assert "TiO2" in materials
    assert "SiO2" in materials
    assert "MgF2" in materials

def test_load_material():
    """Verify that TiO2 loads and interpolates to correct length."""
    wavelengths = np.linspace(400, 700, 37)
    n, k = load_material("TiO2", wavelengths)
    
    assert len(n) == 37
    assert len(k) == 37
    assert np.all(n > 0.0)
    assert np.all(k >= 0.0)

def test_missing_material_raises_error():
    """Verify that looking up a non-existent material raises MaterialNotFoundError."""
    with pytest.raises(MaterialNotFoundError):
        load_material("NonExistentMaterialXYX", [550.0])
        
    with pytest.raises(MaterialNotFoundError):
        get_nk("NonExistentMaterialXYX", [550.0])

def test_get_nk_types():
    """Test get_nk dispatcher for various argument types (floats, complex, Material)."""
    wavelengths = np.linspace(450, 650, 10)
    
    # Float constant
    n_f, k_f = get_nk(1.46, wavelengths)
    assert np.allclose(n_f, 1.46)
    assert np.allclose(k_f, 0.0)
    
    # Complex constant (N = n - ik)
    n_c, k_c = get_nk(1.5 - 1j * 0.2, wavelengths)
    assert np.allclose(n_c, 1.5)
    assert np.allclose(k_c, 0.2)
    
    # Custom arrays
    custom_n = np.linspace(2.0, 2.5, 10)
    custom_k = np.zeros(10)
    n_a, k_a = get_nk((custom_n, custom_k), wavelengths)
    assert np.array_equal(n_a, custom_n)
    assert np.array_equal(k_a, custom_k)
    
    # Material object
    mat = Material.constant("my_const", 1.8, 0.05)
    n_m, k_m = get_nk(mat, wavelengths)
    assert np.allclose(n_m, 1.8)
    assert np.allclose(k_m, 0.05)
