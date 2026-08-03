import sys
from unittest.mock import MagicMock, patch
import pytest
import numpy as np
from cuda_thinfilm.materials import Material, get_nk, _CUSTOM_REGISTRY, _DATABASE
from cuda_thinfilm import ThinFilmStack

def test_default_tauc_lorentz():
    # Verify default materials are in _CUSTOM_REGISTRY
    assert "a-Si" in _CUSTOM_REGISTRY
    assert "a-SiN" in _CUSTOM_REGISTRY
    assert "ITO" in _CUSTOM_REGISTRY
    
    wls = np.array([400.0, 500.0, 600.0])
    for mat_name in ["a-Si", "a-SiN", "ITO"]:
        n, k = get_nk(mat_name, wls)
        assert len(n) == 3
        assert len(k) == 3
        assert np.all(n > 0)
        assert np.all(k >= 0)

def test_jones_mueller_matrix_exposure():
    # Setup a simple stack
    stack = ThinFilmStack(wavelengths=np.linspace(400, 800, 5))
    stack.add_layer("a-Si", 100.0)
    
    # Test reflection and transmission Jones matrix
    j_ref = stack.jones_matrix("reflection")
    j_trn = stack.jones_matrix("transmission")
    assert j_ref.shape == (5, 2, 2)
    assert j_trn.shape == (5, 2, 2)
    
    # Test Mueller matrix
    m_ref = stack.mueller_matrix("reflection")
    m_trn = stack.mueller_matrix("transmission")
    assert m_ref.shape == (5, 4, 4)
    assert m_trn.shape == (5, 4, 4)

def test_berreman_m_matrix():
    stack = ThinFilmStack(wavelengths=np.linspace(400, 800, 5))
    stack.add_layer("a-Si", 100.0)
    
    res = stack.calculate_berreman()
    assert "M_matrix" in res
    assert res["M_matrix"].shape == (5, 4, 4)
    assert not np.any(np.isnan(res["M_matrix"]))

def test_rii_import_error():
    # If refractiveindex is missing, evaluating dynamic material must raise ImportError
    # We patch sys.modules to simulate refractiveindex not installed
    with patch.dict(sys.modules, {"refractiveindex": None}):
        # 1. Via Python class
        try:
            mat = Material.refractive_index_info("test_missing_rii", "main", "SiO2", "Hass")
            get_nk(mat, 600)
            pytest.fail("Should have raised ImportError")
        except ImportError as e:
            assert "pip install refractiveindex" in str(e)
            
        # 2. Via dict
        try:
            get_nk({"shelf": "main", "book": "SiO2", "page": "Hass"}, 600)
            pytest.fail("Should have raised ImportError")
        except ImportError as e:
            assert "pip install refractiveindex" in str(e)
            
        # 3. Via Database entry
        try:
            get_nk("SiO2_RII", 600)
            pytest.fail("Should have raised ImportError")
        except ImportError as e:
            assert "pip install refractiveindex" in str(e)

def test_rii_success_mock():
    # Mock refractiveindex package
    mock_rii_module = MagicMock()
    mock_material_cls = MagicMock()
    mock_mat_instance = MagicMock()
    
    # Setup mock methods
    mock_mat_instance.get_refractive_index.side_effect = lambda wl: 1.45 if np.ndim(wl) == 0 else np.full_like(wl, 1.45)
    mock_mat_instance.get_extinction_coefficient.side_effect = lambda wl: 0.01 if np.ndim(wl) == 0 else np.full_like(wl, 0.01)
    mock_material_cls.return_value = mock_mat_instance
    mock_rii_module.RefractiveIndexMaterial = mock_material_cls
    
    with patch.dict(sys.modules, {"refractiveindex": mock_rii_module}):
        # 1. Via Python class
        mat = Material.refractive_index_info("test_mock_rii", "main", "SiO2", "Hass")
        n, k = get_nk(mat, [500.0, 600.0])
        assert np.allclose(n, [1.45, 1.45])
        assert np.allclose(k, [0.01, 0.01])
        
        # 2. Via Dict
        n_dict, k_dict = get_nk({"shelf": "main", "book": "SiO2", "page": "Hass"}, [500.0, 600.0])
        assert np.allclose(n_dict, [1.45, 1.45])
        assert np.allclose(k_dict, [0.01, 0.01])
        
        # 3. Via Database entry
        n_db, k_db = get_nk("SiO2_RII", [500.0, 600.0])
        assert np.allclose(n_db, [1.45, 1.45])
        assert np.allclose(k_db, [0.01, 0.01])
