import numpy as np
import pytest
import re
import os
from cuda_thinfilm import ThinFilmStack

def test_reflectance_color():
    """Verify that reflectance_color returns all color dictionaries with valid formats."""
    # Coverage of visible spectrum
    wavelengths = np.linspace(380, 780, 100)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52
    )
    stack.add_layer("TiO2", thickness_nm=80)
    
    # Check if data files are missing before calling (to skip or expect success)
    try:
        color = stack.reflectance_color()
        
        # Verify keys
        assert "XYZ" in color
        assert "sRGB" in color
        assert "hex" in color
        assert "Lab" in color
        
        # Verify hex format: #RRGGBB
        hex_str = color["hex"]
        assert re.match(r"^#[0-9A-F]{6}$", hex_str)
        
        # Verify Lab dimensions
        assert len(color["Lab"]) == 3
        # Verify sRGB bounds
        assert np.all(color["sRGB"] >= 0.0) and np.all(color["sRGB"] <= 1.0)
        
    except FileNotFoundError as e:
        # If the environment is missing data files, we skip the test
        pytest.skip(f"Packaged data files not available: {e}")
