import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack, scan_angle_wavelength, average_na_cone

def test_angle_scanning_and_na():
    stack = ThinFilmStack(wavelengths=[500.0, 550.0])
    stack.add_layer(1.45, 100.0)
    
    # 1. scan_angle_wavelength
    angles = np.array([0.0, 15.0, 30.0])
    res_scan = scan_angle_wavelength(stack, stack.wavelengths, angles)
    assert res_scan["R"].shape == (3, 2)
    assert res_scan["T"].shape == (3, 2)
    assert res_scan["A"].shape == (3, 2)
    
    # 2. average_na_cone
    res_na = average_na_cone(stack, stack.wavelengths, na=0.5, num_angles=10)
    assert res_na["R"].shape == (2,)
    assert res_na["T"].shape == (2,)
    assert res_na["A"].shape == (2,)
