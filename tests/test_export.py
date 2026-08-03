import os
import tempfile
import numpy as np
import pytest
from cuda_thinfilm import ThinFilmStack, export_csv_spectrum, export_json_design, export_zemax_coating, export_codev_coating

def test_exporters():
    stack = ThinFilmStack(wavelengths=[500.0, 550.0])
    stack.add_layer(1.45, 100.0)
    stack.add_layer(2.1, 50.0)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "spectrum.csv")
        json_path = os.path.join(tmpdir, "design.json")
        zemax_path = os.path.join(tmpdir, "coating.dat")
        codev_path = os.path.join(tmpdir, "coating.seq")
        
        # CSV spectrum
        w = stack.wavelengths
        r, t, a = stack.calculate()
        export_csv_spectrum(csv_path, w, r, t, a)
        assert os.path.exists(csv_path)
        
        # JSON design
        export_json_design(json_path, stack)
        assert os.path.exists(json_path)
        
        # Zemax coating
        export_zemax_coating(zemax_path, stack, "MY_TEST_COATING")
        assert os.path.exists(zemax_path)
        
        # Code V coating
        export_codev_coating(codev_path, stack, "MY_TEST_COATING")
        assert os.path.exists(codev_path)
