"""Tests for bundled AM1.5G solar spectrum and photocurrent calculation."""

import numpy as np
import pytest

from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.solar import _load_bundled_am15g, photocurrent


def test_bundled_am15g_loads():
    """Bundled spectrum must be non-empty and cover visible–NIR range."""
    wl, irr = _load_bundled_am15g()
    assert len(wl) > 20
    assert np.min(wl) < 400.0
    assert np.max(wl) > 1000.0
    assert np.all(irr >= 0.0)


def test_photocurrent_no_path_uses_bundled():
    """Calling photocurrent() without a path must NOT raise FileNotFoundError."""
    wls = np.linspace(300.0, 1100.0, 80)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Si")
    stack.add_layer("Si", 200.0)

    jsc = photocurrent(stack, spectrum_path=None, active_layer_index=0, iqe=1.0)
    assert jsc > 0.0
    assert np.isfinite(jsc)


def test_photocurrent_missing_file_raises():
    """Explicit missing file path must raise FileNotFoundError."""
    wls = np.linspace(300.0, 1100.0, 20)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Si")
    stack.add_layer("Si", 200.0)
    with pytest.raises(FileNotFoundError):
        photocurrent(stack, spectrum_path="does_not_exist.csv", active_layer_index=0)


def test_photocurrent_solar_data_path_alias():
    """solar_data_path kwarg must work identically to spectrum_path=None."""
    wls = np.linspace(300.0, 1100.0, 40)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Si")
    stack.add_layer("Si", 200.0)
    jsc = photocurrent(stack, solar_data_path=None, active_layer_index=0)
    assert jsc > 0.0
