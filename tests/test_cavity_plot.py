import os
import tempfile

import numpy as np
import pytest

from cuda_thinfilm.cavity import cavity_analysis, find_resonances
from cuda_thinfilm.engine import ThinFilmStack
from cuda_thinfilm.plotting import (
    HAS_MATPLOTLIB,
    plot_admittance_locus,
    plot_angle_map,
    plot_field,
    plot_growth_curve,
    plot_spectrum,
)


def test_find_resonances_positive_fwhm():
    """Verify that all detected resonances have positive FWHM and Q factors."""
    wavelengths = np.linspace(400, 1000, 500)
    # Create a microcavity stack
    # DBR mirror: TiO2/SiO2 (3 periods), SiO2 (220nm spacer), DBR mirror
    stack = ThinFilmStack(wavelengths=wavelengths, incident_medium="Air", substrate="Glass")
    for _ in range(3):
        stack.add_layer("TiO2", 60.0)
        stack.add_layer("SiO2", 95.0)
    stack.add_layer("SiO2", 220.0)  # spacer
    for _ in range(3):
        stack.add_layer("SiO2", 95.0)
        stack.add_layer("TiO2", 60.0)

    resonances = find_resonances(stack, wavelength_range=(400, 1000), samples=1000)
    assert len(resonances) > 0

    for res in resonances:
        assert res["wavelength_nm"] > 0
        assert res["fwhm_nm"] > 0
        assert res["q_factor"] > 0
        assert np.isfinite(res["q_factor"])


def test_cavity_analysis_positive_fwhm():
    """Verify that cavity_analysis returns valid positive metrics or None when no peak is found."""
    wavelengths = np.linspace(400, 1000, 500)
    stack = ThinFilmStack(wavelengths=wavelengths, incident_medium="Air", substrate="Glass")
    # Add a thin single layer (which won't exhibit a high-Q microcavity resonance)
    stack.add_layer("TiO2", 50.0)
    metrics = cavity_analysis(stack, wavelength_range=(400, 1000), samples=200)

    # It might return None/nan if there's no resonance peak above transmittance threshold
    if metrics["resonance_wavelength_nm"] is not None:
        assert metrics["fwhm_nm"] > 0
        assert metrics["q_factor"] > 0


def test_plotting_module_fails_gracefully(monkeypatch):
    """Verify plotting functions raise a clear ImportError if matplotlib is missing."""
    import cuda_thinfilm.plotting

    monkeypatch.setattr(cuda_thinfilm.plotting, "HAS_MATPLOTLIB", False)

    dummy_x = [1, 2, 3]
    dummy_y = [10, 20, 30]

    with pytest.raises(ImportError) as excinfo:
        plot_spectrum(dummy_x, dummy_y, dummy_y)
    assert "Plotting requires matplotlib" in str(excinfo.value)

    with pytest.raises(ImportError):
        plot_field(dummy_x, dummy_y)

    with pytest.raises(ImportError):
        plot_admittance_locus(dummy_x, dummy_y)

    with pytest.raises(ImportError):
        plot_growth_curve(dummy_x, dummy_y)

    with pytest.raises(ImportError):
        plot_angle_map(dummy_x, dummy_x, np.zeros((3, 3)))


def test_plotting_successful():
    """Verify that plotting functions execute successfully and write files when matplotlib is present."""
    if not HAS_MATPLOTLIB:
        pytest.skip("matplotlib not available; skipping plotting execution test.")

    dummy_x = np.linspace(400, 700, 10)
    dummy_y = np.linspace(10, 90, 10)

    with tempfile.TemporaryDirectory() as tmpdir:
        spec_path = os.path.join(tmpdir, "spectrum.png")
        plot_spectrum(dummy_x, dummy_y, dummy_y, A=dummy_y, save_path=spec_path, show=False)
        assert os.path.exists(spec_path)

        field_path = os.path.join(tmpdir, "field.png")
        plot_field(
            dummy_x,
            dummy_y,
            boundaries=[0.0, 150.0],
            layer_names=["SiO2"],
            save_path=field_path,
            show=False,
        )
        assert os.path.exists(field_path)

        admit_path = os.path.join(tmpdir, "admit.png")
        plot_admittance_locus(
            dummy_y, dummy_y, labels=["Substrate", "Layer 1"], save_path=admit_path, show=False
        )
        assert os.path.exists(admit_path)

        growth_path = os.path.join(tmpdir, "growth.png")
        plot_growth_curve(
            dummy_x,
            dummy_y,
            turning_points_thicknesses=[10.0],
            turning_points_values=[50.0],
            save_path=growth_path,
            show=False,
        )
        assert os.path.exists(growth_path)

        angle_path = os.path.join(tmpdir, "angle.png")
        plot_angle_map(dummy_x[:3], dummy_x, np.zeros((3, 10)), save_path=angle_path, show=False)
        assert os.path.exists(angle_path)
