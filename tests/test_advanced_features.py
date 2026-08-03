import numpy as np
import pytest
import os
from cuda_thinfilm import ThinFilmStack, MeritFunction, Material


def test_graded_packing_layer():
    stack = ThinFilmStack(wavelengths=[500.0])
    stack.add_graded_packing_layer(
        material="TiO2",
        thickness_nm=200.0,
        packing_start=0.8,
        packing_end=1.0,
        slices=10
    )
    assert len(stack.layers) == 10
    assert np.allclose(stack.layers[0]["packing_density"], 0.81) # midpoint of first slice (0.8 + 0.1*(1.0-0.8)/2 = 0.81)
    assert np.allclose(stack.layers[-1]["packing_density"], 0.99)

def test_chirped_bragg_mirror():
    stack = ThinFilmStack(wavelengths=[550.0])
    stack.add_chirped_bragg_mirror(
        high_index_material="TiO2",
        low_index_material="SiO2",
        center_wavelength_start_nm=700.0,
        center_wavelength_end_nm=950.0,
        periods=5
    )
    assert len(stack.layers) == 10

def test_microcavity():
    stack = ThinFilmStack(wavelengths=[650.0])
    stack.add_microcavity(
        mirror_high="TiO2",
        mirror_low="SiO2",
        mirror_periods=4,
        cavity_material="SiO2",
        cavity_wavelength_nm=650.0
    )
    # 4 pairs of DBR1 + 1 cavity + 4 pairs of DBR2 = 8 + 1 + 8 = 17 layers
    assert len(stack.layers) == 17

def test_ellipsometry_rho():
    stack = ThinFilmStack(wavelengths=[500.0, 600.0], angle_deg=45.0)
    stack.add_layer("TiO2", 80.0)
    rho = stack.ellipsometry_rho()
    assert len(rho) == 2
    assert np.all(np.isfinite(rho))

def test_tod():
    stack = ThinFilmStack(wavelengths=np.linspace(500, 600, 50))
    stack.add_layer("TiO2", 80.0)
    tod = stack.tod()
    assert len(tod) == 50
    assert np.all(np.isfinite(tod))

def test_absorption_and_power():
    stack = ThinFilmStack(wavelengths=np.array([550.0]))
    stack.add_layer("SiO2", 80.0)
    stack.add_layer("TiO2", 50.0)
    
    abs_data = stack.layer_absorption(550.0)
    assert "layers" in abs_data
    assert len(abs_data["absorption"]) == 2
    
    z, p_z = stack.absorption_profile(550.0)
    assert len(z) == len(p_z)
    assert np.all(p_z >= 0.0)
    
    z, power = stack.absorbed_power_density(550.0, input_power_density=1e6)
    assert len(z) == len(power)
    assert np.all(power >= 0.0)
    
    damage = stack.laser_damage_analysis(980.0, input_power_density=1e6)
    assert "peak_field_enhancement" in damage
    assert "highest_risk_layer" in damage
    assert "normalized_damage_indicator" in damage

def test_polarization_properties():
    stack = ThinFilmStack(wavelengths=np.array([550.0]), angle_deg=45.0)
    stack.add_layer("TiO2", 80.0)
    
    props = stack.polarization_properties()
    assert "diattenuation" in props
    assert "retardance_rad" in props
    assert "polarization_dependent_loss_db" in props

def test_band_structure():
    stack = ThinFilmStack(wavelengths=np.linspace(400, 800, 50))
    unit_cell = [("TiO2", 65.0), ("SiO2", 103.0)]
    band = stack.band_structure(unit_cell, periods=10, wavelength_range=(400.0, 800.0), samples=20)
    assert "bloch_phase" in band
    assert "stopband" in band
    assert len(band["stopband"]) == 20

def test_averages():
    stack = ThinFilmStack(wavelengths=np.linspace(500, 600, 10))
    stack.add_layer("TiO2", 80.0)
    
    scan = stack.angle_scan(angles=[0.0, 15.0, 30.0])
    assert scan["R"].shape == (3, 10)
    
    cone = stack.cone_average(center_angle=0.0, numerical_aperture=0.2, samples=5)
    assert len(cone["R"]) == 10
    
    g_beam = stack.gaussian_beam_average(center_angle=15.0, divergence_deg=2.0, samples=5)
    assert len(g_beam["R"]) == 10

def test_color_difference():
    stack = ThinFilmStack(wavelengths=np.linspace(380, 780, 81))
    stack.add_layer("TiO2", 80.0)
    
    res = stack.angle_dependent_color(angles=[0, 15])
    assert 0.0 in res
    assert 15.0 in res
    
    diff = stack.color_difference([50.0, 10.0, -10.0])
    assert isinstance(diff, float)

def test_emissivity():
    stack = ThinFilmStack(wavelengths=np.linspace(2500, 25000, 50))
    stack.add_layer(1.5, 500.0)
    eps = stack.emissivity(temperature_K=300.0, wavelength_range=(2500.0, 25000.0), samples=10)
    assert 0.0 <= eps <= 1.0

def test_stress_analysis():
    stack = ThinFilmStack(wavelengths=[550.0])
    stack.add_layer("TiO2", 80.0)
    res = stack.stress_analysis(substrate_thickness_mm=1.0)
    assert "curvature_m1" in res
    assert "radius_of_curvature_m" in res

def test_refine():
    stack = ThinFilmStack(wavelengths=np.linspace(400, 700, 20))
    stack.add_layer("TiO2", 80.0)
    
    merit = MeritFunction()
    merit.add_reflectance_target(wavelength_range=(450, 650), target=0.01)
    
    res = stack.refine(merit_function=merit, maxiter=2)
    assert "optimized_thicknesses" in res
    assert len(res["optimized_thicknesses"]) == 1

def test_monitoring():
    stack = ThinFilmStack(wavelengths=np.linspace(400, 800, 50))
    stack.add_layer("TiO2", 80.0)
    stack.add_layer("SiO2", 120.0)
    
    curve = stack.monitoring_curve(layer_index=1, monitor_wavelength_nm=550.0, thickness_range_nm=(0, 120), samples=10)
    assert len(curve["thickness"]) == 10
    assert len(curve["signal"]) == 10
    
    growth = stack.growth_spectrum(layer_index=1, thickness_range_nm=(0, 120), samples=10)
    assert growth["reflectance"].shape == (10, 50)

def test_errors_and_exports(tmp_path):
    stack = ThinFilmStack(wavelengths=np.linspace(400, 700, 10))
    stack.add_layer("TiO2", 80.0)
    
    stack.with_random_thickness_errors(sigma_nm=1.0)
    stack.with_random_index_errors(sigma_n=0.01)
    stack.simulate_deposition_errors(rate_error=0.01)
    
    csv_file = os.path.join(tmp_path, "test.csv")
    json_file = os.path.join(tmp_path, "test.json")
    yaml_file = os.path.join(tmp_path, "test.yaml")
    rt_file = os.path.join(tmp_path, "test_rt.csv")
    
    stack.export_csv(csv_file)
    stack.export_stack_json(json_file)
    stack.export_stack_yaml(yaml_file)
    stack.export_rt_table(rt_file)
    
    assert os.path.exists(csv_file)
    assert os.path.exists(json_file)
    assert os.path.exists(yaml_file)
    assert os.path.exists(rt_file)
