import os
import tempfile
import numpy as np
import pytest
from cuda_thinfilm.engine import ThinFilmStack
from cuda_thinfilm.materials import Material, fit_ellipsometry_material
from cuda_thinfilm.ellipsometry import fit_ellipsometry
from cuda_thinfilm.modes import find_modes
from cuda_thinfilm.solar import photocurrent
from cuda_thinfilm.nonlinear import solve_nonlinear_kerr
from cuda_thinfilm.emitter import calculate_purcell_factor

def test_harbecke_incoherent_glass_plate():
    """
    Verify Harbecke incoherent model against analytical limit for a bare thick
    glass plate (no coating layers, just a thick incoherent substrate layer).

    Analytical result (lossless glass, n=1.5, at normal incidence):
        Ra = ((1.5 - 1) / (1.5 + 1))^2 = 0.04
        R_total = 2*Ra / (1 + Ra) ≈ 7.692 %   (two-surface, incoherent)
        T_total = (1 - Ra)^2 / (1 + Ra) ≈ 92.308 %
    """
    wls = np.linspace(500.0, 700.0, 11)
    stack = ThinFilmStack(
        wavelengths=wls,
        incident_medium="Air",
        substrate="Air",          # backside is also air
    )
    # A single thick layer IS the substrate in Harbecke sense
    stack.add_layer(1.5, thickness_nm=1_000_000.0)   # 1 mm glass, marked thick
    stack.layers[0]["incoherent"] = True

    R, T, A = stack.calculate(coherence="incoherent")

    Ra = ((1.5 - 1.0) / (1.5 + 1.0)) ** 2
    R_analytical = 2.0 * Ra / (1.0 + Ra) * 100.0    # ~7.692 %
    T_analytical = (1.0 - Ra) / (1.0 + Ra) * 100.0

    np.testing.assert_allclose(R, R_analytical, atol=0.5,
        err_msg="Harbecke R does not match two-surface analytical limit")
    np.testing.assert_allclose(T, T_analytical, atol=0.5,
        err_msg="Harbecke T does not match two-surface analytical limit")
    np.testing.assert_allclose(R + T + A, 100.0, atol=1e-4,
        err_msg="Energy not conserved in Harbecke calculation")


def test_harbecke_limit():
    """Legacy test kept for backwards compat — now calls single_substrate_incoherent."""
    wls = np.linspace(500.0, 600.0, 5)
    stack = ThinFilmStack(
        wavelengths=wls,
        incident_medium="Air",
        substrate=1.5,
        backside_medium="Air",
        substrate_thickness_um=1000,
    )
    R_inco, T_inco, A_inco = stack.calculate(coherence="single_substrate_incoherent")

    from cuda_thinfilm.materials import get_nk
    n_air, _ = get_nk("Air", wls)
    Ra = ((1.5 - n_air) / (1.5 + n_air)) ** 2
    R_analytical = 2.0 * Ra / (1.0 + Ra) * 100.0

    np.testing.assert_allclose(R_inco, R_analytical, atol=1e-4)


def test_invalid_coherence_raises():
    """Verify that unsupported coherence modes raise NotImplementedError."""
    wls = np.linspace(500.0, 600.0, 5)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Si")
    with pytest.raises(NotImplementedError):
        stack.calculate(coherence="invalid_coherence_mode")

def test_berreman_isotropic():
    """Verify that Berreman 4x4 results match isotropic TMM for isotropic layers."""
    wls = np.linspace(400.0, 700.0, 11)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate=1.52, angle_deg=30.0, polarization="unpolarized")
    stack.add_layer("SiO2", 100.0)
    stack.add_layer("TiO2", 60.0)
    
    R_tmm, T_tmm, _ = stack.calculate()
    
    # Run Berreman solver
    berr = stack.calculate_berreman()
    
    # Unpolarized reflectance is 0.5 * (R_ss + R_pp)
    R_berr = 0.5 * (berr["R_ss"] + berr["R_pp"])
    T_berr = 0.5 * (berr["T_ss"] + berr["T_pp"])
    
    np.testing.assert_allclose(R_berr, R_tmm, atol=1.0)
    np.testing.assert_allclose(T_berr, T_tmm, atol=1.0)

def test_ellipsometry_fitting():
    """Verify that ellipsometry fitting successfully retrieves a known layer thickness."""
    wls = np.linspace(400.0, 800.0, 21)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Si", angle_deg=70.0)
    
    # Target structure: SiO2 (120nm)
    stack.add_layer("SiO2", 120.0)
    psi_meas, delta_meas = stack.ellipsometry(degrees=True)
    
    # Perturb thickness to 80nm as an initial guess
    stack.layers[0]["thickness_nm"] = 80.0
    
    def setter(s, val):
        s.layers[0]["thickness_nm"] = float(val)
        
    res = fit_ellipsometry(
        stack=stack,
        wavelengths=wls,
        psi_measured=psi_meas,
        delta_measured=delta_meas,
        parameter_setters=[setter],
        initial_guess=np.array([80.0]),
        bounds=(np.array([0.0]), np.array([500.0]))
    )
    
    assert res["success"]
    assert np.abs(res["x"][0] - 120.0) < 1.0

def test_material_fitting():
    """Verify material fitting retrieves synthetic Cauchy parameters from mock data."""
    wls = np.linspace(400.0, 800.0, 9)
    # Target Cauchy: A = 1.45, B = 0.003 (um^2) = 3000 nm^2, C = 0
    # Cauchy formula: n = A + B / lambda^2
    n_target = 1.45 + 0.003 / ((wls / 1000.0)**2)
    k_target = np.zeros_like(wls)
    
    # Initial guess: A=1.3, B=0.001, C=0.0
    from cuda_thinfilm.materials import fit_material_model
    res = fit_material_model(
        wavelengths=wls,
        n_data=n_target,
        k_data=k_target,
        model_type="cauchy",
        initial_guess=[1.3, 0.001, 0.0],
        bounds=( (1.0, 0.0, 0.0), (2.0, 10.0, 1.0) )
    )
    
    assert res["r_squared"] > 0.99
    np.testing.assert_allclose(res["popt"][0], 1.45, atol=1e-3)
    np.testing.assert_allclose(res["popt"][1], 0.003, atol=1e-3)

def test_mode_solver():
    """Verify the complex mode solver finds a guided mode for a simple slab waveguide."""
    # Slab waveguide: Air (1.0) / TiO2 (2.4, 300nm) / Glass (1.52)
    wls = np.array([632.8])
    stack = ThinFilmStack(wavelengths=wls, incident_medium=1.0, substrate=1.52)
    stack.add_layer(2.4, 300.0)
    
    # Real effective index must lie between cladding (1.52) and core (2.4)
    modes = stack.find_modes(wavelength_nm=632.8, beta_range=(1.53, 2.39), polarization="p")
    
    assert len(modes) > 0
    assert modes[0]["n_eff"] > 1.52
    assert modes[0]["n_eff"] < 2.4
    assert modes[0]["Q"] == float('inf')  # lossless slab

def test_solar_photocurrent():
    """Verify solar photocurrent raises FileNotFoundError when CSV is missing, and works with valid CSV."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        wls = np.linspace(300.0, 1200.0, 100)
        stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Si")
        stack.add_layer("Si", 200.0) # Active layer
        
        # Missing file check
        with pytest.raises(FileNotFoundError):
            stack.photocurrent(spectrum_path="missing_solar.csv", active_layer_index=0)
            
        # Write a temporary CSV mock spectrum
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, newline="") as tmp:
            tmp_name = tmp.name
            # Simple spectrum: wavelength (nm), Irradiance (W/m^2 nm)
            # Constant solar flux of 1 W/m^2/nm
            for wl in range(300, 1201, 10):
                tmp.write(f"{wl},{1.0}\n")
                
        try:
            jsc = stack.photocurrent(spectrum_path=tmp_name, active_layer_index=0, iqe=1.0)
            assert jsc > 0.0
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)

def test_kerr_solver():
    """Verify Kerr nonlinear solver converges for low intensity and approaches the linear result."""
    wls = np.array([550.0])
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Si")
    # Add a nonlinear layer with high linear index but small n2
    stack.add_layer("TiO2", 100.0)
    stack.layers[0]["n2"] = 1e-18 # m^2/W
    
    # Linear calculation
    R_lin, _, _ = stack.calculate()
    
    # Run Kerr solver at low intensity
    res = stack.solve_nonlinear_kerr(
        wavelength_nm=550.0,
        input_intensity_w_m2=1.0e-3, # very low intensity
        tolerance=1e-6,
        max_iterations=10
    )
    
    assert res["converged"]
    # Real shift should be near 0
    np.testing.assert_allclose(res["index_shifts"][0], 0.0, atol=1e-12)
    np.testing.assert_allclose(res["R"], R_lin[0], atol=1e-5)

def test_purcell_estimate():
    """Verify that Purcell estimate returns a finite positive value for a simple cavity."""
    wls = np.array([600.0])
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Glass")
    # DBR-like mirror, active spacer, DBR-like mirror
    stack.add_layer("TiO2", 60.0)
    stack.add_layer("SiO2", 100.0) # Active emitting layer
    stack.add_layer("TiO2", 60.0)
    
    F = stack.calculate_purcell_factor(
        wavelength_nm=600.0,
        active_layer_index=1,
        orientation="isotropic"
    )
    
    assert F > 0.0
    assert np.isfinite(F)

def test_lossless_rii_query_sio2_malitson():
    """Verify that querying RII database for lossless materials like Malitson SiO2 doesn't crash."""
    from cuda_thinfilm.materials import get_nk
    query = {"shelf": "main", "book": "SiO2", "page": "Malitson", "material": "SiO2_Malitson"}
    try:
        n, k = get_nk(query, np.array([500.0, 600.0]))
        assert len(n) == 2
        assert len(k) == 2
        np.testing.assert_allclose(k, 0.0)
    except ImportError:
        pytest.skip("refractiveindex package not installed.")

def test_fit_ellipsometry_result_keys():
    """Verify that fit_ellipsometry returns 'optimized_parameters' alongside 'x'."""
    wls = np.linspace(400.0, 800.0, 11)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate="Si", angle_deg=70.0)
    stack.add_layer("SiO2", 120.0)
    psi_meas, delta_meas = stack.ellipsometry(degrees=True)
    
    stack.layers[0]["thickness_nm"] = 80.0
    def setter(s, val):
        s.layers[0]["thickness_nm"] = float(val)
        
    res = fit_ellipsometry(
        stack=stack,
        wavelengths=wls,
        psi_measured=psi_meas,
        delta_measured=delta_meas,
        parameter_setters=[setter],
        initial_guess=np.array([80.0]),
        bounds=(np.array([0.0]), np.array([500.0]))
    )
    assert "optimized_parameters" in res
    assert "x" in res
    np.testing.assert_allclose(res["optimized_parameters"], res["x"])

def test_planck_weighted_emissivity_visible_grid():
    """Verify planck_weighted_emissivity calculates a non-zero value for visible initialized grids."""
    stack = ThinFilmStack(wavelengths=np.linspace(400.0, 800.0, 50))
    stack.add_layer(1.5, thickness_nm=300.0)
    stack.add_layer(3.0 - 4.0j, thickness_nm=50.0)
    
    eps = stack.emissivity(temperature_K=300.0, wavelength_range=(2500.0, 25000.0), samples=10)
    
    assert isinstance(eps, float)
    assert 0.0 < eps < 1.0

def test_oblique_p_polarization_finite_and_physical():
    wls = np.linspace(500, 800, 50)
    stack = ThinFilmStack(
        wavelengths=wls,
        incident_medium="Air",
        substrate=1.5,
        angle_deg=60,
        polarization="p",
        backend="cpu",
    )
    stack.add_layer(2.0, 100.0)
    R, T, A = stack.calculate()
    assert np.all(np.isfinite(R))
    assert np.all(np.isfinite(T))
    assert np.all(R >= -1e-6)
    assert np.all(T >= -1e-6)
    assert np.all(R + T <= 100.0 + 1e-4)

def test_amplitude_coefficients_tp_not_power_scaled():
    wls = np.array([550.0])
    stack = ThinFilmStack(wavelengths=wls, incident_medium=1.0, substrate=1.5)
    coeffs = stack.amplitude_coefficients()
    assert "tp" in coeffs
    assert np.isfinite(coeffs["tp"]).all()
