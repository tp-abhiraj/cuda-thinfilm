"""Regression tests added during the manuscript revision (v1.1.0).

They pin down the sign convention N = n - ik with forward waves exp(-i k0 q z),
the decaying-branch rule Im(q) <= 0 in the exit medium, field continuity,
and the power normalisation of layer-resolved absorption.
"""

import numpy as np
import pytest

from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.absorption import calculate_spatial_absorption_profile

# np.trapezoid exists only in NumPy >= 2.0; np.trapz in older versions
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _kretschmann_reference(angle_deg, n0=1.515, N_au=0.197 - 3.09j, d=48.0, wl=633.0):
    """Independent single-layer p-polarised reflectance with the decaying branch."""
    s = n0 * np.sin(np.deg2rad(angle_deg))
    q0 = n0 * np.cos(np.deg2rad(angle_deg))
    q = np.sqrt(N_au**2 - s**2 + 0j)
    qs = np.sqrt(1.0 - s**2 + 0j)
    if qs.imag > 0:
        qs = -qs
    e0, e, es = n0**2 / q0, N_au**2 / q, 1.0 / qs
    dl = 2 * np.pi / wl * d * q
    B = np.cos(dl) + 1j * np.sin(dl) / e * es
    C = 1j * e * np.sin(dl) + np.cos(dl) * es
    r = (e0 * B - C) / (e0 * B + C)
    return abs(r) ** 2


@pytest.mark.parametrize("method", ["tmm", "smatrix"])
def test_kretschmann_spr_dip_uses_decaying_branch(method):
    """Beyond the critical angle the exit-medium wave must decay (SPR dip appears)."""
    angles = [40.0, 44.0, 45.0, 50.0]
    R = []
    for ang in angles:
        st = ThinFilmStack(
            wavelengths=np.array([633.0]),
            incident_medium=1.515,
            substrate=1.0,
            angle_deg=ang,
            polarization="p",
            method=method,
        )
        st.add_layer(0.197 - 3.09j, 48.0)
        R.append(st.calculate()[0][0] / 100.0)
    ref = [_kretschmann_reference(a) for a in angles]
    np.testing.assert_allclose(R, ref, rtol=1e-6, atol=1e-9)
    assert min(R) < 0.2  # plasmon resonance dip


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("angle", [0.0, 60.0])
def test_layer_absorption_sums_to_total(pol, angle):
    """Sum of layer absorptances equals 1 - R - T for a transparent substrate."""
    st = ThinFilmStack(
        wavelengths=np.array([600.0]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=angle,
        polarization=pol,
    )
    st.add_layer("TiO2", 50.0)
    st.add_layer("Ag", 20.0)
    st.add_layer("SiO2", 80.0)
    _, _, A = st.calculate()
    la = st.layer_absorption(600.0)["absorption"]
    np.testing.assert_allclose(np.sum(la), A[0], rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_absorption_profile_integrates_to_layer_absorptance(pol):
    """Integral of Q(z) (Eqs. 31-32) over a layer equals its absorptance A_j."""
    st = ThinFilmStack(
        wavelengths=np.array([600.0]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=60.0,
        polarization=pol,
    )
    st.add_layer("TiO2", 50.0)
    st.add_layer("Ag", 20.0)
    st.add_layer("SiO2", 80.0)
    la = st.layer_absorption(600.0)["absorption"]
    z, q = calculate_spatial_absorption_profile(
        600.0, st.layers, "Air", 1.52, 60.0, pol, points_per_layer=4000
    )
    m = (z >= 50.0) & (z < 70.0)
    np.testing.assert_allclose(_trapezoid(q[m], z[m]), la[1] / 100.0, rtol=2e-3)


def test_field_decays_in_absorbing_substrate():
    st = ThinFilmStack(
        wavelengths=np.array([600.0]), incident_medium="Air", substrate="Si", angle_deg=0.0
    )
    st.add_layer("SiO2", 100.0)
    z, f = st.field_distribution(600.0, polarization="s")
    sub = z > 100.0
    assert np.all(np.diff(f[sub]) <= 1e-12)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_field_continuous_across_index_matched_interface(pol):
    """With an n=1 first layer the field must be continuous at the air interface."""
    st = ThinFilmStack(
        wavelengths=np.array([600.0]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=30.0,
        polarization=pol,
    )
    st.add_layer(1.0, 50.0)
    st.add_layer(1.52, 60.0)
    z, f = st.field_distribution(600.0, polarization=pol, points_per_layer=2000)
    i_med = np.where(z < 0.0)[0][-1]
    i_lay = np.where(z >= 0.0)[0][0]
    # extrapolate the medium-side value to z = 0 with the local slope
    slope = (f[i_med] - f[i_med - 1]) / (z[i_med] - z[i_med - 1])
    f_med0 = f[i_med] + slope * (0.0 - z[i_med])
    assert abs(f_med0 - f[i_lay]) < 2e-3


def test_batched_merit_respects_target_angle_and_polarization():
    """MeritFunction.evaluate_batch must agree with the single-design evaluate() for
    targets at oblique incidence and a specific polarization (multi-angle design)."""
    from cuda_thinfilm import MeritFunction, SpectralTarget

    wl = np.linspace(450.0, 750.0, 61)
    st = ThinFilmStack(wavelengths=wl, incident_medium="Air", substrate=1.52, angle_deg=0.0)
    for m, d in [("TiO2", 60.0), ("SiO2", 90.0), ("TiO2", 40.0)]:
        st.add_layer(m, d)
    mf = MeritFunction(targets=[
        SpectralTarget("R", wl, np.zeros_like(wl), angle_deg=0.0),
        SpectralTarget("R", wl, np.zeros_like(wl), angle_deg=45.0, polarization="p"),
        SpectralTarget("T", wl, np.ones_like(wl), angle_deg=30.0, polarization="s"),
    ])
    X = np.array([[60.0, 90.0, 40.0], [55.0, 100.0, 35.0], [80.0, 70.0, 20.0]])
    batch = mf.evaluate_batch(st, X)
    single = []
    for row in X:
        for layer, d in zip(st.layers, row):
            layer["thickness_nm"] = float(d)
        st._invalidate_cache()
        single.append(mf.evaluate(st))
    np.testing.assert_allclose(batch, single, rtol=1e-8)
    assert st.angle_deg == 0.0


def test_batched_gradient_refinement_matches_sequential():
    """L-BFGS-B with the batched finite-difference gradient must reach the same design
    as SciPy's sequential finite differences, with far fewer merit-function calls."""
    from cuda_thinfilm import MeritFunction, SpectralTarget
    from cuda_thinfilm.optimize import optimize_stack

    wl = np.linspace(450.0, 750.0, 61)

    def make():
        st = ThinFilmStack(wavelengths=wl, incident_medium="Air", substrate=1.52)
        for m, d in [("TiO2", 30.0), ("SiO2", 70.0), ("TiO2", 90.0), ("SiO2", 100.0)]:
            st.add_layer(m, d)
        return st

    mf = MeritFunction(targets=[
        SpectralTarget("R", wl, np.zeros_like(wl), angle_deg=0.0),
        SpectralTarget("R", wl, np.zeros_like(wl), angle_deg=30.0, polarization="p"),
    ])
    kw = dict(bounds=[(5.0, 250.0)] * 4, method="L-BFGS-B", merit_function=mf, maxiter=30)
    seq = optimize_stack(make(), batched_gradient=False, **kw)
    bat = optimize_stack(make(), **kw)
    assert bat["final_error"] <= seq["final_error"] * (1 + 1e-5) + 1e-12
    np.testing.assert_allclose(
        bat["optimized_thicknesses"], seq["optimized_thicknesses"], atol=0.05
    )
    np.testing.assert_allclose(bat["final_error"], seq["final_error"], rtol=1e-5)
    assert bat["nfev"] * 4 < seq["nfev"]
