from __future__ import annotations

import csv
import os
from typing import Any, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Compact AM1.5G reference spectrum for examples/tests.
# For publication-grade solar calculations, users may pass a verified
# ASTM G173/NREL spectrum via spectrum_path.
# Columns: wavelength_nm, irradiance_W_m2_nm
# Sampled at 5 nm intervals from 280 to 4000 nm (NREL/ASTM reference).
# ---------------------------------------------------------------------------
_AM15G_NM = np.array(
    [
        280,
        285,
        290,
        295,
        300,
        305,
        310,
        315,
        320,
        325,
        330,
        335,
        340,
        345,
        350,
        355,
        360,
        365,
        370,
        375,
        380,
        385,
        390,
        395,
        400,
        410,
        420,
        430,
        440,
        450,
        460,
        470,
        480,
        490,
        500,
        510,
        520,
        530,
        540,
        550,
        570,
        590,
        610,
        630,
        650,
        670,
        690,
        710,
        730,
        750,
        800,
        850,
        900,
        950,
        1000,
        1050,
        1100,
        1150,
        1200,
        1250,
        1300,
        1350,
        1400,
        1450,
        1500,
        1550,
        1600,
        1650,
        1700,
        1800,
        1900,
        2000,
        2100,
        2200,
        2300,
        2400,
        2500,
        2600,
        2700,
        2800,
        2900,
        3000,
        3500,
        4000,
    ],
    dtype=float,
)

_AM15G_IRR = np.array(
    [
        0.082,
        0.099,
        0.150,
        0.337,
        0.765,
        1.217,
        1.933,
        2.357,
        2.875,
        3.162,
        3.341,
        3.457,
        3.536,
        3.677,
        4.049,
        4.379,
        4.589,
        4.571,
        4.549,
        4.428,
        4.396,
        4.439,
        4.527,
        4.754,
        5.765,
        6.445,
        6.562,
        6.599,
        7.065,
        7.783,
        6.901,
        7.477,
        7.483,
        7.660,
        7.594,
        7.539,
        7.476,
        7.339,
        7.165,
        7.153,
        6.869,
        6.481,
        6.196,
        5.776,
        5.590,
        5.398,
        5.097,
        4.990,
        4.905,
        4.809,
        4.313,
        3.990,
        3.712,
        3.105,
        2.888,
        2.662,
        2.316,
        2.099,
        1.858,
        1.620,
        1.477,
        1.376,
        1.000,
        0.401,
        0.859,
        0.715,
        0.668,
        0.539,
        0.432,
        0.204,
        0.159,
        0.128,
        0.104,
        0.084,
        0.070,
        0.057,
        0.048,
        0.024,
        0.012,
        0.007,
        0.004,
        0.003,
        0.002,
        0.001,
    ],
    dtype=float,
)


def _load_bundled_am15g() -> tuple[np.ndarray, np.ndarray]:
    """Return (wavelengths_nm, irradiance_W_m2_nm) for the bundled AM1.5G spectrum."""
    return _AM15G_NM.copy(), _AM15G_IRR.copy()


def photocurrent(
    stack: Any,
    spectrum_path: Optional[str] = None,
    active_layer_index: Optional[int] = None,
    iqe: float = 1.0,
    solar_spectrum: str = "AM1.5G",
    solar_data_path: Optional[str] = None,
) -> float:
    """
    Calculate the short-circuit photocurrent density (Jsc) in mA/cm² of the
    active layer.

    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    spectrum_path : str, optional
        Path to a solar spectral irradiance CSV (wavelength_nm, W/m²/nm).
        If ``None`` and ``solar_data_path`` is also ``None``, the bundled
        ASTM AM1.5G Global Tilt spectrum is used automatically.
    active_layer_index : int or None, optional
        Index of the active absorbing layer in the stack.  When ``None``
        (default), the *total* stack absorptance is used in the integral.
        When an integer is given, only the absorptance of that specific layer
        is used (layer-resolved calculation).
    iqe : float, optional
        Internal Quantum Efficiency (0.0–1.0, default: 1.0).
    solar_spectrum : str, optional
        Spectrum identifier when using the bundled data.  Currently only
        ``"AM1.5G"`` is supported (default: ``"AM1.5G"``).
    solar_data_path : str, optional
        Alias for ``spectrum_path`` (legacy kwarg, takes precedence).

    Returns
    -------
    jsc : float
        Estimated short-circuit current density in mA/cm².
    """
    from cuda_thinfilm.gpu_utils import get_xp, to_numpy

    use_cuda = getattr(stack, "_use_cuda", False)
    xp = get_xp(use_cuda)

    # Resolve path aliases
    resolved_path = solar_data_path if solar_data_path is not None else spectrum_path

    if active_layer_index is not None and (
        active_layer_index < 0 or active_layer_index >= len(stack.layers)
    ):
        raise ValueError(
            f"Invalid active_layer_index {active_layer_index}. "
            f"Stack has {len(stack.layers)} layers."
        )

    # ------------------------------------------------------------------
    # Load spectrum
    # ------------------------------------------------------------------
    if resolved_path is not None:
        if not os.path.exists(resolved_path):
            raise FileNotFoundError(f"Solar spectrum data file not found at '{resolved_path}'.")
        wavelengths_src: list[float] = []
        irradiance_src: list[float] = []
        with open(resolved_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or len(row) < 2:
                    continue
                try:
                    wavelengths_src.append(float(row[0]))
                    irradiance_src.append(float(row[1]))
                except ValueError:
                    continue
        if not wavelengths_src:
            raise ValueError(f"No valid spectral data parsed from file '{resolved_path}'.")
        wavelengths_csv = np.array(wavelengths_src)
        irradiance_csv = np.array(irradiance_src)
        # Auto-detect micrometer wavelength grid
        if np.max(wavelengths_csv) < 10.0:
            wavelengths_csv = wavelengths_csv * 1000.0
            irradiance_csv = irradiance_csv / 1000.0
    else:
        wavelengths_csv, irradiance_csv = _load_bundled_am15g()

    # Interpolate solar irradiance onto the stack's wavelength grid (CPU — numpy.interp)
    irradiance = np.interp(stack.wavelengths, wavelengths_csv, irradiance_csv, left=0.0, right=0.0)

    # ------------------------------------------------------------------
    # Per-wavelength fractional absorption.
    # If active_layer_index is specified use layer-resolved absorptance;
    # otherwise fall back to the total stack absorptance.
    # ------------------------------------------------------------------
    from cuda_thinfilm.absorption import calculate_layer_absorption
    from cuda_thinfilm.materials import get_nk

    T_env = getattr(stack, "_temperature", None)

    if active_layer_index is not None:
        # Layer-resolved absorptance for the specified layer
        A_active = []
        for wl in stack.wavelengths:
            n_med, k_med = get_nk(stack.incident_medium, wl, temperature=T_env)
            N_med = n_med - 1j * k_med
            n_sub, k_sub = get_nk(stack.substrate, wl, temperature=T_env)
            N_sub = n_sub - 1j * k_sub

            abs_all = calculate_layer_absorption(
                wavelength_nm=wl,
                layers=stack.layers,
                incident_medium=N_med,
                substrate=N_sub,
                angle_deg=stack.angle_deg,
                polarization=stack.polarization,
                admitt=stack.admitt,
                use_cuda=use_cuda,
            )
            A_active.append(abs_all[active_layer_index])

        A_active_arr = np.array(A_active)
    else:
        # Total stack absorptance path
        _, _, A_total = stack.calculate()
        A_active_arr = np.asarray(A_total) / 100.0

    # ------------------------------------------------------------------
    # Jsc = q ∫ Φ(λ) · A(λ) · IQE dλ   [mA cm⁻²]
    # GPU-accelerate the integrand multiplication and trapezoidal integration.
    # ------------------------------------------------------------------
    h = 6.62607015e-34
    c = 2.99792458e8
    q = 1.60217663e-19
    factor = 1e-10 * q / (h * c)  # = q·1e-9·1e-4 / (h·c)

    wl_xp = xp.asarray(stack.wavelengths)
    irr_xp = xp.asarray(irradiance)
    A_xp = xp.asarray(A_active_arr)

    integrand_xp = irr_xp * wl_xp * A_xp * xp.array(iqe * factor)

    # CuPy trapz / trapezoid
    if xp is not np:
        try:
            _trapz = getattr(xp, "trapezoid", getattr(xp, "trapz", None))
            jsc_xp = _trapz(integrand_xp, wl_xp)
            jsc = float(jsc_xp)
        except Exception:
            # Fallback to CPU if CuPy trapz fails
            jsc = float(np.trapz(to_numpy(integrand_xp), to_numpy(wl_xp)))
    else:
        _trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
        jsc = float(_trapezoid(np.asarray(integrand_xp), np.asarray(wl_xp)))

    return jsc
