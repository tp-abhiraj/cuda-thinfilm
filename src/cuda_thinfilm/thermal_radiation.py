from __future__ import annotations
import warnings
import numpy as np
from typing import Tuple, Any

_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


def planck_radiance(
    wavelength_nm: np.ndarray,
    temperature_k: float,
    use_cuda: bool = False,
) -> np.ndarray:
    """
    Calculate spectral radiance of a blackbody using Planck's law.

    Parameters
    ----------
    wavelength_nm : ndarray
        Wavelength in nanometers.
    temperature_k : float
        Temperature in Kelvin.
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    radiance : ndarray
        Spectral radiance in W / (m^3 * sr).
    """
    from cuda_thinfilm.gpu_utils import get_xp, to_numpy
    xp = get_xp(use_cuda)

    h   = 6.62607015e-34   # J s
    c   = 2.99792458e8     # m/s
    k_B = 1.380649e-23     # J/K

    wl  = xp.asarray(wavelength_nm, dtype=float) * 1e-9   # nm → m
    exp = (h * c) / (wl * k_B * float(temperature_k))
    exp = xp.clip(exp, 1e-9, 700.0)   # prevent overflow

    numerator   = 2.0 * h * c ** 2
    denominator = (wl ** 5) * (xp.exp(exp) - 1.0)
    result = numerator / denominator

    return to_numpy(result) if xp is not np else np.asarray(result)


def spectral_emissivity(
    stack: Any,
    wavelengths: np.ndarray,
    angle_deg: float = 0.0,
    polarization: str = "unpolarized",
) -> np.ndarray:
    """
    Calculate spectral emissivity using Kirchhoff's law: emissivity(λ, θ) = absorptivity(λ, θ).

    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    wavelengths : ndarray
        Wavelengths in nanometers.
    angle_deg : float, optional
        Incident angle in degrees (default: 0.0).
    polarization : str, optional
        Polarization state (default: 'unpolarized').

    Returns
    -------
    emissivity : ndarray
        Spectral emissivity (0.0 to 1.0).
    """
    orig_wls = stack.wavelengths
    orig_angle = stack.angle_deg
    orig_pol = stack.polarization

    # Temporarily interpolate custom tuple/list layers to match the new wavelengths
    orig_layers_materials = []
    for layer in stack.layers:
        mat = layer["material"]
        orig_layers_materials.append(mat)
        if isinstance(mat, (tuple, list)) and len(mat) == 2:
            n_arr = np.asarray(mat[0], dtype=float)
            k_arr = np.asarray(mat[1], dtype=float)
            n_interp = np.interp(wavelengths, orig_wls, n_arr)
            k_interp = np.interp(wavelengths, orig_wls, k_arr)
            layer["material"] = (n_interp, k_interp)

    orig_inc = stack.incident_medium
    if isinstance(orig_inc, (tuple, list)) and len(orig_inc) == 2:
        n_arr = np.asarray(orig_inc[0], dtype=float)
        k_arr = np.asarray(orig_inc[1], dtype=float)
        n_interp = np.interp(wavelengths, orig_wls, n_arr)
        k_interp = np.interp(wavelengths, orig_wls, k_arr)
        stack.incident_medium = (n_interp, k_interp)

    orig_sub = stack.substrate
    if isinstance(orig_sub, (tuple, list)) and len(orig_sub) == 2:
        n_arr = np.asarray(orig_sub[0], dtype=float)
        k_arr = np.asarray(orig_sub[1], dtype=float)
        n_interp = np.interp(wavelengths, orig_wls, n_arr)
        k_interp = np.interp(wavelengths, orig_wls, k_arr)
        stack.substrate = (n_interp, k_interp)

    try:
        stack.wavelengths = wavelengths
        stack.angle_deg = angle_deg
        stack.polarization = polarization
        _, _, A = stack.calculate()
        return A / 100.0  # Convert percentage to fractional scale
    finally:
        stack.wavelengths = orig_wls
        stack.angle_deg = orig_angle
        stack.polarization = orig_pol
        for i, layer in enumerate(stack.layers):
            layer["material"] = orig_layers_materials[i]
        stack.incident_medium = orig_inc
        stack.substrate = orig_sub


def _check_material_wavelength_coverage(
    stack: Any,
    wavelength_range: Tuple[float, float],
) -> None:
    """
    Emit UserWarnings for any layer whose tabulated n,k data does not overlap
    with the requested wavelength_range.  Only checks string-named materials
    that are present in the bundled JSON database with a known wavelength array.
    """
    from cuda_thinfilm.materials import _load_database, _DATABASE

    _load_database()

    wl_lo, wl_hi = float(wavelength_range[0]), float(wavelength_range[1])

    layers_to_check = list(stack.layers)

    for layer in layers_to_check:
        mat = layer.get("material")
        if not isinstance(mat, str):
            continue  # Skip numeric/tuple/Material-object layers — no tabulated range to check.

        mat_name = mat
        if mat_name.lower() == "air":
            continue

        mat_data = _DATABASE.get(mat_name)
        if mat_data is None:
            continue

        # Only check entries that have an explicit wavelength column (not RII redirects).
        if "wavelength" not in mat_data:
            continue

        mat_wav = mat_data["wavelength"]
        mat_wl_min = float(np.min(mat_wav))
        mat_wl_max = float(np.max(mat_wav))

        # No overlap if thermal range is entirely above or below the material range.
        if wl_lo > mat_wl_max or wl_hi < mat_wl_min:
            warnings.warn(
                f"Material '{mat_name}' has no tabulated data covering the thermal range "
                f"{wl_lo:.0f}–{wl_hi:.0f} nm. "
                f"Flat extrapolation of k=0 will give emissivity=0. "
                f"Provide IR-range n,k data for physically meaningful results.",
                UserWarning,
                stacklevel=4,
            )


def planck_weighted_emissivity(
    stack: Any,
    temperature_K: float,
    wavelength_range: Tuple[float, float] = (2500.0, 25000.0),
    angle_deg: float = 0.0,
    polarization: str = "unpolarized",
    samples: int = 200,
    validate_wavelength_coverage: bool = True,
) -> float:
    """
    Calculate the Planck-weighted average emissivity over a given thermal
    wavelength range via Kirchhoff's law (emissivity = absorptivity).

    The stack's wavelength grid is temporarily replaced with a fine thermal
    grid that spans `wavelength_range`, so results are always physically
    meaningful regardless of the stack's original wavelength setting.

    GPU is used automatically for the Planck radiance calculation when CuPy
    is available and the stack uses the CUDA backend.

    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    temperature_K : float
        Blackbody temperature in Kelvin.
    wavelength_range : tuple of (float, float), optional
        (min_nm, max_nm) thermal wavelength range (default: 2500–25000 nm).
    angle_deg : float, optional
        Incident angle in degrees (default: 0.0).
    polarization : str, optional
        Polarization state (default: 'unpolarized').
    samples : int, optional
        Number of wavelength sample points (default: 200).
    validate_wavelength_coverage : bool, optional
        When True (default), check whether each layer's tabulated n,k data
        covers the requested wavelength_range and emit a UserWarning for any
        layer whose data does not overlap, as flat-extrapolated k=0 will
        produce emissivity=0 that is physically unreliable.

    Returns
    -------
    emissivity : float
        Planck-weighted average emissivity (0.0 to 1.0).
    """
    use_cuda = getattr(stack, "_use_cuda", False)
    wls_thermal = np.linspace(wavelength_range[0], wavelength_range[1], samples)

    # Validate material wavelength coverage before computation.
    if validate_wavelength_coverage:
        _check_material_wavelength_coverage(stack, wavelength_range)

    # Always evaluate absorptivity directly on the thermal grid
    try:
        eps = spectral_emissivity(stack, wls_thermal, angle_deg, polarization)
    except Exception as exc:
        raise RuntimeError(
            f"spectral_emissivity failed on the thermal wavelength grid "
            f"[{wavelength_range[0]:.0f}, {wavelength_range[1]:.0f}] nm: {exc}"
        ) from exc

    # Warn if the result is effectively all zeros (unphysical silent failure).
    # Use atol=1e-6 to catch floating-point near-zero artifacts from k=0 extrapolation.
    if np.allclose(eps, 0.0, rtol=0, atol=1e-6):
        warnings.warn(
            f"planck_weighted_emissivity: spectral emissivity is zero at all "
            f"{samples} sample points in the range "
            f"{wavelength_range[0]:.0f}–{wavelength_range[1]:.0f} nm. "
            f"This is almost certainly caused by material n,k data that does not "
            f"cover the thermal IR range (flat-extrapolated k=0 gives zero absorptance). "
            f"Provide IR-range n,k data for a physically meaningful result.",
            UserWarning,
            stacklevel=2,
        )

    # GPU Planck radiance calculation
    rad = planck_radiance(wls_thermal, temperature_K, use_cuda=use_cuda)

    denominator = _trapezoid(rad, wls_thermal)
    if denominator == 0.0:
        return 0.0
    numerator = _trapezoid(eps * rad, wls_thermal)
    return float(numerator / denominator)
