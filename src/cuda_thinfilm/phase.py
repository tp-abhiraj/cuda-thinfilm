from __future__ import annotations
import numpy as np
from typing import Union, Tuple

# Exact speed of light in vacuum (m/s)
c_light = 299792458.0


def calculate_phase(
    coeff: np.ndarray,
    unwrap: bool = True,
    degrees: bool = False,
    use_cuda: bool = False,
) -> np.ndarray:
    """
    Calculate the phase of a complex coefficient array.

    Parameters
    ----------
    coeff : ndarray
        Complex amplitude coefficient array.
    unwrap : bool, optional
        Unwrap phase if True (default: True).
    degrees : bool, optional
        Return phase in degrees if True, radians if False (default: False).
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    phase : ndarray
    """
    from cuda_thinfilm.gpu_utils import get_xp, to_numpy, gpu_unwrap
    xp = get_xp(use_cuda)

    coeff_xp = xp.asarray(coeff)
    phase = xp.angle(coeff_xp)

    if unwrap:
        phase = gpu_unwrap(phase, xp=xp)
    if degrees:
        phase = xp.degrees(phase)

    return to_numpy(phase) if xp is not np else np.asarray(phase)


def calculate_group_delay(
    wavelength_nm: np.ndarray,
    coeff: np.ndarray,
    use_cuda: bool = False,
) -> np.ndarray:
    """
    Calculate Group Delay (GD) in femtoseconds from complex coefficients.

    GD = -dφ/dω

    Parameters
    ----------
    wavelength_nm : ndarray
        Wavelengths array in nanometers.
    coeff : ndarray
        Complex amplitude coefficient array.
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    gd_fs : ndarray
        Group delay in femtoseconds.
    """
    from cuda_thinfilm.gpu_utils import get_xp, to_numpy, gpu_unwrap, gpu_gradient
    xp = get_xp(use_cuda)

    wl_m = xp.asarray(wavelength_nm, dtype=float) * 1e-9
    wl_m = xp.where(wl_m == 0.0, 1e-30, wl_m)
    omega = 2.0 * xp.pi * c_light / wl_m
    phi = xp.angle(xp.asarray(coeff))

    # Sort by omega ascending for correct numerical derivative
    sort_idx = xp.argsort(omega)
    omega_sorted = omega[sort_idx]
    phi_sorted = phi[sort_idx]

    # Unwrap phase along sorted omega
    phi_unwrapped = gpu_unwrap(phi_sorted, xp=xp)

    # Guard against duplicate omega values — work on host for safety
    omega_np = to_numpy(omega_sorted) if xp is not np else np.asarray(omega_sorted)
    phi_np   = to_numpy(phi_unwrapped) if xp is not np else np.asarray(phi_unwrapped)

    d_omega = np.diff(omega_np)
    if np.any(d_omega == 0.0):
        omega_np = omega_np.copy()
        for i in range(1, len(omega_np)):
            if omega_np[i] <= omega_np[i-1]:
                omega_np[i] = omega_np[i-1] + 1e-15

    # Compute derivative: GD = -dphi/domega
    gd_sorted_np = -np.gradient(phi_np, omega_np)

    # Map back to original order
    sort_idx_np = to_numpy(sort_idx) if xp is not np else np.asarray(sort_idx)
    unsort_idx = np.argsort(sort_idx_np)
    gd_seconds = gd_sorted_np[unsort_idx]

    # Convert to femtoseconds (1s = 1e15 fs)
    return gd_seconds * 1e15


def calculate_gdd(
    wavelength_nm: np.ndarray,
    coeff: np.ndarray,
    use_cuda: bool = False,
) -> np.ndarray:
    """
    Calculate Group Delay Dispersion (GDD) in femtoseconds squared.

    GDD = d²φ/dω²

    Parameters
    ----------
    wavelength_nm : ndarray
        Wavelengths array in nanometers.
    coeff : ndarray
        Complex amplitude coefficient array.
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    gdd_fs2 : ndarray
        Group delay dispersion in femtoseconds squared.
    """
    from cuda_thinfilm.gpu_utils import get_xp, to_numpy, gpu_unwrap
    xp = get_xp(use_cuda)

    wl_m = xp.asarray(wavelength_nm, dtype=float) * 1e-9
    wl_m = xp.where(wl_m == 0.0, 1e-30, wl_m)
    omega = 2.0 * xp.pi * c_light / wl_m
    phi = xp.angle(xp.asarray(coeff))

    sort_idx = xp.argsort(omega)
    omega_sorted = omega[sort_idx]
    phi_sorted = phi[sort_idx]

    phi_unwrapped = gpu_unwrap(phi_sorted, xp=xp)

    # Work on host for gradient (safe on all CuPy versions)
    omega_np = to_numpy(omega_sorted) if xp is not np else np.asarray(omega_sorted)
    phi_np   = to_numpy(phi_unwrapped) if xp is not np else np.asarray(phi_unwrapped)
    sort_idx_np = to_numpy(sort_idx) if xp is not np else np.asarray(sort_idx)

    d_omega = np.diff(omega_np)
    if np.any(d_omega == 0.0):
        omega_np = omega_np.copy()
        for i in range(1, len(omega_np)):
            if omega_np[i] <= omega_np[i-1]:
                omega_np[i] = omega_np[i-1] + 1e-15

    dphi_domega = np.gradient(phi_np, omega_np)
    gdd_sorted_np = np.gradient(dphi_domega, omega_np)

    unsort_idx = np.argsort(sort_idx_np)
    gdd_seconds2 = gdd_sorted_np[unsort_idx]

    return gdd_seconds2 * 1e30


def calculate_tod(
    wavelength_nm: np.ndarray,
    coeff: np.ndarray,
    use_cuda: bool = False,
) -> np.ndarray:
    """
    Calculate Third-Order Dispersion (TOD) in femtoseconds cubed.

    TOD = d³φ/dω³

    Parameters
    ----------
    wavelength_nm : ndarray
        Wavelengths array in nanometers.
    coeff : ndarray
        Complex amplitude coefficient array.
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    tod_fs3 : ndarray
        Third-order dispersion in femtoseconds cubed.
    """
    from cuda_thinfilm.gpu_utils import get_xp, to_numpy, gpu_unwrap
    xp = get_xp(use_cuda)

    wl_m = xp.asarray(wavelength_nm, dtype=float) * 1e-9
    wl_m = xp.where(wl_m == 0.0, 1e-30, wl_m)
    omega = 2.0 * xp.pi * c_light / wl_m
    phi = xp.angle(xp.asarray(coeff))

    sort_idx = xp.argsort(omega)
    omega_sorted = omega[sort_idx]
    phi_sorted = phi[sort_idx]

    phi_unwrapped = gpu_unwrap(phi_sorted, xp=xp)

    omega_np = to_numpy(omega_sorted) if xp is not np else np.asarray(omega_sorted)
    phi_np   = to_numpy(phi_unwrapped) if xp is not np else np.asarray(phi_unwrapped)
    sort_idx_np = to_numpy(sort_idx) if xp is not np else np.asarray(sort_idx)

    d_omega = np.diff(omega_np)
    if np.any(d_omega == 0.0):
        omega_np = omega_np.copy()
        for i in range(1, len(omega_np)):
            if omega_np[i] <= omega_np[i-1]:
                omega_np[i] = omega_np[i-1] + 1e-15

    dphi_domega = np.gradient(phi_np, omega_np)
    gdd_sorted_np = np.gradient(dphi_domega, omega_np)
    tod_sorted_np = np.gradient(gdd_sorted_np, omega_np)

    unsort_idx = np.argsort(sort_idx_np)
    tod_seconds3 = tod_sorted_np[unsort_idx]

    return tod_seconds3 * 1e45


def calculate_dispersion(
    wavelength_nm: np.ndarray,
    coeff: np.ndarray,
    degrees: bool = False,
    use_cuda: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate phase, Group Delay (GD), and Group Delay Dispersion (GDD) simultaneously.

    Parameters
    ----------
    wavelength_nm : ndarray
        Wavelengths array in nanometers.
    coeff : ndarray
        Complex amplitude coefficient array.
    degrees : bool, optional
        Return phase in degrees if True, radians if False (default: False).
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    phase : ndarray
        Unwrapped phase (radians or degrees).
    gd : ndarray
        Group delay in femtoseconds.
    gdd : ndarray
        Group delay dispersion in femtoseconds squared.
    """
    phase = calculate_phase(coeff, unwrap=True, degrees=degrees, use_cuda=use_cuda)
    gd = calculate_group_delay(wavelength_nm, coeff, use_cuda=use_cuda)
    gdd = calculate_gdd(wavelength_nm, coeff, use_cuda=use_cuda)
    return phase, gd, gdd
