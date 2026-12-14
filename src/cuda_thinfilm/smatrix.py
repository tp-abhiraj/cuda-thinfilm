from __future__ import annotations

import numpy as np

from cuda_thinfilm.gpu_utils import get_xp, to_numpy


def calculate_smatrix(
    wave_spacing: np.ndarray,
    N_layers: np.ndarray,
    N_medium: complex,
    N_substrate: complex,
    thicknesses: np.ndarray,
    starting_angle: float,
    polarization: str,
    use_cuda: bool,
    admitt: float = 0.0026544,
):
    """
    Calculate reflectance and transmittance spectra using the S-matrix propagation algorithm.

    This implementation is numerically stable for highly absorbing or very thick stacks.

    Parameters
    ----------
    wave_spacing : ndarray
        Wavelength grid in nanometers.
    N_layers : ndarray
        Refractive indices of the layers, shape (num_layers, num_wavelengths).
    N_medium : complex or ndarray
        Refractive index of the incident medium.
    N_substrate : complex or ndarray
        Refractive index of the substrate.
    thicknesses : ndarray
        Thicknesses of the layers.
    starting_angle : float
        Angle of incidence in radians.
    polarization : str
        "s", "p", or "unpolarized".
    use_cuda : bool
        Whether to use CuPy if available.
    admitt : float
        Optical admittance scaling factor.

    Returns
    -------
    ts, rs, tp, rp : Tuple[ndarray, ndarray, ndarray, ndarray] or similar depending on polarization
        Complex amplitude coefficients (or power spectra depending on needs,
        but let's return the complex coefficients rs, rp, ts, tp on host CPU).
    """
    xp = get_xp(use_cuda)

    num_wavelengths = len(wave_spacing)
    num_layers = N_layers.shape[0]

    # Send variables to GPU if enabled
    wavelengths = xp.asarray(wave_spacing, dtype=xp.float64)
    N_lay = xp.asarray(N_layers, dtype=xp.complex128)
    N_med = xp.asarray(N_medium, dtype=xp.complex128)
    N_sub = xp.asarray(N_substrate, dtype=xp.complex128)
    thick = xp.asarray(thicknesses, dtype=xp.float64)

    # 1. Propagate angles and calculate admittances
    # S and P calculations
    sin_start = xp.sin(starting_angle)

    # We will build list of admittances for each layer j = 0 (medium) to num_layers+1 (substrate)
    eta_med_s, eta_med_p = _get_admittance(N_med, sin_start, starting_angle, admitt, xp)
    eta_sub_s, eta_sub_p = _get_admittance(N_sub, N_med * sin_start, None, admitt, xp)

    eta_layers_s = []
    eta_layers_p = []
    cos_layers = []

    for j in range(num_layers):
        N = N_lay[j]
        cos_term = xp.sqrt(N * N - (N_med * sin_start) ** 2)
        cos_term = xp.where(xp.imag(cos_term) > 0.0, -cos_term, cos_term)
        eta_layers_s.append(admitt * cos_term)
        eta_layers_p.append(admitt * (N * N) / cos_term)
        cos_layers.append(cos_term)

    # We run the S-matrix propagation loop for S and P
    rs, ts = _propagate_smatrix_pol(
        wavelengths,
        eta_med_s,
        eta_sub_s,
        eta_layers_s,
        cos_layers,
        N_lay,
        thick,
        num_layers,
        num_wavelengths,
        xp,
    )
    rp, tp = _propagate_smatrix_pol(
        wavelengths,
        eta_med_p,
        eta_sub_p,
        eta_layers_p,
        cos_layers,
        N_lay,
        thick,
        num_layers,
        num_wavelengths,
        xp,
    )

    # Return to CPU
    return to_numpy(rs), to_numpy(ts), to_numpy(rp), to_numpy(tp)


def _get_admittance(N, sin_start, theta, admitt, xp):
    """Calculate S and P optical admittances for a medium of index N."""
    if theta is not None:
        cos_theta = xp.cos(theta)
    else:
        # Snell's law angle propagation
        sin_theta = sin_start / N
        cos_theta = xp.sqrt(1.0 - sin_theta**2)
        q = N * cos_theta
        cos_theta = xp.where(xp.imag(q) > 0.0, -cos_theta, cos_theta)

    eta_s = admitt * N * cos_theta
    eta_p = admitt * N / cos_theta
    return eta_s, eta_p


def _propagate_smatrix_pol(
    wavelengths,
    eta_med,
    eta_sub,
    eta_layers,
    cos_layers,
    N_layers,
    thicknesses,
    num_layers,
    num_wavelengths,
    xp,
):
    """Run S-matrix propagation for a single polarization."""
    # Initialize global S-matrix as identity (no layers yet)
    # S = [[T11, R12], [R21, T22]]
    T11 = xp.ones(num_wavelengths, dtype=xp.complex128)
    T22 = xp.ones(num_wavelengths, dtype=xp.complex128)
    R12 = xp.zeros(num_wavelengths, dtype=xp.complex128)
    R21 = xp.zeros(num_wavelengths, dtype=xp.complex128)

    # List of all admittances: medium, layers, substrate
    all_eta = [eta_med] + eta_layers + [eta_sub]

    # Loop over all interfaces: j -> j+1 from j=0 (medium interface) to j=num_layers (substrate interface)
    for j in range(num_layers + 1):
        eta_j = all_eta[j]
        eta_jp1 = all_eta[j + 1]

        # Interface Fresnel coefficients (j -> j+1)
        denom = eta_j + eta_jp1
        r = (eta_j - eta_jp1) / denom
        t = 2.0 * eta_j / denom
        t_prime = 2.0 * eta_jp1 / denom

        # Star combination of S_global (A) and S_interface (B)
        # B is: T11_B = t, R12_B = -r, R21_B = r, T22_B = t_prime
        D = 1.0 / (1.0 - R12 * r)

        T11_new = t * T11 * D
        R12_new = -r + t * R12 * t_prime * D
        R21_new = R21 + T22 * r * T11 * D
        T22_new = T22 * t_prime * D

        T11, R12, R21, T22 = T11_new, R12_new, R21_new, T22_new

        # If there is a next layer (j < num_layers), propagate through it
        if j < num_layers:
            d = thicknesses[j]
            N_layers[j]
            cos_theta = cos_layers[j]

            # Phase thickness (delta)
            delta = (2.0 * xp.pi / wavelengths) * d * cos_theta
            P = xp.exp(-1j * delta)

            # Apply layer propagation matrix
            T11 = P * T11
            R12 = P * P * R12
            T22 = P * T22

    # Return complex amplitude coefficients:
    # rs = R21 (reflection from left)
    # ts = T11 (transmission from left)
    return R21, T11
