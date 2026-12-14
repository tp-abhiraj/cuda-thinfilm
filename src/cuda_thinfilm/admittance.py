from __future__ import annotations

import numpy as np

from cuda_thinfilm.gpu_utils import _decaying_branch


def calculate_admittance_locus(
    wavelength_nm: float,
    layers: list,
    incident_medium: float,
    substrate: float,
    angle_deg: float,
    polarization: str = "s",
    admitt: float = 0.0026544,
) -> list[complex]:
    """
    Calculate complex optical admittance after each layer (from substrate to incident medium).

    Parameters
    ----------
    wavelength_nm : float
        Wavelength in nanometers.
    layers : list of dict
        Layers specification list.
    incident_medium : float
        Refractive index of the incident medium.
    substrate : float
        Refractive index of the substrate.
    angle_deg : float
        Angle of incidence in degrees.
    polarization : str, optional
        Polarization: "s" or "p" (default: "s").
    admitt : float, optional
        Optical admittance scaling factor.

    Returns
    -------
    Y : list of complex
        Complex optical admittance at each layer boundary.
    """
    wl = float(wavelength_nm)
    pol = polarization.lower()

    # Evaluate refractive indices
    from cuda_thinfilm.materials import get_nk

    n_med, k_med = get_nk(incident_medium, [wl])
    N_medium = n_med[0] - 1j * k_med[0]

    n_sub, k_sub = get_nk(substrate, [wl])
    N_substrate = n_sub[0] - 1j * k_sub[0]

    theta_0 = np.radians(angle_deg)
    sin_start = N_medium * np.sin(theta_0)

    # Substrate admittance
    sin_theta_sub = sin_start / N_substrate
    cos_theta_sub = np.sqrt(1.0 - sin_theta_sub**2)
    cos_theta_sub = _decaying_branch(N_substrate, cos_theta_sub, np)

    if pol == "s":
        eta_sub = admitt * N_substrate * cos_theta_sub
    else:  # P-polarization
        eta_sub = admitt * N_substrate / cos_theta_sub

    # Layer admittances and thicknesses
    num_layers = len(layers)
    if num_layers == 0:
        return [eta_sub]

    # Build matrices from substrate to incident medium
    # We will accumulate the vector (B, C) starting from (1, eta_sub)
    B = 1.0 + 0j
    C = eta_sub

    # Store admittances at the top of each layer (interface closer to incident medium)
    # Since we propagate from bottom to top, we will collect them and reverse at the end
    Y_bottom_to_top = []

    # Iterate from last layer (N-1) down to first layer (0)
    for layer in reversed(layers):
        n_l, k_l = get_nk(layer["material"], [wl])
        from cuda_thinfilm.emt import apply_emt

        P = layer.get("packing_density", 1.0)
        emt_model = layer.get("emt_model", "Lorentz-Lorenz")
        n_void = layer.get("n_void", 1.0)
        n_eff, k_eff = apply_emt(n_l, k_l, P, model=emt_model, n_void=n_void)
        N = n_eff[0] - 1j * k_eff[0]

        d = float(layer["thickness_nm"])

        sin_theta = sin_start / N
        cos_theta = np.sqrt(1.0 - sin_theta**2)

        if pol == "s":
            eta = admitt * N * cos_theta
            delta = (2 * np.pi / wl) * d * N * cos_theta
        else:  # P-polarization
            eta = admitt * N / cos_theta
            delta = (2 * np.pi / wl) * d * N * cos_theta  # cos(theta) is cos_theta

        cos_d = np.cos(delta)
        sin_d = np.sin(delta)

        # Propagate vector
        B_new = cos_d * B + (1j * sin_d / eta) * C
        C_new = (1j * eta * sin_d) * B + cos_d * C

        B, C = B_new, C_new
        Y_bottom_to_top.append(C / B)

    # Reverse to match standard layer indexing (0 to N-1)
    Y_bottom_to_top.reverse()
    return Y_bottom_to_top
