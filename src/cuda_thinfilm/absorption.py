from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from cuda_thinfilm.field import calculate_field_distribution
from cuda_thinfilm.materials import get_nk


def calculate_layer_absorption(
    wavelength_nm: float,
    layers: List[Dict[str, Any]],
    incident_medium: float,
    substrate: float,
    angle_deg: float,
    polarization: str = "s",
    admitt: float = 0.0026544,
    use_cuda: bool = False,
) -> np.ndarray:
    """
    Calculate the fractional absorption in each layer of the thin-film stack.

    Parameters
    ----------
    wavelength_nm : float
        Wavelength in nanometers (must be a scalar).
    layers : list of dict
        Layers specification list.
    incident_medium : float
        Refractive index of the incident medium.
    substrate : float
        Refractive index of the substrate.
    angle_deg : float
        Angle of incidence in degrees.
    polarization : str, optional
        Polarization: "s", "p", or "unpolarized" (default: "s").
    admitt : float, optional
        Optical admittance scaling factor.
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    absorption : ndarray
        Fractional absorption (0.0 to 1.0) in each layer.
    """
    if not isinstance(wavelength_nm, (int, float, np.integer, np.floating)):
        raise ValueError("Wavelength must be a single scalar float value.")

    wl = float(wavelength_nm)
    polarization = polarization.lower()
    if polarization not in ["s", "p", "unpolarized"]:
        raise ValueError(f"Invalid polarization '{polarization}'.")

    if polarization == "unpolarized":
        abs_s = _compute_layer_absorption_single(
            wl, layers, incident_medium, substrate, angle_deg, "s", admitt, use_cuda
        )
        abs_p = _compute_layer_absorption_single(
            wl, layers, incident_medium, substrate, angle_deg, "p", admitt, use_cuda
        )
        return 0.5 * (abs_s + abs_p)
    else:
        return _compute_layer_absorption_single(
            wl, layers, incident_medium, substrate, angle_deg, polarization, admitt, use_cuda
        )


def _compute_layer_absorption_single(
    wl: float,
    layers: List[Dict[str, Any]],
    incident_medium: float,
    substrate: float,
    angle_deg: float,
    pol: str,
    admitt: float,
    use_cuda: bool = False,
) -> np.ndarray:
    """GPU-accelerated Poynting flux layer absorption calculator."""
    from cuda_thinfilm.gpu_utils import get_xp

    xp = get_xp(use_cuda)

    theta_0 = xp.array(np.radians(angle_deg))

    n_med, k_med = get_nk(incident_medium, [wl])
    N_medium = complex(n_med[0] - 1j * k_med[0])

    n_sub, k_sub = get_nk(substrate, [wl])
    N_substrate = complex(n_sub[0] - 1j * k_sub[0])

    N_layers_list = []
    thicknesses = []
    for layer in layers:
        n_l, k_l = get_nk(layer["material"], [wl])
        from cuda_thinfilm.emt import apply_emt

        P = layer.get("packing_density", 1.0)
        emt_model = layer.get("emt_model", "Lorentz-Lorenz")
        n_void = layer.get("n_void", 1.0)
        n_eff, k_eff = apply_emt(n_l, k_l, P, model=emt_model, n_void=n_void, xp=xp)
        N_layers_list.append(complex(n_eff[0] - 1j * k_eff[0]))
        thicknesses.append(float(layer["thickness_nm"]))

    all_N = [N_medium] + N_layers_list + [N_substrate]
    num_layers = len(N_layers_list)

    # Move to GPU
    all_N_xp = xp.array(all_N, dtype=xp.complex128)
    thicknesses_xp = xp.array(thicknesses, dtype=float)

    N_med_xp = all_N_xp[0]
    all_N_xp[-1]
    all_N_xp[1:-1]

    # Calculate propagation angles and admittances
    sin_start = N_med_xp * xp.sin(theta_0)
    all_eta = []
    all_cos = []
    for idx_N, N in enumerate(all_N_xp):
        sin_theta = sin_start / N
        cos_theta = xp.sqrt(1.0 - sin_theta**2)
        if idx_N == len(all_N_xp) - 1:
            cos_theta = xp.where(xp.imag(N * cos_theta) > 0.0, -cos_theta, cos_theta)
        all_cos.append(cos_theta)
        if pol == "s":
            all_eta.append(admitt * N * cos_theta)
        else:
            all_eta.append(admitt * N / cos_theta)

    # Build per-layer 2×2 transfer matrices as a stacked GPU tensor
    # Shape: (num_layers, 2, 2)
    if num_layers > 0:
        mat_stack = xp.zeros((num_layers, 2, 2), dtype=xp.complex128)
        for j in range(num_layers):
            N = all_N_xp[j + 1]
            d = thicknesses_xp[j]
            cos_theta = all_cos[j + 1]
            eta = all_eta[j + 1]

            delta = (2.0 * xp.pi / xp.array(wl, dtype=float)) * d * N * cos_theta
            cos_d = xp.cos(delta)
            sin_d = xp.sin(delta)

            mat_stack[j, 0, 0] = cos_d
            mat_stack[j, 0, 1] = 1j * sin_d / eta
            mat_stack[j, 1, 0] = 1j * eta * sin_d
            mat_stack[j, 1, 1] = cos_d

        # Compute cumulative product matrices: boundary_matrices[j] = M_j @ ... @ M_{N-1}
        # (matrix from boundary j to substrate)
        eye2 = xp.eye(2, dtype=xp.complex128)
        boundary_mats = [eye2]  # index num_layers → identity
        for j in range(num_layers - 1, -1, -1):
            boundary_mats.append(xp.matmul(mat_stack[j], boundary_mats[-1]))
        boundary_mats.reverse()  # index 0 = M_total, index j = partial from j to end
    else:
        eye2 = xp.eye(2, dtype=xp.complex128)
        boundary_mats = [eye2]

    # Total transfer matrix
    M_total = boundary_mats[0]
    eta_sub = all_eta[-1]
    eta_med = all_eta[0]

    B = M_total[0, 0] + M_total[0, 1] * eta_sub
    C = M_total[1, 0] + M_total[1, 1] * eta_sub

    rho = (eta_med * B - C) / (eta_med * B + C)

    if pol == "s":
        t = (1.0 + rho) / B
    else:
        t = xp.cos(theta_0) * (1.0 + rho) / B

    # Incident power flux for unit incident field amplitude.  For p-polarization
    # the tangential incident amplitude is cos(theta_0), hence the |cos|^2 factor.
    S_inc = xp.real(eta_med)
    if pol == "p":
        S_inc = S_inc * xp.abs(xp.cos(theta_0)) ** 2
    if float(xp.abs(S_inc)) < 1e-30:
        S_inc = xp.array(1e-30, dtype=xp.float64)

    # Calculate net power flux at each boundary j using pre-computed matrices
    fluxes = []
    for j in range(num_layers + 1):
        M_sub = boundary_mats[j]
        E_j = M_sub[0, 0] * t + M_sub[0, 1] * t * eta_sub
        H_j = M_sub[1, 0] * t + M_sub[1, 1] * t * eta_sub
        net_flux = xp.real(E_j * xp.conj(H_j)) / S_inc
        fluxes.append(net_flux)

    # Absorption in layer j = P(z_j) - P(z_{j+1})
    absorption = []
    for j in range(num_layers):
        abs_val = float(fluxes[j]) - float(fluxes[j + 1])
        absorption.append(max(0.0, abs_val))

    return np.array(absorption)


def calculate_spatial_absorption_profile(
    wavelength_nm: float,
    layers: List[Dict[str, Any]],
    incident_medium: float,
    substrate: float,
    angle_deg: float,
    polarization: str = "s",
    points_per_layer: int = 100,
    use_cuda: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate the spatial absorption profile p(z) = (4*pi*n*k / lambda) * |E(z)/E_inc|²
    throughout the stack.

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
        Polarization: "s", "p", or "unpolarized" (default: "s").
    points_per_layer : int, optional
        Number of points to sample in each layer.
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    z : ndarray
        Spatial coordinates in nanometers.
    absorbed_power_density : ndarray
        Absorbed power density profile.
    """
    z_arr, field_intensity = calculate_field_distribution(
        wavelength_nm, layers, incident_medium, substrate, angle_deg, polarization, points_per_layer
    )

    wl = float(wavelength_nm)

    n_med, k_med = get_nk(incident_medium, [wl])
    n_sub, k_sub = get_nk(substrate, [wl])

    # Layer positions
    layer_positions = [0.0]
    for layer in layers:
        layer_positions.append(layer_positions[-1] + float(layer["thickness_nm"]))

    # Pre-evaluate n, k for layers (GPU-accelerated via EMT)
    from cuda_thinfilm.gpu_utils import get_xp

    xp = get_xp(use_cuda)

    n_layers = []
    k_layers = []
    for layer in layers:
        n_l, k_l = get_nk(layer["material"], [wl])
        from cuda_thinfilm.emt import apply_emt

        P = layer.get("packing_density", 1.0)
        emt_model = layer.get("emt_model", "Lorentz-Lorenz")
        n_void = layer.get("n_void", 1.0)
        n_eff, k_eff = apply_emt(n_l, k_l, P, model=emt_model, n_void=n_void, xp=xp)
        n_layers.append(float(n_eff[0]))
        k_layers.append(float(k_eff[0]))

    # GPU-vectorized alpha profile computation
    z_xp = xp.asarray(z_arr)
    lp_arr = xp.asarray(layer_positions)

    # Classify each z as: <0 (medium), in layer j, or >z_last (substrate)
    alpha_arr = xp.zeros(len(z_arr), dtype=float)
    z_last = layer_positions[-1]

    # Build n*k array for all z using conditional logic
    # medium zone
    mask_med = z_xp < 0.0
    alpha_arr[mask_med] = (4.0 * np.pi * float(n_med[0]) * float(k_med[0]) / (wl * 1e-9)) * 1e-9

    # substrate zone
    mask_sub = z_xp > z_last
    alpha_arr[mask_sub] = (4.0 * np.pi * float(n_sub[0]) * float(k_sub[0]) / (wl * 1e-9)) * 1e-9

    # layer zones — loop over layers but use GPU mask per layer
    for idx in range(len(layers)):
        mask_layer = (z_xp >= lp_arr[idx]) & (z_xp <= lp_arr[idx + 1])
        if float(xp.sum(mask_layer.astype(xp.float32))) > 0:
            alpha_val = (4.0 * np.pi * n_layers[idx] * k_layers[idx] / (wl * 1e-9)) * 1e-9
            alpha_arr[mask_layer] = alpha_val

    # Normalize to the incident power flux so that the integral of the profile
    # over layer j equals its absorptance A_j:  Q(z) = n alpha |E|^2 / Re(N0 cos(theta0)).
    norm_inc = float(np.real(complex(n_med[0] - 1j * k_med[0]) * np.cos(np.radians(angle_deg))))
    if norm_inc <= 0.0:
        norm_inc = 1.0
    field_xp = xp.asarray(field_intensity)
    absorbed_xp = field_xp * alpha_arr / norm_inc

    if xp is not np:
        from cuda_thinfilm.gpu_utils import to_numpy

        return z_arr, to_numpy(absorbed_xp)
    return z_arr, np.asarray(absorbed_xp)


def laser_damage_diagnostic(
    wavelength_nm: float,
    layers: List[Dict[str, Any]],
    incident_medium: float,
    substrate: float,
    angle_deg: float,
    incident_power_density_mw_cm2: float = 1.0,
    polarization: str = "s",
    use_cuda: bool = False,
) -> Dict[str, Any]:
    """
    Calculate engineering diagnostics for laser-induced damage threshold (LIDT) analysis.

    Parameters
    ----------
    wavelength_nm : float
        Wavelength in nanometers.
    layers : list of dict
        Layers specification.
    incident_medium : float
        Incident medium index.
    substrate : float
        Substrate index.
    angle_deg : float
        Angle of incidence in degrees.
    incident_power_density_mw_cm2 : float
        Incident laser power density in MW/cm².
    polarization : str
        Polarization.
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    dict
        Diagnostics containing:
        - peak_field_enhancement_factor: max |E/E_0|²
        - peak_absorbed_power_density_w_cm3: peak absorbed power in W/cm³
        - layer_resolved_absorbed_power_w_cm2: list of total power absorbed in each layer in W/cm²
    """
    # 1. Peak Field Enhancement
    z_arr, field_intensity = calculate_field_distribution(
        wavelength_nm,
        layers,
        incident_medium,
        substrate,
        angle_deg,
        polarization,
        points_per_layer=200,
    )
    pef = float(np.max(field_intensity))

    # 2. Peak absorbed power density in W/cm³
    z_arr, abs_density_nm = calculate_spatial_absorption_profile(
        wavelength_nm,
        layers,
        incident_medium,
        substrate,
        angle_deg,
        polarization,
        points_per_layer=200,
        use_cuda=use_cuda,
    )
    I_0 = incident_power_density_mw_cm2 * 1e6  # W/cm²
    abs_density_w_cm3 = I_0 * abs_density_nm * 1e7
    peak_abs_power = float(np.max(abs_density_w_cm3))

    # 3. Layer resolved total absorbed power in W/cm²
    frac_abs = calculate_layer_absorption(
        wavelength_nm,
        layers,
        incident_medium,
        substrate,
        angle_deg,
        polarization,
        use_cuda=use_cuda,
    )
    layer_abs_power = [float(f * I_0) for f in frac_abs]

    return {
        "peak_field_enhancement_factor": pef,
        "peak_absorbed_power_density_w_cm3": peak_abs_power,
        "layer_resolved_absorbed_power_w_cm2": layer_abs_power,
    }
