from __future__ import annotations

import numpy as np


def calculate_field_distribution(
    wavelength_nm: float,
    layers: list,
    incident_medium: float,
    substrate: float,
    angle_deg: float,
    polarization: str = "s",
    points_per_layer: int = 100,
    admitt: float = 0.0026544,
    use_cuda: bool = False,
) -> tuple:
    """
    Calculate the 1D electric field intensity distribution |E(z)|² throughout the stack.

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
    points_per_layer : int, optional
        Number of points to sample inside each layer (default: 100).
    admitt : float, optional
        Optical admittance scaling factor.
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    z : ndarray
        1D spatial coordinates in nanometers.
    field_intensity : ndarray
        Normalized electric field intensity |E(z)|².
    """
    if not isinstance(wavelength_nm, (int, float, np.integer, np.floating)):
        raise ValueError("Wavelength must be a single scalar float value.")

    wl = float(wavelength_nm)

    polarization = polarization.lower()
    if polarization not in ["s", "p", "unpolarized"]:
        raise ValueError(
            f"Invalid polarization '{polarization}'. Must be 's', 'p', or 'unpolarized'."
        )

    theta_0 = np.radians(angle_deg)

    from cuda_thinfilm.materials import get_nk

    n_med, k_med = get_nk(incident_medium, [wl])
    N_medium = n_med[0] - 1j * k_med[0]

    n_sub, k_sub = get_nk(substrate, [wl])
    N_substrate = n_sub[0] - 1j * k_sub[0]

    len(layers)
    N_layers = []
    thicknesses = []

    for layer in layers:
        n_l, k_l = get_nk(layer["material"], [wl])
        from cuda_thinfilm.emt import apply_emt

        P = layer.get("packing_density", 1.0)
        emt_model = layer.get("emt_model", "Lorentz-Lorenz")
        n_void = layer.get("n_void", 1.0)
        n_eff, k_eff = apply_emt(n_l, k_l, P, model=emt_model, n_void=n_void)
        N_layers.append(n_eff[0] - 1j * k_eff[0])
        thicknesses.append(float(layer["thickness_nm"]))

    if polarization == "unpolarized":
        z_s, field_s = _compute_field_profile(
            wl,
            N_medium,
            N_substrate,
            theta_0,
            N_layers,
            thicknesses,
            "s",
            points_per_layer,
            admitt,
            use_cuda,
        )
        _, field_p = _compute_field_profile(
            wl,
            N_medium,
            N_substrate,
            theta_0,
            N_layers,
            thicknesses,
            "p",
            points_per_layer,
            admitt,
            use_cuda,
        )
        return z_s, 0.5 * (field_s + field_p)
    else:
        return _compute_field_profile(
            wl,
            N_medium,
            N_substrate,
            theta_0,
            N_layers,
            thicknesses,
            polarization,
            points_per_layer,
            admitt,
            use_cuda,
        )


def _compute_field_profile(
    wl: float,
    N_medium: complex,
    N_substrate: complex,
    theta_0: float,
    N_layers: list,
    thicknesses: list,
    pol: str,
    points_per_layer: int,
    admitt: float,
    use_cuda: bool = False,
) -> tuple:
    """
    GPU-accelerated field profile for a single polarization.

    The z-sampling loop (previously a Python for-loop) is replaced with
    fully vectorized GPU array operations.
    """
    from cuda_thinfilm.gpu_utils import get_xp, to_numpy

    xp = get_xp(use_cuda)

    all_N = [N_medium] + N_layers + [N_substrate]
    all_d = [0.0] + thicknesses + [0.0]
    num_layers = len(N_layers)

    # Propagation angles and admittances (scalar per interface, computed on CPU)
    sin_start = complex(N_medium) * np.sin(theta_0)
    all_theta = []
    all_cos = []
    all_eta = []

    for idx_N, N in enumerate(all_N):
        sin_theta = sin_start / complex(N)
        cos_theta = np.sqrt(complex(1.0 - sin_theta**2))
        if idx_N == len(all_N) - 1 and (complex(N) * cos_theta).imag > 0.0:
            # Decaying branch in the semi-infinite exit medium (Im q <= 0).
            cos_theta = -cos_theta
        all_theta.append(np.arcsin(sin_theta))
        all_cos.append(cos_theta)
        if pol == "s":
            all_eta.append(admitt * complex(N) * cos_theta)
        else:
            all_eta.append(admitt * complex(N) / cos_theta)

    # Per-layer transfer matrices (2×2 each, computed on CPU → move to GPU)
    matrices_np = []
    for j in range(1, num_layers + 1):
        N = all_N[j]
        d = all_d[j]
        cos_theta = all_cos[j]
        eta = all_eta[j]

        if pol == "s":
            delta = (2 * np.pi / wl) * d * N * cos_theta
        else:
            delta = (2 * np.pi / wl) * d * N * np.cos(all_theta[j])

        cos_d = np.cos(delta)
        sin_d = np.sin(delta)

        M = np.array([[cos_d, 1j * sin_d / eta], [1j * eta * sin_d, cos_d]], dtype=complex)
        matrices_np.append(M)

    # Total matrix M_total
    M_total = np.eye(2, dtype=complex)
    for M in matrices_np:
        M_total = np.dot(M_total, M)

    eta_sub = all_eta[-1]
    eta_med = all_eta[0]

    B = M_total[0, 0] + M_total[0, 1] * eta_sub
    C = M_total[1, 0] + M_total[1, 1] * eta_sub

    rho = (eta_med * B - C) / (eta_med * B + C)

    if pol == "s":
        t = (1.0 + rho) / B
    else:
        t = np.cos(theta_0) * (1.0 + rho) / B

    # Boundary positions
    layer_positions = [0.0]
    for d in thicknesses:
        layer_positions.append(layer_positions[-1] + d)
    z_last = layer_positions[-1]

    # Cumulative boundary matrices: boundary_mats[j] = matrix from z_j to z_last
    boundary_mats_np = [np.eye(2, dtype=complex)]
    for M in reversed(matrices_np):
        boundary_mats_np.append(np.dot(M, boundary_mats_np[-1]))
    boundary_mats_np.reverse()

    # -----------------------------------------------------------------------
    # Vectorized field sampling — build a single z array and compute all
    # field values simultaneously using GPU broadcasting.
    # -----------------------------------------------------------------------

    # 1. Incident medium segment z ∈ [-100, 0)
    z_med_np = np.linspace(-100.0, 0.0, 100, endpoint=False)

    # 2. Layer segments
    layer_z_segments = []
    for j in range(num_layers):
        z_seg = np.linspace(
            layer_positions[j], layer_positions[j + 1], points_per_layer, endpoint=False
        )
        layer_z_segments.append(z_seg)

    # 3. Substrate segment z ∈ [z_last, z_last + 100]
    z_sub_np = np.linspace(z_last, z_last + 100.0, 100)

    # -- Medium field (vectorized on GPU) --
    kz_med = complex((2.0 * np.pi / wl) * N_medium * np.cos(theta_0))
    z_med = xp.asarray(z_med_np)
    kz_med_xp = xp.array(kz_med)

    # Convention: N = n - ik, time dependence exp(+i w t); a forward wave is
    # exp(-i kz z) and the reflected wave exp(+i kz z) (z measured from the
    # front surface).  rho is the tangential-field reflection coefficient.
    val_f = xp.exp(-1j * kz_med_xp * z_med)
    val_b = xp.exp(1j * kz_med_xp * z_med)
    if pol == "s":
        E_med = val_f + xp.array(rho) * val_b
        field_med = xp.abs(E_med) ** 2
    else:
        Ex_med = (val_f + xp.array(rho) * val_b) * xp.array(np.cos(theta_0))
        Ez_med = -(val_f - xp.array(rho) * val_b) * xp.array(np.sin(theta_0))
        field_med = xp.abs(Ex_med) ** 2 + xp.abs(Ez_med) ** 2

    # -- Layer fields (vectorized per layer on GPU) --
    field_layer_segments = []
    for j in range(num_layers):
        z_vals = xp.asarray(layer_z_segments[j])
        N = all_N[j + 1]
        cos_theta = all_cos[j + 1]
        theta = all_theta[j + 1]
        eta = all_eta[j + 1]
        M_sub = boundary_mats_np[j + 1]  # 2×2 numpy matrix

        # dz = remaining thickness from each z to boundary j+1
        dz = xp.array(layer_positions[j + 1]) - z_vals  # shape (pts,)

        if pol == "s":
            delta = (2 * np.pi / wl) * dz * complex(N) * complex(cos_theta)
        else:
            delta = (2 * np.pi / wl) * dz * complex(N) * complex(np.cos(theta))

        cos_d = xp.cos(delta)  # (pts,)
        sin_d = xp.sin(delta)  # (pts,)

        eta_xp = xp.array(complex(eta))

        # M_z per z-point (stacked 2×2): build element-wise then contract
        # E_t(z) = [M_z @ M_sub] [0,0] * t + [M_z @ M_sub] [0,1] * t * eta_sub
        # M_z = [[cos_d, i*sin_d/eta], [i*eta*sin_d, cos_d]]  → shapes (pts,)
        # M_sub is a 2×2 numpy constant
        m00 = cos_d
        m01 = 1j * sin_d / eta_xp
        m10 = 1j * eta_xp * sin_d
        m11 = cos_d

        # Contracted product:  (M_z @ M_sub)[0,:] and [1,:]
        # [M_z @ M_sub][row, col] = sum_k M_z[row,k] * M_sub[k,col]
        m_sub_xp = xp.asarray(M_sub)  # (2,2)
        # row 0
        r0c0 = m00 * m_sub_xp[0, 0] + m01 * m_sub_xp[1, 0]
        r0c1 = m00 * m_sub_xp[0, 1] + m01 * m_sub_xp[1, 1]
        # row 1
        r1c0 = m10 * m_sub_xp[0, 0] + m11 * m_sub_xp[1, 0]
        r1c1 = m10 * m_sub_xp[0, 1] + m11 * m_sub_xp[1, 1]

        t_xp = xp.array(complex(t))
        eta_sub_xp = xp.array(complex(all_eta[-1]))

        E_t = r0c0 * t_xp + r0c1 * t_xp * eta_sub_xp
        H_t = r1c0 * t_xp + r1c1 * t_xp * eta_sub_xp

        if pol == "s":
            field_seg = xp.abs(E_t) ** 2
        else:
            N_med_xp = xp.array(complex(N_medium))
            N_xp = xp.array(complex(N))
            admitt_xp = xp.array(admitt)
            Ez = -H_t * N_med_xp * xp.sin(xp.array(theta_0)) / (N_xp**2 * admitt_xp)
            field_seg = xp.abs(E_t) ** 2 + xp.abs(Ez) ** 2

        field_layer_segments.append(field_seg)

    # -- Substrate field (vectorized on GPU) --
    kz_sub = complex((2.0 * np.pi / wl) * N_substrate * all_cos[-1])
    z_sub = xp.asarray(z_sub_np)
    dz_sub = z_sub - xp.array(z_last)
    kz_sub_xp = xp.array(kz_sub)
    t_xp = xp.array(complex(t))

    val = xp.exp(-1j * kz_sub_xp * dz_sub)
    if pol == "s":
        E_sub = t_xp * val
        field_sub = xp.abs(E_sub) ** 2
    else:
        # t is the tangential (x) field amplitude at the exit interface;
        # Ez follows from continuity of H_y: Ez = -Ex * sin(theta)/cos(theta).
        cos_s = xp.array(complex(all_cos[-1]))
        sin_s = xp.array(complex(sin_start / complex(N_substrate)))
        Ex_sub = t_xp * val
        Ez_sub = -t_xp * (sin_s / cos_s) * val
        field_sub = xp.abs(Ex_sub) ** 2 + xp.abs(Ez_sub) ** 2

    # Concatenate everything into final arrays
    all_field_parts = [field_med] + field_layer_segments + [field_sub]
    all_z_parts = [z_med] + [xp.asarray(seg) for seg in layer_z_segments] + [z_sub]

    z_out = xp.concatenate(all_z_parts)
    field_out = xp.concatenate(all_field_parts)

    if xp is not np:
        return to_numpy(xp.real(z_out)).astype(float), to_numpy(xp.real(field_out)).astype(float)
    return np.real(np.asarray(z_out)).astype(float), np.real(np.asarray(field_out)).astype(float)
