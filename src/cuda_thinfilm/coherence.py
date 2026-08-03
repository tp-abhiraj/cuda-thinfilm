from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from cuda_thinfilm.materials import get_nk


def calculate_coherence(
    stack: Any, coherence: str = "coherent", coherence_length_um: float = 50.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform thin-film calculation under different coherence conditions.

    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    coherence : str, optional
        Calculation mode: 'coherent', 'incoherent', or 'partial' (default: 'coherent').
    coherence_length_um : float, optional
        Coherence length in micrometers for partial coherence (default: 50.0).

    Returns
    -------
    R, T, A : Tuple[ndarray, ndarray, ndarray]
        Calculated spectra (percentage).
    """
    if coherence == "coherent":
        return stack.calculate()

    # Find the incoherent substrate layer index
    inco_idx = -1
    for idx, layer in enumerate(stack.layers):
        if layer.get("incoherent", False):
            inco_idx = idx
            break

    # Fallback: if no layer is marked as incoherent, but one of the layers is thick (e.g. >= 10,000 nm), treat it as incoherent
    if inco_idx == -1:
        for idx, layer in enumerate(stack.layers):
            if layer.get("thickness_nm", 0.0) >= 10000.0:
                inco_idx = idx
                break

    if inco_idx == -1:
        raise ValueError(
            "Incoherent or partial coherence calculation requires at least one layer to be marked "
            "with 'incoherent=True' or have a thickness >= 10,000 nm."
        )

    sub_layer = stack.layers[inco_idx]
    mat_sub = sub_layer["material"]
    d_sub = sub_layer["thickness_nm"]

    # Calculate the refractive index of the incoherent substrate
    T = getattr(stack, "_temperature", None)
    n_sub, k_sub = get_nk(mat_sub, stack.wavelengths, temperature=T)
    N_sub = n_sub - 1j * k_sub

    # Define temporary stacks to perform EMT and roughness expansion
    from cuda_thinfilm.engine import ThinFilmStack

    stack_A = ThinFilmStack(
        wavelengths=stack.wavelengths,
        incident_medium=stack.incident_medium,
        substrate=mat_sub,
        angle_deg=stack.angle_deg,
        polarization=stack.polarization,
        backend=stack._backend_choice,
        method=stack._method,
    )
    stack_A.layers = stack.layers[:inco_idx]
    N_med_A, N_sub_A, N_layers_A, thicks_A = stack_A._get_expanded_stack()

    stack_B = ThinFilmStack(
        wavelengths=stack.wavelengths,
        incident_medium=mat_sub,
        substrate=stack.substrate,
        angle_deg=stack.angle_deg,
        polarization=stack.polarization,
        backend=stack._backend_choice,
        method=stack._method,
    )
    stack_B.layers = stack.layers[inco_idx + 1 :]
    N_med_B, N_sub_B, N_layers_B, thicks_B = stack_B._get_expanded_stack()

    wls = stack.wavelengths
    num_wavelengths = len(wls)

    n_inc_real, k_inc_real = get_nk(stack.incident_medium, wls, temperature=T)
    N_inc = n_inc_real - 1j * k_inc_real

    theta_0 = np.deg2rad(stack.angle_deg)
    kx = N_inc * np.sin(theta_0)

    # Run TMM custom solvers
    from cuda_thinfilm.incoherent import calculate_tmm_custom

    # System A Forward
    rs_a_f, ts_a_f, rp_a_f, tp_a_f = calculate_tmm_custom(
        wls, N_inc, N_sub, N_layers_A, thicks_A, kx, stack.admitt
    )

    # System A Backward (reversed layers)
    rs_a_b, ts_a_b, rp_a_b, tp_a_b = calculate_tmm_custom(
        wls, N_sub, N_inc, N_layers_A[::-1], thicks_A[::-1], kx, stack.admitt
    )

    # System B Forward
    rs_b_f, ts_b_f, rp_b_f, tp_b_f = calculate_tmm_custom(
        wls, N_sub, N_sub_B, N_layers_B, thicks_B, kx, stack.admitt
    )

    # Compute wave vectors / cosines in incident, substrate, and backside medium
    q_inc = np.sqrt(N_inc**2 - kx**2)
    q_sub = np.sqrt(N_sub**2 - kx**2)
    q_back = np.sqrt(N_sub_B**2 - kx**2)

    # Phase roundtrip in substrate (in radians)
    opd = 2.0 * d_sub * np.real(q_sub)
    phi_rt = (2.0 * np.pi / wls) * opd

    # Substrate internal transmittance (intensity decay)
    alpha = 4.0 * np.pi * k_sub / wls
    cos_theta_sub = np.real(q_sub / N_sub)
    cos_theta_sub = np.where(cos_theta_sub == 0.0, 1e-30, cos_theta_sub)
    T_s = np.exp(-alpha * d_sub / cos_theta_sub)

    # Compute admittances for power scaling
    eta_med_s = stack.admitt * q_inc
    eta_med_p = stack.admitt * (N_inc**2) / q_inc

    eta_sub_s = stack.admitt * q_sub
    eta_sub_p = stack.admitt * (N_sub**2) / q_sub

    eta_back_s = stack.admitt * q_back
    eta_back_p = stack.admitt * (N_sub_B**2) / q_back

    R_net_s = np.zeros(num_wavelengths)
    T_net_s = np.zeros(num_wavelengths)
    R_net_p = np.zeros(num_wavelengths)
    T_net_p = np.zeros(num_wavelengths)

    # Damping factor logic
    if coherence == "incoherent":
        gamma = np.zeros(num_wavelengths)
    elif coherence == "partial":
        Lc = coherence_length_um * 1000.0
        gamma = np.exp(-((opd / Lc) ** 2))
    else:
        raise ValueError(f"Unsupported coherence mode: {coherence}")

    for pol_name, (
        rs_a,
        ts_a,
        rs_a_rev,
        ts_a_rev,
        rs_b,
        ts_b,
        eta_med,
        eta_sub,
        eta_back,
        R_net,
        T_net,
    ) in [
        (
            "s",
            (
                rs_a_f,
                ts_a_f,
                rs_a_b,
                ts_a_b,
                rs_b_f,
                ts_b_f,
                eta_med_s,
                eta_sub_s,
                eta_back_s,
                R_net_s,
                T_net_s,
            ),
        ),
        (
            "p",
            (
                rp_a_f,
                tp_a_f,
                rp_a_b,
                tp_a_b,
                rp_b_f,
                tp_b_f,
                eta_med_p,
                eta_sub_p,
                eta_back_p,
                R_net_p,
                T_net_p,
            ),
        ),
    ]:
        # Single-pass powers
        R_a_plus = np.abs(rs_a) ** 2
        R_a_minus = np.abs(rs_a_rev) ** 2
        R_b_plus = np.abs(rs_b) ** 2

        T_a_plus = np.abs(ts_a) ** 2 * np.real(eta_sub) / np.maximum(np.real(eta_med), 1e-30)
        T_a_minus = np.abs(ts_a_rev) ** 2 * np.real(eta_med) / np.maximum(np.real(eta_sub), 1e-30)
        T_b_plus = np.abs(ts_b) ** 2 * np.real(eta_back) / np.maximum(np.real(eta_sub), 1e-30)

        if coherence == "incoherent":
            denom = 1.0 - R_a_minus * R_b_plus * (T_s**2)
            denom = np.where(denom == 0.0, 1e-30, denom)
            R_net[:] = R_a_plus + (T_a_plus * T_a_minus * R_b_plus * (T_s**2)) / denom
            T_net[:] = (T_a_plus * T_b_plus * T_s) / denom
        else:
            # Partial coherence summation series
            M = 50
            a = np.zeros((M + 1, num_wavelengths), dtype=complex)
            b = np.zeros((M + 1, num_wavelengths), dtype=complex)

            phase_factor = rs_a_rev * rs_b

            for m in range(1, M + 1):
                a[m] = ts_a * ts_a_rev * rs_b * (phase_factor ** (m - 1)) * (T_s**m)
                b[m] = ts_a * ts_b * (phase_factor ** (m - 1)) * (T_s ** (m - 0.5))

            R_val = R_a_plus.copy()
            R_val += np.sum(np.abs(a[1:]) ** 2, axis=0)

            term3 = np.zeros(num_wavelengths, dtype=complex)
            for m in range(1, M + 1):
                gamma_m = gamma ** (m**2)
                term3 += a[m] * np.conj(rs_a) * gamma_m * np.exp(-1j * m * phi_rt)
            R_val += 2.0 * np.real(term3)

            term4 = np.zeros(num_wavelengths, dtype=complex)
            for m in range(2, M + 1):
                for n in range(1, m):
                    gamma_mn = gamma ** ((m - n) ** 2)
                    term4 += a[m] * np.conj(a[n]) * gamma_mn * np.exp(-1j * (m - n) * phi_rt)
            R_val += 2.0 * np.real(term4)

            R_net[:] = R_val

            T_val = np.sum(np.abs(b[1:]) ** 2, axis=0)

            term_t = np.zeros(num_wavelengths, dtype=complex)
            for m in range(2, M + 1):
                for n in range(1, m):
                    gamma_mn = gamma ** ((m - n) ** 2)
                    term_t += b[m] * np.conj(b[n]) * gamma_mn * np.exp(-1j * (m - n) * phi_rt)
            T_val += 2.0 * np.real(term_t)

            scaling = np.real(eta_back) / np.maximum(np.real(eta_med), 1e-30)
            T_net[:] = T_val * scaling

    # Calculate percentage
    R_s_pct = R_net_s * 100.0
    T_s_pct = T_net_s * 100.0
    R_p_pct = R_net_p * 100.0
    T_p_pct = T_net_p * 100.0

    if stack.polarization == "s":
        R = R_s_pct
        T = T_s_pct
    elif stack.polarization == "p":
        R = R_p_pct
        T = T_p_pct
    else:
        R = 0.5 * (R_s_pct + R_p_pct)
        T = 0.5 * (T_s_pct + T_p_pct)

    A = np.clip(100.0 - R - T, 0.0, 100.0)
    return R, T, A
