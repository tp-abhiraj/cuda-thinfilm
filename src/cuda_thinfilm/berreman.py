from __future__ import annotations
import numpy as np
from typing import Tuple, Any, Dict, Optional
from scipy.linalg import expm
from cuda_thinfilm.materials import get_nk
from cuda_thinfilm.anisotropy import create_epsilon_tensor


def calculate_berreman(
    stack_or_wavelengths,
    layers=None,
    incident_medium=None,
    substrate=None,
    angle_deg: float = 0.0,
    temperature_c: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Perform Berreman 4x4 matrix calculation for anisotropic and isotropic layers.

    Preferred call signature (ThinFilmStack first):
        calculate_berreman(stack, angle_deg=45.0)

    Low-level call signature (arrays):
        calculate_berreman(wavelengths_nm, layers, incident_medium, substrate, angle_deg)

    Parameters
    ----------
    stack_or_wavelengths : ThinFilmStack or ndarray
        Either a ThinFilmStack instance (preferred) or a 1-D array of wavelengths
        in nanometers (legacy low-level path).
    layers : list of dict, optional
        Layers list (only used when stack_or_wavelengths is an ndarray).
    incident_medium : Any, optional
        Incident medium name or index (only used in low-level path).
    substrate : Any, optional
        Substrate name or index (only used in low-level path).
    angle_deg : float, optional
        Incident angle in degrees (default: 0.0).  When a ThinFilmStack is
        passed and angle_deg is 0.0, the stack's own angle is used instead.
    temperature_c : float, optional
        Temperature in Celsius.

    Returns
    -------
    results : dict of ndarray
        Calculated S/P and cross-polarized amplitude coefficients and power values.
    """
    # --- Overloaded dispatch: ThinFilmStack first argument ---
    from cuda_thinfilm.engine import ThinFilmStack as _TFS
    if isinstance(stack_or_wavelengths, _TFS):
        _stack = stack_or_wavelengths
        wavelengths_nm = _stack.wavelengths
        if layers is None:
            layers = _stack.layers
        if incident_medium is None:
            incident_medium = _stack.incident_medium
        if substrate is None:
            substrate = _stack.substrate
        # Only override angle_deg from the stack when caller left it at the default.
        if angle_deg == 0.0:
            angle_deg = _stack.angle_deg
        if temperature_c is None:
            temperature_c = getattr(_stack, "_temperature", None)
    else:
        wavelengths_nm = stack_or_wavelengths
        if layers is None or incident_medium is None or substrate is None:
            raise TypeError(
                "calculate_berreman(): when the first argument is an ndarray, "
                "'layers', 'incident_medium', and 'substrate' must all be provided."
            )

    num_wavelengths = len(wavelengths_nm)
    theta_0 = np.deg2rad(angle_deg)
    
    # Pre-allocate output arrays
    r_ss = np.zeros(num_wavelengths, dtype=complex)
    r_sp = np.zeros(num_wavelengths, dtype=complex)
    r_ps = np.zeros(num_wavelengths, dtype=complex)
    r_pp = np.zeros(num_wavelengths, dtype=complex)
    
    t_ss = np.zeros(num_wavelengths, dtype=complex)
    t_sp = np.zeros(num_wavelengths, dtype=complex)
    t_ps = np.zeros(num_wavelengths, dtype=complex)
    t_pp = np.zeros(num_wavelengths, dtype=complex)
    
    M_matrix = np.zeros((num_wavelengths, 4, 4), dtype=complex)
    
    admitt = 0.0026544  # conversion factor
    
    for idx_w, wl in enumerate(wavelengths_nm):
        # 1. Get incident and substrate indices
        n_inc, k_inc = get_nk(incident_medium, wl, temperature=temperature_c)
        N_inc = n_inc - 1j * k_inc
        
        n_sub, k_sub = get_nk(substrate, wl, temperature=temperature_c)
        N_sub = n_sub - 1j * k_sub
        
        # Conserved parallel wavevector
        kx = N_inc * np.sin(theta_0)
        
        # Wavevector in free space
        k0 = 2.0 * np.pi / wl
        
        # 2. Setup projection matrices
        # Incident medium projection
        q_inc = np.sqrt(N_inc**2 - kx**2)
        if np.abs(q_inc) < 1e-15:
            q_inc = 1e-15
            
        # P_inc_inv matrix
        P_inc_inv = np.array([
            [N_inc / (2.0 * q_inc), 1.0 / (2.0 * N_inc), 0.0, 0.0],
            [-N_inc / (2.0 * q_inc), 1.0 / (2.0 * N_inc), 0.0, 0.0],
            [0.0, 0.0, 0.5, 1.0 / (2.0 * q_inc)],
            [0.0, 0.0, 0.5, -1.0 / (2.0 * q_inc)]
        ], dtype=complex)
        
        # Substrate projection P_sub
        q_sub = np.sqrt(N_sub**2 - kx**2)
        if np.abs(q_sub) < 1e-15:
            q_sub = 1e-15
            
        P_sub = np.array([
            [q_sub / N_sub, -q_sub / N_sub, 0.0, 0.0],
            [N_sub, N_sub, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, q_sub, -q_sub]
        ], dtype=complex)
        
        # 3. Stack propagation matrix
        M_stack = np.eye(4, dtype=complex)
        
        # Loop through layers from incident to substrate (front to back)
        for layer in layers:
            d = layer["thickness_nm"]
            if d <= 0.0:
                continue
                
            # Determine epsilon tensor for this layer
            if layer.get("anisotropy", False):
                material = layer["material"]
                n_e = layer.get("n_e", None)
                orientation = layer.get("orientation", (0.0, 0.0, 0.0))
                
                # If material is already a 3x3 epsilon tensor, use it
                if isinstance(material, np.ndarray) and material.shape == (3, 3):
                    eps = material
                else:
                    n_l, k_l = get_nk(material, wl, temperature=temperature_c)
                    N_l = n_l - 1j * k_l
                    if n_e is not None:
                        eps = create_epsilon_tensor(N_l, n_e, orientation)
                    else:
                        eps = np.diag([N_l**2, N_l**2, N_l**2])
            elif layer.get("magneto_optic", False):
                # Import here to avoid circular imports
                from cuda_thinfilm.magneto import create_magneto_optic_tensor
                eps = create_magneto_optic_tensor(layer, wl, temperature_c)
            else:
                # Isotropic layer
                material = layer["material"]
                n_l, k_l = get_nk(material, wl, temperature=temperature_c)
                N_l = n_l - 1j * k_l
                eps = np.diag([N_l**2, N_l**2, N_l**2])
                
            # Construct Delta matrix
            eps_xx, eps_xy, eps_xz = eps[0, 0], eps[0, 1], eps[0, 2]
            eps_yx, eps_yy, eps_yz = eps[1, 0], eps[1, 1], eps[1, 2]
            eps_zx, eps_zy, eps_zz = eps[2, 0], eps[2, 1], eps[2, 2]
            
            if np.abs(eps_zz) < 1e-15:
                eps_zz = 1e-15
                
            Delta = np.zeros((4, 4), dtype=complex)
            # Row 0: dEx/dz'
            Delta[0, 0] = -kx * eps_zx / eps_zz
            Delta[0, 1] = 1.0 - (kx**2) / eps_zz
            Delta[0, 2] = -kx * eps_zy / eps_zz
            
            # Row 1: dHy/dz'
            Delta[1, 0] = eps_xx - (eps_xz * eps_zx) / eps_zz
            Delta[1, 1] = -kx * eps_xz / eps_zz
            Delta[1, 2] = eps_xy - (eps_xz * eps_zy) / eps_zz
            
            # Row 2: dEy/dz'
            Delta[2, 3] = 1.0
            
            # Row 3: d(-Hx)/dz'
            Delta[3, 0] = eps_yx - (eps_yz * eps_zx) / eps_zz
            Delta[3, 1] = -kx * eps_yz / eps_zz
            Delta[3, 2] = eps_yy - (eps_yz * eps_zy) / eps_zz - kx**2
            
            # Layer transfer matrix expm(-i * k0 * d * Delta)
            M_layer = expm(-1j * k0 * d * Delta)
            
            # Multiply onto stack matrix
            M_stack = M_stack @ M_layer
            
        M_matrix[idx_w] = M_stack
        # 4. Total scattering transfer matrix
        S = P_inc_inv @ M_stack @ P_sub
        
        # 5. Extract blocks
        # S_uu = [[S00, S02], [S20, S22]]
        S_uu = np.array([
            [S[0, 0], S[0, 2]],
            [S[2, 0], S[2, 2]]
        ], dtype=complex)
        
        # S_du = [[S10, S12], [S30, S32]]
        S_du = np.array([
            [S[1, 0], S[1, 2]],
            [S[3, 0], S[3, 2]]
        ], dtype=complex)
        
        # S_uu inverse
        det_uu = S_uu[0, 0] * S_uu[1, 1] - S_uu[0, 1] * S_uu[1, 0]
        if np.abs(det_uu) < 1e-15:
            det_uu = 1e-15
        S_uu_inv = np.array([
            [S_uu[1, 1], -S_uu[0, 1]],
            [-S_uu[1, 0], S_uu[0, 0]]
        ], dtype=complex) / det_uu
        
        # R = S_du @ S_uu_inv
        R = S_du @ S_uu_inv
        
        # T = S_uu_inv
        T_mat = S_uu_inv
        
        # Extract reflection coefficients
        # Row 0: p, Row 1: s (matching the vector layout [a_p^+, a_p^-, a_s^+, a_s^-])
        # Reflection matrix maps [a_p^+, a_s^+] to [a_p^-, a_s^-]
        # So:
        # a_p^- = R_00 a_p^+ + R_01 a_s^+  => r_pp = R_00, r_ps = R_01
        # a_s^- = R_10 a_p^+ + R_11 a_s^+  => r_sp = R_10, r_ss = R_11
        r_pp[idx_w] = R[0, 0]
        r_ps[idx_w] = R[0, 1]
        r_sp[idx_w] = R[1, 0]
        r_ss[idx_w] = R[1, 1]
        
        # Transmission matrix maps [a_p^+, a_s^+] to [a_p,sub^+, a_s,sub^+]
        # So:
        # t_pp = T_00, t_ps = T_01
        # t_sp = T_10, t_ss = T_11
        t_pp[idx_w] = T_mat[0, 0]
        t_ps[idx_w] = T_mat[0, 1]
        t_sp[idx_w] = T_mat[1, 0]
        t_ss[idx_w] = T_mat[1, 1]
        
    # 6. Compute power values: R and T
    # Re(eta_sub) / Re(eta_med) factors
    # For incident medium:
    N_inc_arr = np.array([get_nk(incident_medium, wl, temperature=temperature_c)[0] - 1j*get_nk(incident_medium, wl, temperature=temperature_c)[1] for wl in wavelengths_nm])
    N_sub_arr = np.array([get_nk(substrate, wl, temperature=temperature_c)[0] - 1j*get_nk(substrate, wl, temperature=temperature_c)[1] for wl in wavelengths_nm])
    
    kx_arr = N_inc_arr * np.sin(theta_0)
    q_inc_arr = np.sqrt(N_inc_arr**2 - kx_arr**2)
    q_sub_arr = np.sqrt(N_sub_arr**2 - kx_arr**2)
    
    eta_med_s = admitt * q_inc_arr
    eta_med_p = admitt * (N_inc_arr**2) / q_inc_arr
    
    eta_sub_s = admitt * q_sub_arr
    eta_sub_p = admitt * (N_sub_arr**2) / q_sub_arr
    
    R_ss_val = np.abs(r_ss)**2
    R_sp_val = np.abs(r_sp)**2
    R_ps_val = np.abs(r_ps)**2
    R_pp_val = np.abs(r_pp)**2
    
    T_scale = np.real(q_sub_arr) / np.maximum(np.real(q_inc_arr), 1e-30)
    T_ss_val = np.abs(t_ss)**2 * T_scale
    T_sp_val = np.abs(t_sp)**2 * T_scale
    T_ps_val = np.abs(t_ps)**2 * T_scale
    T_pp_val = np.abs(t_pp)**2 * T_scale
    
    return {
        "r_ss": r_ss, "r_sp": r_sp, "r_ps": r_ps, "r_pp": r_pp,
        "t_ss": t_ss, "t_sp": t_sp, "t_ps": t_ps, "t_pp": t_pp,
        "R_ss": R_ss_val * 100.0, "R_sp": R_sp_val * 100.0, "R_ps": R_ps_val * 100.0, "R_pp": R_pp_val * 100.0,
        "T_ss": T_ss_val * 100.0, "T_sp": T_sp_val * 100.0, "T_ps": T_ps_val * 100.0, "T_pp": T_pp_val * 100.0,
        "M_matrix": M_matrix
    }
