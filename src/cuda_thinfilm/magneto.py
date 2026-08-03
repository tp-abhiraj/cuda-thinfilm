from __future__ import annotations
import numpy as np
from typing import Dict, Any, Union, Optional
from cuda_thinfilm.materials import get_nk

def create_magneto_optic_tensor(
    layer: dict,
    wl: float,
    temperature_c: Optional[float] = None
) -> np.ndarray:
    """
    Create a 3x3 dielectric tensor for a magneto-optic layer.
    
    The tensor is constructed as:
    [  eps_0,   i*g_z,  -i*g_y ]
    [ -i*g_z,   eps_0,   i*g_x ]
    [  i*g_y,  -i*g_x,   eps_0 ]
    """
    material = layer["material"]
    n_l, k_l = get_nk(material, wl, temperature=temperature_c)
    eps_0 = (n_l - 1j * k_l)**2
    
    gyration = layer.get("gyration", 0.0)
    if isinstance(gyration, (list, tuple, np.ndarray)) and len(gyration) == 3:
        gx, gy, gz = gyration
    else:
        gx, gy, gz = 0.0, 0.0, float(gyration)
        
    eps = np.zeros((3, 3), dtype=complex)
    eps[0, 0] = eps_0
    eps[1, 1] = eps_0
    eps[2, 2] = eps_0
    
    eps[0, 1] = 1j * gz
    eps[1, 0] = -1j * gz
    
    eps[0, 2] = -1j * gy
    eps[2, 0] = 1j * gy
    
    eps[1, 2] = 1j * gx
    eps[2, 1] = -1j * gx
    
    # Apply optional orientation rotation if present
    orientation = layer.get("orientation", (0.0, 0.0, 0.0))
    if any(a != 0.0 for a in orientation):
        from cuda_thinfilm.anisotropy import create_epsilon_tensor
        # To rotate the MO tensor, we rotate it using the rotation matrix
        theta, phi, psi = np.radians(orientation)
        cos_p, sin_p = np.cos(psi), np.sin(psi)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cos_p, -sin_p], [0.0, sin_p, cos_p]], dtype=complex)
        
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        Ry = np.array([[cos_t, 0.0, sin_t], [0.0, 1.0, 0.0], [-sin_t, 0.0, cos_t]], dtype=complex)
        
        cos_f, sin_f = np.cos(phi), np.sin(phi)
        Rz = np.array([[cos_f, -sin_f, 0.0], [sin_f, cos_f, 0.0], [0.0, 0.0, 1.0]], dtype=complex)
        
        R = Rz @ Ry @ Rx
        eps = R @ eps @ R.T
        
    return eps

def calculate_magneto_optic(
    wavelength_nm: np.ndarray,
    layers: list,
    incident_medium: Any,
    substrate: Any,
    angle_deg: float,
    temperature_c: Optional[float] = None
) -> dict:
    """
    Calculate Kerr and Faraday polarization rotation and ellipticity for a magneto-optic stack.
    Exposed as an experimental feature.
    
    Returns
    -------
    results : dict
        Contains 'theta_k_s' (Kerr rotation s-pol), 'eta_k_s' (Kerr ellipticity s-pol), etc.
    """
    from cuda_thinfilm.berreman import calculate_berreman
    
    # Run the 4x4 Berreman solver
    berr = calculate_berreman(
        wavelengths_nm=wavelength_nm,
        layers=layers,
        incident_medium=incident_medium,
        substrate=substrate,
        angle_deg=angle_deg,
        temperature_c=temperature_c
    )
    
    r_ss = berr["r_ss"]
    r_sp = berr["r_sp"]
    r_ps = berr["r_ps"]
    r_pp = berr["r_pp"]
    
    t_ss = berr["t_ss"]
    t_sp = berr["t_sp"]
    t_ps = berr["t_ps"]
    t_pp = berr["t_pp"]
    
    # Kerr rotation and ellipticity (reflection)
    # s-polarization incident: complex rotation = r_ps / r_ss
    complex_kerr_s = r_ps / np.where(r_ss == 0.0, 1e-30, r_ss)
    theta_k_s = np.real(complex_kerr_s)
    eta_k_s = np.imag(complex_kerr_s)
    
    # p-polarization incident: complex rotation = -r_sp / r_pp
    complex_kerr_p = -r_sp / np.where(r_pp == 0.0, 1e-30, r_pp)
    theta_k_p = np.real(complex_kerr_p)
    eta_k_p = np.imag(complex_kerr_p)
    
    # Faraday rotation and ellipticity (transmission)
    complex_faraday_s = t_ps / np.where(t_ss == 0.0, 1e-30, t_ss)
    theta_f_s = np.real(complex_faraday_s)
    eta_f_s = np.imag(complex_faraday_s)
    
    complex_faraday_p = -t_sp / np.where(t_pp == 0.0, 1e-30, t_pp)
    theta_f_p = np.real(complex_faraday_p)
    eta_f_p = np.imag(complex_faraday_p)
    
    return {
        "berreman_results": berr,
        "kerr_s_rotation_rad": theta_k_s,
        "kerr_s_ellipticity_rad": eta_k_s,
        "kerr_p_rotation_rad": theta_k_p,
        "kerr_p_ellipticity_rad": eta_k_p,
        "faraday_s_rotation_rad": theta_f_s,
        "faraday_s_ellipticity_rad": eta_f_s,
        "faraday_p_rotation_rad": theta_f_p,
        "faraday_p_ellipticity_rad": eta_f_p
    }
