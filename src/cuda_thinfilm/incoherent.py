from __future__ import annotations
import numpy as np
from typing import Tuple, Any

def calculate_tmm_custom(
    wavelengths: np.ndarray,
    N_med: np.ndarray,
    N_sub: np.ndarray,
    N_layers: np.ndarray,
    thicknesses: np.ndarray,
    kx: np.ndarray,
    admitt: float = 0.0026544
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Custom TMM solver using a conserved parallel wavevector kx.
    Returns (rs, ts, rp, tp).
    """
    num_wavelengths = len(wavelengths)
    num_layers = len(thicknesses)
    
    # Initialize transfer matrices
    M_s = np.zeros((num_wavelengths, 2, 2), dtype=complex)
    M_s[:, 0, 0] = 1.0
    M_s[:, 1, 1] = 1.0
    
    M_p = np.zeros((num_wavelengths, 2, 2), dtype=complex)
    M_p[:, 0, 0] = 1.0
    M_p[:, 1, 1] = 1.0
    
    for l in range(num_layers):
        N = N_layers[l]
        d = thicknesses[l]
        
        q = np.sqrt(N**2 - kx**2)
        eta_s = admitt * q
        eta_p = admitt * (N**2) / q
        
        delta = (2.0 * np.pi / wavelengths) * d * q
        
        cos_d = np.cos(delta)
        sin_d = np.sin(delta)
        
        # S layer matrix
        L_s = np.zeros((num_wavelengths, 2, 2), dtype=complex)
        L_s[:, 0, 0] = cos_d
        L_s[:, 0, 1] = 1j * sin_d / eta_s
        L_s[:, 1, 0] = 1j * eta_s * sin_d
        L_s[:, 1, 1] = cos_d
        
        # P layer matrix
        L_p = np.zeros((num_wavelengths, 2, 2), dtype=complex)
        L_p[:, 0, 0] = cos_d
        L_p[:, 0, 1] = 1j * sin_d / eta_p
        L_p[:, 1, 0] = 1j * eta_p * sin_d
        L_p[:, 1, 1] = cos_d
        
        M_s = np.matmul(M_s, L_s)
        M_p = np.matmul(M_p, L_p)
        
    q_med = np.sqrt(N_med**2 - kx**2)
    q_sub = np.sqrt(N_sub**2 - kx**2)
    
    eta_med_s = admitt * q_med
    eta_sub_s = admitt * q_sub
    
    eta_med_p = admitt * (N_med**2) / q_med
    eta_sub_p = admitt * (N_sub**2) / q_sub
    
    # S polarization
    B_s = M_s[:, 0, 0] + M_s[:, 0, 1] * eta_sub_s
    C_s = M_s[:, 1, 0] + M_s[:, 1, 1] * eta_sub_s
    rs = (eta_med_s * B_s - C_s) / (eta_med_s * B_s + C_s)
    ts = 2.0 * eta_med_s / (eta_med_s * B_s + C_s)
    
    # P polarization
    B_p = M_p[:, 0, 0] + M_p[:, 0, 1] * eta_sub_p
    C_p = M_p[:, 1, 0] + M_p[:, 1, 1] * eta_sub_p
    rp = (eta_med_p * B_p - C_p) / (eta_med_p * B_p + C_p)
    tp = 2.0 * eta_med_p / (eta_med_p * B_p + C_p)
    
    return rs, ts, rp, tp

def calculate_incoherent(
    stack: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate reflectance, transmittance, and absorptance spectra for a stack 
    containing a single thick incoherent substrate using the Harbecke formulation.
    """
    from cuda_thinfilm.coherence import calculate_coherence
    return calculate_coherence(stack, coherence="incoherent")
