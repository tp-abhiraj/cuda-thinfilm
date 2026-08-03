from __future__ import annotations
import numpy as np
from typing import Union

def jones_matrix(rp: Union[np.ndarray, list, complex], rs: Union[np.ndarray, list, complex]) -> np.ndarray:
    """
    Construct the Jones matrix J = [[rp, 0], [0, rs]] for reflection or transmission.
    
    Supports both scalar and vectorized arrays of coefficients.
    
    Parameters
    ----------
    rp : complex or ndarray
        P-polarization amplitude coefficient.
    rs : complex or ndarray
        S-polarization amplitude coefficient.
        
    Returns
    -------
    J : ndarray
        The Jones matrix. Shape is (2, 2) for scalars or (N, 2, 2) for arrays of length N.
    """
    rp_arr = np.asarray(rp, dtype=complex)
    rs_arr = np.asarray(rs, dtype=complex)
    
    if rp_arr.ndim == 0:
        # Scalar case
        J = np.zeros((2, 2), dtype=complex)
        J[0, 0] = rp_arr
        J[1, 1] = rs_arr
        return J
    else:
        # Vectorized case
        N = len(rp_arr)
        J = np.zeros((N, 2, 2), dtype=complex)
        J[:, 0, 0] = rp_arr
        J[:, 1, 1] = rs_arr
        return J

def mueller_matrix(rp: Union[np.ndarray, list, complex], rs: Union[np.ndarray, list, complex]) -> np.ndarray:
    """
    Construct the Mueller matrix from complex reflection or transmission coefficients.
    
    Supports both scalar and vectorized arrays of coefficients.
    
    Parameters
    ----------
    rp : complex or ndarray
        P-polarization amplitude coefficient.
    rs : complex or ndarray
        S-polarization amplitude coefficient.
        
    Returns
    -------
    M : ndarray
        The Mueller matrix. Shape is (4, 4) for scalars or (N, 4, 4) for arrays of length N.
    """
    rp_arr = np.asarray(rp, dtype=complex)
    rs_arr = np.asarray(rs, dtype=complex)
    
    # Precompute intermediate products
    rp_sq = np.abs(rp_arr)**2
    rs_sq = np.abs(rs_arr)**2
    
    m00 = 0.5 * (rp_sq + rs_sq)
    m01 = 0.5 * (rp_sq - rs_sq)
    m10 = m01
    m11 = m00
    
    cross = rp_arr * np.conj(rs_arr)
    m22 = np.real(cross)
    m23 = np.imag(cross)
    m32 = -m23
    m33 = m22
    
    if rp_arr.ndim == 0:
        # Scalar case
        M = np.zeros((4, 4), dtype=float)
        M[0, 0] = m00
        M[0, 1] = m01
        M[1, 0] = m10
        M[1, 1] = m11
        M[2, 2] = m22
        M[2, 3] = m23
        M[3, 2] = m32
        M[3, 3] = m33
        return M
    else:
        # Vectorized case
        N = len(rp_arr)
        M = np.zeros((N, 4, 4), dtype=float)
        M[:, 0, 0] = m00
        M[:, 0, 1] = m01
        M[:, 1, 0] = m10
        M[:, 1, 1] = m11
        M[:, 2, 2] = m22
        M[:, 2, 3] = m23
        M[:, 3, 2] = m32
        M[:, 3, 3] = m33
        return M

def calculate_polarization_properties(rp: Union[np.ndarray, list, complex], rs: Union[np.ndarray, list, complex]) -> dict:
    """
    Calculate polarization properties: diattenuation, retardance, PDL, DOP, and depolarization.
    """
    rp_arr = np.asarray(rp, dtype=complex)
    rs_arr = np.asarray(rs, dtype=complex)
    
    rp_sq = np.abs(rp_arr)**2
    rs_sq = np.abs(rs_arr)**2
    
    # Diattenuation
    denom = rp_sq + rs_sq
    denom_safe = np.where(denom == 0.0, 1e-30, denom)
    diattenuation = np.abs(rp_sq - rs_sq) / denom_safe
    
    # Retardance
    retardance = np.angle(rp_arr) - np.angle(rs_arr)
    retardance = (retardance + np.pi) % (2.0 * np.pi) - np.pi
    
    # PDL
    max_sq = np.maximum(rp_sq, rs_sq)
    min_sq = np.minimum(rp_sq, rs_sq)
    min_sq_safe = np.where(min_sq == 0.0, 1e-30, min_sq)
    pdl = 10.0 * np.log10(max_sq / min_sq_safe)
    
    # DOP and depolarization
    if rp_arr.ndim == 0:
        dop = 1.0
        depol = 0.0
    else:
        dop = np.ones_like(rp_sq, dtype=float)
        depol = np.zeros_like(rp_sq, dtype=float)
        
    return {
        "diattenuation": diattenuation,
        "retardance_rad": retardance,
        "retardance_deg": np.degrees(retardance),
        "polarization_dependent_loss_db": pdl,
        "degree_of_polarization": dop,
        "depolarization": depol,
        "note": "No depolarization unless an explicit depolarization model is added."
    }

