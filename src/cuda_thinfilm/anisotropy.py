from __future__ import annotations
import numpy as np
from typing import Any, Union, Optional

def create_epsilon_tensor(
    n_o: Union[float, list, tuple, np.ndarray],
    n_e: Optional[float] = None,
    orientation: tuple = (0.0, 0.0, 0.0)
) -> np.ndarray:
    """
    Create a 3x3 dielectric tensor for anisotropic (uniaxial/biaxial) or isotropic materials.
    
    Parameters
    ----------
    n_o : float or array-like of 3 floats
        Ordinary refractive index (uniaxial), or list/tuple of [n_x, n_y, n_z] (biaxial).
    n_e : float, optional
        Extraordinary refractive index for uniaxial materials.
    orientation : tuple of float, optional
        Euler rotation angles (theta, phi, psi) in degrees (default: (0, 0, 0)).
        
    Returns
    -------
    epsilon : ndarray
        3x3 complex dielectric permittivity tensor.
    """
    # 1. Determine principal refractive indices
    if isinstance(n_o, (list, tuple, np.ndarray)) and len(n_o) == 3:
        nx, ny, nz = n_o
    elif n_e is not None:
        nx, ny, nz = n_o, n_o, n_e
    else:
        nx, ny, nz = n_o, n_o, n_o
        
    # Convert to dielectric constants (can be complex)
    eps_x = complex(nx)**2
    eps_y = complex(ny)**2
    eps_z = complex(nz)**2
    
    eps_diagonal = np.diag([eps_x, eps_y, eps_z])
    
    # 2. Convert angles to radians
    theta, phi, psi = np.radians(orientation)
    
    # 3. Construct rotation matrices
    # Rx(psi)
    cos_p, sin_p = np.cos(psi), np.sin(psi)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos_p, -sin_p],
        [0.0, sin_p, cos_p]
    ], dtype=complex)
    
    # Ry(theta)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    Ry = np.array([
        [cos_t, 0.0, sin_t],
        [0.0, 1.0, 0.0],
        [-sin_t, 0.0, cos_t]
    ], dtype=complex)
    
    # Rz(phi)
    cos_f, sin_f = np.cos(phi), np.sin(phi)
    Rz = np.array([
        [cos_f, -sin_f, 0.0],
        [sin_f, cos_f, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=complex)
    
    # Combine rotations: R = Rz * Ry * Rx
    R = Rz @ Ry @ Rx
    
    # 4. Rotated epsilon tensor = R * diag * R.T (using conjugate transpose or transpose)
    # Since rotation matrix R is real (Euler angles are real), R^T is equal to R^H.
    epsilon = R @ eps_diagonal @ R.T
    
    return epsilon
