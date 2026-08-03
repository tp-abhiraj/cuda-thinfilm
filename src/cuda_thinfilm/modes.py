from __future__ import annotations
import numpy as np
from scipy.optimize import root
from typing import Any, Tuple, List
from cuda_thinfilm.materials import get_nk
from cuda_thinfilm.incoherent import calculate_tmm_custom

def modal_condition(
    neff_complex: complex,
    stack: Any,
    wavelength_nm: float,
    polarization: str = "p"
) -> complex:
    """
    Evaluate the complex modal dispersion relation denominator at a given N_eff.
    """
    # Temporarily set stack wavelength grid to a single wavelength
    orig_wls = stack.wavelengths
    stack.wavelengths = np.array([wavelength_nm])
    
    try:
        # Get expanded stack for the single wavelength
        N_med_arr, N_sub_arr, N_layers_arr, thicknesses = stack._get_expanded_stack()
        
        # Take the scalar values at index 0
        N_med = N_med_arr[0]
        N_sub = N_sub_arr[0]
        N_layers = N_layers_arr[:, 0] if len(N_layers_arr) > 0 else np.array([])
        
        # Conserved wavevector kx is exactly neff_complex
        kx = np.array([neff_complex], dtype=complex)
        
        rs, ts, rp, tp = calculate_tmm_custom(
            wavelengths=np.array([wavelength_nm]),
            N_med=np.array([N_med]),
            N_sub=np.array([N_sub]),
            N_layers=N_layers[:, None] if len(N_layers) > 0 else np.empty((0, 1)),
            thicknesses=thicknesses,
            kx=kx,
            admitt=stack.admitt
        )
        
        # Reconstruct the denominator for S or P
        q_med = np.sqrt(N_med**2 - neff_complex**2)
        q_sub = np.sqrt(N_sub**2 - neff_complex**2)
        
        # S and P layers matrices
        num_layers = len(thicknesses)
        M_s = np.eye(2, dtype=complex)
        M_p = np.eye(2, dtype=complex)
        
        for l in range(num_layers):
            N = N_layers[l]
            d = thicknesses[l]
            
            q = np.sqrt(N**2 - neff_complex**2)
            eta_s = stack.admitt * q
            eta_p = stack.admitt * (N**2) / q
            
            delta = (2.0 * np.pi / wavelength_nm) * d * q
            cos_d = np.cos(delta)
            sin_d = np.sin(delta)
            
            L_s = np.array([[cos_d, 1j * sin_d / eta_s], [1j * eta_s * sin_d, cos_d]], dtype=complex)
            L_p = np.array([[cos_d, 1j * sin_d / eta_p], [1j * eta_p * sin_d, cos_d]], dtype=complex)
            
            M_s = M_s @ L_s
            M_p = M_p @ L_p
            
        eta_med_s = stack.admitt * q_med
        eta_sub_s = stack.admitt * q_sub
        
        eta_med_p = stack.admitt * (N_med**2) / q_med
        eta_sub_p = stack.admitt * (N_sub**2) / q_sub
        
        if polarization.lower() == "s":
            B_s = M_s[0, 0] + M_s[0, 1] * eta_sub_s
            C_s = M_s[1, 0] + M_s[1, 1] * eta_sub_s
            denom = eta_med_s * B_s + C_s
        else:  # "p"
            B_p = M_p[0, 0] + M_p[0, 1] * eta_sub_p
            C_p = M_p[1, 0] + M_p[1, 1] * eta_sub_p
            denom = eta_med_p * B_p + C_p
            
        return denom
        
    finally:
        stack.wavelengths = orig_wls

def find_modes(
    stack: Any,
    wavelength_nm: float,
    beta_range: Tuple[float, float] = (1.0, 2.0),
    polarization: str = "p"
) -> List[dict]:
    """
    Find guided and surface-plasmon modes in the stack by searching for roots
    of the modal dispersion relation in the complex effective index plane.
    
    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    wavelength_nm : float
        Wavelength in nanometers.
    beta_range : tuple of float
        Range of real effective index (Re(N_eff)) to search.
    polarization : str
        Polarization: 's' or 'p'.
        
    Returns
    -------
    modes : list of dict
        Discovered modes containing 'n_eff', 'k_eff', and 'Q'.
    """
    # 1. 2D grid search in complex N_eff plane
    real_vals = np.linspace(beta_range[0], beta_range[1], 100)
    # Search slightly off-axis to catch complex poles, e.g. from -0.05 to 0.05
    imag_vals = np.linspace(-0.05, 0.05, 21)
    
    R_grid, I_grid = np.meshgrid(real_vals, imag_vals)
    V = np.zeros_like(R_grid)
    
    for r in range(R_grid.shape[0]):
        for c in range(R_grid.shape[1]):
            neff = R_grid[r, c] + 1j * I_grid[r, c]
            V[r, c] = np.abs(modal_condition(neff, stack, wavelength_nm, polarization))
            
    # Locate candidate local minima
    candidates = []
    for r in range(1, V.shape[0] - 1):
        for c in range(1, V.shape[1] - 1):
            val = V[r, c]
            if (val < V[r-1, c] and val < V[r+1, c] and
                val < V[r, c-1] and val < V[r, c+1] and
                val < V[r-1, c-1] and val < V[r-1, c+1] and
                val < V[r+1, c-1] and val < V[r+1, c+1]):
                candidates.append(R_grid[r, c] + 1j * I_grid[r, c])
                
    # If no local minima found, try the absolute global minimum
    if len(candidates) == 0:
        min_idx = np.unravel_index(np.argmin(V), V.shape)
        candidates.append(R_grid[min_idx] + 1j * I_grid[min_idx])
        
    # 2. Refine candidates using scipy.optimize.root
    modes = []
    
    def root_func(x):
        neff = x[0] + 1j * x[1]
        val = modal_condition(neff, stack, wavelength_nm, polarization)
        return [val.real, val.imag]
        
    for cand in candidates:
        res = root(root_func, [cand.real, cand.imag], method='hybr', tol=1e-8)
        if res.success:
            n_eff_fit = res.x[0]
            k_eff_fit = res.x[1]
            neff_fit = n_eff_fit + 1j * k_eff_fit
            
            # Check if it lies within the search range
            if n_eff_fit < beta_range[0] or n_eff_fit > beta_range[1]:
                continue
                
            # Check if this mode was already found (avoid duplicate entries)
            duplicate = False
            for m in modes:
                if np.abs(m["n_eff"] - n_eff_fit) < 1e-4 and np.abs(m["k_eff"] - k_eff_fit) < 1e-4:
                    duplicate = True
                    break
                    
            if not duplicate:
                # Calculate Q-factor
                if np.abs(k_eff_fit) > 1e-12:
                    Q = float(n_eff_fit / (2.0 * np.abs(k_eff_fit)))
                else:
                    Q = float('inf')
                    
                modes.append({
                    "n_eff": float(n_eff_fit),
                    "k_eff": float(k_eff_fit),
                    "Q": Q
                })
                
    # Sort modes by real effective index
    modes.sort(key=lambda x: x["n_eff"])
    return modes
