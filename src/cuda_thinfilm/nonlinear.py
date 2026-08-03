from __future__ import annotations
import numpy as np
import warnings
from typing import Any, Dict
from cuda_thinfilm.materials import get_nk
from cuda_thinfilm.field import calculate_field_distribution

def solve_nonlinear_kerr(
    stack: Any,
    wavelength_nm: float,
    input_intensity_w_m2: float,
    tolerance: float = 1e-5,
    max_iterations: int = 50,
    polarization: str = "s"
) -> Dict[str, Any]:
    """
    Solve for self-consistent nonlinear Kerr effect index shifts under normal incidence.
    
    This solver uses a beta scalar approximation: n(I) = n0 + n2 * I,
    where I is the local electric field intensity in W/m² and n2 is in m²/W.
    
    Parameters
    ----------
    stack : ThinFilmStack
        The thin-film stack instance.
    wavelength_nm : float
        Wavelength in nanometers.
    input_intensity_w_m2 : float
        Input incident intensity in W/m².
    tolerance : float, optional
        Convergence tolerance on the maximum index change (default: 1e-5).
    max_iterations : int, optional
        Maximum number of self-consistent iterations (default: 50).
    polarization : str, optional
        Polarization state for field calculation (default: "s").
        
    Returns
    -------
    results : dict
        Contains:
        - 'converged': bool
        - 'iterations': int
        - 'n_indices': ndarray of final complex refractive indices of layers
        - 'index_shifts': ndarray of final real index shifts
        - 'R': float (reflectance %)
        - 'T': float (transmittance %)
        - 'A': float (absorptance %)
    """
    # Save original materials to restore later
    orig_materials = [layer["material"] for layer in stack.layers]
    num_layers = len(stack.layers)
    
    T = getattr(stack, "_temperature", None)
    
    # 1. Initialize N_original and N_current
    N_original = []
    for layer in stack.layers:
        n, k = get_nk(layer["material"], wavelength_nm, temperature=T)
        N_original.append(n - 1j * k)
    N_original = np.array(N_original, dtype=complex)
    
    N_current = N_original.copy()
    
    converged = False
    n_shifts = np.zeros(num_layers)
    
    try:
        for it in range(max_iterations):
            # Temporarily replace materials with complex constants in stack
            for j in range(num_layers):
                stack.layers[j]["material"] = N_current[j]
            stack._cache["valid"] = False
            
            # Get incident and substrate indices
            n_med, k_med = get_nk(stack.incident_medium, wavelength_nm, temperature=T)
            N_med = n_med - 1j * k_med
            
            n_sub, k_sub = get_nk(stack.substrate, wavelength_nm, temperature=T)
            N_sub = n_sub - 1j * k_sub
            
            # Calculate 1D field distribution (at normal incidence, angle_deg = 0.0)
            z, field_intensity = calculate_field_distribution(
                wavelength_nm=wavelength_nm,
                layers=stack.layers,
                incident_medium=N_med,
                substrate=N_sub,
                angle_deg=0.0,
                polarization=polarization,
                points_per_layer=100,
                admitt=stack.admitt
            )
            
            N_new = N_current.copy()
            
            # Update index of each layer
            for j in range(num_layers):
                layer = stack.layers[j]
                n2 = layer.get("n2", 0.0)
                
                # Slices for layer j (starts at index 100 due to incident medium points)
                start_idx = 100 + j * 100
                end_idx = 100 + (j + 1) * 100
                field_slice = field_intensity[start_idx:end_idx]
                
                # Local intensity: I(z) = I0 * Re(n_j) / Re(n_med) * |E(z)|^2 / |E_inc|^2
                I_z = input_intensity_w_m2 * (np.real(N_current[j]) / np.maximum(np.real(N_med), 1e-30)) * field_slice
                I_avg = np.mean(I_z)
                
                # Real index shift
                delta_n = n2 * I_avg
                n_shifts[j] = delta_n
                
                # New complex refractive index: keep original imaginary part
                N_new[j] = (np.real(N_original[j]) + delta_n) + 1j * np.imag(N_original[j])
                
            # Check convergence
            diff = np.max(np.abs(N_new - N_current))
            N_current = N_new
            
            if diff < tolerance:
                converged = True
                final_iterations = it + 1
                break
        else:
            final_iterations = max_iterations
            warnings.warn(
                f"Kerr solver did not converge within {max_iterations} iterations. "
                f"Final index change difference was {diff:.2e}."
            )
            
        # Calculate final reflectance/transmittance at this wavelength
        # Temporarily apply final indices to stack layers
        for j in range(num_layers):
            stack.layers[j]["material"] = N_current[j]
        stack._cache["valid"] = False
        
        orig_wls = stack.wavelengths
        stack.wavelengths = np.array([wavelength_nm])
        R, T_pct, A = stack.calculate()
        stack.wavelengths = orig_wls
        
        return {
            "converged": converged,
            "iterations": final_iterations,
            "n_indices": N_current,
            "index_shifts": n_shifts,
            "R": float(R[0]),
            "T": float(T_pct[0]),
            "A": float(A[0])
        }
        
    finally:
        # Always restore original materials
        for j in range(num_layers):
            stack.layers[j]["material"] = orig_materials[j]
        stack._cache["valid"] = False
