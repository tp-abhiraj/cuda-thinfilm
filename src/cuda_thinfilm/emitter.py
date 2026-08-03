from __future__ import annotations
import numpy as np
from typing import Any, Optional

def calculate_purcell_factor(
    stack: Any,
    wavelength_nm: float,
    active_layer_index: int,
    orientation: str = "isotropic",
    mode_volume_m3: Optional[float] = None,
    full_ldos: bool = False
) -> float:
    """
    Calculate the approximate cavity Purcell factor (F_p) for a dipole emitter 
    inside the active layer of a planar thin-film microcavity.
    
    This solver provides a planar cavity approximation:
        F_p ≈ (3 / (4 * pi^2)) * (lambda / n)^3 * (Q / V)
        
    Parameters
    ----------
    stack : ThinFilmStack
        The thin-film stack instance.
    wavelength_nm : float
        Wavelength of the emitter in nanometers.
    active_layer_index : int
        Index of the active emitting layer in the stack.
    orientation : str, optional
        Orientation of the dipole: "isotropic", "horizontal", or "vertical" (default: "isotropic").
    mode_volume_m3 : float, optional
        Custom mode volume in cubic meters. If None, defaults to (lambda / n)^3.
    full_ldos : bool, optional
        If True, requests full Local Density of States / dyadic Green's function solver.
        This is not supported and will raise NotImplementedError.
        
    Returns
    -------
    purcell_factor : float
        The estimated Purcell factor (dimensionless).
    """
    if full_ldos:
        raise NotImplementedError(
            "Full Local Density of States (LDOS) and dyadic Green's function solvers "
            "are not yet implemented."
        )
        
    if active_layer_index < 0 or active_layer_index >= len(stack.layers):
        raise ValueError(
            f"Invalid active_layer_index {active_layer_index}. "
            f"Stack has {len(stack.layers)} layers."
        )
        
    orientation = orientation.lower()
    if orientation not in ["isotropic", "horizontal", "vertical"]:
        raise ValueError(f"Unknown dipole orientation: {orientation}")
        
    # 1. Split the stack to compute the front and back mirror reflectances
    from cuda_thinfilm.materials import get_nk
    from cuda_thinfilm.engine import ThinFilmStack
    
    T = getattr(stack, "_temperature", None)
    active_layer = stack.layers[active_layer_index]
    mat_c = active_layer["material"]
    d_c = active_layer["thickness_nm"]
    
    n_c, k_c = get_nk(mat_c, wavelength_nm, temperature=T)
    N_c = n_c - 1j * k_c
    
    # Mirror A (front coating)
    stack_A = ThinFilmStack(
        wavelengths=[wavelength_nm],
        incident_medium=stack.incident_medium,
        substrate=mat_c,
        angle_deg=stack.angle_deg,
        polarization=stack.polarization,
        backend=stack._backend_choice,
        method=stack._method
    )
    stack_A.layers = stack.layers[:active_layer_index]
    R_a_pct, _, _ = stack_A.calculate()
    R_a = float(R_a_pct[0]) / 100.0
    
    # Mirror B (backside coating)
    stack_B = ThinFilmStack(
        wavelengths=[wavelength_nm],
        incident_medium=mat_c,
        substrate=stack.substrate,
        angle_deg=stack.angle_deg,
        polarization=stack.polarization,
        backend=stack._backend_choice,
        method=stack._method
    )
    stack_B.layers = stack.layers[active_layer_index+1:]
    R_b_pct, _, _ = stack_B.calculate()
    R_b = float(R_b_pct[0]) / 100.0
    
    # 2. Estimate Q-factor of the Fabry-Perot cavity
    # R_mean = sqrt(Ra * Rb)
    R_mean = np.sqrt(R_a * R_b)
    # Clip R_mean to prevent division by zero for perfect cavity
    R_mean = np.clip(R_mean, 0.0, 0.999999)
    
    # Q = (2 * pi * n_c * d_c) / (lambda_0 * (1 - R_mean))
    Q = (2.0 * np.pi * np.real(N_c) * d_c) / (wavelength_nm * (1.0 - R_mean))
    Q = np.maximum(Q, 1e-3)
    
    # 3. Mode volume scaling
    # If mode_volume_m3 is provided, convert it to units of (lambda / n_c)^3
    # Else, default to V = (lambda / n_c)^3, making the factor: F = 3 * Q / (4 * pi^2)
    if mode_volume_m3 is not None:
        wl_m = wavelength_nm * 1e-9
        v_unit = (wl_m / np.real(N_c))**3
        V_norm = mode_volume_m3 / v_unit
    else:
        V_norm = 1.0
        
    F = (3.0 / (4.0 * np.pi**2)) * (Q / V_norm)
    
    # 4. Dipole orientation scaling
    if orientation == "horizontal":
        F_final = 1.5 * F
    elif orientation == "vertical":
        F_final = 3.0 * F
    else:  # "isotropic"
        F_final = F
        
    return float(F_final)
