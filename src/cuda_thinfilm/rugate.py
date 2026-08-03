from __future__ import annotations
import numpy as np
import uuid
from typing import List, Dict, Any, Union, Optional

from cuda_thinfilm.materials import Material, get_nk

def slice_rugate_layer(
    n_mean: Any,
    delta_n: Any,
    thickness: float,
    num_slices: int,
    period: Optional[float] = None,
    num_periods: Optional[float] = None,
    phase: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Slices a rugate index layer into a list of homogeneous sublayers.
    
    The refractive index profile is:
    n(z) = n_mean + (delta_n / 2) * cos(2*pi*z / period + phase)
    
    Parameters
    ----------
    n_mean : Any
        Mean material representation (dispersive or constant).
    delta_n : Any
        Index modulation amplitude representation (dispersive or constant).
    thickness : float
        Total thickness of the rugate layer in nanometers.
    num_slices : int
        Number of sublayers to slice the rugate layer into.
    period : float, optional
        Spatial period of modulation in nanometers.
    num_periods : float, optional
        Number of periods in the rugate layer. Used if period is not specified.
    phase : float, optional
        Phase offset in radians.
        
    Returns
    -------
    List[Dict[str, Any]]
        List of layer dictionaries representing the homogeneous slices.
    """
    if num_slices <= 0:
        raise ValueError("Number of slices must be greater than 0.")
    if thickness <= 0:
        raise ValueError("Thickness must be greater than 0.")
        
    if period is None:
        if num_periods is not None and num_periods > 0:
            period = thickness / num_periods
        else:
            period = thickness  # Default to 1 period
            
    slice_thickness = thickness / num_slices
    layers = []
    
    # Generate a unique ID for this rugate layer
    unique_id = str(uuid.uuid4())[:8]
    
    for i in range(num_slices):
        # Calculate midpoint of the slice
        z = (i + 0.5) * slice_thickness
        
        # Cosine modulation factor
        factor = float(np.cos(2.0 * np.pi * z / period + phase))
        
        # Create a dynamic Material for this slice
        slice_name = f"rugate_{unique_id}_{i}"
        
        # Capture variables in closure
        def make_eval_fn(fact=factor, nm=n_mean, dn=delta_n):
            def eval_fn(w: np.ndarray, temp: Optional[float] = None) -> tuple:
                n_m_val, k_m_val = get_nk(nm, w, temp)
                n_d_val, k_d_val = get_nk(dn, w, temp)
                n_val = n_m_val + 0.5 * n_d_val * fact
                k_val = k_m_val + 0.5 * k_d_val * fact
                # Clip n to be at least 1.0 to avoid unphysical values
                n_val = np.maximum(n_val, 1.0)
                # Keep k non-negative
                k_val = np.maximum(k_val, 0.0)
                return n_val, k_val
            return eval_fn
            
        dn_dT_m = getattr(n_mean, "dn_dT", 0.0) if isinstance(n_mean, Material) else 0.0
        dn_dT_d = getattr(delta_n, "dn_dT", 0.0) if isinstance(delta_n, Material) else 0.0
        dn_dT_avg = dn_dT_m + 0.5 * dn_dT_d * factor
        
        alpha_m = getattr(n_mean, "thermal_expansion", 0.0) if isinstance(n_mean, Material) else 0.0
        alpha_d = getattr(delta_n, "thermal_expansion", 0.0) if isinstance(delta_n, Material) else 0.0
        alpha_avg = alpha_m + 0.5 * alpha_d * factor
        
        ref_temp_m = getattr(n_mean, "reference_temperature", 20.0) if isinstance(n_mean, Material) else 20.0
        ref_temp_d = getattr(delta_n, "reference_temperature", 20.0) if isinstance(delta_n, Material) else 20.0
        ref_temp_avg = ref_temp_m + 0.5 * ref_temp_d * factor
        
        Material(
            name=slice_name,
            material_type="rugate_slice",
            evaluate_fn=make_eval_fn(),
            dn_dT=dn_dT_avg,
            thermal_expansion=alpha_avg,
            reference_temperature=ref_temp_avg
        )
        
        layers.append({
            "material": slice_name,
            "thickness": slice_thickness
        })
        
    return layers
