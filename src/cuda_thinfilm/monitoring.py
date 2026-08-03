from __future__ import annotations
import numpy as np
from scipy.signal import argrelextrema
from typing import Dict, Any, List, Union, Optional

from cuda_thinfilm.engine import ThinFilmStack
from cuda_thinfilm.typing import ArrayLike

def simulate_growth_curve(
    stack: ThinFilmStack,
    monitoring_wavelength: float,
    polarization: str = "unpolarized",
    angle_deg: float = 0.0,
    step_nm: float = 1.0
) -> Dict[str, Any]:
    """
    Simulate growth monitoring curve (single wavelength reflectance/transmittance)
    for a thin film stack.
    
    Parameters
    ----------
    stack : ThinFilmStack
        The thin film stack to simulate.
    monitoring_wavelength : float
        The monitoring wavelength in nanometers.
    polarization : str, optional
        Polarization state: "s", "p", or "unpolarized" (default: "unpolarized").
    angle_deg : float, optional
        Incident angle in degrees (default: 0.0).
    step_nm : float, optional
        Simulation step in physical thickness in nanometers (default: 1.0).
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with:
        - 'cumulative_thickness': 1D array of thickness values.
        - 'reflectance': 1D array of reflectance values (percentage).
        - 'transmittance': 1D array of transmittance values (percentage).
        - 'layer_boundaries': 1D array of cumulative thicknesses at layer boundaries.
    """
    temp_stack = ThinFilmStack(
        wavelengths=[monitoring_wavelength],
        incident_medium=stack.incident_medium,
        substrate=stack.substrate,
        angle_deg=angle_deg,
        polarization=polarization,
        backend=stack._backend_choice,
        method=stack.method
    )
    if hasattr(stack, "_temperature") and stack._temperature is not None:
        temp_stack.set_temperature(stack._temperature)
        
    cum_thick = [0.0]
    r_vals = []
    t_vals = []
    boundaries = [0.0]
    
    # Initial calculation (0 layers deposited)
    temp_stack.clear_layers()
    r, t, _ = temp_stack.calculate()
    r_vals.append(float(r[0]))
    t_vals.append(float(t[0]))
    
    completed_layers: List[Dict[str, Any]] = []
    curr_cum = 0.0
    
    for layer in stack.layers:
        d_target = layer["thickness_nm"]
        if d_target <= 0.0:
            boundaries.append(curr_cum)
            continue
            
        num_steps = int(np.ceil(d_target / step_nm))
        steps = np.linspace(0.0, d_target, num_steps + 1)[1:]
        
        for s_d in steps:
            temp_stack.clear_layers()
            for prev in completed_layers:
                temp_stack.layers.append(dict(prev))
            
            growing_layer = dict(layer)
            growing_layer["thickness_nm"] = s_d
            temp_stack.layers.append(growing_layer)
            
            r, t, _ = temp_stack.calculate()
            r_vals.append(float(r[0]))
            t_vals.append(float(t[0]))
            cum_thick.append(curr_cum + s_d)
            
        completed_layers.append(dict(layer))
        curr_cum += d_target
        boundaries.append(curr_cum)
        
    return {
        "cumulative_thickness": np.array(cum_thick),
        "reflectance": np.array(r_vals),
        "transmittance": np.array(t_vals),
        "layer_boundaries": np.array(boundaries)
    }

def simulate_broadband_growth(
    stack: ThinFilmStack,
    monitoring_wavelengths: ArrayLike,
    polarization: str = "unpolarized",
    angle_deg: float = 0.0,
    step_nm: float = 1.0
) -> Dict[str, Any]:
    """
    Simulate broadband growth monitoring for a thin film stack.
    
    Parameters
    ----------
    stack : ThinFilmStack
        The thin film stack to simulate.
    monitoring_wavelengths : ArrayLike
        List or array of monitoring wavelengths in nanometers.
    polarization : str, optional
        Polarization state: "s", "p", or "unpolarized" (default: "unpolarized").
    angle_deg : float, optional
        Incident angle in degrees (default: 0.0).
    step_nm : float, optional
        Simulation step in physical thickness in nanometers (default: 1.0).
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with:
        - 'cumulative_thickness': 1D array of thickness values.
        - 'reflectance': 2D array of shape (len(thicknesses), len(wavelengths)).
        - 'transmittance': 2D array.
        - 'layer_boundaries': 1D array of cumulative thicknesses at layer boundaries.
    """
    wls = np.asarray(monitoring_wavelengths, dtype=float)
    temp_stack = ThinFilmStack(
        wavelengths=wls,
        incident_medium=stack.incident_medium,
        substrate=stack.substrate,
        angle_deg=angle_deg,
        polarization=polarization,
        backend=stack._backend_choice,
        method=stack.method
    )
    if hasattr(stack, "_temperature") and stack._temperature is not None:
        temp_stack.set_temperature(stack._temperature)
        
    cum_thick = [0.0]
    r_vals = []
    t_vals = []
    boundaries = [0.0]
    
    # Initial calculation (0 layers deposited)
    temp_stack.clear_layers()
    r, t, _ = temp_stack.calculate()
    r_vals.append(np.array(r))
    t_vals.append(np.array(t))
    
    completed_layers: List[Dict[str, Any]] = []
    curr_cum = 0.0
    
    for layer in stack.layers:
        d_target = layer["thickness_nm"]
        if d_target <= 0.0:
            boundaries.append(curr_cum)
            continue
            
        num_steps = int(np.ceil(d_target / step_nm))
        steps = np.linspace(0.0, d_target, num_steps + 1)[1:]
        
        for s_d in steps:
            temp_stack.clear_layers()
            for prev in completed_layers:
                temp_stack.layers.append(dict(prev))
            
            growing_layer = dict(layer)
            growing_layer["thickness_nm"] = s_d
            temp_stack.layers.append(growing_layer)
            
            r, t, _ = temp_stack.calculate()
            r_vals.append(np.array(r))
            t_vals.append(np.array(t))
            cum_thick.append(curr_cum + s_d)
            
        completed_layers.append(dict(layer))
        curr_cum += d_target
        boundaries.append(curr_cum)
        
    return {
        "cumulative_thickness": np.array(cum_thick),
        "reflectance": np.vstack(r_vals),
        "transmittance": np.vstack(t_vals),
        "layer_boundaries": np.array(boundaries)
    }

def detect_turning_points(thickness: np.ndarray, signal: np.ndarray) -> Dict[str, Any]:
    """
    Detect turning points (local extrema) in a growth monitoring signal.
    
    Parameters
    ----------
    thickness : ndarray
        1D array of thickness values.
    signal : ndarray
        1D array of the monitoring signal.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with:
        - 'indices': list of indices of the turning points.
        - 'thicknesses': list of thickness values at the turning points.
        - 'values': list of signal values at the turning points.
        - 'types': list of 'max' or 'min' for each turning point.
    """
    thickness = np.asarray(thickness)
    signal = np.asarray(signal)
    
    max_idx = argrelextrema(signal, np.greater)[0]
    min_idx = argrelextrema(signal, np.less)[0]
    
    all_idx = np.concatenate([max_idx, min_idx])
    all_idx = np.sort(all_idx)
    
    types = []
    for idx in all_idx:
        if idx in max_idx:
            types.append("max")
        else:
            types.append("min")
            
    return {
        "indices": all_idx.tolist(),
        "thicknesses": thickness[all_idx].tolist(),
        "values": signal[all_idx].tolist(),
        "types": types
    }

def monitoring_curve(
    stack: ThinFilmStack,
    layer_index: int,
    monitor_wavelength_nm: float,
    thickness_range_nm: Tuple[float, float],
    samples: int = 300,
    quantity: str = "R"
) -> Dict[str, Any]:
    """
    Calculate simulated single-wavelength monitoring curve for a growing layer.
    """
    if layer_index < 0 or layer_index >= len(stack.layers):
        raise ValueError(f"Invalid layer_index: {layer_index}")
        
    t_min, t_max = thickness_range_nm
    thickness_arr = np.linspace(t_min, t_max, samples)
    
    orig_wls = stack.wavelengths
    orig_layers = [dict(l) for l in stack.layers]
    
    signal = []
    try:
        stack.wavelengths = np.array([monitor_wavelength_nm])
        
        for t in thickness_arr:
            temp_layers = []
            for idx in range(layer_index):
                temp_layers.append(dict(orig_layers[idx]))
            growing = dict(orig_layers[layer_index])
            growing["thickness_nm"] = t
            temp_layers.append(growing)
            
            stack.set_layers(temp_layers)
            R, T, A = stack.calculate()
            
            val = R[0] if quantity.upper() == "R" else T[0]
            signal.append(val)
    finally:
        stack.wavelengths = orig_wls
        stack.set_layers(orig_layers)
        
    signal = np.array(signal)
    
    # Detect turning points
    tp = detect_turning_points(thickness_arr, signal)
    
    from cuda_thinfilm.materials import get_nk
    mat = orig_layers[layer_index]["material"]
    n_val = get_nk(mat, [monitor_wavelength_nm])[0][0]
    qwot_nm = monitor_wavelength_nm / (4.0 * n_val)
    
    return {
        "thickness": thickness_arr,
        "signal": signal,
        "turning_points": tp,
        "qwot_estimate_nm": float(qwot_nm)
    }

def growth_spectrum(
    stack: ThinFilmStack,
    layer_index: int,
    thickness_range_nm: Tuple[float, float],
    samples: int = 300
) -> Dict[str, Any]:
    """
    Calculate simulated broadband growth spectra vs thickness for a growing layer.
    """
    if layer_index < 0 or layer_index >= len(stack.layers):
        raise ValueError(f"Invalid layer_index: {layer_index}")
        
    t_min, t_max = thickness_range_nm
    thickness_arr = np.linspace(t_min, t_max, samples)
    
    orig_layers = [dict(l) for l in stack.layers]
    
    R_vs_t = []
    T_vs_t = []
    A_vs_t = []
    
    try:
        for t in thickness_arr:
            temp_layers = []
            for idx in range(layer_index):
                temp_layers.append(dict(orig_layers[idx]))
            growing = dict(orig_layers[layer_index])
            growing["thickness_nm"] = t
            temp_layers.append(growing)
            
            stack.set_layers(temp_layers)
            R, T, A = stack.calculate()
            
            R_vs_t.append(R.copy())
            T_vs_t.append(T.copy())
            A_vs_t.append(A.copy())
    finally:
        stack.set_layers(orig_layers)
        
    return {
        "thickness": thickness_arr,
        "wavelengths": stack.wavelengths,
        "reflectance": np.array(R_vs_t),
        "transmittance": np.array(T_vs_t),
        "absorptance": np.array(A_vs_t)
    }

