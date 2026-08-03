from __future__ import annotations
import numpy as np
from typing import Dict, Any, List, Optional

def calculate_sensitivity(
    stack: Any,
    layer_index: int,
    quantity: str = "R",
    step_nm: float = 0.1
) -> np.ndarray:
    """
    Calculate numerical derivative of reflectance/transmittance with respect to layer thickness.
    
    dR_dd or dT_dd
    
    Parameters
    ----------
    stack : ThinFilmStack
        The stack instance.
    layer_index : int
        0-based index of the layer to perturb (excludes incident medium/substrate).
    quantity : str, optional
        "R" or "T" (default: "R").
    step_nm : float, optional
        The step size for the numerical derivative in nanometers (default: 0.1).
        
    Returns
    -------
    derivative : ndarray
        Numerical derivative (fractional change per nm).
    """
    quantity = quantity.upper()
    if quantity not in ["R", "T"]:
        raise ValueError(f"Unknown quantity '{quantity}'. Must be 'R' or 'T'.")
        
    num_active_layers = len(stack.layers)
    if layer_index < 0 or layer_index >= num_active_layers:
        raise IndexError(f"Layer index {layer_index} is out of bounds for active stack.")
        
    # Get active layer thicknesses
    active_d = np.array([layer["thickness_nm"] for layer in stack.layers])
    d_orig = active_d[layer_index]
    
    # helper to get spectrum
    def get_spectrum(d_val):
        active_d[layer_index] = max(d_val, 0.0)
        full_d = np.zeros(num_active_layers + 2, dtype=float)
        full_d[1:-1] = active_d
        
        res = stack.recalculate_from_thickness_array(full_d)
        pol = stack.polarization.lower()
        if pol == "s":
            val = res["reflectance_s"] if quantity == "R" else res["transmittance_s"]
        elif pol == "p":
            val = res["reflectance_p"] if quantity == "R" else res["transmittance_p"]
        else: # unpolarized
            r_sim = 0.5 * (res["reflectance_s"] + res["reflectance_p"])
            t_sim = 0.5 * (res["transmittance_s"] + res["transmittance_p"])
            val = r_sim if quantity == "R" else t_sim
        return val / 100.0 # convert % to 0..1 scale
        
    # Central difference
    spec_plus = get_spectrum(d_orig + step_nm)
    spec_minus = get_spectrum(d_orig - step_nm)
    
    # Restore original thickness
    stack.layers[layer_index]["thickness_nm"] = d_orig
    
    return (spec_plus - spec_minus) / (2.0 * step_nm)


def run_tolerance_analysis(
    stack: Any,
    thickness_sigma_nm: float = 0.5,
    samples: int = 100,
    quantity: str = "R",
    seed: Optional[int] = None
) -> Dict[str, Any]:
    """
    Perform Monte Carlo tolerance analysis of layer thicknesses.
    
    This function differs from `run_monte_carlo_tolerance` in `tolerance.py` in that it only perturbs
    layer thicknesses, whereas the latter perturbs both thicknesses and material refractive indices.
    
    Parameters
    ----------
    stack : ThinFilmStack
        The stack instance.
    thickness_sigma_nm : float, optional
        Standard deviation of layer thickness perturbation in nanometers (default: 0.5).
    samples : int, optional
        Number of Monte Carlo samples (default: 100).
    quantity : str, optional
        "R" or "T" (default: "R").
        
    Returns
    -------
    result : dict
        Contains nominal, mean, std, worst_case_error, sensitive_layer_ranking,
        and three_sigma_envelope.
    """
    quantity = quantity.upper()
    if quantity not in ["R", "T"]:
        raise ValueError(f"Unknown quantity '{quantity}'. Must be 'R' or 'T'.")
        
    num_active_layers = len(stack.layers)
    if num_active_layers == 0:
        raise ValueError("Cannot perform tolerance analysis on a stack with 0 layers.")
        
    # Get nominal active layer thicknesses
    active_d_nominal = np.array([layer["thickness_nm"] for layer in stack.layers])
    
    # helper to get spectrum from active thicknesses
    def get_spectrum(active_d):
        full_d = np.zeros(num_active_layers + 2, dtype=float)
        full_d[1:-1] = active_d
        res = stack.recalculate_from_thickness_array(full_d)
        pol = stack.polarization.lower()
        if pol == "s":
            val = res["reflectance_s"] if quantity == "R" else res["transmittance_s"]
        elif pol == "p":
            val = res["reflectance_p"] if quantity == "R" else res["transmittance_p"]
        else: # unpolarized
            r_sim = 0.5 * (res["reflectance_s"] + res["reflectance_p"])
            t_sim = 0.5 * (res["transmittance_s"] + res["transmittance_p"])
            val = r_sim if quantity == "R" else t_sim
        return val # Keep in % scale
        
    # Compute nominal spectrum
    nominal_spectrum = get_spectrum(active_d_nominal)
    
    # Run Monte Carlo sampling
    num_wl = len(stack.wavelengths)
    simulated_samples = np.zeros((samples, num_wl))
    
    rng = np.random.default_rng(seed)
    
    for s in range(samples):
        # Perturb active thicknesses
        perturbation = rng.normal(0.0, thickness_sigma_nm, size=num_active_layers)
        perturbed_d = np.maximum(active_d_nominal + perturbation, 0.0)
        simulated_samples[s, :] = get_spectrum(perturbed_d)
        
    # Calculations
    mean_spectrum = np.mean(simulated_samples, axis=0)
    std_spectrum = np.std(simulated_samples, axis=0)
    
    # worst_case_error = max |perturbed_spectrum - nominal_spectrum|
    worst_case_error = np.max(np.abs(simulated_samples - nominal_spectrum[None, :]))
    
    # Rank layers by sensitivity using numerical derivatives at nominal state
    sensitivities = []
    for i in range(num_active_layers):
        deriv = calculate_sensitivity(stack, i, quantity=quantity, step_nm=0.1)
        # We rank by the mean absolute sensitivity across the wavelength range
        sensitivities.append(np.mean(np.abs(deriv)))
        
    sensitive_layer_ranking = list(np.argsort(sensitivities)[::-1])
    
    # Compute three-sigma envelopes (clipped to valid physical bounds)
    lower_envelope = np.maximum(mean_spectrum - 3.0 * std_spectrum, 0.0)
    upper_envelope = np.minimum(mean_spectrum + 3.0 * std_spectrum, 100.0)
    
    # Restore original layers in stack
    for idx, d_val in enumerate(active_d_nominal):
        stack.layers[idx]["thickness_nm"] = d_val
        
    return {
        "nominal": nominal_spectrum,
        "mean": mean_spectrum,
        "std": std_spectrum,
        "worst_case_error": worst_case_error,
        "sensitive_layer_ranking": sensitive_layer_ranking,
        "three_sigma_envelope_lower": lower_envelope,
        "three_sigma_envelope_upper": upper_envelope
    }
