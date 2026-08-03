from __future__ import annotations
import numpy as np
from typing import List, Dict, Any, Tuple, Union

def calculate_stoney_curvature(
    layers_stress_thickness: List[Tuple[float, float]],
    substrate_youngs_modulus: float,
    substrate_poisson_ratio: float,
    substrate_thickness_m: float
) -> Tuple[float, float]:
    """
    Calculate the curvature and radius of curvature of the substrate using Stoney's equation.
    
    Parameters
    ----------
    layers_stress_thickness : list of tuple
        List of tuples containing (thickness_nm, stress_pa) for each layer.
        Positive stress is tensile, negative is compressive.
    substrate_youngs_modulus : float
        Young's modulus of the substrate in Pascals (Pa).
    substrate_poisson_ratio : float
        Poisson's ratio of the substrate.
    substrate_thickness_m : float
        Thickness of the substrate in meters (m).
        
    Returns
    -------
    curvature : float
        Curvature in m^-1.
    radius_of_curvature : float
        Radius of curvature in meters (m). Positive for concave, negative for convex, inf if zero.
    """
    # Total stress-thickness product: Sum(sigma_j * d_j)
    # Convert thickness from nm to m
    total_stress_thickness = 0.0
    for d_nm, sigma_pa in layers_stress_thickness:
        d_m = d_nm * 1e-9
        total_stress_thickness += sigma_pa * d_m
        
    M_s = substrate_youngs_modulus / (1.0 - substrate_poisson_ratio)  # Substrate biaxial modulus
    t_s2 = substrate_thickness_m ** 2
    
    if M_s == 0.0 or t_s2 == 0.0:
        return 0.0, float('inf')
        
    # Stoney's equation: curvature = 6 * Sum(sigma_j * d_j) / (M_s * t_s^2)
    curvature = 6.0 * total_stress_thickness / (M_s * t_s2)
    
    if curvature == 0.0:
        radius = float('inf')
    else:
        radius = 1.0 / curvature
        
    return curvature, radius

def calculate_thermal_stress(
    film_youngs_modulus: float,
    film_poisson_ratio: float,
    film_cte: float,
    substrate_cte: float,
    temperature_change_k: float
) -> float:
    """
    Calculate thermal mismatch stress in a thin film.
    
    sigma_th = M_f * (cte_sub - cte_film) * dT
    
    Parameters
    ----------
    film_youngs_modulus : float
        Young's modulus of the film (Pa).
    film_poisson_ratio : float
        Poisson's ratio of the film.
    film_cte : float
        Coefficient of thermal expansion of the film (K^-1).
    substrate_cte : float
        Coefficient of thermal expansion of the substrate (K^-1).
    temperature_change_k : float
        Temperature change (T_final - T_deposition) in Kelvin or Celsius.
        
    Returns
    -------
    thermal_stress : float
        Thermal stress in Pascals (Pa).
    """
    M_f = film_youngs_modulus / (1.0 - film_poisson_ratio)
    thermal_stress = M_f * (substrate_cte - film_cte) * temperature_change_k
    return thermal_stress

def analyze_stack_stress(
    layers: List[Dict[str, Any]],
    substrate_properties: Dict[str, float],
    deposition_temperature: float = 20.0,
    measurement_temperature: float = 20.0
) -> Dict[str, Any]:
    """
    Analyze stress, thermal stress, total stress, and curvature of a thin-film stack.
    
    Parameters
    ----------
    layers : list of dict
        List of layer specifications. Each layer dictionary can contain:
        - 'thickness_nm'
        - 'intrinsic_stress': float in Pa (default: 0.0)
        - 'youngs_modulus': float in Pa (default: 70e9 for silica-like)
        - 'poisson_ratio': float (default: 0.17)
        - 'cte': float in K^-1 (default: 0.5e-6)
    substrate_properties : dict
        Properties of the substrate:
        - 'youngs_modulus' (Pa)
        - 'poisson_ratio'
        - 'thickness' (m)
        - 'cte' (K^-1)
    deposition_temperature : float, optional
        Temperature during deposition in °C.
    measurement_temperature : float, optional
        Current measurement temperature in °C.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with curvature, radius of curvature, and layer stress details.
    """
    dT = measurement_temperature - deposition_temperature
    sub_cte = substrate_properties.get("cte", 0.0)
    
    layers_stress_thickness = []
    layer_details = []
    
    for idx, layer in enumerate(layers):
        d_nm = float(layer["thickness_nm"])
        intrinsic = float(layer.get("intrinsic_stress", 0.0))
        
        # Estimate thermal stress if film mechanical props are given
        E_f = float(layer.get("youngs_modulus", 70e9))
        nu_f = float(layer.get("poisson_ratio", 0.17))
        cte_f = float(layer.get("cte", 0.0))
        
        thermal = calculate_thermal_stress(E_f, nu_f, cte_f, sub_cte, dT)
        total_stress = intrinsic + thermal
        
        layers_stress_thickness.append((d_nm, total_stress))
        layer_details.append({
            "index": idx,
            "material": layer.get("material", "unknown"),
            "thickness_nm": d_nm,
            "intrinsic_stress_pa": intrinsic,
            "thermal_stress_pa": thermal,
            "total_stress_pa": total_stress
        })
        
    sub_E = float(substrate_properties["youngs_modulus"])
    sub_nu = float(substrate_properties["poisson_ratio"])
    sub_d = float(substrate_properties["thickness"])
    
    curvature, radius = calculate_stoney_curvature(
        layers_stress_thickness, sub_E, sub_nu, sub_d
    )
    
    return {
        "curvature_m1": curvature,
        "radius_of_curvature_m": radius,
        "layer_details": layer_details
    }
