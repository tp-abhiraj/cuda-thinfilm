from __future__ import annotations
import numpy as np
from typing import List, Tuple, Dict, Any
from cuda_thinfilm.materials import get_nk

def calculate_band_structure(
    stack: Any,
    unit_cell: List[Tuple[Any, float]],
    periods: int = 20,
    wavelength_range: Tuple[float, float] = (400.0, 1200.0),
    samples: int = 500
) -> Dict[str, Any]:
    """
    Calculate 1D photonic crystal band structure from a unit cell specification.
    
    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    unit_cell : List[Tuple[Any, float]]
        List of unit cell layers specified as (material, physical_thickness_nm).
    periods : int, optional
        Number of unit cell periods (default: 20).
    wavelength_range : Tuple[float, float], optional
        Wavelength range (start_nm, end_nm) to analyze (default: (400.0, 1200.0)).
    samples : int, optional
        Number of wavelength points to sample (default: 500).
        
    Returns
    -------
    Dict[str, Any]
        Stopband edges, Bloch phase, and bandgap widths.
    """
    wls = np.linspace(wavelength_range[0], wavelength_range[1], samples)
    
    # We compute the transfer matrix of the unit cell at normal incidence
    # for each wavelength.
    # M_cell = M_1 * M_2 * ... * M_m
    half_trace = np.zeros(len(wls), dtype=complex)
    
    # Get refractive index for each layer in unit cell
    layer_indices = []
    thicknesses = []
    for mat, d in unit_cell:
        n, k = get_nk(mat, wls)
        layer_indices.append(n - 1j * k)
        thicknesses.append(d)
        
    admitt = stack.admitt  # 0.0026544
    
    for idx, wl in enumerate(wls):
        M = np.eye(2, dtype=complex)
        for j in range(len(unit_cell)):
            N = layer_indices[j][idx]
            d = thicknesses[j]
            delta = (2.0 * np.pi / wl) * N * d
            
            cos_d = np.cos(delta)
            sin_d = np.sin(delta)
            eta = admitt * N
            
            Mj = np.array([
                [cos_d, 1j * sin_d / eta],
                [1j * eta * sin_d, cos_d]
            ], dtype=complex)
            M = np.matmul(M, Mj)
            
        half_trace[idx] = 0.5 * (M[0, 0] + M[1, 1])
        
    # Bloch phase K * Lambda = arccos(half_trace)
    # If absolute value of real part of half_trace > 1, it is a stopband (bandgap)
    bloch_phase = np.arccos(np.clip(np.real(half_trace), -1.0, 1.0))  # real part
    stopband = np.abs(np.real(half_trace)) > 1.0
    
    # Find stopband edges
    edges = []
    in_gap = False
    for idx, wl in enumerate(wls):
        if stopband[idx] and not in_gap:
            edges.append(("start", wl))
            in_gap = True
        elif not stopband[idx] and in_gap:
            edges.append(("end", wl))
            in_gap = False
            
    bandgap_width = 0.0
    for i in range(0, len(edges) - 1, 2):
        bandgap_width += abs(edges[i+1][1] - edges[i][1])
        
    return {
        "wavelengths": wls,
        "half_trace": half_trace,
        "bloch_phase": bloch_phase,
        "stopband": stopband,
        "edges": edges,
        "bandgap_width_nm": bandgap_width,
        "group_velocity_m_s": np.full_like(wls, np.nan)  # group velocity scaffold
    }
