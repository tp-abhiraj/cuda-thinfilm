from __future__ import annotations
import numpy as np
from typing import Union, List, Dict, Any, Optional

from cuda_thinfilm.engine import ThinFilmStack
from cuda_thinfilm.gpu_utils import CUDA_AVAILABLE, cp, get_xp, to_numpy

_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


def scan_angle_wavelength(
    stack: ThinFilmStack,
    wavelengths: np.ndarray,
    angles_deg: np.ndarray,
    polarization: str = "unpolarized"
) -> Dict[str, np.ndarray]:
    """
    Scan reflectance, transmittance, and absorptance over a grid of wavelengths and angles in parallel.
    
    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    wavelengths : ndarray
        Array of wavelengths in nanometers.
    angles_deg : ndarray
        Array of angles in degrees.
    polarization : str
        Polarization: "s", "p", or "unpolarized".
        
    Returns
    -------
    Dict[str, ndarray]
        Reflectance, Transmittance, Absorptance grids of shape (len(angles_deg), len(wavelengths)).
    """
    wavelengths = np.asarray(wavelengths, dtype=float)
    angles_deg = np.asarray(angles_deg, dtype=float)

    orig_wls = stack.wavelengths
    orig_pol = stack.polarization
    
    try:
        stack.wavelengths = wavelengths
        stack.polarization = polarization

        # Parallel multi-angle TMM solver
        R_grid, T_grid, A_grid = stack.calculate_batch_angles(angles_deg, polarization=polarization, keep_on_gpu=False)

        # Ellipsometry grids in 1 batched GPU calculation
        xp = get_xp(getattr(stack, "_use_cuda", False))
        N_medium, N_substrate, N_layers = stack._get_cached_optical_constants(xp)
        thick = xp.asarray([l["thickness_nm"] for l in stack.layers], dtype=xp.float64)
        rs, ts, rp, tp = stack._calculate_tmm_batch_angles(N_medium, N_substrate, N_layers, thick, angles_deg, keep_on_gpu=True)

        rs_safe = xp.where(rs == 0.0, 1e-30, rs)
        rho = rp / rs_safe
        psi_grid = to_numpy(xp.degrees(xp.arctan(xp.abs(rho))))
        delta_grid = to_numpy(xp.degrees(xp.angle(rho)))
    finally:
        stack.wavelengths = orig_wls
        stack.polarization = orig_pol

    return {
        "R": R_grid,
        "T": T_grid,
        "A": A_grid,
        "psi": psi_grid,
        "delta": delta_grid,
        "angles": angles_deg,
        "wavelengths": wavelengths
    }


def average_na_cone(
    stack: ThinFilmStack,
    wavelengths: np.ndarray,
    na: float,
    num_angles: int = 21,
    weighting: str = "pupil",
    polarization: str = "unpolarized"
) -> Dict[str, np.ndarray]:
    """
    Calculate NA cone averaged reflectance, transmittance, and absorptance.
    """
    return cone_average(stack, center_angle=0.0, numerical_aperture=na, polarization=polarization, samples=num_angles, weighting=weighting)


def cone_average(
    stack: ThinFilmStack,
    center_angle: float = 0.0,
    numerical_aperture: float = 0.25,
    polarization: str = "unpolarized",
    samples: int = 51,
    weighting: str = "solid_angle"
) -> Dict[str, np.ndarray]:
    """
    Calculate cone-averaged reflectance, transmittance, and absorptance in parallel on GPU/CPU.
    """
    if numerical_aperture <= 0.0:
        raise ValueError("NA must be greater than 0.")
        
    wavelengths = stack.wavelengths
    theta_c = np.radians(center_angle)
    alpha_max = np.arcsin(numerical_aperture)
    
    alphas = np.linspace(0.0, alpha_max, samples)
    
    if center_angle == 0.0:
        if weighting == "pupil":
            weights = np.sin(alphas) * np.cos(alphas)
        elif weighting == "solid_angle":
            weights = np.sin(alphas)
        elif weighting == "uniform":
            weights = np.ones_like(alphas)
        elif weighting == "gaussian":
            weights = np.exp(-2.0 * (alphas / alpha_max)**2) * np.sin(alphas)
        else:
            raise ValueError(f"Unknown weighting type: {weighting}")
            
        angles_deg = np.degrees(alphas)
        scan = scan_angle_wavelength(stack, wavelengths, angles_deg, polarization)
        R_grid = scan["R"]
        T_grid = scan["T"]
        A_grid = scan["A"]
        
        norm = _trapezoid(weights, alphas)
        if norm == 0:
            norm = 1e-30

        xp = get_xp(getattr(stack, "_use_cuda", False))
        R_avg = _trapezoid(R_grid * weights[:, None], alphas, axis=0) / norm
        T_avg = _trapezoid(T_grid * weights[:, None], alphas, axis=0) / norm
        A_avg = _trapezoid(A_grid * weights[:, None], alphas, axis=0) / norm

        return {"R": R_avg, "T": T_avg, "A": A_avg}
    
    else:
        num_phi = 24
        phis = np.linspace(0.0, 2.0 * np.pi, num_phi)

        all_thetas = []
        all_weights = []

        for alpha in alphas:
            if alpha == 0.0:
                theta = theta_c
                w_base = np.cos(alpha) if weighting == "pupil" else 1.0
                w_int = w_base * 1e-6
                all_thetas.append(theta)
                all_weights.append(w_int)
                continue

            if weighting == "pupil":
                w_base = np.cos(alpha)
            elif weighting in ["solid_angle", "gaussian", "uniform"]:
                w_base = 1.0
            else:
                raise ValueError(f"Unknown weighting type: {weighting}")

            if weighting == "gaussian":
                w_base *= np.exp(-2.0 * (alpha / alpha_max)**2)

            integration_weight = w_base if weighting == "uniform" else w_base * np.sin(alpha)

            for phi in phis:
                cos_theta = np.cos(theta_c) * np.cos(alpha) + np.sin(theta_c) * np.sin(alpha) * np.cos(phi)
                cos_theta = np.clip(cos_theta, -1.0, 1.0)
                theta = np.arccos(cos_theta)
                all_thetas.append(theta)
                all_weights.append(integration_weight)

        all_angles_deg = np.degrees(all_thetas)
        weights_arr = np.array(all_weights)
        weight_sum = np.sum(weights_arr)
        if weight_sum == 0.0:
            weight_sum = 1e-30

        orig_angle = stack.angle_deg
        orig_wls = stack.wavelengths
        orig_pol = stack.polarization

        try:
            stack.wavelengths = wavelengths
            stack.polarization = polarization
            R_batch, T_batch, A_batch = stack.calculate_batch_angles(all_angles_deg, polarization=polarization, keep_on_gpu=False)
            
            R_sum = np.sum(R_batch * weights_arr[:, None], axis=0)
            T_sum = np.sum(T_batch * weights_arr[:, None], axis=0)
            A_sum = np.sum(A_batch * weights_arr[:, None], axis=0)

            return {
                "R": R_sum / weight_sum,
                "T": T_sum / weight_sum,
                "A": A_sum / weight_sum
            }
        finally:
            stack.angle_deg = orig_angle
            stack.wavelengths = orig_wls
            stack.polarization = orig_pol


def gaussian_beam_average(
    stack: ThinFilmStack,
    center_angle: float = 0.0,
    divergence_deg: float = 2.0,
    polarization: str = "unpolarized",
    samples: int = 51
) -> Dict[str, np.ndarray]:
    """
    Calculate Gaussian beam angularly-averaged reflectance, transmittance, and absorptance in parallel.
    """
    if divergence_deg <= 0.0:
        raise ValueError("Divergence must be greater than 0.")
        
    wavelengths = stack.wavelengths
    angles = np.linspace(center_angle - 3.0 * divergence_deg, center_angle + 3.0 * divergence_deg, samples)
    
    weights = np.exp(-2.0 * ((angles - center_angle) / divergence_deg)**2)
    physical_angles = np.abs(angles)
    
    scan = scan_angle_wavelength(stack, wavelengths, physical_angles, polarization)
    R_grid = scan["R"]
    T_grid = scan["T"]
    A_grid = scan["A"]
    
    norm = _trapezoid(weights, angles)
    if norm == 0:
        norm = 1e-30

    R_avg = _trapezoid(R_grid * weights[:, None], angles, axis=0) / norm
    T_avg = _trapezoid(T_grid * weights[:, None], angles, axis=0) / norm
    A_avg = _trapezoid(A_grid * weights[:, None], angles, axis=0) / norm

    return {"R": R_avg, "T": T_avg, "A": A_avg}
