from __future__ import annotations
import numpy as np
from typing import Any, Tuple, Union, Optional

def calculate_rho(rs: Union[np.ndarray, list, complex], rp: Union[np.ndarray, list, complex]) -> np.ndarray:
    """
    Calculate the complex ratio rho = rp / rs.
    
    Parameters
    ----------
    rs : ndarray or complex
        S-polarization complex amplitude reflection coefficient.
    rp : ndarray or complex
        P-polarization complex amplitude reflection coefficient.
        
    Returns
    -------
    rho : ndarray
        Complex ratio rho.
    """
    rs_arr = np.asarray(rs, dtype=complex)
    rp_arr = np.asarray(rp, dtype=complex)
    rs_safe = np.where(rs_arr == 0.0, 1e-30, rs_arr)
    return rp_arr / rs_safe

def calculate_ellipsometry(rs: Union[np.ndarray, list, complex], rp: Union[np.ndarray, list, complex], degrees: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate ellipsometric parameters psi and delta from complex reflection coefficients.
    
    Parameters
    ----------
    rs : ndarray or complex
        S-polarization complex amplitude reflection coefficient.
    rp : ndarray or complex
        P-polarization complex amplitude reflection coefficient.
    degrees : bool, optional
        Return results in degrees if True, radians if False (default: True).
        
    Returns
    -------
    psi : ndarray
        Psi parameter (psi = arctan(|rho|)).
    delta : ndarray
        Delta parameter (delta = angle(rho)).
    """
    rho = calculate_rho(rs, rp)
    psi = np.arctan(np.abs(rho))
    delta = np.angle(rho)
    
    if degrees:
        psi = np.degrees(psi)
        delta = np.degrees(delta)
        # Wrap delta to [0, 360) or keep it in standard np.angle format (degrees in [-180, 180])
        # Standard ellipsometry keeps delta in [0, 360) or [-180, 180]. Let's keep it in [-180, 180] as default by np.angle,
        # but let's make sure it is wrapped properly if needed. Keeping it in standard np.angle format is standard.
        
    return psi, delta

def fit_ellipsometry(
    stack: Any,
    wavelengths: np.ndarray,
    psi_measured: np.ndarray,
    delta_measured: np.ndarray,
    parameter_setters: list,
    initial_guess: np.ndarray,
    bounds: Optional[tuple] = None,
    angle_deg: Optional[float] = None,
    **kwargs
) -> dict:
    """
    Fit stack parameters to ellipsometric measurements at a single angle.
    
    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance template.
    wavelengths : ndarray
        1D array of wavelengths.
    psi_measured : ndarray
        Measured Psi spectrum (degrees).
    delta_measured : ndarray
        Measured Delta spectrum (degrees).
    parameter_setters : list of callable
        Functions with signature setter(stack, value) that update the stack's state.
    initial_guess : ndarray
        Initial values for the parameter variables.
    bounds : tuple, optional
        Tuple of (min_bounds, max_bounds).
    angle_deg : float, optional
        Angle of incidence in degrees. If None, uses stack's angle_deg.
        
    Returns
    -------
    dict
        Keys:
        ``optimized_parameters`` (ndarray) — fitted parameter values (canonical key).
        ``x`` (ndarray) — alias for ``optimized_parameters`` (backwards compatible).
        ``success`` (bool), ``message`` (str), ``fun`` (ndarray),
        ``optimality`` (float), ``nfev`` (int).
    """
    from scipy.optimize import least_squares
    
    # Save original state of stack
    orig_wls = stack.wavelengths
    orig_angle = stack.angle_deg
    
    kwargs.setdefault("diff_step", 1e-3)
    
    if angle_deg is not None:
        stack.angle_deg = angle_deg
    stack.wavelengths = wavelengths
    
    def objective(params):
        # Apply parameters
        for setter, val in zip(parameter_setters, params):
            setter(stack, val)
        # Invalidate cache
        stack._cache["valid"] = False
        
        # Compute model psi/delta
        try:
            psi_mod, delta_mod = stack.ellipsometry(degrees=True)
        except Exception:
            # Return huge residuals on failure
            return np.ones(2 * len(wavelengths)) * 1e6
            
        # Wrapped delta differences in [-180, 180]
        delta_diff = (delta_mod - delta_measured) % 360.0
        delta_diff = np.where(delta_diff > 180.0, delta_diff - 360.0, delta_diff)
        
        # Combine residuals
        return np.concatenate([psi_mod - psi_measured, delta_diff])
        
    try:
        # Run solver
        if bounds is not None:
            res = least_squares(objective, initial_guess, bounds=bounds, **kwargs)
        else:
            res = least_squares(objective, initial_guess, **kwargs)
            
        # Apply final optimal parameters
        for setter, val in zip(parameter_setters, res.x):
            setter(stack, val)
        stack._cache["valid"] = False
        
        return {
            "success": res.success,
            "x": res.x,
            "optimized_parameters": res.x,
            "message": res.message,
            "fun": res.fun,
            "optimality": res.optimality,
            "nfev": res.nfev
        }
    finally:
        # Restore stack
        stack.wavelengths = orig_wls
        stack.angle_deg = orig_angle
        stack._cache["valid"] = False

def fit_multi_angle_ellipsometry(
    stack: Any,
    wavelengths: np.ndarray,
    angles_deg: np.ndarray,
    psi_measured: np.ndarray,
    delta_measured: np.ndarray,
    parameter_setters: list,
    initial_guess: np.ndarray,
    bounds: tuple = None,
    **kwargs
) -> dict:
    """
    Fit stack parameters to ellipsometric measurements at multiple angles.
    
    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance template.
    wavelengths : ndarray
        1D array of wavelengths.
    angles_deg : ndarray
        1D array of angles of incidence (degrees).
    psi_measured : ndarray
        2D array of measured Psi spectra, shape (num_angles, num_wavelengths).
    delta_measured : ndarray
        2D array of measured Delta spectra, shape (num_angles, num_wavelengths).
    parameter_setters : list of callable
        Functions with signature setter(stack, value) that update the stack's state.
    initial_guess : ndarray
        Initial values for the parameter variables.
    bounds : tuple, optional
        Tuple of (min_bounds, max_bounds).
        
    Returns
    -------
    dict
        Keys:
        ``optimized_parameters`` (ndarray) — fitted parameter values (canonical key).
        ``x`` (ndarray) — alias for ``optimized_parameters`` (backwards compatible).
        ``success`` (bool), ``message`` (str), ``fun`` (ndarray),
        ``optimality`` (float), ``nfev`` (int).
    """
    from scipy.optimize import least_squares
    
    orig_wls = stack.wavelengths
    orig_angle = stack.angle_deg
    
    kwargs.setdefault("diff_step", 1e-3)
    
    stack.wavelengths = wavelengths
    
    def objective(params):
        for setter, val in zip(parameter_setters, params):
            setter(stack, val)
        stack._cache["valid"] = False
        
        residuals_list = []
        for i_ang, angle in enumerate(angles_deg):
            stack.angle_deg = angle
            stack._cache["valid"] = False
            try:
                psi_mod, delta_mod = stack.ellipsometry(degrees=True)
            except Exception:
                return np.ones(2 * len(angles_deg) * len(wavelengths)) * 1e6
                
            delta_diff = (delta_mod - delta_measured[i_ang]) % 360.0
            delta_diff = np.where(delta_diff > 180.0, delta_diff - 360.0, delta_diff)
            
            residuals_list.append(psi_mod - psi_measured[i_ang])
            residuals_list.append(delta_diff)
            
        return np.concatenate(residuals_list)
        
    try:
        if bounds is not None:
            res = least_squares(objective, initial_guess, bounds=bounds, **kwargs)
        else:
            res = least_squares(objective, initial_guess, **kwargs)
            
        # Apply final optimal parameters
        for setter, val in zip(parameter_setters, res.x):
            setter(stack, val)
        stack._cache["valid"] = False
        
        return {
            "success": res.success,
            "x": res.x,
            "optimized_parameters": res.x,
            "message": res.message,
            "fun": res.fun,
            "optimality": res.optimality,
            "nfev": res.nfev
        }
    finally:
        stack.wavelengths = orig_wls
        stack.angle_deg = orig_angle
        stack._cache["valid"] = False
