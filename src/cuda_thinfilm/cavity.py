from __future__ import annotations
import numpy as np
from typing import Dict, Any

def cavity_analysis(
    stack: Any,
    wavelength_range: tuple = (500.0, 900.0),
    samples: int = 1000
) -> Dict[str, Any]:
    """
    Perform microcavity spectral analysis.
    Finds cavity resonance, FWHM, Q factor, finesse, and electric field enhancement.
    
    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    wavelength_range : tuple of float
        Wavelength range (start_nm, end_nm) to analyze.
    samples : int, optional
        Wavelength grid sampling resolution (default: 1000).
        
    Returns
    -------
    Dict[str, Any]
        Cavity metrics including resonance wavelength, FWHM, Q factor, finesse, and field enhancement.
    """
    orig_wls = stack.wavelengths
    try:
        wls = np.linspace(wavelength_range[0], wavelength_range[1], samples)
        stack.wavelengths = wls
        R, T, A = stack.calculate()
        
        # Locate the absolute maximum peak in Transmittance
        peak_idx = np.argmax(T)
        peak_val = T[peak_idx]
        peak_wl = wls[peak_idx]
        
        if peak_val < 0.1:
            # No significant transmission peak found
            return {
                "resonance_wavelength_nm": None,
                "fwhm_nm": None,
                "q_factor": None,
                "finesse": None,
                "field_enhancement": None,
                "mode_volume_m3": float('nan')
            }
            
        half_max = peak_val / 2.0
        
        # Traverse left to find half-max crossing
        idx_left = peak_idx
        while idx_left > 0 and T[idx_left] > half_max:
            idx_left -= 1
        wl_left = wls[idx_left]
        
        # Traverse right to find half-max crossing
        idx_right = peak_idx
        while idx_right < len(wls) - 1 and T[idx_right] > half_max:
            idx_right += 1
        wl_right = wls[idx_right]
        if wl_left > wl_right:
            wl_left, wl_right = wl_right, wl_left
            
        fwhm = abs(wl_right - wl_left)
        if fwhm <= 0.0:
            return {
                "resonance_wavelength_nm": None,
                "fwhm_nm": None,
                "q_factor": None,
                "finesse": None,
                "field_enhancement": None,
                "mode_volume_m3": float('nan')
            }
            
        q_factor = peak_wl / fwhm
        
        # Field enhancement: calculate field distribution at peak wavelength
        z, E2 = stack.field_distribution(wavelength_nm=peak_wl)
        peak_field_enhancement = float(np.max(E2))
        
        # Finesse calculation
        # F = pi * sqrt(R_eff) / (1 - R_eff)
        # Using peak transmittance to estimate effective reflectance of the cavity mirrors
        r_eff = 1.0 - (peak_val / 100.0)
        if 0.0 < r_eff < 1.0:
            finesse = np.pi * np.sqrt(r_eff) / (1.0 - r_eff)
        else:
            finesse = float('inf')
            
        return {
            "resonance_wavelength_nm": float(peak_wl),
            "fwhm_nm": float(fwhm),
            "q_factor": float(q_factor),
            "finesse": float(finesse),
            "field_enhancement": peak_field_enhancement,
            "mode_volume_m3": float('nan')  # mode-volume scaffold
        }
    finally:
        stack.wavelengths = orig_wls


def find_resonances(
    stack: Any,
    wavelength_range: tuple = (400.0, 1000.0),
    samples: int = 2000,
    peak_threshold_pct: float = 10.0
) -> list:
    """
    Automatically detect transmission peaks, compute free spectral range (FSR), finesse, and Q-factor.
    
    Parameters
    ----------
    stack : ThinFilmStack
        ThinFilmStack instance.
    wavelength_range : tuple of float
        Wavelength range (start_nm, end_nm) to analyze.
    samples : int, optional
        Wavelength grid sampling resolution (default: 2000).
    peak_threshold_pct : float, optional
        Minimum transmittance peak height in percentage (default: 10.0).
        
    Returns
    -------
    list of dict
        A list of dictionaries, one for each resonance peak found, sorted by wavelength.
        Each dictionary contains:
        - 'wavelength_nm': peak wavelength.
        - 'fwhm_nm': FWHM.
        - 'q_factor': Q factor.
        - 'finesse': Finesse.
        - 'fsr_nm': Free spectral range (wavelength distance to the next peak).
        - 'fsr_hz': Free spectral range in frequency (Hz).
    """
    from scipy.signal import find_peaks
    
    orig_wls = stack.wavelengths
    try:
        wls = np.linspace(wavelength_range[0], wavelength_range[1], samples)
        stack.wavelengths = wls
        _, T, _ = stack.calculate()
        
        # Locate peaks in T
        peaks, _ = find_peaks(T, height=peak_threshold_pct)
        
        resonances = []
        for idx in peaks:
            peak_wl = wls[idx]
            peak_val = T[idx]
            half_max = peak_val / 2.0
            
            # Left crossing point
            idx_left = idx
            while idx_left > 0 and T[idx_left] > half_max:
                idx_left -= 1
            if idx_left < idx and T[idx_left+1] != T[idx_left]:
                wl_left = wls[idx_left] + (half_max - T[idx_left]) * (wls[idx_left+1] - wls[idx_left]) / (T[idx_left+1] - T[idx_left])
            else:
                wl_left = wls[idx_left]
                
            # Right crossing point
            idx_right = idx
            while idx_right < len(wls) - 1 and T[idx_right] > half_max:
                idx_right += 1
            if idx_right > idx and T[idx_right] != T[idx_right-1]:
                wl_right = wls[idx_right-1] + (half_max - T[idx_right-1]) * (wls[idx_right] - wls[idx_right-1]) / (T[idx_right] - T[idx_right-1])
            else:
                wl_right = wls[idx_right]
                
            if wl_left > wl_right:
                wl_left, wl_right = wl_right, wl_left
                
            fwhm = abs(wl_right - wl_left)
            if fwhm <= 0.0:
                continue
                
            q_factor = peak_wl / fwhm
            
            r_eff = 1.0 - (peak_val / 100.0)
            if 0.0 < r_eff < 1.0:
                finesse = np.pi * np.sqrt(r_eff) / (1.0 - r_eff)
            else:
                finesse = float('inf')
                
            resonances.append({
                "wavelength_nm": float(peak_wl),
                "fwhm_nm": float(fwhm),
                "q_factor": float(q_factor),
                "finesse": float(finesse),
                "fsr_nm": None,
                "fsr_hz": None
            })
            
        # Calculate FSR between adjacent resonances
        c = 299792458.0  # m/s
        for i in range(len(resonances) - 1):
            wl_curr = resonances[i]["wavelength_nm"]
            wl_next = resonances[i+1]["wavelength_nm"]
            fsr = wl_next - wl_curr
            # convert FSR to Hz: df = c * dl / (l1 * l2)
            fsr_hz = c * fsr * 1e9 / (wl_curr * wl_next)
            resonances[i]["fsr_nm"] = float(fsr)
            resonances[i]["fsr_hz"] = float(fsr_hz)
            
        return resonances
    finally:
        stack.wavelengths = orig_wls
