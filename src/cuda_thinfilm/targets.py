from __future__ import annotations
import numpy as np
from typing import Union, List, Dict, Any, Tuple, Optional
from cuda_thinfilm.gpu_utils import CUDA_AVAILABLE, cp, get_xp

class Target:
    """Base class for all optimization targets."""
    
    def __init__(self, target_type: str, weight: float = 1.0, mode: str = "equal") -> None:
        self.target_type = target_type
        self.weight = weight
        self.mode = mode.lower()

    def evaluate(self, stack: Any) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate the target.
        
        Returns
        -------
        calculated : ndarray
            Calculated values.
        target_values : ndarray
            Target/desired values.
        """
        raise NotImplementedError

    def evaluate_batch(self, stack: Any, batch_R: Any, batch_T: Any, batch_A: Any, xp=None) -> Any:
        """
        Evaluate target on a batch of spectra (shape (B, N_wl)) on GPU or CPU.
        Returns diff matrix of shape (B, N_wl).
        """
        raise NotImplementedError


class SpectralTarget(Target):
    """Target on a spectral quantity like R, T, A, phase, GD, GDD, or ellipsometry."""
    
    def __init__(
        self,
        quantity: str,
        wavelengths: Union[float, List[float], np.ndarray],
        target_values: Union[float, List[float], np.ndarray],
        weight: float = 1.0,
        polarization: str = "unpolarized",
        angle_deg: float = 0.0,
        mode: str = "equal"
    ) -> None:
        super().__init__("spectral", weight, mode)
        self.quantity = quantity.lower()  # 'r', 't', 'a', 'phase_r', 'phase_t', 'gd_r', 'gd_t', 'gdd_r', 'gdd_t', 'psi', 'delta'
        self.wavelengths = np.asarray(wavelengths, dtype=float)
        
        w_len = len(self.wavelengths) if self.wavelengths.ndim > 0 else 1
        self.wavelengths = np.atleast_1d(self.wavelengths)
        
        target_arr = np.asarray(target_values, dtype=float)
        if target_arr.ndim == 0:
            self.target_values = np.full(w_len, float(target_values))
        else:
            if len(target_arr) != w_len:
                raise ValueError("Length of target_values must match wavelengths.")
            self.target_values = target_arr
            
        self.polarization = polarization.lower()
        self.angle_deg = float(angle_deg)

    def evaluate(self, stack: Any) -> Tuple[np.ndarray, np.ndarray]:
        orig_wls = stack.wavelengths
        orig_angle = stack.angle_deg
        orig_pol = stack.polarization
        
        try:
            stack.wavelengths = self.wavelengths
            stack.angle_deg = self.angle_deg
            stack.polarization = self.polarization
            
            stack.calculate()
            
            if self.quantity == 'r':
                calc = stack.reflectance() / 100.0
            elif self.quantity == 't':
                calc = stack.transmittance() / 100.0
            elif self.quantity == 'a':
                calc = stack.absorptance() / 100.0
            elif self.quantity == 'phase_r':
                calc = stack.reflection_phase(polarization=self.polarization, unwrap=True, degrees=False)
            elif self.quantity == 'phase_t':
                calc = stack.transmission_phase(polarization=self.polarization, unwrap=True, degrees=False)
            elif self.quantity == 'gd_r':
                calc = stack.group_delay(polarization=self.polarization)
            elif self.quantity == 'gdd_r':
                calc = stack.gdd(polarization=self.polarization)
            elif self.quantity in ['psi', 'delta']:
                psi, delta = stack.ellipsometry(degrees=False)
                calc = psi if self.quantity == 'psi' else delta
            else:
                raise ValueError(f"Unsupported quantity in SpectralTarget: {self.quantity}")
                
        finally:
            stack.wavelengths = orig_wls
            stack.angle_deg = orig_angle
            stack.polarization = orig_pol
            
        return calc, self.target_values

    def evaluate_batch(self, stack: Any, batch_R: Any, batch_T: Any, batch_A: Any, xp=None) -> Any:
        if xp is None:
            xp = cp if (CUDA_AVAILABLE and isinstance(batch_R, cp.ndarray)) else np

        if self.quantity == 'r':
            calc = batch_R / 100.0
        elif self.quantity == 't':
            calc = batch_T / 100.0
        elif self.quantity == 'a':
            calc = batch_A / 100.0
        else:
            # Fallback to evaluating row by row for non-power quantities (e.g. phase, GDD)
            num_designs = batch_R.shape[0]
            diffs = []
            for i in range(num_designs):
                c_val, t_val = self.evaluate(stack)
                diffs.append(c_val - t_val)
            return xp.asarray(diffs)

        stack_wls = stack.wavelengths
        target_wls = getattr(self, "wavelengths", None)
        if target_wls is not None and len(target_wls) > 0 and len(target_wls) != calc.shape[1]:
            target_vals_interp = xp.interp(
                xp.asarray(stack_wls, dtype=xp.float64),
                xp.asarray(target_wls, dtype=xp.float64),
                xp.asarray(self.target_values, dtype=xp.float64)
            )
            target_vals = target_vals_interp[None, :]
        else:
            target_vals = xp.asarray(self.target_values, dtype=xp.float64)
            if target_vals.ndim == 1 and calc.ndim == 2:
                target_vals = target_vals[None, :]

        if self.mode == "less_than":
            diff = xp.maximum(calc - target_vals, 0.0)
        elif self.mode == "greater_than":
            diff = xp.maximum(target_vals - calc, 0.0)
        else:
            diff = calc - target_vals

        return diff


class ColorTarget(Target):
    """Target on color coordinates calculated from R or T spectrum."""
    
    def __init__(
        self,
        quantity: str,  # 'r' or 't'
        coordinate_system: str,  # 'xyz', 'srgb', or 'lab'
        target_values: Union[List[float], Tuple[float, float, float]],
        weight: float = 1.0,
        angle_deg: float = 0.0,
        polarization: str = "unpolarized"
    ) -> None:
        super().__init__("color", weight)
        self.quantity = quantity.lower()
        if self.quantity not in ['r', 't']:
            raise ValueError("Color target quantity must be 'r' or 't'.")
        self.coordinate_system = coordinate_system.lower()
        if self.coordinate_system not in ['xyz', 'srgb', 'lab']:
            raise ValueError("Color coordinate system must be 'xyz', 'srgb', or 'lab'.")
        self.target_values = np.asarray(target_values, dtype=float)
        if len(self.target_values) != 3:
            raise ValueError("Color target must have exactly 3 coordinates.")
        self.angle_deg = angle_deg
        self.polarization = polarization

    def evaluate(self, stack: Any) -> Tuple[np.ndarray, np.ndarray]:
        orig_angle = stack.angle_deg
        orig_pol = stack.polarization
        
        try:
            stack.angle_deg = self.angle_deg
            stack.polarization = self.polarization
            
            color_dict = stack.reflectance_color() if self.quantity == 'r' else None
            if self.quantity == 't':
                from cuda_thinfilm.color import spectrum_to_xyz, spectrum_to_srgb, xyz_to_lab
                stack.calculate()
                T = stack.transmittance() / 100.0
                xyz = spectrum_to_xyz(stack.wavelengths, T)
                srgb = spectrum_to_srgb(stack.wavelengths, T)
                lab = xyz_to_lab(xyz)
                color_dict = {"XYZ": xyz, "sRGB": srgb, "Lab": lab}
                
            if self.coordinate_system == 'xyz':
                calc = np.array(color_dict["XYZ"])
            elif self.coordinate_system == 'srgb':
                calc = np.array(color_dict["sRGB"])
            else:  # 'lab'
                calc = np.array(color_dict["Lab"])
        finally:
            stack.angle_deg = orig_angle
            stack.polarization = orig_pol
            
        return calc, self.target_values


class PhysicalTarget(Target):
    """Target on layer count, thickness limits, or stress."""
    
    def __init__(
        self,
        quantity: str,  # 'total_thickness', 'layer_count', 'layer_thickness_bounds'
        target_value: float = 0.0,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        weight: float = 1.0
    ) -> None:
        super().__init__("physical", weight)
        self.quantity = quantity.lower()
        self.target_value = float(target_value)
        self.min_value = min_value
        self.max_value = max_value

    def evaluate(self, stack: Any) -> Tuple[np.ndarray, np.ndarray]:
        if self.quantity == "layer_count":
            calc = len(stack.layers)
            target = self.target_value
            return np.array([float(calc)]), np.array([float(target)])
            
        elif self.quantity == "total_thickness":
            calc = sum(layer["thickness_nm"] for layer in stack.layers)
            if self.min_value is not None and calc < self.min_value:
                return np.array([calc]), np.array([self.min_value])
            elif self.max_value is not None and calc > self.max_value:
                return np.array([calc]), np.array([self.max_value])
            else:
                return np.array([calc]), np.array([calc])
                
        elif self.quantity == "layer_thickness_bounds":
            errors = []
            targets = []
            for layer in stack.layers:
                d = layer["thickness_nm"]
                if self.min_value is not None and d < self.min_value:
                    errors.append(d)
                    targets.append(self.min_value)
                elif self.max_value is not None and d > self.max_value:
                    errors.append(d)
                    targets.append(self.max_value)
                    
            if len(errors) == 0:
                return np.array([0.0]), np.array([0.0])
            return np.array(errors), np.array(targets)
            
        else:
            raise ValueError(f"Unknown quantity in PhysicalTarget: {self.quantity}")
