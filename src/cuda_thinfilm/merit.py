from __future__ import annotations

from typing import Any, List, Tuple, Union

import numpy as np

from cuda_thinfilm.gpu_utils import CUDA_AVAILABLE, cp, to_numpy
from cuda_thinfilm.targets import Target


class MeritFunction:
    """Class holding a list of optimization targets and calculating the overall merit index."""

    def __init__(
        self,
        targets: List[Target] = None,
        metric: str = "weighted_mse",
        target_R=None,
        target_T=None,
        wavelengths=None,
        weights=None,
    ) -> None:
        """
        Initialize the MeritFunction.
        """
        if metric.lower() not in [
            "mse",
            "rmse",
            "mae",
            "weighted_mse",
            "max_error",
            "integrated_error",
        ]:
            raise ValueError(f"Unknown metric: {metric}")
        self.metric = metric.lower()

        if targets is None and (target_R is not None or target_T is not None):
            from cuda_thinfilm.targets import SpectralTarget

            auto_targets = []
            if target_R is not None:
                w = (
                    float(weights)
                    if weights is not None and np.ndim(weights) == 0
                    else (np.asarray(weights, dtype=float) if weights is not None else 1.0)
                )
                auto_targets.append(
                    SpectralTarget(
                        quantity="R",
                        wavelengths=np.asarray(wavelengths, dtype=float)
                        if wavelengths is not None
                        else np.arange(len(np.asarray(target_R))),
                        target_values=np.asarray(target_R, dtype=float),
                        weight=1.0 if not isinstance(w, np.ndarray) else 1.0,
                    )
                )
            if target_T is not None:
                auto_targets.append(
                    SpectralTarget(
                        quantity="T",
                        wavelengths=np.asarray(wavelengths, dtype=float)
                        if wavelengths is not None
                        else np.arange(len(np.asarray(target_T))),
                        target_values=np.asarray(target_T, dtype=float),
                        weight=1.0,
                    )
                )
            self.targets = auto_targets
        else:
            self.targets = targets if targets is not None else []

    def add_target(self, target: Target) -> None:
        """Add a target to the merit function."""
        self.targets.append(target)

    def clear_targets(self) -> None:
        """Clear all targets."""
        self.targets = []

    def evaluate(self, stack: Any) -> float:
        """
        Evaluate the overall merit index of the given stack.
        """
        if not self.targets:
            return 0.0

        total_sq_error = 0.0
        total_abs_error = 0.0
        max_error = 0.0
        total_points = 0
        integrated_error = 0.0

        for target in self.targets:
            calc, target_vals = target.evaluate(stack)
            calc = np.asarray(calc, dtype=float)
            target_vals = np.asarray(target_vals, dtype=float)

            mode = getattr(target, "mode", "equal")
            if mode == "less_than":
                diff = np.maximum(calc - target_vals, 0.0)
            elif mode == "greater_than":
                diff = np.maximum(target_vals - calc, 0.0)
            else:
                diff = calc - target_vals

            abs_diff = np.abs(diff)
            sq_diff = diff**2

            w = target.weight

            total_sq_error += w * np.sum(sq_diff)
            total_abs_error += w * np.sum(abs_diff)

            if len(abs_diff) > 0:
                max_error = max(max_error, w * np.max(abs_diff))

            total_points += len(calc)

            if (
                target.target_type == "spectral"
                and hasattr(target, "wavelengths")
                and len(target.wavelengths) > 1
            ):
                _trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
                int_val = _trapezoid(abs_diff, target.wavelengths)
                integrated_error += w * int_val
            else:
                integrated_error += w * np.sum(abs_diff)

        if total_points == 0:
            return 0.0

        if self.metric == "weighted_mse":
            return float(total_sq_error)
        elif self.metric == "mse":
            return float(total_sq_error / total_points)
        elif self.metric == "rmse":
            return float(np.sqrt(total_sq_error / total_points))
        elif self.metric == "mae":
            return float(total_abs_error / total_points)
        elif self.metric == "max_error":
            return float(max_error)
        elif self.metric == "integrated_error":
            return float(integrated_error)
        else:
            return float(total_sq_error)

    def evaluate_batch(self, stack: Any, thicknesses_matrix: Any, keep_on_gpu: bool = False) -> Any:
        """
        Evaluate overall merit index for a batch of thickness configurations (shape (B, N_layers)) in parallel on GPU/CPU.

        Parameters
        ----------
        stack : ThinFilmStack
            The stack object.
        thicknesses_matrix : array-like, shape (B, N_layers)
            Batch matrix of layer thicknesses.
        keep_on_gpu : bool
            If True, return a 1D GPU array (CuPy) without host transfer.

        Returns
        -------
        merits : ndarray of shape (B,)
            Merit index values for each design in the batch.
        """
        if not self.targets:
            xp = cp if (CUDA_AVAILABLE and getattr(stack, "_use_cuda", False)) else np
            num_designs = len(thicknesses_matrix)
            res = xp.zeros(num_designs, dtype=xp.float64)
            return res if keep_on_gpu else to_numpy(res)

        # Each target is evaluated at its own incidence angle and polarization, exactly as in
        # the single-design path (SpectralTarget.evaluate). Spectra are computed once per
        # distinct (angle, polarization) pair; the stack's private attributes are swapped
        # temporarily so that the cached optical constants stay valid.
        spectra = {}
        for target in self.targets:
            key = (
                float(getattr(target, "angle_deg", stack._angle_deg)),
                str(getattr(target, "polarization", stack._polarization)).lower(),
            )
            if key in spectra:
                continue
            saved = (stack._angle_deg, stack._polarization)
            try:
                stack._angle_deg, stack._polarization = key
                spectra[key] = stack.calculate_batch_thickness(thicknesses_matrix, keep_on_gpu=True)
            finally:
                stack._angle_deg, stack._polarization = saved

        R_batch = next(iter(spectra.values()))[0]
        xp = cp if (CUDA_AVAILABLE and isinstance(R_batch, cp.ndarray)) else np

        num_designs = R_batch.shape[0]
        total_sq_error = xp.zeros(num_designs, dtype=xp.float64)
        total_abs_error = xp.zeros(num_designs, dtype=xp.float64)
        max_error = xp.zeros(num_designs, dtype=xp.float64)
        integrated_error = xp.zeros(num_designs, dtype=xp.float64)
        total_points = 0

        for target in self.targets:
            key = (
                float(getattr(target, "angle_deg", stack._angle_deg)),
                str(getattr(target, "polarization", stack._polarization)).lower(),
            )
            R_batch, T_batch, A_batch = spectra[key]
            diff = target.evaluate_batch(stack, R_batch, T_batch, A_batch, xp=xp)
            abs_diff = xp.abs(diff)
            sq_diff = diff**2
            w = float(target.weight)

            # Sum over wavelength dimension (axis=-1)
            total_sq_error += w * xp.sum(sq_diff, axis=-1)
            total_abs_error += w * xp.sum(abs_diff, axis=-1)
            max_error = xp.maximum(max_error, w * xp.max(abs_diff, axis=-1))

            n_pts = abs_diff.shape[-1]
            total_points += n_pts

            wls = xp.asarray(stack.wavelengths, dtype=xp.float64)
            if len(wls) > 1 and len(wls) == abs_diff.shape[-1]:
                dw = xp.diff(wls)
                int_val = xp.sum(0.5 * (abs_diff[:, :-1] + abs_diff[:, 1:]) * dw[None, :], axis=-1)
                integrated_error += w * int_val
            else:
                integrated_error += w * xp.sum(abs_diff, axis=-1)

        if total_points == 0:
            res = xp.zeros(num_designs, dtype=xp.float64)
        elif self.metric == "weighted_mse":
            res = total_sq_error
        elif self.metric == "mse":
            res = total_sq_error / total_points
        elif self.metric == "rmse":
            res = xp.sqrt(total_sq_error / total_points)
        elif self.metric == "mae":
            res = total_abs_error / total_points
        elif self.metric == "max_error":
            res = max_error
        elif self.metric == "integrated_error":
            res = integrated_error
        else:
            res = total_sq_error

        if keep_on_gpu or xp is np:
            return res
        return cp.asnumpy(res)

    def add_reflectance_target(
        self,
        wavelength_range: Tuple[float, float],
        target: float,
        weight: float = 1.0,
        mode: str = "equal",
        angle_deg: float = 0.0,
        polarization: str = "unpolarized",
        samples: int = 50,
    ) -> None:
        """Add a spectral reflectance target over a given wavelength range."""
        from cuda_thinfilm.targets import SpectralTarget

        wls = np.linspace(wavelength_range[0], wavelength_range[1], samples)
        t = SpectralTarget(
            quantity="r",
            wavelengths=wls,
            target_values=target,
            weight=weight,
            angle_deg=angle_deg,
            polarization=polarization,
            mode=mode,
        )
        self.add_target(t)

    def add_transmittance_target(
        self,
        wavelength_range: Tuple[float, float],
        target: float,
        weight: float = 1.0,
        mode: str = "equal",
        angle_deg: float = 0.0,
        polarization: str = "unpolarized",
        samples: int = 50,
    ) -> None:
        """Add a spectral transmittance target over a given wavelength range."""
        from cuda_thinfilm.targets import SpectralTarget

        wls = np.linspace(wavelength_range[0], wavelength_range[1], samples)
        t = SpectralTarget(
            quantity="t",
            wavelengths=wls,
            target_values=target,
            weight=weight,
            angle_deg=angle_deg,
            polarization=polarization,
            mode=mode,
        )
        self.add_target(t)

    def add_gdd_target(
        self,
        wavelength_range: Tuple[float, float],
        target: float,
        weight: float = 1.0,
        mode: str = "equal",
        angle_deg: float = 0.0,
        polarization: str = "unpolarized",
        samples: int = 50,
    ) -> None:
        """Add a group delay dispersion (GDD) target over a given wavelength range."""
        from cuda_thinfilm.targets import SpectralTarget

        wls = np.linspace(wavelength_range[0], wavelength_range[1], samples)
        t = SpectralTarget(
            quantity="gdd_r",
            wavelengths=wls,
            target_values=target,
            weight=weight,
            angle_deg=angle_deg,
            polarization=polarization,
            mode=mode,
        )
        self.add_target(t)

    def add_color_target(
        self,
        target_lab: Union[List[float], np.ndarray],
        weight: float = 1.0,
        quantity: str = "r",
        angle_deg: float = 0.0,
        polarization: str = "unpolarized",
    ) -> None:
        """Add a color target in CIELAB (Lab) coordinates."""
        from cuda_thinfilm.targets import ColorTarget

        t = ColorTarget(
            quantity=quantity,
            coordinate_system="lab",
            target_values=target_lab,
            weight=weight,
            angle_deg=angle_deg,
            polarization=polarization,
        )
        self.add_target(t)
