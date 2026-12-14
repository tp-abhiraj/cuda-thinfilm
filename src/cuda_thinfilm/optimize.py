from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import differential_evolution, minimize

from cuda_thinfilm.exceptions import InvalidLayerError, OptimizationTargetError
from cuda_thinfilm.gpu_utils import get_xp


_GRADIENT_METHODS = {"L-BFGS-B", "TNC", "SLSQP", "BFGS", "CG", "TRUST-CONSTR"}
_REL_STEP = float(np.sqrt(np.finfo(float).eps))


def optimize_stack(
    stack: Any,
    target_spectrum: Optional[Union[np.ndarray, List[float]]] = None,
    target: Optional[str] = None,
    wavelength_range: Optional[Tuple[float, float]] = None,
    variables: str = "thickness",
    bounds: Optional[List[Tuple[float, float]]] = None,
    method: str = "differential_evolution",
    metric: str = "mse",
    weights: Optional[np.ndarray] = None,
    merit_function: Any = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Optimize stack design parameters (thicknesses) to match a target performance.

    Parameters
    ----------
    stack : ThinFilmStack
        The stack instance to optimize.
    target_spectrum : ArrayLike, optional
        Explicit target spectrum array (must match masked wavelength grid length).
    target : str, optional
        Built-in target string: 'anti_reflection', 'high_reflector', 'min_reflectance', 'max_transmittance'.
    wavelength_range : Tuple[float, float], optional
        Wavelength range (min, max) in nanometers for optimization.
    variables : str, optional
        Optimized variables (currently only 'thickness' is supported).
    bounds : list of Tuple[float, float], optional
        Search bounds for layer thicknesses.
    method : str, optional
        SciPy optimization method: 'differential_evolution' or 'minimize'.
    metric : str, optional
        Error metric: 'mse', 'rmse', 'mae', 'max_error', 'weighted_mse'.
    weights : ndarray, optional
        Weights array for 'weighted_mse'.
    merit_function : MeritFunction, optional
        Custom MeritFunction containing multiple targets to optimize.
    batched_gradient : bool, optional (keyword)
        For gradient-based local methods (e.g. 'L-BFGS-B'), evaluate the finite-difference
        gradient of all N thicknesses in one batched call (default True). Set False to use
        SciPy's sequential finite differences.

    Returns
    -------
    result : dict
        Optimization results containing optimized thicknesses, final error, etc.
    """
    if variables != "thickness":
        raise NotImplementedError("Only thickness optimization is supported.")

    num_active_layers = len(stack.layers)
    if num_active_layers == 0:
        raise InvalidLayerError("Cannot optimize a stack with 0 layers.")

    if bounds is None:
        bounds = [(1.0, 500.0) for _ in range(num_active_layers)]
    elif len(bounds) != num_active_layers:
        raise ValueError(
            f"Bounds length ({len(bounds)}) must match the number of active layers ({num_active_layers})."
        )

    x0 = np.array([layer["thickness_nm"] for layer in stack.layers], dtype=float)
    original_layers = [dict(layer) for layer in stack.layers]

    # Pre-cache invariant optical constants on GPU/CPU
    xp = get_xp(getattr(stack, "_use_cuda", False))
    N_medium, N_substrate, N_layers = stack._get_cached_optical_constants(xp)

    effective_merit = merit_function
    if effective_merit is None:
        if target is not None:
            target = target.lower()
            if target not in [
                "anti_reflection",
                "high_reflector",
                "min_reflectance",
                "max_transmittance",
            ]:
                raise OptimizationTargetError(f"Unknown built-in target '{target}'")
        elif target_spectrum is not None:
            target_spectrum = np.asarray(target_spectrum, dtype=float)
        else:
            raise OptimizationTargetError(
                "Either target, target_spectrum, or merit_function must be specified."
            )

        wavelengths = stack.wavelengths
        if wavelength_range is not None:
            w_min, w_max = wavelength_range
            mask = (wavelengths >= w_min) & (wavelengths <= w_max)
        else:
            mask = np.ones_like(wavelengths, dtype=bool)

        wl_subset = wavelengths[mask]
        num_wl_subset = np.sum(mask)

        if num_wl_subset == 0:
            raise ValueError("No wavelengths match the specified wavelength_range.")

        if target is None and target_spectrum is not None:
            if len(target_spectrum) != num_wl_subset:
                raise ValueError("target_spectrum length does not match masked wavelengths.")

        if target is not None:
            if target in ["anti_reflection", "min_reflectance"]:
                y_target = np.zeros(num_wl_subset)
                quantity = "R"
            elif target == "high_reflector":
                y_target = np.ones(num_wl_subset)
                quantity = "R"
            elif target == "max_transmittance":
                y_target = np.ones(num_wl_subset)
                quantity = "T"
        else:
            y_target = target_spectrum
            quantity = kwargs.get("quantity", "R").upper()
            if quantity not in ["R", "T"]:
                quantity = "R"

        from cuda_thinfilm.merit import MeritFunction
        from cuda_thinfilm.targets import SpectralTarget

        t_obj = SpectralTarget(
            quantity=quantity.lower(), wavelengths=wl_subset, target_values=y_target, weight=1.0
        )
        effective_merit = MeritFunction(targets=[t_obj], metric=metric)
        if metric == "weighted_mse" and weights is not None:
            weights[mask] if len(weights) == len(wavelengths) else weights
            t_obj.weight = 1.0

    # Define objective function (supports both 1D single vector and 2D population batch)
    def objective(x):
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            for idx, t_val in enumerate(x_arr):
                stack.layers[idx]["thickness_nm"] = max(0.0, float(t_val))
            stack._cache["valid"] = False
            return effective_merit.evaluate(stack)
        elif x_arr.ndim == 2:
            # SciPy vectorized DE passes shape (N_vars, PopSize) or (PopSize, N_vars)
            if x_arr.shape[0] == num_active_layers:
                batch_matrix = x_arr.T
            else:
                batch_matrix = x_arr
            batch_matrix = np.maximum(batch_matrix, 0.0)
            merits = effective_merit.evaluate_batch(stack, batch_matrix, keep_on_gpu=False)
            return merits
        else:
            raise ValueError("Invalid input dimension to optimization objective.")

    initial_error = objective(x0)

    if method == "differential_evolution":
        de_kwargs = dict(kwargs)
        if "vectorized" not in de_kwargs:
            de_kwargs["vectorized"] = True
        opt_res = differential_evolution(objective, bounds, **de_kwargs)
    else:
        minimize_kwargs = {}
        options = {}
        for k, v in list(kwargs.items()):
            if k in ["maxiter", "disp", "gtol", "xtol", "ftol"]:
                options[k] = v
            else:
                minimize_kwargs[k] = v
        if options:
            minimize_kwargs["options"] = options

        batched_gradient = bool(minimize_kwargs.pop("batched_gradient", True))
        if (
            batched_gradient
            and "jac" not in minimize_kwargs
            and str(method).upper() in _GRADIENT_METHODS
        ):
            # Forward-difference gradient evaluated in ONE batched call: the current design
            # and its N perturbed copies are sent to MeritFunction.evaluate_batch together,
            # instead of N+1 sequential single-design calls. Step sizes follow SciPy's
            # default 2-point rule (h = sqrt(eps) * max(1, |x|)), with a backward step
            # where the forward step would leave the bounds.
            lb = np.array([-np.inf if b[0] is None else b[0] for b in bounds], dtype=float)
            ub = np.array([np.inf if b[1] is None else b[1] for b in bounds], dtype=float)
            counter = {"designs": 0}

            def fun_and_grad(x):
                x = np.asarray(x, dtype=float)
                h = _REL_STEP * np.maximum(1.0, np.abs(x))
                h = np.where(x + h > ub, -h, h)
                batch = np.repeat(x[None, :], len(x) + 1, axis=0)
                batch[1:][np.diag_indices(len(x))] += h
                vals = np.asarray(objective(batch), dtype=float)
                counter["designs"] += batch.shape[0]
                f0 = float(vals[0])
                dx = (x + h) - x  # actual representable step
                return f0, (vals[1:] - f0) / dx

            opt_res = minimize(
                fun_and_grad, x0, method=method, bounds=bounds, jac=True, **minimize_kwargs
            )
            opt_res.designs_evaluated = counter["designs"]
        else:
            opt_res = minimize(objective, x0, method=method, bounds=bounds, **minimize_kwargs)

    optimized_x = opt_res.x
    for idx, t_opt in enumerate(optimized_x):
        original_layers[idx]["thickness_nm"] = max(0.0, float(t_opt))
    stack.set_layers(original_layers)

    final_error = objective(optimized_x)

    return {
        "success": bool(opt_res.success),
        "optimized_thicknesses": list(optimized_x),
        "initial_error": float(initial_error),
        "final_error": float(final_error),
        "message": str(opt_res.message),
        "nfev": int(getattr(opt_res, "nfev", -1)),
        "nit": int(getattr(opt_res, "nit", -1)),
        "designs_evaluated": int(getattr(opt_res, "designs_evaluated", getattr(opt_res, "nfev", -1))),
    }
