from __future__ import annotations
import numpy as np
from typing import List, Dict, Any, Tuple, Union, Optional

from cuda_thinfilm.materials import Material, get_nk
from cuda_thinfilm.gpu_utils import CUDA_AVAILABLE, cp, get_xp, to_numpy


def run_monte_carlo_tolerance(
    stack: Any,
    thickness_std_nm: float = 0.5,
    index_std: float = 0.005,
    samples: int = 100,
    quantity: str = "R",
    seed: Optional[int] = None
) -> Dict[str, Any]:
    """
    Run Monte Carlo tolerance analysis simulating manufacturing errors in layer thicknesses and refractive indices.
    
    Parameters
    ----------
    stack : ThinFilmStack
        The stack instance to analyze.
    thickness_std_nm : float, optional
        Standard deviation of layer thickness errors in nanometers (default: 0.5).
    index_std : float, optional
        Standard deviation of refractive index errors (default: 0.005).
    samples : int, optional
        Number of Monte Carlo trials (default: 100).
    quantity : str, optional
        Optical quantity to analyze: 'R', 'T', or 'A' (default: 'R').
    seed : int, optional
        Random seed for reproducibility of the Monte Carlo simulation (default: None).
        
    Returns
    -------
    result : dict
        Statistics of the tolerance analysis containing nominal, mean, std, 
        min_envelope, max_envelope, and layer sensitivity rankings.
    """
    if seed is not None:
        np.random.seed(seed)
        if CUDA_AVAILABLE and cp is not None:
            cp.random.seed(seed)

    orig_layers = [dict(layer) for layer in stack.layers]
    num_layers = len(stack.layers)
    
    if num_layers == 0:
        raise ValueError("Cannot perform tolerance analysis on a stack with 0 layers.")
        
    quantity = quantity.upper()
    if quantity not in ["R", "T", "A"]:
        quantity = "R"
        
    stack.calculate()
    if quantity == "R":
        nominal = stack.reflectance().copy()
    elif quantity == "T":
        nominal = stack.transmittance().copy()
    else:
        nominal = stack.absorptance().copy()
        
    wls = stack.wavelengths
    num_wls = len(wls)
    xp = get_xp(getattr(stack, "_use_cuda", False))

    nominal_thicknesses = np.array([layer["thickness_nm"] for layer in stack.layers], dtype=float)

    # Fast path: Vectorized thickness-only perturbations or GPU batch
    if index_std == 0.0:
        # Generate all S thickness perturbations simultaneously on GPU/CPU
        t_errors = xp.random.normal(0.0, thickness_std_nm, size=(samples, num_layers))
        D_batch = xp.maximum(0.0, xp.asarray(nominal_thicknesses)[None, :] + t_errors)

        R_batch, T_batch, A_batch = stack.calculate_batch_thickness(D_batch, keep_on_gpu=True)

        if quantity == "R":
            trials = R_batch
        elif quantity == "T":
            trials = T_batch
        else:
            trials = A_batch
    else:
        trials = xp.zeros((samples, num_wls), dtype=xp.float64)
        for trial in range(samples):
            temp_layers = []
            for layer in orig_layers:
                t_err = np.random.normal(0.0, thickness_std_nm)
                t_pert = max(0.0, layer["thickness_nm"] + t_err)
                
                n_err = np.random.normal(0.0, index_std)
                orig_mat = layer["material"]
                
                def make_perturbed_eval(omat=orig_mat, nerr=n_err):
                    def eval_fn(w: np.ndarray, temp: Optional[float] = None) -> tuple:
                        n_vals, k_vals = get_nk(omat, w, temp)
                        n_pert = n_vals + nerr
                        n_pert = np.maximum(n_pert, 1.0)
                        return n_pert, k_vals
                    return eval_fn
                    
                perturbed_mat = Material(
                    name=f"mc_pert_{trial}_{np.random.randint(1000000)}",
                    material_type="mc_perturbed",
                    evaluate_fn=make_perturbed_eval()
                )
                
                temp_layers.append({
                    "material": perturbed_mat,
                    "thickness_nm": t_pert,
                    "packing_density": layer.get("packing_density", 1.0),
                    "roughness_nm": layer.get("roughness_nm", 0.0)
                })
                
            stack.set_layers(temp_layers)
            
            if quantity == "R":
                trials[trial, :] = xp.asarray(stack.reflectance())
            elif quantity == "T":
                trials[trial, :] = xp.asarray(stack.transmittance())
            else:
                trials[trial, :] = xp.asarray(stack.absorptance())
                
        stack.set_layers(orig_layers)

    # Calculate statistics on GPU/CPU
    nominal_xp = xp.asarray(nominal, dtype=xp.float64)
    mean_spec = xp.mean(trials, axis=0)
    std_spec = xp.std(trials, axis=0)

    if xp is cp:
        trials_sorted = cp.sort(trials, axis=0)
        idx5 = max(0, int(0.05 * samples))
        idx95 = min(samples - 1, int(0.95 * samples))
        min_env = trials_sorted[idx5, :]
        max_env = trials_sorted[idx95, :]
    else:
        min_env = np.percentile(trials, 5.0, axis=0)
        max_env = np.percentile(trials, 95.0, axis=0)

    worst_case = xp.max(xp.abs(trials - nominal_xp[None, :]), axis=0)

    # 2. Parallel Layer Sensitivity Ranking
    # Perturb each layer individually by 1 nm in 1 batched call of size N
    D_sens = xp.tile(xp.asarray(nominal_thicknesses)[None, :], (num_layers, 1))
    for i in range(num_layers):
        D_sens[i, i] += 1.0

    R_sens, T_sens, A_sens = stack.calculate_batch_thickness(D_sens, keep_on_gpu=True)
    if quantity == "R":
        sens_trials = R_sens
    elif quantity == "T":
        sens_trials = T_sens
    else:
        sens_trials = A_sens

    sensitivity_ranking = xp.mean(xp.abs(sens_trials - nominal_xp[None, :]), axis=-1)

    return {
        "wavelengths": list(wls),
        "nominal": list(nominal),
        "mean": list(to_numpy(mean_spec)),
        "std": list(to_numpy(std_spec)),
        "min_envelope": list(to_numpy(min_env)),
        "max_envelope": list(to_numpy(max_env)),
        "worst_case_deviation": list(to_numpy(worst_case)),
        "layer_sensitivity_ranking": [float(val) for val in to_numpy(sensitivity_ranking)]
    }
