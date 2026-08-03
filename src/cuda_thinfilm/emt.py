from __future__ import annotations
import numpy as np
from typing import Tuple, Union

EMT_LORENTZ_LORENZ = "Lorentz-Lorenz"
EMT_BRUGGEMAN = "Bruggeman"

# ---------------------------------------------------------------------------
# Internal helper — resolve array module once
# ---------------------------------------------------------------------------
def _get_xp(use_cuda: bool = False):
    """Return cupy if requested and available, else numpy."""
    if use_cuda:
        from cuda_thinfilm.gpu_utils import get_xp
        return get_xp(use_cuda=True)
    return np


def apply_bruggeman(
    n_array: np.ndarray,
    k_array: np.ndarray,
    P: float,
    n_void: float = 1.0,
    xp=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bruggeman Effective Medium Approximation (EMA).

    Physical picture: Neither solid nor void is the host — both phases are
    embedded symmetrically in the effective medium itself. Best for granular,
    columnar, or randomly mixed films.

    Parameters
    ----------
    n_array : ndarray
        Bulk real refractive index.
    k_array : ndarray
        Bulk extinction coefficient.
    P : float
        Packing density [0, 1].
    n_void : float, optional
        Refractive index of void medium (default: 1.0).
    xp : module, optional
        Array module to use (numpy or cupy). Defaults to numpy.

    Returns
    -------
    n_eff, k_eff : Tuple[ndarray, ndarray]
    """
    if xp is None:
        xp = np

    n_array = xp.asarray(n_array, dtype=float)
    k_array = xp.asarray(k_array, dtype=float)

    if P >= 1.0:
        return n_array.copy(), k_array.copy()
    if P <= 0.0:
        arr_void = xp.asarray(n_void)
        if xp.issubdtype(arr_void.dtype, xp.complexfloating):
            n_v_real = xp.real(arr_void)
            k_v_imag = xp.maximum(-xp.imag(arr_void), 0.0)
            res_n = xp.full_like(n_array, n_v_real) if n_v_real.ndim == 0 else n_v_real
            res_k = xp.full_like(k_array, k_v_imag) if k_v_imag.ndim == 0 else k_v_imag
        else:
            res_n = xp.full_like(n_array, float(n_void))
            res_k = xp.zeros_like(k_array)
            
        if xp is not np:
            from cuda_thinfilm.gpu_utils import to_numpy
            return to_numpy(res_n).astype(float), to_numpy(res_k).astype(float)
        return res_n.astype(float), res_k.astype(float)

    N_bulk = n_array.astype(xp.complex128) - 1j * k_array.astype(xp.complex128)
    eps_m  = N_bulk ** 2
    
    # Resolve void index
    arr_void = xp.asarray(n_void)
    if xp.issubdtype(arr_void.dtype, xp.complexfloating):
        N_void = arr_void.astype(xp.complex128)
        n_void_real = xp.real(N_void)
    else:
        N_void = arr_void.astype(xp.float64)
        n_void_real = N_void
        
    eps_v  = (N_void ** 2) * xp.ones_like(eps_m)

    B     = (3.0 * P - 1.0) * eps_m + (2.0 - 3.0 * P) * eps_v
    disc  = B ** 2 + 8.0 * eps_m * eps_v
    sqrt_disc = xp.sqrt(disc)

    eps_eff = (B + sqrt_disc) / 4.0

    bad = xp.imag(eps_eff) > 0.0
    if xp.any(bad):
        eps_eff = xp.where(bad, (B - sqrt_disc) / 4.0, eps_eff)

    N_eff = xp.sqrt(eps_eff)
    n_eff =  xp.real(N_eff)
    k_eff = -xp.imag(N_eff)

    n_eff = xp.maximum(n_eff, n_void_real)
    k_eff = xp.maximum(k_eff, 0.0)

    # Always return as numpy float arrays (host-side) for compatibility
    if xp is not np:
        from cuda_thinfilm.gpu_utils import to_numpy
        return to_numpy(n_eff).astype(float), to_numpy(k_eff).astype(float)
    return n_eff.astype(float), k_eff.astype(float)


def apply_lorentz_lorenz(
    n_array: np.ndarray,
    k_array: np.ndarray,
    P: float,
    n_void: float = 1.0,
    xp=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lorentz-Lorenz (Clausius-Mossotti) Effective Medium Model.

    Physical picture: The solid material is a continuous host matrix and the
    voids are isolated inclusions embedded inside it. Applies the local-field
    (Lorentz) correction to account for the electric field enhancement inside
    the inclusion cavities. Recommended for dense sputtered films.

    Parameters
    ----------
    n_array : ndarray
        Bulk real refractive index.
    k_array : ndarray
        Bulk extinction coefficient.
    P : float
        Packing density [0, 1].
    n_void : float, optional
        Refractive index of void medium (default: 1.0).
    xp : module, optional
        Array module to use (numpy or cupy). Defaults to numpy.

    Returns
    -------
    n_eff, k_eff : Tuple[ndarray, ndarray]
    """
    if xp is None:
        xp = np

    n_array = xp.asarray(n_array, dtype=float)
    k_array = xp.asarray(k_array, dtype=float)

    if P >= 1.0:
        return n_array.copy(), k_array.copy()
    if P <= 0.0:
        arr_void = xp.asarray(n_void)
        if xp.issubdtype(arr_void.dtype, xp.complexfloating):
            n_v_real = xp.real(arr_void)
            k_v_imag = xp.maximum(-xp.imag(arr_void), 0.0)
            res_n = xp.full_like(n_array, n_v_real) if n_v_real.ndim == 0 else n_v_real
            res_k = xp.full_like(k_array, k_v_imag) if k_v_imag.ndim == 0 else k_v_imag
        else:
            res_n = xp.full_like(n_array, float(n_void))
            res_k = xp.zeros_like(k_array)
            
        if xp is not np:
            from cuda_thinfilm.gpu_utils import to_numpy
            return to_numpy(res_n).astype(float), to_numpy(res_k).astype(float)
        return res_n.astype(float), res_k.astype(float)

    N_bulk = n_array.astype(xp.complex128) - 1j * k_array.astype(xp.complex128)
    eps_m  = N_bulk ** 2
    
    # Resolve void index
    arr_void = xp.asarray(n_void)
    if xp.issubdtype(arr_void.dtype, xp.complexfloating):
        N_void = arr_void.astype(xp.complex128)
        n_void_real = xp.real(N_void)
    else:
        N_void = arr_void.astype(xp.float64)
        n_void_real = N_void
        
    eps_v  = N_void ** 2

    f_m   = (eps_m - eps_v) / (eps_m + 2.0 * eps_v)
    f_v   = (eps_v - 1.0)  / (eps_v + 2.0)

    alpha   = P * f_m + f_v
    eps_eff = (1.0 + 2.0 * alpha) / (1.0 - alpha)

    denom = 1.0 - alpha
    near_zero = xp.abs(denom) < 1e-12
    if xp.any(near_zero):
        br_n, br_k = apply_bruggeman(n_array, k_array, P, n_void, xp=xp)
        # bring bruggeman result back to xp device for where()
        br_eps = xp.asarray(br_n) ** 2
        eps_eff = xp.where(near_zero, br_eps, eps_eff)

    N_eff = xp.sqrt(eps_eff)
    n_eff =  xp.real(N_eff)
    k_eff = -xp.imag(N_eff)

    n_eff = xp.maximum(n_eff, n_void_real)
    k_eff = xp.maximum(k_eff, 0.0)

    if xp is not np:
        from cuda_thinfilm.gpu_utils import to_numpy
        return to_numpy(n_eff).astype(float), to_numpy(k_eff).astype(float)
    return n_eff.astype(float), k_eff.astype(float)


def apply_emt(
    n_array: np.ndarray,
    k_array: np.ndarray,
    P: float,
    model: str = EMT_LORENTZ_LORENZ,
    n_void: float = 1.0,
    xp=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unified dispatcher for Effective Medium Theory models.

    Parameters
    ----------
    n_array : ndarray
        Bulk real refractive index.
    k_array : ndarray
        Bulk extinction coefficient.
    P : float
        Packing density [0, 1].
    model : str, optional
        EMT model: 'Lorentz-Lorenz' or 'Bruggeman' (default: 'Lorentz-Lorenz').
    n_void : float, optional
        Refractive index of void medium (default: 1.0).
    xp : module, optional
        Array module to use (numpy or cupy). Defaults to numpy.

    Returns
    -------
    n_eff, k_eff : Tuple[ndarray, ndarray]
    """
    if model == EMT_BRUGGEMAN:
        return apply_bruggeman(n_array, k_array, P, n_void, xp=xp)
    else:
        return apply_lorentz_lorenz(n_array, k_array, P, n_void, xp=xp)


def apply_columnar_film_scaffold(*args, **kwargs):
    """
    Scaffold for columnar film microstructure effective medium theory.
    """
    raise NotImplementedError(
        "Columnar film microstructure modeling requires a columnar EMT model and is not implemented."
    )

def apply_anisotropic_porosity_scaffold(*args, **kwargs):
    """
    Scaffold for anisotropic porosity microstructure modeling.
    """
    raise NotImplementedError(
        "Anisotropic porosity modeling is not implemented."
    )
