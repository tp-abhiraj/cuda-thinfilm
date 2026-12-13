"""
gpu_utils.py — Centralized GPU/CPU array-module helpers for cuda_thinfilm.

All modules should import `get_xp`, `to_numpy`, and `CUDA_AVAILABLE` from here
rather than importing CuPy directly, so that CPU-fallback is automatic.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Attempt to import CuPy once at package load time.
# ---------------------------------------------------------------------------
try:
    import cupy as cp

    _ = cp.array([0])  # Force CUDA context initialisation
    CUDA_AVAILABLE: bool = True
    _CUPY_VERSION = tuple(int(x) for x in cp.__version__.split(".")[:2])
except Exception:
    cp = None
    CUDA_AVAILABLE: bool = False
    _CUPY_VERSION = (0, 0)


def get_xp(use_cuda: bool = True):
    """
    Return the array module (cupy or numpy) appropriate for the request.

    Parameters
    ----------
    use_cuda : bool
        If True *and* CUDA is available, return cupy; otherwise return numpy.
    """
    if use_cuda and CUDA_AVAILABLE:
        return cp
    return np


def _decaying_branch(N: Any, cos_theta: Any, xp=None) -> Any:
    """
    Select the physical branch of the complex cosine in a semi-infinite medium.

    With the convention N = n - ik and plane waves exp[i(wt - k0 q z)],
    a wave that propagates or decays away from the interface requires
    Im(q) <= 0, where q = N cos(theta) = sqrt(N^2 - (N0 sin theta0)^2).
    NumPy/CuPy return the principal square root (Re >= 0), which gives
    Im(q) > 0 for evanescent waves in a lossless exit medium (e.g. total
    internal reflection, Kretschmann/ATR geometries). In that case the
    sign of cos(theta) is flipped so that the transmitted field decays.
    """
    if xp is None:
        xp = np
    q = N * cos_theta
    return xp.where(xp.imag(q) > 0.0, -cos_theta, cos_theta)


def to_numpy(arr: Any) -> np.ndarray:
    """
    Safely transfer an array from GPU to CPU (no-op when already on CPU).

    Parameters
    ----------
    arr : array-like
        A cupy or numpy array.

    Returns
    -------
    np.ndarray
        Host-side numpy array.
    """
    if CUDA_AVAILABLE and cp is not None and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


def to_gpu(arr: Any) -> Any:
    """
    Safely transfer an array to GPU if CUDA is available (no-op if already on GPU or CUDA unavailable).

    Parameters
    ----------
    arr : array-like
        A numpy or cupy array.

    Returns
    -------
    cupy.ndarray or numpy.ndarray
        Device or host array depending on CUDA availability.
    """
    if CUDA_AVAILABLE and cp is not None:
        if isinstance(arr, cp.ndarray):
            return arr
        return cp.asarray(arr)
    return np.asarray(arr)


def as_xp_array(arr: Any, xp=None) -> Any:
    """Ensure array is on target array module xp without unnecessary copies."""
    if xp is None:
        xp = np
    if CUDA_AVAILABLE and cp is not None and xp is cp:
        if isinstance(arr, cp.ndarray):
            return arr
        return cp.asarray(arr)
    if isinstance(arr, np.ndarray):
        return arr
    if CUDA_AVAILABLE and cp is not None and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


def gpu_unwrap(phase_arr: Any, xp=None) -> Any:
    """
    Unwrap a phase array, using cp.unwrap when available (CuPy ≥ 12),
    otherwise falling back to numpy on host.

    Parameters
    ----------
    phase_arr : array-like
        1-D phase array (radians).
    xp : module, optional
        Array module in use. Inferred automatically if None.

    Returns
    -------
    unwrapped : array-like
        Unwrapped phase on the same device as the input.
    """
    if xp is None:
        xp = np

    if xp is np:
        return np.unwrap(np.asarray(phase_arr))

    # CuPy path
    if CUDA_AVAILABLE and cp is not None:
        if _CUPY_VERSION >= (12, 0):
            return cp.unwrap(phase_arr)
        else:
            # Fallback: bring to CPU, unwrap, send back to GPU
            host = cp.asnumpy(phase_arr)
            unwrapped = np.unwrap(host)
            return cp.asarray(unwrapped)

    return np.unwrap(np.asarray(phase_arr))


def gpu_gradient(arr: Any, spacing: Any, xp=None) -> Any:
    """
    Compute np.gradient-equivalent on GPU or CPU.

    CuPy's ``cp.gradient`` is available from CuPy ≥ 9. For older builds we
    fall back to CPU.
    """
    if xp is None:
        xp = np

    if xp is np:
        return np.gradient(np.asarray(arr), np.asarray(spacing))

    if CUDA_AVAILABLE and cp is not None:
        if _CUPY_VERSION >= (9, 0):
            return cp.gradient(arr, spacing)
        else:
            host_arr = cp.asnumpy(arr)
            host_spacing = cp.asnumpy(spacing)
            result = np.gradient(host_arr, host_spacing)
            return cp.asarray(result)

    return np.gradient(np.asarray(arr), np.asarray(spacing))


@contextmanager
def cuda_stream_context(stream: Any = None):
    """Context manager to execute CuPy operations on a specific CUDA stream."""
    if CUDA_AVAILABLE and cp is not None and stream is not None:
        with stream:
            yield
    else:
        yield


def create_cuda_stream():
    """Create a new CUDA stream if CUDA is available."""
    if CUDA_AVAILABLE and cp is not None:
        return cp.cuda.Stream(non_blocking=True)
    return None


# ---------------------------------------------------------------------------
# High-Performance Compiled CUDA C++ Elementwise Kernels for TMM
# ---------------------------------------------------------------------------
_CUDA_TMM_SINGLE_KERNEL = None
_CUDA_TMM_BATCH_THICKNESS_KERNEL = None
_CUDA_TMM_BATCH_ANGLES_KERNEL = None

if CUDA_AVAILABLE and cp is not None:
    try:
        _CUDA_TMM_SINGLE_KERNEL = cp.ElementwiseKernel(
            "raw complex128 N_lay, raw float64 thick, raw complex128 N_med, raw complex128 N_sub, raw float64 wave_spacing, float64 theta_0, int32 num_layers, float64 admitt",
            "complex128 rs, complex128 ts, complex128 rp, complex128 tp",
            """
            int num_wls = _ind.size();
            int wl_idx = i;

            double wave_sp = wave_spacing[wl_idx];
            double sin_start = sin(theta_0);
            complex<double> n_med = N_med[wl_idx];
            complex<double> n_sub = N_sub[wl_idx];

            complex<double> sin_sub = n_med * sin_start / n_sub;
            complex<double> cos_sub = sqrt(1.0 - sin_sub * sin_sub);
            if ((n_sub * cos_sub).imag() > 0.0) { cos_sub = -cos_sub; }
            complex<double> cos_med = cos(theta_0);

            complex<double> eta_med_s = admitt * n_med * cos_med;
            complex<double> eta_sub_s = admitt * n_sub * cos_sub;

            complex<double> eta_med_p = admitt * n_med / cos_med;
            complex<double> eta_sub_p = admitt * n_sub / cos_sub;

            complex<double> m00_s = 1.0, m01_s = 0.0, m10_s = 0.0, m11_s = 1.0;
            complex<double> m00_p = 1.0, m01_p = 0.0, m10_p = 0.0, m11_p = 1.0;

            for (int l = 0; l < num_layers; ++l) {
                complex<double> N = N_lay[l * num_wls + wl_idx];
                double d = thick[l];

                complex<double> cos_term = sqrt(N * N - (n_med * sin_start) * (n_med * sin_start));
                complex<double> eta_s = admitt * cos_term;
                complex<double> eta_p = admitt * (N * N) / cos_term;

                complex<double> delta = (2.0 * 3.14159265358979323846 / wave_sp) * d * cos_term;
                complex<double> cos_d = cos(delta);
                complex<double> sin_d = sin(delta);

                complex<double> a01_s = complex<double>(0.0, 1.0) * sin_d / eta_s;
                complex<double> a10_s = complex<double>(0.0, 1.0) * eta_s * sin_d;

                complex<double> next_m00_s = m00_s * cos_d + m01_s * a10_s;
                complex<double> next_m01_s = m00_s * a01_s + m01_s * cos_d;
                complex<double> next_m10_s = m10_s * cos_d + m11_s * a10_s;
                complex<double> next_m11_s = m10_s * a01_s + m11_s * cos_d;

                m00_s = next_m00_s; m01_s = next_m01_s; m10_s = next_m10_s; m11_s = next_m11_s;

                complex<double> a01_p = complex<double>(0.0, 1.0) * sin_d / eta_p;
                complex<double> a10_p = complex<double>(0.0, 1.0) * eta_p * sin_d;

                complex<double> next_m00_p = m00_p * cos_d + m01_p * a10_p;
                complex<double> next_m01_p = m00_p * a01_p + m01_p * cos_d;
                complex<double> next_m10_p = m10_p * cos_d + m11_p * a10_p;
                complex<double> next_m11_p = m10_p * a01_p + m11_p * cos_d;

                m00_p = next_m00_p; m01_p = next_m01_p; m10_p = next_m10_p; m11_p = next_m11_p;
            }

            complex<double> B_s = m00_s + m01_s * eta_sub_s;
            complex<double> C_s = m10_s + m11_s * eta_sub_s;
            rs = (eta_med_s * B_s - C_s) / (eta_med_s * B_s + C_s);
            ts = 2.0 * eta_med_s / (eta_med_s * B_s + C_s);

            complex<double> B_p = m00_p + m01_p * eta_sub_p;
            complex<double> C_p = m10_p + m11_p * eta_sub_p;
            rp = (eta_med_p * B_p - C_p) / (eta_med_p * B_p + C_p);
            tp = 2.0 * eta_med_p / (eta_med_p * B_p + C_p);
            """,
            "tmm_single_kernel",
        )

        _CUDA_TMM_BATCH_THICKNESS_KERNEL = cp.ElementwiseKernel(
            "raw complex128 N_lay, raw float64 thick_batch, raw complex128 N_med, raw complex128 N_sub, raw float64 wave_spacing, float64 theta_0, int32 num_layers, float64 admitt, int32 num_wls",
            "complex128 rs, complex128 ts, complex128 rp, complex128 tp",
            """
            int idx = i;
            int design_idx = idx / num_wls;
            int wl_idx = idx % num_wls;

            double wave_sp = wave_spacing[wl_idx];
            double sin_start = sin(theta_0);
            complex<double> n_med = N_med[wl_idx];
            complex<double> n_sub = N_sub[wl_idx];

            complex<double> sin_sub = n_med * sin_start / n_sub;
            complex<double> cos_sub = sqrt(1.0 - sin_sub * sin_sub);
            if ((n_sub * cos_sub).imag() > 0.0) { cos_sub = -cos_sub; }
            complex<double> cos_med = cos(theta_0);

            complex<double> eta_med_s = admitt * n_med * cos_med;
            complex<double> eta_sub_s = admitt * n_sub * cos_sub;

            complex<double> eta_med_p = admitt * n_med / cos_med;
            complex<double> eta_sub_p = admitt * n_sub / cos_sub;

            complex<double> m00_s = 1.0, m01_s = 0.0, m10_s = 0.0, m11_s = 1.0;
            complex<double> m00_p = 1.0, m01_p = 0.0, m10_p = 0.0, m11_p = 1.0;

            for (int l = 0; l < num_layers; ++l) {
                complex<double> N = N_lay[l * num_wls + wl_idx];
                double d = thick_batch[design_idx * num_layers + l];

                complex<double> cos_term = sqrt(N * N - (n_med * sin_start) * (n_med * sin_start));
                complex<double> eta_s = admitt * cos_term;
                complex<double> eta_p = admitt * (N * N) / cos_term;

                complex<double> delta = (2.0 * 3.14159265358979323846 / wave_sp) * d * cos_term;
                complex<double> cos_d = cos(delta);
                complex<double> sin_d = sin(delta);

                complex<double> a01_s = complex<double>(0.0, 1.0) * sin_d / eta_s;
                complex<double> a10_s = complex<double>(0.0, 1.0) * eta_s * sin_d;

                complex<double> next_m00_s = m00_s * cos_d + m01_s * a10_s;
                complex<double> next_m01_s = m00_s * a01_s + m01_s * cos_d;
                complex<double> next_m10_s = m10_s * cos_d + m11_s * a10_s;
                complex<double> next_m11_s = m10_s * a01_s + m11_s * cos_d;

                m00_s = next_m00_s; m01_s = next_m01_s; m10_s = next_m10_s; m11_s = next_m11_s;

                complex<double> a01_p = complex<double>(0.0, 1.0) * sin_d / eta_p;
                complex<double> a10_p = complex<double>(0.0, 1.0) * eta_p * sin_d;

                complex<double> next_m00_p = m00_p * cos_d + m01_p * a10_p;
                complex<double> next_m01_p = m00_p * a01_p + m01_p * cos_d;
                complex<double> next_m10_p = m10_p * cos_d + m11_p * a10_p;
                complex<double> next_m11_p = m10_p * a01_p + m11_p * cos_d;

                m00_p = next_m00_p; m01_p = next_m01_p; m10_p = next_m10_p; m11_p = next_m11_p;
            }

            complex<double> B_s = m00_s + m01_s * eta_sub_s;
            complex<double> C_s = m10_s + m11_s * eta_sub_s;
            rs = (eta_med_s * B_s - C_s) / (eta_med_s * B_s + C_s);
            ts = 2.0 * eta_med_s / (eta_med_s * B_s + C_s);

            complex<double> B_p = m00_p + m01_p * eta_sub_p;
            complex<double> C_p = m10_p + m11_p * eta_sub_p;
            rp = (eta_med_p * B_p - C_p) / (eta_med_p * B_p + C_p);
            tp = 2.0 * eta_med_p / (eta_med_p * B_p + C_p);
            """,
            "tmm_batch_thickness_kernel",
        )

        _CUDA_TMM_BATCH_ANGLES_KERNEL = cp.ElementwiseKernel(
            "raw complex128 N_lay, raw float64 thick, raw complex128 N_med, raw complex128 N_sub, raw float64 wave_spacing, raw float64 theta_array, int32 num_layers, float64 admitt, int32 num_wls",
            "complex128 rs, complex128 ts, complex128 rp, complex128 tp",
            """
            int idx = i;
            int angle_idx = idx / num_wls;
            int wl_idx = idx % num_wls;

            double wave_sp = wave_spacing[wl_idx];
            double theta_0 = theta_array[angle_idx];
            double sin_start = sin(theta_0);
            complex<double> n_med = N_med[wl_idx];
            complex<double> n_sub = N_sub[wl_idx];

            complex<double> sin_sub = n_med * sin_start / n_sub;
            complex<double> cos_sub = sqrt(1.0 - sin_sub * sin_sub);
            if ((n_sub * cos_sub).imag() > 0.0) { cos_sub = -cos_sub; }
            complex<double> cos_med = cos(theta_0);

            complex<double> eta_med_s = admitt * n_med * cos_med;
            complex<double> eta_sub_s = admitt * n_sub * cos_sub;

            complex<double> eta_med_p = admitt * n_med / cos_med;
            complex<double> eta_sub_p = admitt * n_sub / cos_sub;

            complex<double> m00_s = 1.0, m01_s = 0.0, m10_s = 0.0, m11_s = 1.0;
            complex<double> m00_p = 1.0, m01_p = 0.0, m10_p = 0.0, m11_p = 1.0;

            for (int l = 0; l < num_layers; ++l) {
                complex<double> N = N_lay[l * num_wls + wl_idx];
                double d = thick[l];

                complex<double> cos_term = sqrt(N * N - (n_med * sin_start) * (n_med * sin_start));
                complex<double> eta_s = admitt * cos_term;
                complex<double> eta_p = admitt * (N * N) / cos_term;

                complex<double> delta = (2.0 * 3.14159265358979323846 / wave_sp) * d * cos_term;
                complex<double> cos_d = cos(delta);
                complex<double> sin_d = sin(delta);

                complex<double> a01_s = complex<double>(0.0, 1.0) * sin_d / eta_s;
                complex<double> a10_s = complex<double>(0.0, 1.0) * eta_s * sin_d;

                complex<double> next_m00_s = m00_s * cos_d + m01_s * a10_s;
                complex<double> next_m01_s = m00_s * a01_s + m01_s * cos_d;
                complex<double> next_m10_s = m10_s * cos_d + m11_s * a10_s;
                complex<double> next_m11_s = m10_s * a01_s + m11_s * cos_d;

                m00_s = next_m00_s; m01_s = next_m01_s; m10_s = next_m10_s; m11_s = next_m11_s;

                complex<double> a01_p = complex<double>(0.0, 1.0) * sin_d / eta_p;
                complex<double> a10_p = complex<double>(0.0, 1.0) * eta_p * sin_d;

                complex<double> next_m00_p = m00_p * cos_d + m01_p * a10_p;
                complex<double> next_m01_p = m00_p * a01_p + m01_p * cos_d;
                complex<double> next_m10_p = m10_p * cos_d + m11_p * a10_p;
                complex<double> next_m11_p = m10_p * a01_p + m11_p * cos_d;

                m00_p = next_m00_p; m01_p = next_m01_p; m10_p = next_m10_p; m11_p = next_m11_p;
            }

            complex<double> B_s = m00_s + m01_s * eta_sub_s;
            complex<double> C_s = m10_s + m11_s * eta_sub_s;
            rs = (eta_med_s * B_s - C_s) / (eta_med_s * B_s + C_s);
            ts = 2.0 * eta_med_s / (eta_med_s * B_s + C_s);

            complex<double> B_p = m00_p + m01_p * eta_sub_p;
            complex<double> C_p = m10_p + m11_p * eta_sub_p;
            rp = (eta_med_p * B_p - C_p) / (eta_med_p * B_p + C_p);
            tp = 2.0 * eta_med_p / (eta_med_p * B_p + C_p);
            """,
            "tmm_batch_angles_kernel",
        )
    except Exception:
        pass
