from __future__ import annotations

import csv
from importlib.resources import files
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from scipy.interpolate import interp1d

# Global variables for standard observer and illuminant
_CIE_GRID: Optional[np.ndarray] = None
_CIE_X: Optional[np.ndarray] = None
_CIE_Y: Optional[np.ndarray] = None
_CIE_Z: Optional[np.ndarray] = None
_D65_SPD: Optional[np.ndarray] = None

# Reference white point (CIE D65 2-degree observer)
# Normalized to Y_n = 100.0
X_N = 95.047
Y_N = 100.000
Z_N = 108.883


def _get_data_file(filename: str):
    try:
        p = files("cuda_thinfilm.data").joinpath(filename)
        if p.is_file():
            return p
    except Exception:
        pass
    local_p = Path(__file__).parent / "data" / filename
    if local_p.is_file():
        return local_p
    raise FileNotFoundError(f"Data file {filename} not found.")


def _load_color_data() -> None:
    """Load packaged CIE color matching functions and D65 spectral data."""
    global _CIE_GRID, _CIE_X, _CIE_Y, _CIE_Z, _D65_SPD
    if _CIE_GRID is not None:
        return

    try:
        cie_path = _get_data_file("cie_1931_2deg_5nm.csv")
        with cie_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            cie_data = np.array([[float(x) for x in row] for row in reader])

        _CIE_GRID = cie_data[:, 0]
        _CIE_X = cie_data[:, 1]
        _CIE_Y = cie_data[:, 2]
        _CIE_Z = cie_data[:, 3]

        d65_path = _get_data_file("d65_5nm.csv")
        with d65_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            d65_data = np.array([[float(x) for x in row] for row in reader])

        # Verify wavelength grids match, otherwise interpolate D65 to CIE grid
        if not np.array_equal(d65_data[:, 0], _CIE_GRID):
            f_d65 = interp1d(
                d65_data[:, 0], d65_data[:, 1], kind="linear", fill_value=0.0, bounds_error=False
            )
            _D65_SPD = f_d65(_CIE_GRID)
        else:
            _D65_SPD = d65_data[:, 1]

    except Exception as e:
        raise FileNotFoundError(
            f"Required CIE/D65 data files are missing or corrupt: {e}\n"
            "Please reinstall the package to restore packaged data assets."
        )


def spectrum_to_xyz(
    wavelengths: Union[np.ndarray, List[float]],
    spectrum: Union[np.ndarray, List[float]],
    illuminant: str = "D65",
    observer: str = "CIE1931",
    use_cuda: bool = False,
) -> np.ndarray:
    """
    Calculate CIE 1931 XYZ tristimulus values from a spectrum (reflectance or transmittance).

    Parameters
    ----------
    wavelengths : ArrayLike
        Wavelengths array in nanometers.
    spectrum : ArrayLike
        Spectrum (reflectance or transmittance) on a 0.0 to 1.0 scale.
    illuminant : str, optional
        Standard illuminant to use. Only "D65" is supported (default: "D65").
    observer : str, optional
        Standard observer. Only "CIE1931" (2-degree) is supported (default: "CIE1931").
    use_cuda : bool, optional
        Use GPU acceleration if available (default: False).

    Returns
    -------
    xyz : ndarray
        XYZ tristimulus coordinates [X, Y, Z] normalized to Y_perfect_diffuser = 100.
    """
    if illuminant.upper() != "D65":
        raise NotImplementedError(f"Illuminant '{illuminant}' is not supported. Use 'D65'.")
    if observer.upper() != "CIE1931":
        raise NotImplementedError(f"Observer '{observer}' is not supported. Use 'CIE1931'.")

    _load_color_data()

    from cuda_thinfilm.gpu_utils import get_xp

    xp = get_xp(use_cuda)

    w_arr = np.asarray(wavelengths, dtype=float)
    spec_arr = np.asarray(spectrum, dtype=float)

    # Interpolate user spectrum to CIE 5 nm grid — must stay on CPU (scipy)
    f_interp = interp1d(w_arr, spec_arr, kind="linear", fill_value=0.0, bounds_error=False)
    spec_cie_np = f_interp(_CIE_GRID)

    # Move to GPU for the summation
    spec_cie = xp.asarray(spec_cie_np)
    D65 = xp.asarray(_D65_SPD)
    cie_x = xp.asarray(_CIE_X)
    cie_y = xp.asarray(_CIE_Y)
    cie_z = xp.asarray(_CIE_Z)

    k_norm = 100.0 / float(xp.sum(D65 * cie_y))

    X = float(k_norm * xp.sum(spec_cie * D65 * cie_x))
    Y = float(k_norm * xp.sum(spec_cie * D65 * cie_y))
    Z = float(k_norm * xp.sum(spec_cie * D65 * cie_z))

    return np.array([X, Y, Z])


def spectrum_to_srgb(
    wavelengths: np.ndarray,
    spectrum: np.ndarray,
    use_cuda: bool = False,
) -> np.ndarray:
    """Convert a spectrum to standard sRGB values [R, G, B] in the range [0.0, 1.0]."""
    from cuda_thinfilm.gpu_utils import get_xp, to_numpy

    xp = get_xp(use_cuda)

    xyz = spectrum_to_xyz(wavelengths, spectrum, use_cuda=use_cuda)

    # Scale XYZ to [0, 1] for RGB matrix multiplication
    X = xyz[0] / 100.0
    Y = xyz[1] / 100.0
    Z = xyz[2] / 100.0

    # These are scalar — no GPU advantage; keep on CPU
    R_lin = 3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    G_lin = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    B_lin = 0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z

    rgb_lin = xp.array([R_lin, G_lin, B_lin])

    # Gamma companding
    rgb_srgb = xp.zeros_like(rgb_lin)
    mask = rgb_lin <= 0.0031308
    rgb_srgb[mask] = 12.92 * rgb_lin[mask]
    rgb_srgb[~mask] = 1.055 * (xp.maximum(rgb_lin[~mask], 0.0) ** (1.0 / 2.4)) - 0.055

    result = xp.clip(rgb_srgb, 0.0, 1.0)
    if xp is not np:
        from cuda_thinfilm.gpu_utils import to_numpy

        return to_numpy(result)
    return np.asarray(result)


def spectrum_to_hex(
    wavelengths: np.ndarray,
    spectrum: np.ndarray,
    use_cuda: bool = False,
) -> str:
    """Convert a spectrum to a hex color string: '#RRGGBB'."""
    rgb = spectrum_to_srgb(wavelengths, spectrum, use_cuda=use_cuda)
    r = int(np.round(rgb[0] * 255.0))
    g = int(np.round(rgb[1] * 255.0))
    b = int(np.round(rgb[2] * 255.0))
    return f"#{r:02X}{g:02X}{b:02X}"


def xyz_to_lab(
    xyz: np.ndarray,
    use_cuda: bool = False,
) -> np.ndarray:
    """
    Convert CIE XYZ coordinates to CIELAB (Lab).

    Reference white point: D65 standard observer (X_N, Y_N, Z_N).
    """
    from cuda_thinfilm.gpu_utils import get_xp

    xp = get_xp(use_cuda)

    xyz_xp = xp.asarray(xyz, dtype=float)
    x_r = xyz_xp[0] / X_N
    y_r = xyz_xp[1] / Y_N
    z_r = xyz_xp[2] / Z_N

    delta = 6.0 / 29.0

    def f(t):
        return xp.where(t > (delta**3), t ** (1.0 / 3.0), (t / (3.0 * (delta**2))) + (4.0 / 29.0))

    fx = f(x_r)
    fy = f(y_r)
    fz = f(z_r)

    L = float(116.0 * fy - 16.0)
    a = float(500.0 * (fx - fy))
    b = float(200.0 * (fy - fz))

    return np.array([L, a, b])


def delta_e_lab(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Calculate CIE76 color difference delta E between two Lab coordinates."""
    return float(np.sqrt(np.sum((lab1 - lab2) ** 2)))
