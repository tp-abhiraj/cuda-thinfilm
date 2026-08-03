from __future__ import annotations

import json
import warnings
from importlib.resources import files
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import interpolate

from cuda_thinfilm import dispersion
from cuda_thinfilm.exceptions import MaterialNotFoundError
from cuda_thinfilm.typing import ArrayLike

_DATABASE: Dict[str, Dict[str, np.ndarray]] = {}
_CUSTOM_REGISTRY: Dict[str, "Material"] = {}


def _load_database() -> None:
    """Load material tabulated data from the packaged JSON file."""
    global _DATABASE
    if _DATABASE:
        return
    try:
        try:
            path = files("cuda_thinfilm.data").joinpath("materialLibrary.json")
            if not path.is_file():
                path = Path(__file__).parent / "data" / "materialLibrary.json"
        except Exception:
            path = Path(__file__).parent / "data" / "materialLibrary.json"

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for entry in data:
            name = entry["material"]
            if "shelf" in entry and "book" in entry and "page" in entry:
                _DATABASE[name] = {
                    "shelf": entry["shelf"],
                    "book": entry["book"],
                    "page": entry["page"],
                }
            else:
                _DATABASE[name] = {
                    "wavelength": np.array(entry["wavelength"], dtype=float),
                    "real": np.array(entry["real"], dtype=float),
                    "complex": np.array(entry["complex"], dtype=float),
                }
    except Exception as e:
        raise MaterialNotFoundError(f"Failed to load material library JSON database: {e}")


def list_materials() -> List[str]:
    """
    List names of all materials available in the JSON database.

    Returns
    -------
    list of str
        Names of the loaded materials.
    """
    _load_database()
    return list(_DATABASE.keys())


def _interpolate_nk(
    name: str,
    mat_wav: np.ndarray,
    mat_real: np.ndarray,
    mat_comp: np.ndarray,
    wavelengths: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate refractive indices with flat extrapolation and a warning if out-of-bounds."""
    if len(wavelengths) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    min_w = np.min(wavelengths)
    max_w = np.max(wavelengths)

    if min_w < mat_wav[0] or max_w > mat_wav[-1]:
        warnings.warn(
            f"Wavelength grid [{min_w:.1f}, {max_w:.1f}] nm is outside the range "
            f"for tabulated material '{name}' [{mat_wav[0]:.1f}, {mat_wav[-1]:.1f}] nm. "
            f"Flat extrapolation applied.",
            UserWarning,
        )

    # Clip query points to prevent out of bounds and enforce flat extrapolation
    query_w = np.clip(wavelengths, mat_wav[0], mat_wav[-1])

    f_real = interpolate.interp1d(mat_wav, mat_real, kind="linear")
    f_comp = interpolate.interp1d(mat_wav, mat_comp, kind="linear")

    n = f_real(query_w)
    k = f_comp(query_w)
    return n, k


def load_material(name: str, wavelengths: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a material from the database and evaluate n and k at given wavelengths.

    Parameters
    ----------
    name : str
        Name of the material in the database.
    wavelengths : ArrayLike
        Wavelengths in nanometers.

    Returns
    -------
    n : ndarray
        Real refractive indices.
    k : ndarray
        Extinction coefficients.
    """
    _load_database()
    w_arr = np.asarray(wavelengths, dtype=float)
    if name in _DATABASE:
        mat_data = _DATABASE[name]
        return _interpolate_nk(
            name, mat_data["wavelength"], mat_data["real"], mat_data["complex"], w_arr
        )
    raise MaterialNotFoundError(f"Material '{name}' not found in the database.")


def get_nk(
    material: Any, wavelengths: ArrayLike, temperature: Optional[float] = None
) -> Tuple[Any, Any]:
    """
    General helper to get wavelength-dependent n and k for strings, numbers,
    Material objects, or arrays.

    Parameters
    ----------
    material : Any
        Material representation. Can be:
        - A string corresponding to a registered Material or JSON database entry.
        - A registered Material instance.
        - A float or int (constant real index, k=0).
        - A complex number (constant complex index, k=-imag).
        - A tuple/list of two arrays (custom n and k arrays).
    wavelengths : ArrayLike
        Wavelengths in nanometers.
    temperature : float, optional
        Current temperature in °C.

    Returns
    -------
    n : float or ndarray
        Real refractive indices.
    k : float or ndarray
        Extinction coefficients.
    """
    is_scalar = np.ndim(wavelengths) == 0
    w_arr = np.atleast_1d(np.asarray(wavelengths, dtype=float))

    n, k = _get_nk_internal(material, w_arr, temperature)

    if is_scalar:
        return float(n[0]), float(k[0])
    return n, k


def get_group_index(
    material: Any,
    wavelengths: ArrayLike,
    temperature: Optional[float] = None,
    delta_wavelength_nm: float = 0.01,
) -> Union[float, np.ndarray]:
    """
    Calculate the group refractive index n_g(λ) of a material:
    n_g = n - λ * (dn/dλ)
    using a central numerical derivative.

    Parameters
    ----------
    material : Any
        Material representation (constant, string, Material object, etc.).
    wavelengths : ArrayLike
        Wavelengths in nanometers.
    temperature : float, optional
        Temperature in °C.
    delta_wavelength_nm : float, optional
        Step size in nanometers for numerical differentiation (default: 0.01).

    Returns
    -------
    n_g : float or ndarray
        Group refractive index values.
    """
    w_arr = np.asarray(wavelengths, dtype=float)
    is_scalar = np.ndim(wavelengths) == 0
    w_arr = np.atleast_1d(w_arr)

    # Calculate n at w
    n_w, _ = get_nk(material, w_arr, temperature)

    # Calculate n at w + dw and w - dw
    n_plus, _ = get_nk(material, w_arr + delta_wavelength_nm, temperature)
    n_minus, _ = get_nk(material, w_arr - delta_wavelength_nm, temperature)

    dn_dw = (n_plus - n_minus) / (2.0 * delta_wavelength_nm)
    n_g = n_w - w_arr * dn_dw

    if is_scalar:
        return float(n_g[0])
    return n_g


def _query_rii(
    shelf: str, book: str, page: str, wavelengths: np.ndarray, name: str = "dynamic"
) -> Tuple[np.ndarray, np.ndarray]:
    """Helper to query the refractiveindex package for n and k arrays."""
    try:
        from refractiveindex import NoExtinctionCoefficient, RefractiveIndexMaterial
    except ImportError:
        raise ImportError(
            "Accessing RefractiveIndex.INFO database requires the 'refractiveindex' package. "
            "Install it with: pip install refractiveindex"
        )
    try:
        mat_obj = RefractiveIndexMaterial(shelf=shelf, book=book, page=page)
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize material '{name}' from RefractiveIndex.INFO "
            f"(shelf={shelf}, book={book}, page={page}): {e}"
        ) from e

    try:
        n = mat_obj.get_refractive_index(wavelengths)
        if np.ndim(n) == 0:
            n = np.array([n], dtype=float)
        else:
            n = np.asarray(n, dtype=float)

        try:
            k = mat_obj.get_extinction_coefficient(wavelengths)
            if np.ndim(k) == 0:
                k = np.array([k], dtype=float)
            else:
                k = np.asarray(k, dtype=float)
        except NoExtinctionCoefficient:
            k = np.zeros_like(n)

        return n, k
    except Exception as e:
        try:
            n_list = []
            k_list = []
            for w in wavelengths:
                n_val = mat_obj.get_refractive_index(w)
                try:
                    k_val = mat_obj.get_extinction_coefficient(w)
                except NoExtinctionCoefficient:
                    k_val = 0.0
                n_list.append(n_val)
                k_list.append(k_val)
            return np.array(n_list, dtype=float), np.array(k_list, dtype=float)
        except Exception as ex:
            raise RuntimeError(
                f"Error querying refractiveindex.info for '{name}' "
                f"(shelf={shelf}, book={book}, page={page}): {ex}"
            ) from e


def _get_nk_internal(
    material: Any, w_arr: np.ndarray, temperature: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    # 0. Dict definition for RefractiveIndex.INFO
    if (
        isinstance(material, dict)
        and "shelf" in material
        and "book" in material
        and "page" in material
    ):
        name = material.get("material", "unnamed_dict")
        return _query_rii(material["shelf"], material["book"], material["page"], w_arr, name)

    # 1. Custom Material class instances
    if isinstance(material, Material):
        return material.evaluate(w_arr, temperature)

    # 2. Complex/float constants
    if isinstance(material, (int, float, complex)):
        if isinstance(material, complex):
            n_val = material.real
            k_val = -material.imag
        else:
            n_val = float(material)
            k_val = 0.0
        return np.full_like(w_arr, n_val), np.full_like(w_arr, k_val)

    # 3. String names
    if isinstance(material, str):
        if material.lower() == "air":
            return np.full_like(w_arr, 1.00027), np.zeros_like(w_arr)
        if material in _CUSTOM_REGISTRY:
            return _CUSTOM_REGISTRY[material].evaluate(w_arr, temperature)

        _load_database()
        if material in _DATABASE:
            mat_data = _DATABASE[material]
            if "shelf" in mat_data:
                return _query_rii(
                    mat_data["shelf"], mat_data["book"], mat_data["page"], w_arr, material
                )
            return _interpolate_nk(
                material, mat_data["wavelength"], mat_data["real"], mat_data["complex"], w_arr
            )

        # Try to parse string as float
        try:
            val = float(material)
            return np.full_like(w_arr, val), np.zeros_like(w_arr)
        except ValueError:
            raise MaterialNotFoundError(f"Material '{material}' not found in database or registry.")

    # 4. Custom arrays passed directly as (n_array, k_array)
    if isinstance(material, (tuple, list)) and len(material) == 2:
        n_arr = np.asarray(material[0], dtype=float)
        k_arr = np.asarray(material[1], dtype=float)
        if len(n_arr) != len(w_arr) or len(k_arr) != len(w_arr):
            raise ValueError("Custom n/k array lengths must match the wavelengths array length.")
        return n_arr, k_arr

    raise TypeError(f"Unsupported material definition: {type(material)}")


class Material:
    """Class representing custom dispersion or tabulated materials with thermal expansion/shifts."""

    def __init__(
        self,
        name: str,
        material_type: str,
        evaluate_fn,
        dn_dT: float = 0.0,
        thermal_expansion: float = 0.0,
        reference_temperature: float = 20.0,
    ) -> None:
        self.name = name
        self.material_type = material_type
        self.evaluate_fn = evaluate_fn
        self.dn_dT = dn_dT
        self.thermal_expansion = thermal_expansion
        self.reference_temperature = reference_temperature
        _CUSTOM_REGISTRY[name] = self

    def evaluate(
        self, wavelengths: np.ndarray, temperature: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate the material's optical constants at given wavelengths and temperature."""
        n, k = self.evaluate_fn(wavelengths)
        if temperature is not None:
            dT = temperature - self.reference_temperature
            n = n + self.dn_dT * dT
        return n, k

    @classmethod
    def constant(cls, name: str, n: float, k: float = 0.0, **kwargs) -> "Material":
        """Create a constant refractive index material."""

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return np.full_like(w, float(n)), np.full_like(w, float(k))

        return cls(name, "constant", eval_fn, **kwargs)

    @classmethod
    def tabulated(
        cls, name: str, wavelength: ArrayLike, n: ArrayLike, k: ArrayLike, **kwargs
    ) -> "Material":
        """Create a tabulated material using custom data."""
        w_arr = np.asarray(wavelength, dtype=float)
        n_arr = np.asarray(n, dtype=float)
        k_arr = np.asarray(k, dtype=float)

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return _interpolate_nk(name, w_arr, n_arr, k_arr, w)

        return cls(name, "tabulated", eval_fn, **kwargs)

    @classmethod
    def cauchy(cls, name: str, A: float, B: float = 0.0, C: float = 0.0, **kwargs) -> "Material":
        """Create a material from the Cauchy dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {"A": A, "B": B, "C": C}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return dispersion.cauchy(
                w, obj.parameters["A"], obj.parameters["B"], obj.parameters["C"]
            )

        obj.__init__(name, "cauchy", eval_fn, **kwargs)
        return obj

    @classmethod
    def sellmeier(cls, name: str, B: List[float], C: List[float], **kwargs) -> "Material":
        """Create a material from the Sellmeier dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {"B": B, "C": C}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return dispersion.sellmeier(w, obj.parameters["B"], obj.parameters["C"])

        obj.__init__(name, "sellmeier", eval_fn, **kwargs)
        return obj

    @classmethod
    def drude(
        cls, name: str, eps_inf: float, plasma_frequency: float, gamma: float, **kwargs
    ) -> "Material":
        """Create a material from the Drude dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {"eps_inf": eps_inf, "plasma_frequency": plasma_frequency, "gamma": gamma}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return dispersion.drude(
                w,
                obj.parameters["eps_inf"],
                obj.parameters["plasma_frequency"],
                obj.parameters["gamma"],
            )

        obj.__init__(name, "drude", eval_fn, **kwargs)
        return obj

    @classmethod
    def lorentz(
        cls,
        name: str,
        eps_inf: float,
        A: List[float],
        E0: List[float],
        Gamma: List[float],
        **kwargs,
    ) -> "Material":
        """Create a material from the Lorentz dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {"eps_inf": eps_inf, "A": A, "E0": E0, "Gamma": Gamma}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            return dispersion.lorentz(
                w,
                obj.parameters["eps_inf"],
                obj.parameters["A"],
                obj.parameters["E0"],
                obj.parameters["Gamma"],
            )

        obj.__init__(name, "lorentz", eval_fn, **kwargs)
        return obj

    @classmethod
    def drude_lorentz(
        cls,
        name: str,
        eps_inf: float,
        plasma_energy: float,
        damping_energy: float,
        A: List[float],
        E0: List[float],
        Gamma: List[float],
        **kwargs,
    ) -> "Material":
        """Create a material from the Drude-Lorentz dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {
            "eps_inf": eps_inf,
            "plasma_energy": plasma_energy,
            "damping_energy": damping_energy,
            "A": A,
            "E0": E0,
            "Gamma": Gamma,
        }

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            p = obj.parameters
            return dispersion.drude_lorentz(
                w,
                p["eps_inf"],
                p["plasma_energy"],
                p["damping_energy"],
                p["A"],
                p["E0"],
                p["Gamma"],
            )

        obj.__init__(name, "drude_lorentz", eval_fn, **kwargs)
        return obj

    @classmethod
    def tauc_lorentz(
        cls,
        name: str,
        eps_inf: float,
        Eg: float,
        A: List[float],
        E0: List[float],
        C: List[float],
        **kwargs,
    ) -> "Material":
        """Create a material from the Tauc-Lorentz dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {"eps_inf": eps_inf, "Eg": Eg, "A": A, "E0": E0, "C": C}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            p = obj.parameters
            return dispersion.tauc_lorentz(w, p["eps_inf"], p["Eg"], p["A"], p["E0"], p["C"])

        obj.__init__(name, "tauc_lorentz", eval_fn, **kwargs)
        return obj

    @classmethod
    def forouhi_bloomer(
        cls,
        name: str,
        n_inf: float,
        Eg: float,
        A: List[float],
        B: List[float],
        C: List[float],
        **kwargs,
    ) -> "Material":
        """Create a material from the Forouhi-Bloomer dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {"n_inf": n_inf, "Eg": Eg, "A": A, "B": B, "C": C}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            p = obj.parameters
            return dispersion.forouhi_bloomer(w, p["n_inf"], p["Eg"], p["A"], p["B"], p["C"])

        obj.__init__(name, "forouhi_bloomer", eval_fn, **kwargs)
        return obj

    @classmethod
    def gaussian_oscillator(
        cls,
        name: str,
        eps_inf: float,
        A: List[float],
        E0: List[float],
        Sigma: List[float],
        **kwargs,
    ) -> "Material":
        """Create a material from the Gaussian oscillator dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {"eps_inf": eps_inf, "A": A, "E0": E0, "Sigma": Sigma}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            p = obj.parameters
            return dispersion.gaussian_oscillator(w, p["eps_inf"], p["A"], p["E0"], p["Sigma"])

        obj.__init__(name, "gaussian_oscillator", eval_fn, **kwargs)
        return obj

    @classmethod
    def urbach_tail(
        cls, name: str, Eg: float, k0: float, E0: float, Eu: float, **kwargs
    ) -> "Material":
        """Create a material from the Urbach tail dispersion model."""
        obj = cls.__new__(cls)
        obj.parameters = {"Eg": Eg, "k0": k0, "E0": E0, "Eu": Eu}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            p = obj.parameters
            return dispersion.urbach_tail(w, p["Eg"], p["k0"], p["E0"], p["Eu"])

        obj.__init__(name, "urbach_tail", eval_fn, **kwargs)
        return obj

    @classmethod
    def thin_metal_correction(
        cls,
        name: str,
        eps_inf: float,
        plasma_frequency: float,
        gamma_bulk: float,
        thickness_nm: float,
        fermi_velocity: float = 1.4e6,
        **kwargs,
    ) -> "Material":
        """Create a material from the Drude model with thin-metal size correction."""
        obj = cls.__new__(cls)
        obj.parameters = {
            "eps_inf": eps_inf,
            "plasma_frequency": plasma_frequency,
            "gamma_bulk": gamma_bulk,
            "thickness_nm": thickness_nm,
            "fermi_velocity": fermi_velocity,
        }

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            p = obj.parameters
            return dispersion.thin_metal_correction(
                w,
                p["eps_inf"],
                p["plasma_frequency"],
                p["gamma_bulk"],
                p["thickness_nm"],
                p["fermi_velocity"],
            )

        obj.__init__(name, "thin_metal_correction", eval_fn, **kwargs)
        return obj

    @classmethod
    def refractive_index_info(
        cls, name: str, shelf: str, book: str, page: str, **kwargs
    ) -> "Material":
        """Create a material that pulls data dynamically from the RefractiveIndex.INFO database via the refractiveindex package."""
        obj = cls.__new__(cls)
        obj.parameters = {"shelf": shelf, "book": book, "page": page}

        def eval_fn(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            p = obj.parameters
            return _query_rii(p["shelf"], p["book"], p["page"], w, name)

        obj.__init__(name, "refractive_index_info", eval_fn, **kwargs)
        return obj


def fit_material_model(
    wavelengths: ArrayLike,
    n_data: ArrayLike,
    k_data: ArrayLike,
    model_type: str,
    initial_guess: List[float],
    bounds: Tuple[Any, Any] = (-np.inf, np.inf),
) -> Dict[str, Any]:
    """
    Fit material dispersion model parameters to experimental n and k data.

    Parameters
    ----------
    wavelengths : ArrayLike
        Wavelengths in nanometers.
    n_data : ArrayLike
        Experimental real refractive index.
    k_data : ArrayLike
        Experimental extinction coefficient.
    model_type : str
        The model to fit ('cauchy', 'sellmeier', 'drude', 'lorentz', 'drude_lorentz', 'tauc_lorentz', 'forouhi_bloomer').
    initial_guess : list of float
        Initial parameter values.
    bounds : tuple
        Fitting bounds.

    Returns
    -------
    dict
        Dictionary containing fitted parameters, popt, pcov, r_squared, and mse.
    """
    from scipy.optimize import curve_fit

    w = np.asarray(wavelengths, dtype=float)
    nd = np.asarray(n_data, dtype=float)
    kd = np.asarray(k_data, dtype=float)
    target = np.concatenate([nd, kd])

    if model_type == "cauchy":

        def fit_func(w_val, A, B, C):
            n_val, _ = dispersion.cauchy(w_val, A, B, C)
            return n_val

        try:
            popt, pcov = curve_fit(fit_func, w, nd, p0=initial_guess, bounds=bounds, maxfev=10000)
        except Exception as exc:
            raise RuntimeError(
                f"Material model fitting failed for model '{model_type}': {exc}"
            ) from exc
        fitted_params = {"A": float(popt[0]), "B": float(popt[1]), "C": float(popt[2])}

    elif model_type == "sellmeier":
        n_params = len(initial_guess)
        num_osc = n_params // 2

        def fit_func(w_val, *params):
            B = list(params[:num_osc])
            C = list(params[num_osc:])
            n_val, _ = dispersion.sellmeier(w_val, B, C)
            return n_val

        try:
            popt, pcov = curve_fit(fit_func, w, nd, p0=initial_guess, bounds=bounds, maxfev=10000)
        except Exception as exc:
            raise RuntimeError(
                f"Material model fitting failed for model '{model_type}': {exc}"
            ) from exc
        fitted_params = {
            "B": [float(x) for x in popt[:num_osc]],
            "C": [float(x) for x in popt[num_osc:]],
        }

    elif model_type == "drude":

        def fit_func(w_val, eps_inf, plasma_frequency, gamma):
            n_val, k_val = dispersion.drude(w_val, eps_inf, plasma_frequency, gamma)
            return np.concatenate([n_val, k_val])

        try:
            popt, pcov = curve_fit(
                fit_func, w, target, p0=initial_guess, bounds=bounds, maxfev=10000
            )
        except Exception as exc:
            raise RuntimeError(
                f"Material model fitting failed for model '{model_type}': {exc}"
            ) from exc
        fitted_params = {
            "eps_inf": float(popt[0]),
            "plasma_frequency": float(popt[1]),
            "gamma": float(popt[2]),
        }

    elif model_type == "lorentz":

        def fit_func(w_val, *params):
            eps_inf = params[0]
            other = params[1:]
            num_osc = len(other) // 3
            A = [other[3 * i] for i in range(num_osc)]
            E0 = [other[3 * i + 1] for i in range(num_osc)]
            Gamma = [other[3 * i + 2] for i in range(num_osc)]
            n_val, k_val = dispersion.lorentz(w_val, eps_inf, A, E0, Gamma)
            return np.concatenate([n_val, k_val])

        try:
            popt, pcov = curve_fit(
                fit_func, w, target, p0=initial_guess, bounds=bounds, maxfev=10000
            )
        except Exception as exc:
            raise RuntimeError(
                f"Material model fitting failed for model '{model_type}': {exc}"
            ) from exc
        fitted_params = {
            "eps_inf": float(popt[0]),
            "A": [float(x) for x in popt[1::3]],
            "E0": [float(x) for x in popt[2::3]],
            "Gamma": [float(x) for x in popt[3::3]],
        }

    elif model_type == "drude_lorentz":

        def fit_func(w_val, *params):
            eps_inf = params[0]
            plasma_energy = params[1]
            damping_energy = params[2]
            other = params[3:]
            num_osc = len(other) // 3
            A = [other[3 * i] for i in range(num_osc)]
            E0 = [other[3 * i + 1] for i in range(num_osc)]
            Gamma = [other[3 * i + 2] for i in range(num_osc)]
            n_val, k_val = dispersion.drude_lorentz(
                w_val, eps_inf, plasma_energy, damping_energy, A, E0, Gamma
            )
            return np.concatenate([n_val, k_val])

        try:
            popt, pcov = curve_fit(
                fit_func, w, target, p0=initial_guess, bounds=bounds, maxfev=10000
            )
        except Exception as exc:
            raise RuntimeError(
                f"Material model fitting failed for model '{model_type}': {exc}"
            ) from exc
        fitted_params = {
            "eps_inf": float(popt[0]),
            "plasma_energy": float(popt[1]),
            "damping_energy": float(popt[2]),
            "A": [float(x) for x in popt[3::3]],
            "E0": [float(x) for x in popt[4::3]],
            "Gamma": [float(x) for x in popt[5::3]],
        }

    elif model_type == "tauc_lorentz":

        def fit_func(w_val, *params):
            eps_inf = params[0]
            Eg = params[1]
            other = params[2:]
            num_osc = len(other) // 3
            A = [other[3 * i] for i in range(num_osc)]
            E0 = [other[3 * i + 1] for i in range(num_osc)]
            C = [other[3 * i + 2] for i in range(num_osc)]
            n_val, k_val = dispersion.tauc_lorentz(w_val, eps_inf, Eg, A, E0, C)
            return np.concatenate([n_val, k_val])

        try:
            popt, pcov = curve_fit(
                fit_func, w, target, p0=initial_guess, bounds=bounds, maxfev=10000
            )
        except Exception as exc:
            raise RuntimeError(
                f"Material model fitting failed for model '{model_type}': {exc}"
            ) from exc
        fitted_params = {
            "eps_inf": float(popt[0]),
            "Eg": float(popt[1]),
            "A": [float(x) for x in popt[2::3]],
            "E0": [float(x) for x in popt[3::3]],
            "C": [float(x) for x in popt[4::3]],
        }

    elif model_type == "forouhi_bloomer":

        def fit_func(w_val, *params):
            n_inf = params[0]
            Eg = params[1]
            other = params[2:]
            num_osc = len(other) // 3
            A = [other[3 * i] for i in range(num_osc)]
            B = [other[3 * i + 1] for i in range(num_osc)]
            C = [other[3 * i + 2] for i in range(num_osc)]
            n_val, k_val = dispersion.forouhi_bloomer(w_val, n_inf, Eg, A, B, C)
            return np.concatenate([n_val, k_val])

        try:
            popt, pcov = curve_fit(
                fit_func, w, target, p0=initial_guess, bounds=bounds, maxfev=10000
            )
        except Exception as exc:
            raise RuntimeError(
                f"Material model fitting failed for model '{model_type}': {exc}"
            ) from exc
        fitted_params = {
            "n_inf": float(popt[0]),
            "Eg": float(popt[1]),
            "A": [float(x) for x in popt[2::3]],
            "B": [float(x) for x in popt[3::3]],
            "C": [float(x) for x in popt[4::3]],
        }
    else:
        raise ValueError(f"Unknown model_type for fitting: {model_type}")

    fit_val = fit_func(w, *popt)

    # R-squared and MSE
    if model_type in ["cauchy", "sellmeier"]:
        residuals = nd - fit_val
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((nd - np.mean(nd)) ** 2)
        mse = float(ss_res / len(nd))
    else:
        residuals = target - fit_val
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((target - np.mean(target)) ** 2)
        mse = float(ss_res / len(target))

    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

    return {
        "parameters": fitted_params,
        "popt": [float(x) for x in popt],
        "pcov": pcov.tolist() if pcov is not None else None,
        "r_squared": r_squared,
        "mse": mse,
    }


def fit_ellipsometry_material(
    wavelengths: ArrayLike,
    psi_measured: ArrayLike,
    delta_measured: ArrayLike,
    stack_template: Any,
    variable_material: Any,
    bounds: Tuple[Any, Any] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Fit material model parameters to ellipsometric Psi/Delta measurements.

    Parameters
    ----------
    wavelengths : ArrayLike
        Wavelengths in nanometers.
    psi_measured : ArrayLike
        Measured Psi spectrum (degrees).
    delta_measured : ArrayLike
        Measured Delta spectrum (degrees).
    stack_template : ThinFilmStack
        Stack template.
    variable_material : str or Material
        The Material instance or string key in CUSTOM_REGISTRY whose parameters to fit.
    bounds : tuple, optional
        Tuple of (min_bounds, max_bounds).

    Returns
    -------
    dict
        Fitted parameters, MSE, popt, etc.
    """
    from scipy.optimize import least_squares

    kwargs.setdefault("diff_step", 1e-3)

    # 1. Resolve variable_material
    if isinstance(variable_material, str):
        if variable_material in _CUSTOM_REGISTRY:
            mat = _CUSTOM_REGISTRY[variable_material]
        else:
            raise MaterialNotFoundError(
                f"Custom material '{variable_material}' not found in registry."
            )
    elif isinstance(variable_material, Material):
        mat = variable_material
    else:
        raise TypeError("variable_material must be a string or a Material instance.")

    if not hasattr(mat, "parameters"):
        raise ValueError(
            "The provided material does not support parameter fitting (parameters dict missing)."
        )

    model_type = mat.material_type
    params_dict = mat.parameters

    # Save original parameters to restore if needed
    orig_params = params_dict.copy()

    # Setup parameter mapping
    if model_type == "cauchy":
        init_guess = [params_dict["A"], params_dict["B"], params_dict["C"]]

        def apply_params(vals):
            mat.parameters["A"] = float(vals[0])
            mat.parameters["B"] = float(vals[1])
            mat.parameters["C"] = float(vals[2])
    elif model_type == "sellmeier":
        B_list = list(params_dict["B"])
        C_list = list(params_dict["C"])
        init_guess = B_list + C_list
        num_osc = len(B_list)

        def apply_params(vals):
            mat.parameters["B"] = [float(x) for x in vals[:num_osc]]
            mat.parameters["C"] = [float(x) for x in vals[num_osc:]]
    elif model_type == "drude":
        init_guess = [params_dict["eps_inf"], params_dict["plasma_frequency"], params_dict["gamma"]]

        def apply_params(vals):
            mat.parameters["eps_inf"] = float(vals[0])
            mat.parameters["plasma_frequency"] = float(vals[1])
            mat.parameters["gamma"] = float(vals[2])
    elif model_type == "lorentz":
        A_list = list(params_dict["A"])
        E0_list = list(params_dict["E0"])
        Gamma_list = list(params_dict["Gamma"])
        init_guess = [params_dict["eps_inf"]] + A_list + E0_list + Gamma_list
        num_osc = len(A_list)

        def apply_params(vals):
            mat.parameters["eps_inf"] = float(vals[0])
            mat.parameters["A"] = [float(x) for x in vals[1 : 1 + num_osc]]
            mat.parameters["E0"] = [float(x) for x in vals[1 + num_osc : 1 + 2 * num_osc]]
            mat.parameters["Gamma"] = [float(x) for x in vals[1 + 2 * num_osc :]]
    elif model_type == "drude_lorentz":
        A_list = list(params_dict["A"])
        E0_list = list(params_dict["E0"])
        Gamma_list = list(params_dict["Gamma"])
        init_guess = (
            [params_dict["eps_inf"], params_dict["plasma_energy"], params_dict["damping_energy"]]
            + A_list
            + E0_list
            + Gamma_list
        )
        num_osc = len(A_list)

        def apply_params(vals):
            mat.parameters["eps_inf"] = float(vals[0])
            mat.parameters["plasma_energy"] = float(vals[1])
            mat.parameters["damping_energy"] = float(vals[2])
            mat.parameters["A"] = [float(x) for x in vals[3 : 3 + num_osc]]
            mat.parameters["E0"] = [float(x) for x in vals[3 + num_osc : 3 + 2 * num_osc]]
            mat.parameters["Gamma"] = [float(x) for x in vals[3 + 2 * num_osc :]]
    elif model_type == "tauc_lorentz":
        A_list = list(params_dict["A"])
        E0_list = list(params_dict["E0"])
        C_list = list(params_dict["C"])
        init_guess = [params_dict["eps_inf"], params_dict["Eg"]] + A_list + E0_list + C_list
        num_osc = len(A_list)

        def apply_params(vals):
            mat.parameters["eps_inf"] = float(vals[0])
            mat.parameters["Eg"] = float(vals[1])
            mat.parameters["A"] = [float(x) for x in vals[2 : 2 + num_osc]]
            mat.parameters["E0"] = [float(x) for x in vals[2 + num_osc : 2 + 2 * num_osc]]
            mat.parameters["C"] = [float(x) for x in vals[2 + 2 * num_osc :]]
    else:
        raise ValueError(f"Fitting is not supported for material model type '{model_type}'")

    orig_wls = stack_template.wavelengths
    stack_template.wavelengths = wavelengths
    w = np.asarray(wavelengths, dtype=float)
    pm = np.asarray(psi_measured, dtype=float)
    dm = np.asarray(delta_measured, dtype=float)

    def objective(vals):
        apply_params(vals)
        stack_template._cache["valid"] = False
        try:
            psi_mod, delta_mod = stack_template.ellipsometry(degrees=True)
        except Exception:
            return np.ones(2 * len(w)) * 1e6

        delta_diff = (delta_mod - dm) % 360.0
        delta_diff = np.where(delta_diff > 180.0, delta_diff - 360.0, delta_diff)

        return np.concatenate([psi_mod - pm, delta_diff])

    try:
        if bounds is not None:
            res = least_squares(objective, init_guess, bounds=bounds, **kwargs)
        else:
            res = least_squares(objective, init_guess, **kwargs)

        apply_params(res.x)
        stack_template._cache["valid"] = False

        fit_res = objective(res.x)
        mse = float(np.mean(fit_res**2))

        return {
            "success": res.success,
            "fitted_material": mat,
            "parameters": mat.parameters,
            "popt": [float(x) for x in res.x],
            "message": res.message,
            "mse": mse,
        }
    except Exception as e:
        mat.parameters = orig_params
        stack_template._cache["valid"] = False
        raise e
    finally:
        stack_template.wavelengths = orig_wls
        stack_template._cache["valid"] = False


# Default Semiconductor Tauc-Lorentz Database Entries
Material.tauc_lorentz("a-Si", eps_inf=2.0, Eg=1.6, A=[150.0], E0=[3.7], C=[2.5])
Material.tauc_lorentz("a-SiN", eps_inf=1.9, Eg=3.0, A=[100.0], E0=[4.5], C=[3.5])
Material.tauc_lorentz("ITO", eps_inf=3.2, Eg=3.5, A=[25.0], E0=[4.1], C=[0.5])
