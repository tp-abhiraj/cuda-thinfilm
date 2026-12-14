from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from cuda_thinfilm.exceptions import (
    BackendUnavailableError,
    InvalidAngleError,
    InvalidLayerError,
    InvalidPolarizationError,
)
from cuda_thinfilm.gpu_utils import CUDA_AVAILABLE, _decaying_branch, cp, get_xp, to_numpy
from cuda_thinfilm.typing import ArrayLike


class ThinFilmStack:
    """
    High-performance GPU/CPU thin film optical stack simulator.

    Uses Transfer Matrix Method (TMM) or Scattering Matrix Method (S-matrix)
    to calculate optical properties of multilayer structures.
    """

    def __init__(
        self,
        wavelengths: ArrayLike,
        incident_medium: Any = "Air",
        substrate: Any = 1.52,
        angle_deg: float = 0.0,
        polarization: str = "unpolarized",
        backend: str = "auto",
        method: str = "tmm",
        backside_medium: Any = None,
        substrate_thickness_um: Optional[float] = None,
    ) -> None:
        """
        Initialize the ThinFilmStack.
        """
        self._wavelengths = np.asarray(wavelengths, dtype=float)
        self._incident_medium = incident_medium
        self._substrate = substrate
        self._validate_angle(angle_deg)
        self._angle_deg = float(angle_deg)

        pol_lower = polarization.lower()
        if pol_lower not in ["s", "p", "unpolarized"]:
            raise InvalidPolarizationError(f"Invalid polarization '{polarization}'.")
        self._polarization = pol_lower

        self._backend_choice = backend.lower()
        self._method = method.lower()

        self._backside_medium = backside_medium
        self._substrate_thickness_um = substrate_thickness_um

        self.layers: List[Dict[str, Any]] = []
        self.admitt = 0.0026544  # Optical admittance conversion factor

        # Internal cache for results & optical constants
        self._cache = {
            "valid": False,
            "constants_valid": False,
            "R": None,
            "T": None,
            "A": None,
            "rs": None,
            "rp": None,
            "ts": None,
            "tp": None,
        }
        self._optical_constants_cache = None

        self._temperature = None
        self._setup_backend()

    def _setup_backend(self) -> None:
        """Configure CPU/GPU array library usage."""
        if self._backend_choice == "cuda":
            if not CUDA_AVAILABLE:
                raise BackendUnavailableError(
                    "CuPy/CUDA backend is requested but not available on this system."
                )
            self._use_cuda = True
        elif self._backend_choice == "cpu":
            self._use_cuda = False
        else:  # "auto"
            self._use_cuda = CUDA_AVAILABLE

    def _invalidate_cache(self) -> None:
        """Invalidate results cache and optical constant cache."""
        self._cache["valid"] = False
        self._cache["constants_valid"] = False
        self._optical_constants_cache = None

    # ==================== Properties with Cache Invalidation ====================

    @property
    def temperature(self) -> Union[float, None]:
        return self._temperature

    @temperature.setter
    def temperature(self, val: Union[float, None]) -> None:
        self._invalidate_cache()
        if val is not None:
            self._temperature = float(val)
        else:
            self._temperature = None

    def set_temperature(self, T: Union[float, None]) -> None:
        self.temperature = T

    @property
    def wavelengths(self) -> np.ndarray:
        return self._wavelengths

    @wavelengths.setter
    def wavelengths(self, val: ArrayLike) -> None:
        self._invalidate_cache()
        self._wavelengths = np.asarray(val, dtype=float)

    @property
    def incident_medium(self) -> Any:
        return self._incident_medium

    @incident_medium.setter
    def incident_medium(self, val: Any) -> None:
        self._invalidate_cache()
        self._incident_medium = val

    @property
    def substrate(self) -> Any:
        return self._substrate

    @substrate.setter
    def substrate(self, val: Any) -> None:
        self._invalidate_cache()
        self._substrate = val

    @property
    def angle_deg(self) -> float:
        return self._angle_deg

    @angle_deg.setter
    def angle_deg(self, val: float) -> None:
        self._invalidate_cache()
        self._validate_angle(val)
        self._angle_deg = float(val)

    def _validate_angle(self, val: float) -> None:
        """Validate that the incidence angle is physically meaningful."""
        try:
            angle_value = float(val)
        except (TypeError, ValueError) as exc:
            raise InvalidAngleError("Incidence angle must be a real number.") from exc

        if not np.isfinite(angle_value) or not 0.0 <= angle_value <= 90.0:
            raise InvalidAngleError("Incidence angle must be between 0 and 90 degrees.")

    @property
    def polarization(self) -> str:
        return self._polarization

    @polarization.setter
    def polarization(self, val: str) -> None:
        val_lower = val.lower()
        if val_lower not in ["s", "p", "unpolarized"]:
            raise InvalidPolarizationError(f"Invalid polarization '{val}'.")
        self._cache["valid"] = False
        self._polarization = val_lower

    @property
    def method(self) -> str:
        return self._method

    @method.setter
    def method(self, val: str) -> None:
        val_lower = val.lower()
        if val_lower not in ["tmm", "smatrix"]:
            raise ValueError("Method must be 'tmm' or 'smatrix'")
        self._cache["valid"] = False
        self._method = val_lower

    # ==================== Core Layer Management ====================

    def add_layer(
        self,
        material: Any,
        thickness_nm: float,
        packing_density: float = 1.0,
        roughness_nm: float = 0.0,
    ) -> None:
        """Add a layer to the stack."""
        if thickness_nm < 0.0:
            raise InvalidLayerError("Thickness cannot be negative.")
        self._invalidate_cache()
        self.layers.append(
            {
                "material": material,
                "thickness_nm": float(thickness_nm),
                "packing_density": float(packing_density),
                "roughness_nm": float(roughness_nm),
                "emt_model": "Bruggeman",
                "n_void": 1.0,
            }
        )

    def add_roughness_layer(
        self,
        material: Any,
        thickness_nm: float,
        void_fraction: float = 0.5,
        model: str = "Bruggeman",
    ) -> None:
        """Add a roughness layer simulated using Effective Medium Theory."""
        if thickness_nm < 0.0:
            raise InvalidLayerError("Thickness cannot be negative.")
        self._invalidate_cache()
        self.layers.append(
            {
                "material": material,
                "thickness_nm": float(thickness_nm),
                "packing_density": 1.0 - float(void_fraction),
                "roughness_nm": 0.0,
                "emt_model": model,
                "n_void": 1.0,
            }
        )

    def set_layers(self, layers: List[Union[Dict[str, Any], Tuple[Any, float]]]) -> None:
        """Set the entire layers configuration."""
        self._invalidate_cache()
        self.layers = []
        for layer in layers:
            if isinstance(layer, tuple):
                if len(layer) != 2:
                    raise InvalidLayerError(
                        "Tuple layer spec must have 2 elements: (material, thickness_nm)"
                    )
                self.layers.append(
                    {
                        "material": layer[0],
                        "thickness_nm": float(layer[1]),
                        "packing_density": 1.0,
                        "roughness_nm": 0.0,
                        "emt_model": "Bruggeman",
                        "n_void": 1.0,
                    }
                )
            elif isinstance(layer, dict):
                if "material" not in layer or "thickness_nm" not in layer:
                    raise InvalidLayerError("Layer dict must contain 'material' and 'thickness_nm'")
                self.layers.append(
                    {
                        "material": layer["material"],
                        "thickness_nm": float(layer["thickness_nm"]),
                        "packing_density": float(layer.get("packing_density", 1.0)),
                        "roughness_nm": float(layer.get("roughness_nm", 0.0)),
                        "emt_model": layer.get("emt_model", "Bruggeman"),
                        "n_void": float(layer.get("n_void", 1.0)),
                    }
                )
            else:
                raise TypeError("Layer spec must be a dict or a tuple.")

    def clear_layers(self) -> None:
        """Clear all layers from the stack."""
        self._invalidate_cache()
        self.layers = []

    def add_graded_layer(
        self,
        material_start: Any,
        material_end: Any,
        thickness_nm: float,
        slices: int = 50,
        profile: str = "linear",
        custom_fn: Any = None,
        packing_density: float = 1.0,
        roughness_nm: float = 0.0,
        num_slices: Optional[int] = None,
        profile_type: Optional[str] = None,
    ) -> None:
        """Add a graded layer by slicing it into homogeneous sublayers."""
        from cuda_thinfilm.graded import slice_graded_layer

        n_slices = num_slices if num_slices is not None else slices
        p_type = profile_type if profile_type is not None else profile
        s_layers = slice_graded_layer(
            material_start, material_end, thickness_nm, n_slices, p_type, custom_fn
        )
        for s in s_layers:
            self.add_layer(
                material=s["material"],
                thickness_nm=s["thickness"],
                packing_density=packing_density,
                roughness_nm=roughness_nm,
            )

    def add_rugate_layer(
        self,
        n_mean: Any,
        delta_n: Any,
        thickness_nm: float,
        num_slices: Optional[int] = None,
        period: Union[float, None] = None,
        num_periods: Union[float, None] = None,
        phase: float = 0.0,
        packing_density: float = 1.0,
        roughness_nm: float = 0.0,
        period_nm: Union[float, None] = None,
        slices: Optional[int] = None,
        material_name: Optional[str] = None,
    ) -> None:
        """Add a rugate layer by slicing it into homogeneous sublayers."""
        from cuda_thinfilm.rugate import slice_rugate_layer

        n_slices = num_slices if num_slices is not None else slices
        if n_slices is None:
            n_slices = 100
        p_val = period if period is not None else period_nm
        slices_list = slice_rugate_layer(
            n_mean, delta_n, thickness_nm, n_slices, p_val, num_periods, phase
        )
        for s in slices_list:
            self.add_layer(
                material=s["material"],
                thickness_nm=s["thickness"],
                packing_density=packing_density,
                roughness_nm=roughness_nm,
            )

    # ==================== Computation Engine & Invariant Caching ====================

    def _get_expanded_stack(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Expand stack layers to automatically model interface roughness layers using Bruggeman EMT."""
        from cuda_thinfilm.emt import apply_emt
        from cuda_thinfilm.materials import _CUSTOM_REGISTRY, Material, get_nk

        # Host-side preparation: the expanded stack is assembled with NumPy and moved to
        # the device once (in _get_cached_optical_constants). Running these small per-layer
        # operations on the GPU cost a kernel launch and a device-to-host copy per layer.
        xp = np

        wls = self._wavelengths
        T = getattr(self, "_temperature", None)

        # Medium and substrate
        n_med, k_med = get_nk(self._incident_medium, wls, temperature=T)
        N_medium = n_med - 1j * k_med

        n_sub, k_sub = get_nk(self._substrate, wls, temperature=T)
        N_substrate = n_sub - 1j * k_sub

        # Process layers
        nk_memo: Dict[Any, Any] = {}
        N_layers = []
        thicknesses = []
        roughnesses = []

        for layer in self.layers:
            material = layer["material"]

            alpha = 0.0
            T_ref = 20.0
            if isinstance(material, Material):
                alpha = material.thermal_expansion
                T_ref = material.reference_temperature
            elif isinstance(material, str) and material in _CUSTOM_REGISTRY:
                mat_obj = _CUSTOM_REGISTRY[material]
                alpha = mat_obj.thermal_expansion
                T_ref = mat_obj.reference_temperature

            # Memoise dispersion look-ups within this call: a 500-layer (HL)^n
            # stack contains only two distinct materials.
            if isinstance(material, (str, int, float, complex, np.number)):
                mat_key = ("v", type(material).__name__, material)
            else:
                mat_key = ("id", id(material))
            if mat_key not in nk_memo:
                nk_memo[mat_key] = get_nk(material, wls, temperature=T)
            n_l, k_l = nk_memo[mat_key]
            P = layer.get("packing_density", 1.0)
            emt_model = layer.get("emt_model", "Lorentz-Lorenz")
            n_void = layer.get("n_void", 1.0)

            n_eff, k_eff = apply_emt(n_l, k_l, P, model=emt_model, n_void=n_void, xp=xp)
            N_layers.append(n_eff - 1j * k_eff)

            d_orig = layer["thickness_nm"]
            if T is not None and alpha != 0.0:
                dT = T - T_ref
                d_eff = d_orig * (1.0 + alpha * dT)
            else:
                d_eff = d_orig
            thicknesses.append(d_eff)

            roughnesses.append(layer.get("roughness_nm", 0.0))

        N_expanded = []
        d_expanded = []

        num_layers = len(self.layers)
        for i in range(num_layers):
            N_curr = N_layers[i]
            d_curr = thicknesses[i]
            sigma = roughnesses[i]

            N_curr_np = to_numpy(N_curr) if xp is not np else np.asarray(N_curr)

            if sigma > 0.0:
                d_bulk = d_curr - sigma
                if d_bulk > 0.0:
                    N_expanded.append(N_curr_np)
                    d_expanded.append(d_bulk)

                N_next_np = N_layers[i + 1] if i + 1 < num_layers else N_substrate

                n_rough, k_rough = apply_emt(
                    n_array=np.real(N_curr),
                    k_array=np.maximum(-np.imag(N_curr), 0.0),
                    P=0.5,
                    model=layer.get("emt_model", "Bruggeman"),
                    n_void=N_next_np,
                    xp=xp,
                )

                N_expanded.append(n_rough - 1j * k_rough)
                d_expanded.append(sigma)
            else:
                N_expanded.append(N_curr_np)
                d_expanded.append(d_curr)

        if len(N_expanded) == 0:
            N_exp_arr = np.empty((0, len(wls)), dtype=complex)
            d_exp_arr = np.empty(0, dtype=float)
        else:
            N_exp_arr = np.array(N_expanded)
            d_exp_arr = np.array(d_expanded)

        return N_medium, N_substrate, N_exp_arr, d_exp_arr

    def _get_cached_optical_constants(self, xp=None) -> Tuple[Any, Any, Any]:
        """
        Get or compute cached optical constants (N_medium, N_substrate, N_layers) on target xp.
        Reusable across thickness optimization steps without re-evaluating material dispersion models.
        """
        if xp is None:
            xp = cp if (self._use_cuda and CUDA_AVAILABLE) else np

        if self._optical_constants_cache is None or not self._cache.get("constants_valid", False):
            N_medium, N_substrate, N_exp_arr, _ = self._get_expanded_stack()
            self._optical_constants_cache = {
                "N_medium_np": np.asarray(N_medium, dtype=complex),
                "N_substrate_np": np.asarray(N_substrate, dtype=complex),
                "N_layers_np": np.asarray(N_exp_arr, dtype=complex),
            }
            if CUDA_AVAILABLE and cp is not None:
                self._optical_constants_cache["N_medium_gpu"] = cp.asarray(
                    N_medium, dtype=cp.complex128
                )
                self._optical_constants_cache["N_substrate_gpu"] = cp.asarray(
                    N_substrate, dtype=cp.complex128
                )
                self._optical_constants_cache["N_layers_gpu"] = cp.asarray(
                    N_exp_arr, dtype=cp.complex128
                )
            self._cache["constants_valid"] = True

        cache = self._optical_constants_cache
        if xp is cp and CUDA_AVAILABLE:
            if "N_layers_gpu" not in cache:
                cache["N_medium_gpu"] = cp.asarray(cache["N_medium_np"], dtype=cp.complex128)
                cache["N_substrate_gpu"] = cp.asarray(cache["N_substrate_np"], dtype=cp.complex128)
                cache["N_layers_gpu"] = cp.asarray(cache["N_layers_np"], dtype=cp.complex128)
            return cache["N_medium_gpu"], cache["N_substrate_gpu"], cache["N_layers_gpu"]
        else:
            return cache["N_medium_np"], cache["N_substrate_np"], cache["N_layers_np"]

    def calculate(
        self,
        coherence: str = "coherent",
        coherence_length_um: float = 50.0,
        substrate_thickness_um: Optional[float] = None,
        backside_medium: Any = None,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate reflectance, transmittance, and absorptance spectra.
        """
        if coherence == "incoherent":
            inco_idx = -1
            for idx, layer in enumerate(self.layers):
                if layer.get("incoherent", False) or layer.get("thickness_nm", 0.0) >= 10000.0:
                    inco_idx = idx
                    break
            if inco_idx == -1:
                raise NotImplementedError(
                    "Incoherent or partial coherence calculation requires at least one layer to be marked "
                    "with 'incoherent=True' or have a thickness >= 10,000 nm."
                )
            from cuda_thinfilm.coherence import calculate_coherence

            return calculate_coherence(self, coherence="incoherent")

        if coherence == "single_substrate_incoherent":
            if self._angle_deg != 0.0:
                raise NotImplementedError(
                    "single_substrate_incoherent currently supports normal incidence only."
                )

            sub_thick = (
                substrate_thickness_um
                if substrate_thickness_um is not None
                else getattr(self, "_substrate_thickness_um", None)
            )
            if sub_thick is None:
                raise ValueError(
                    "substrate_thickness_um must be specified for single_substrate_incoherent calculation."
                )

            back_med = (
                backside_medium
                if backside_medium is not None
                else getattr(self, "_backside_medium", None)
            )
            if back_med is None:
                back_med = "Air"

            from cuda_thinfilm.materials import get_nk

            T_env = getattr(self, "_temperature", None)
            n_sub, k_sub = get_nk(self._substrate, self._wavelengths, temperature=T_env)

            lambda_um = self._wavelengths * 1e-3
            alpha_um_inv = 4.0 * np.pi * k_sub / lambda_um
            P = np.exp(-alpha_um_inv * sub_thick)

            stack_f = ThinFilmStack(
                wavelengths=self._wavelengths,
                incident_medium=self._incident_medium,
                substrate=self._substrate,
                angle_deg=0.0,
                polarization=self._polarization,
                backend=self._backend_choice,
                method=self._method,
            )
            stack_f.layers = self.layers.copy()
            R_f_pct, T_f_pct, _ = stack_f.calculate()
            R_front = R_f_pct / 100.0
            T_front_forward = T_f_pct / 100.0

            stack_r = ThinFilmStack(
                wavelengths=self._wavelengths,
                incident_medium=self._substrate,
                substrate=self._incident_medium,
                angle_deg=0.0,
                polarization=self._polarization,
                backend=self._backend_choice,
                method=self._method,
            )
            stack_r.layers = self.layers[::-1]
            R_r_pct, T_r_pct, _ = stack_r.calculate()
            R_front_reverse = R_r_pct / 100.0
            T_front_backward = T_r_pct / 100.0

            stack_b = ThinFilmStack(
                wavelengths=self._wavelengths,
                incident_medium=self._substrate,
                substrate=back_med,
                angle_deg=0.0,
                polarization=self._polarization,
                backend=self._backend_choice,
                method=self._method,
            )
            R_b_pct, T_b_pct, _ = stack_b.calculate()
            R_back = R_b_pct / 100.0
            T_back = T_b_pct / 100.0

            denominator = 1.0 - R_front_reverse * R_back * (P**2)
            denominator = np.where(denominator == 0.0, 1e-30, denominator)

            R_total = R_front + (T_front_forward * T_front_backward * R_back * (P**2)) / denominator
            T_total = (T_front_forward * T_back * P) / denominator

            R_pct = R_total * 100.0
            T_pct = T_total * 100.0
            A_pct = np.clip(100.0 - R_pct - T_pct, 0.0, 100.0)

            return R_pct, T_pct, A_pct

        if coherence not in ("coherent", "partial"):
            raise NotImplementedError(
                f"Coherence mode '{coherence}' is not supported. "
                "Use 'coherent', 'incoherent', 'single_substrate_incoherent', or 'partial'."
            )

        if coherence == "partial":
            coherence_len = kwargs.get("coherence_length_um", coherence_length_um)
            from cuda_thinfilm.coherence import calculate_coherence

            return calculate_coherence(self, coherence="partial", coherence_length_um=coherence_len)

        if self._cache["valid"]:
            return self._cache["R"], self._cache["T"], self._cache["A"]

        N_medium, N_substrate, N_layers, thicknesses = self._get_expanded_stack()

        if self._method == "smatrix":
            from cuda_thinfilm.smatrix import calculate_smatrix

            rs, ts, rp, tp = calculate_smatrix(
                self._wavelengths,
                N_layers,
                N_medium,
                N_substrate,
                thicknesses,
                np.deg2rad(self._angle_deg),
                self._polarization,
                self._use_cuda,
                self.admitt,
            )
            xp = np
        else:
            rs, ts, rp, tp = self._calculate_tmm(N_medium, N_substrate, N_layers, thicknesses)
            xp = cp if self._use_cuda else np

        theta_0 = np.deg2rad(self._angle_deg)
        sin_start = xp.asarray(N_medium) * xp.sin(theta_0)

        sin_sub = sin_start / xp.asarray(N_substrate)
        cos_sub = xp.sqrt(1.0 - sin_sub**2)
        cos_sub = _decaying_branch(xp.asarray(N_substrate), cos_sub, xp)
        cos_med = xp.cos(theta_0)

        eta_med_s = self.admitt * xp.asarray(N_medium) * cos_med
        eta_sub_s = self.admitt * xp.asarray(N_substrate) * cos_sub

        eta_med_p = self.admitt * xp.asarray(N_medium) / cos_med
        eta_sub_p = self.admitt * xp.asarray(N_substrate) / cos_sub

        R_s = xp.abs(rs) ** 2
        T_s = xp.abs(ts) ** 2 * xp.real(eta_sub_s) / xp.real(eta_med_s)

        R_p = xp.abs(rp) ** 2
        T_p = xp.abs(tp) ** 2 * xp.real(eta_sub_p) / xp.real(eta_med_p)

        pol = self._polarization
        if pol == "s":
            R_val = R_s * 100.0
            T_val = T_s * 100.0
        elif pol == "p":
            R_val = R_p * 100.0
            T_val = T_p * 100.0
        else:
            R_val = 0.5 * (R_s + R_p) * 100.0
            T_val = 0.5 * (T_s + T_p) * 100.0

        A_val = xp.clip(100.0 - R_val - T_val, 0.0, 100.0)

        if self._use_cuda and xp is not np:
            R_val_np = cp.asnumpy(R_val)
            T_val_np = cp.asnumpy(T_val)
            A_val_np = cp.asnumpy(A_val)
            rs_np = cp.asnumpy(rs)
            rp_np = cp.asnumpy(rp)
            ts_np = cp.asnumpy(ts)
            tp_np = cp.asnumpy(tp)
        else:
            R_val_np = np.asarray(R_val)
            T_val_np = np.asarray(T_val)
            A_val_np = np.asarray(A_val)
            rs_np = np.asarray(rs)
            rp_np = np.asarray(rp)
            ts_np = np.asarray(ts)
            tp_np = np.asarray(tp)

        self._cache.update(
            {
                "valid": True,
                "R": R_val_np,
                "T": T_val_np,
                "A": A_val_np,
                "rs": rs_np,
                "rp": rp_np,
                "ts": ts_np,
                "tp": tp_np,
            }
        )

        return R_val_np, T_val_np, A_val_np

    def calculate_incoherent(
        self,
        incoherent_layer_index: Optional[int] = None,
        coherence_length_um: float = 50.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculate R, T, A using the package's incoherent intensity model."""
        if incoherent_layer_index is not None:
            if incoherent_layer_index < 0 or incoherent_layer_index >= len(self.layers):
                raise IndexError(
                    f"incoherent_layer_index {incoherent_layer_index} is out of range "
                    f"for a stack with {len(self.layers)} layers."
                )
            self.layers[incoherent_layer_index]["incoherent"] = True
            self._cache["valid"] = False
        return self.calculate(coherence="incoherent")

    def _calculate_tmm(self, N_medium, N_substrate, N_layers, thicknesses) -> Tuple:
        """
        Core Transfer Matrix Solver — uses compiled CUDA ElementwiseKernels when on GPU.
        """

        if self._use_cuda and CUDA_AVAILABLE:
            from cuda_thinfilm.gpu_utils import _CUDA_TMM_SINGLE_KERNEL

            if _CUDA_TMM_SINGLE_KERNEL is not None:
                num_wavelengths = len(self._wavelengths)
                wave_spacing = cp.asarray(self._wavelengths, dtype=cp.float64)
                N_lay = cp.asarray(N_layers, dtype=cp.complex128)
                N_med = cp.asarray(N_medium, dtype=cp.complex128)
                N_sub = cp.asarray(N_substrate, dtype=cp.complex128)
                thick = cp.asarray(thicknesses, dtype=cp.float64)
                num_layers = N_lay.shape[0]

                rs = cp.empty(num_wavelengths, dtype=cp.complex128)
                ts = cp.empty(num_wavelengths, dtype=cp.complex128)
                rp = cp.empty(num_wavelengths, dtype=cp.complex128)
                tp = cp.empty(num_wavelengths, dtype=cp.complex128)

                _CUDA_TMM_SINGLE_KERNEL(
                    N_lay,
                    thick,
                    N_med,
                    N_sub,
                    wave_spacing,
                    np.deg2rad(self._angle_deg),
                    num_layers,
                    self.admitt,
                    rs,
                    ts,
                    rp,
                    tp,
                )
                return rs, ts, rp, tp

        # CPU fallback path
        num_wavelengths = len(self._wavelengths)
        wave_spacing = np.asarray(self._wavelengths, dtype=np.float64)
        N_lay = np.asarray(N_layers, dtype=np.complex128)
        N_med = np.asarray(N_medium, dtype=np.complex128)
        N_sub = np.asarray(N_substrate, dtype=np.complex128)
        thick = np.asarray(thicknesses, dtype=np.float64)

        theta_0 = np.deg2rad(self._angle_deg)
        sin_start = np.sin(theta_0)

        m00_s = np.ones(num_wavelengths, dtype=np.complex128)
        m01_s = np.zeros(num_wavelengths, dtype=np.complex128)
        m10_s = np.zeros(num_wavelengths, dtype=np.complex128)
        m11_s = np.ones(num_wavelengths, dtype=np.complex128)

        m00_p = m00_s.copy()
        m01_p = m01_s.copy()
        m10_p = m10_s.copy()
        m11_p = m11_s.copy()

        num_layers = N_lay.shape[0]
        for layer_idx in range(num_layers):
            N = N_lay[layer_idx]
            d = thick[layer_idx]

            cos_term = np.sqrt(N * N - (N_med * sin_start) ** 2)

            eta_s = self.admitt * cos_term
            eta_p = self.admitt * (N * N) / cos_term

            delta = (2.0 * np.pi / wave_spacing) * d * cos_term
            cos_d = np.cos(delta)
            sin_d = np.sin(delta)

            a01_s = 1j * sin_d / eta_s
            a10_s = 1j * eta_s * sin_d

            new_m00_s = m00_s * cos_d + m01_s * a10_s
            new_m01_s = m00_s * a01_s + m01_s * cos_d
            new_m10_s = m10_s * cos_d + m11_s * a10_s
            new_m11_s = m10_s * a01_s + m11_s * cos_d

            m00_s, m01_s, m10_s, m11_s = new_m00_s, new_m01_s, new_m10_s, new_m11_s

            a01_p = 1j * sin_d / eta_p
            a10_p = 1j * eta_p * sin_d

            new_m00_p = m00_p * cos_d + m01_p * a10_p
            new_m01_p = m00_p * a01_p + m01_p * cos_d
            new_m10_p = m10_p * cos_d + m11_p * a10_p
            new_m11_p = m10_p * a01_p + m11_p * cos_d

            m00_p, m01_p, m10_p, m11_p = new_m00_p, new_m01_p, new_m10_p, new_m11_p

        sin_sub = N_med * sin_start / N_sub
        cos_sub = np.sqrt(1.0 - sin_sub**2)
        cos_sub = _decaying_branch(N_sub, cos_sub, np)
        cos_med = np.cos(theta_0)

        eta_sub_s = self.admitt * N_sub * cos_sub
        eta_med_s = self.admitt * N_med * cos_med

        eta_sub_p = self.admitt * N_sub / cos_sub
        eta_med_p = self.admitt * N_med / cos_med

        B_s = m00_s + m01_s * eta_sub_s
        C_s = m10_s + m11_s * eta_sub_s
        rs = (eta_med_s * B_s - C_s) / (eta_med_s * B_s + C_s)
        ts = 2.0 * eta_med_s / (eta_med_s * B_s + C_s)

        B_p = m00_p + m01_p * eta_sub_p
        C_p = m10_p + m11_p * eta_sub_p
        denom_p = eta_med_p * B_p + C_p
        rp = (eta_med_p * B_p - C_p) / denom_p
        tp = 2.0 * eta_med_p / denom_p

        return rs, ts, rp, tp

    def _calculate_tmm_batch(
        self,
        N_medium: Any,
        N_substrate: Any,
        N_layers: Any,
        thicknesses_matrix: Any,
        keep_on_gpu: bool = False,
    ) -> Tuple[Any, Any, Any, Any]:
        """
        Batched TMM solver over thickness designs on GPU/CPU.
        Returns matrices of shape (num_designs, num_wavelengths).
        """

        if self._use_cuda and CUDA_AVAILABLE:
            from cuda_thinfilm.gpu_utils import _CUDA_TMM_BATCH_THICKNESS_KERNEL

            if _CUDA_TMM_BATCH_THICKNESS_KERNEL is not None:
                num_wavelengths = len(self._wavelengths)
                wave_spacing = cp.asarray(self._wavelengths, dtype=cp.float64)
                N_lay = cp.asarray(N_layers, dtype=cp.complex128)
                N_med = cp.asarray(N_medium, dtype=cp.complex128)
                N_sub = cp.asarray(N_substrate, dtype=cp.complex128)
                thick = cp.asarray(thicknesses_matrix, dtype=cp.float64)
                num_layers = N_lay.shape[0]
                num_designs = thick.shape[0]

                rs = cp.empty((num_designs, num_wavelengths), dtype=cp.complex128)
                ts = cp.empty((num_designs, num_wavelengths), dtype=cp.complex128)
                rp = cp.empty((num_designs, num_wavelengths), dtype=cp.complex128)
                tp = cp.empty((num_designs, num_wavelengths), dtype=cp.complex128)

                _CUDA_TMM_BATCH_THICKNESS_KERNEL(
                    N_lay,
                    thick,
                    N_med,
                    N_sub,
                    wave_spacing,
                    np.deg2rad(self._angle_deg),
                    num_layers,
                    self.admitt,
                    num_wavelengths,
                    rs,
                    ts,
                    rp,
                    tp,
                )
                if not keep_on_gpu:
                    return cp.asnumpy(rs), cp.asnumpy(ts), cp.asnumpy(rp), cp.asnumpy(tp)
                return rs, ts, rp, tp

        # CPU fallback path
        num_wavelengths = len(self._wavelengths)
        wave_spacing = np.asarray(self._wavelengths, dtype=np.float64)
        N_lay = np.asarray(N_layers, dtype=np.complex128)
        N_med = np.asarray(N_medium, dtype=np.complex128)
        N_sub = np.asarray(N_substrate, dtype=np.complex128)
        thick = np.asarray(thicknesses_matrix, dtype=np.float64)

        num_designs = thick.shape[0]
        theta_0 = np.deg2rad(self._angle_deg)
        sin_start = np.sin(theta_0)

        m00_s = np.ones((num_designs, num_wavelengths), dtype=np.complex128)
        m01_s = np.zeros((num_designs, num_wavelengths), dtype=np.complex128)
        m10_s = np.zeros((num_designs, num_wavelengths), dtype=np.complex128)
        m11_s = np.ones((num_designs, num_wavelengths), dtype=np.complex128)

        m00_p = m00_s.copy()
        m01_p = m01_s.copy()
        m10_p = m10_s.copy()
        m11_p = m11_s.copy()

        num_layers = N_lay.shape[0]
        for layer_idx in range(num_layers):
            N = N_lay[layer_idx]
            d = thick[:, layer_idx][:, None]

            cos_term = np.sqrt(N * N - (N_med * sin_start) ** 2)

            eta_s = self.admitt * cos_term
            eta_p = self.admitt * (N * N) / cos_term

            delta = (2.0 * np.pi / wave_spacing) * d * cos_term
            cos_d = np.cos(delta)
            sin_d = np.sin(delta)

            a01_s = 1j * sin_d / eta_s[None, :]
            a10_s = 1j * eta_s[None, :] * sin_d

            new_m00_s = m00_s * cos_d + m01_s * a10_s
            new_m01_s = m00_s * a01_s + m01_s * cos_d
            new_m10_s = m10_s * cos_d + m11_s * a10_s
            new_m11_s = m10_s * a01_s + m11_s * cos_d

            m00_s, m01_s, m10_s, m11_s = new_m00_s, new_m01_s, new_m10_s, new_m11_s

            a01_p = 1j * sin_d / eta_p[None, :]
            a10_p = 1j * eta_p[None, :] * sin_d

            new_m00_p = m00_p * cos_d + m01_p * a10_p
            new_m01_p = m00_p * a01_p + m01_p * cos_d
            new_m10_p = m10_p * cos_d + m11_p * a10_p
            new_m11_p = m10_p * a01_p + m11_p * cos_d

            m00_p, m01_p, m10_p, m11_p = new_m00_p, new_m01_p, new_m10_p, new_m11_p

        sin_sub = N_med * sin_start / N_sub
        cos_sub = np.sqrt(1.0 - sin_sub**2)
        cos_sub = _decaying_branch(N_sub, cos_sub, np)
        cos_med = np.cos(theta_0)

        eta_sub_s = self.admitt * N_sub * cos_sub
        eta_med_s = self.admitt * N_med * cos_med

        eta_sub_p = self.admitt * N_sub / cos_sub
        eta_med_p = self.admitt * N_med / cos_med

        B_s = m00_s + m01_s * eta_sub_s[None, :]
        C_s = m10_s + m11_s * eta_sub_s[None, :]
        rs = (eta_med_s[None, :] * B_s - C_s) / (eta_med_s[None, :] * B_s + C_s)
        ts = 2.0 * eta_med_s[None, :] / (eta_med_s[None, :] * B_s + C_s)

        B_p = m00_p + m01_p * eta_sub_p[None, :]
        C_p = m10_p + m11_p * eta_sub_p[None, :]
        rp = (eta_med_p[None, :] * B_p - C_p) / (eta_med_p[None, :] * B_p + C_p)
        tp = 2.0 * eta_med_p[None, :] / (eta_med_p[None, :] * B_p + C_p)

        return rs, ts, rp, tp

    def _calculate_tmm_batch_angles(
        self,
        N_medium: Any,
        N_substrate: Any,
        N_layers: Any,
        thicknesses: Any,
        angles_deg_array: Any,
        keep_on_gpu: bool = False,
    ) -> Tuple[Any, Any, Any, Any]:
        """
        Batched TMM solver over angles (angles_deg_array) on GPU/CPU.
        Returns matrices of shape (num_angles, num_wavelengths).
        """

        if self._use_cuda and CUDA_AVAILABLE:
            from cuda_thinfilm.gpu_utils import _CUDA_TMM_BATCH_ANGLES_KERNEL

            if _CUDA_TMM_BATCH_ANGLES_KERNEL is not None:
                num_wavelengths = len(self._wavelengths)
                wave_spacing = cp.asarray(self._wavelengths, dtype=cp.float64)
                N_lay = cp.asarray(N_layers, dtype=cp.complex128)
                N_med = cp.asarray(N_medium, dtype=cp.complex128)
                N_sub = cp.asarray(N_substrate, dtype=cp.complex128)
                thick = cp.asarray(thicknesses, dtype=cp.float64)
                angles_rad = cp.radians(cp.asarray(angles_deg_array, dtype=cp.float64))
                num_layers = N_lay.shape[0]
                num_angles = len(angles_rad)

                rs = cp.empty((num_angles, num_wavelengths), dtype=cp.complex128)
                ts = cp.empty((num_angles, num_wavelengths), dtype=cp.complex128)
                rp = cp.empty((num_angles, num_wavelengths), dtype=cp.complex128)
                tp = cp.empty((num_angles, num_wavelengths), dtype=cp.complex128)

                _CUDA_TMM_BATCH_ANGLES_KERNEL(
                    N_lay,
                    thick,
                    N_med,
                    N_sub,
                    wave_spacing,
                    angles_rad,
                    num_layers,
                    self.admitt,
                    num_wavelengths,
                    rs,
                    ts,
                    rp,
                    tp,
                )
                if not keep_on_gpu:
                    return cp.asnumpy(rs), cp.asnumpy(ts), cp.asnumpy(rp), cp.asnumpy(tp)
                return rs, ts, rp, tp

        # CPU fallback path
        num_wavelengths = len(self._wavelengths)
        angles = np.asarray(angles_deg_array, dtype=np.float64)
        num_angles = len(angles)

        wave_spacing = np.asarray(self._wavelengths, dtype=np.float64)
        N_lay = np.asarray(N_layers, dtype=np.complex128)
        N_med = np.asarray(N_medium, dtype=np.complex128)
        N_sub = np.asarray(N_substrate, dtype=np.complex128)
        thick = np.asarray(thicknesses, dtype=np.float64)

        theta_rad = np.radians(angles)
        sin_start = np.sin(theta_rad)[:, None]

        m00_s = np.ones((num_angles, num_wavelengths), dtype=np.complex128)
        m01_s = np.zeros((num_angles, num_wavelengths), dtype=np.complex128)
        m10_s = np.zeros((num_angles, num_wavelengths), dtype=np.complex128)
        m11_s = np.ones((num_angles, num_wavelengths), dtype=np.complex128)

        m00_p = m00_s.copy()
        m01_p = m01_s.copy()
        m10_p = m10_s.copy()
        m11_p = m11_s.copy()

        num_layers = N_lay.shape[0]
        for layer_idx in range(num_layers):
            N = N_lay[layer_idx]
            d = thick[layer_idx]

            cos_term = np.sqrt(N[None, :] ** 2 - (N_med[None, :] * sin_start) ** 2)

            eta_s = self.admitt * cos_term
            eta_p = self.admitt * (N[None, :] ** 2) / cos_term

            delta = (2.0 * np.pi / wave_spacing[None, :]) * d * cos_term
            cos_d = np.cos(delta)
            sin_d = np.sin(delta)

            a01_s = 1j * sin_d / eta_s
            a10_s = 1j * eta_s * sin_d

            new_m00_s = m00_s * cos_d + m01_s * a10_s
            new_m01_s = m00_s * a01_s + m01_s * cos_d
            new_m10_s = m10_s * cos_d + m11_s * a10_s
            new_m11_s = m10_s * a01_s + m11_s * cos_d

            m00_s, m01_s, m10_s, m11_s = new_m00_s, new_m01_s, new_m10_s, new_m11_s

            a01_p = 1j * sin_d / eta_p
            a10_p = 1j * eta_p * sin_d

            new_m00_p = m00_p * cos_d + m01_p * a10_p
            new_m01_p = m00_p * a01_p + m01_p * cos_d
            new_m10_p = m10_p * cos_d + m11_p * a10_p
            new_m11_p = m10_p * a01_p + m11_p * cos_d

            m00_p, m01_p, m10_p, m11_p = new_m00_p, new_m01_p, new_m10_p, new_m11_p

        sin_sub = (N_med[None, :] * sin_start) / N_sub[None, :]
        cos_sub = np.sqrt(1.0 - sin_sub**2)
        cos_sub = _decaying_branch(N_sub[None, :], cos_sub, np)
        cos_med = np.cos(theta_rad)[:, None]

        eta_sub_s = self.admitt * N_sub[None, :] * cos_sub
        eta_med_s = self.admitt * N_med[None, :] * cos_med

        eta_sub_p = self.admitt * N_sub[None, :] / cos_sub
        eta_med_p = self.admitt * N_med[None, :] / cos_med

        B_s = m00_s + m01_s * eta_sub_s
        C_s = m10_s + m11_s * eta_sub_s
        rs = (eta_med_s * B_s - C_s) / (eta_med_s * B_s + C_s)
        ts = 2.0 * eta_med_s / (eta_med_s * B_s + C_s)

        B_p = m00_p + m01_p * eta_sub_p
        C_p = m10_p + m11_p * eta_sub_p
        rp = (eta_med_p * B_p - C_p) / (eta_med_p * B_p + C_p)
        tp = 2.0 * eta_med_p / (eta_med_p * B_p + C_p)

        return rs, ts, rp, tp

    def calculate_batch_thickness(
        self, thicknesses_matrix: Any, keep_on_gpu: bool = False
    ) -> Tuple[Any, Any, Any]:
        """
        Calculate R, T, A spectra for a 2D batch matrix of thickness designs in parallel.

        Parameters
        ----------
        thicknesses_matrix : array-like, shape (num_designs, num_layers)
            Layer thicknesses for each design.
        keep_on_gpu : bool
            If True, return GPU arrays (CuPy) without host transfer.
        """
        xp = cp if (self._use_cuda and CUDA_AVAILABLE) else np
        thick_matrix = xp.asarray(thicknesses_matrix, dtype=xp.float64)
        if thick_matrix.ndim != 2:
            raise ValueError("thicknesses_matrix must be 2D of shape (num_designs, num_layers).")

        N_medium, N_substrate, N_layers = self._get_cached_optical_constants(xp)

        rs, ts, rp, tp = self._calculate_tmm_batch(
            N_medium, N_substrate, N_layers, thick_matrix, keep_on_gpu=True
        )

        theta_0 = np.deg2rad(self._angle_deg)
        sin_start = xp.asarray(N_medium) * xp.sin(theta_0)
        sin_sub = sin_start / xp.asarray(N_substrate)
        cos_sub = xp.sqrt(1.0 - sin_sub**2)
        cos_sub = _decaying_branch(xp.asarray(N_substrate), cos_sub, xp)
        cos_med = xp.cos(theta_0)

        eta_med_s = self.admitt * xp.asarray(N_medium) * cos_med
        eta_sub_s = self.admitt * xp.asarray(N_substrate) * cos_sub
        eta_med_p = self.admitt * xp.asarray(N_medium) / cos_med
        eta_sub_p = self.admitt * xp.asarray(N_substrate) / cos_sub

        R_s = xp.abs(rs) ** 2
        T_s = xp.abs(ts) ** 2 * xp.real(eta_sub_s)[None, :] / xp.real(eta_med_s)[None, :]
        R_p = xp.abs(rp) ** 2
        T_p = xp.abs(tp) ** 2 * xp.real(eta_sub_p)[None, :] / xp.real(eta_med_p)[None, :]

        pol = self._polarization
        if pol == "s":
            R_val = R_s * 100.0
            T_val = T_s * 100.0
        elif pol == "p":
            R_val = R_p * 100.0
            T_val = T_p * 100.0
        else:
            R_val = 0.5 * (R_s + R_p) * 100.0
            T_val = 0.5 * (T_s + T_p) * 100.0

        A_val = xp.clip(100.0 - R_val - T_val, 0.0, 100.0)

        if self._use_cuda and not keep_on_gpu:
            return cp.asnumpy(R_val), cp.asnumpy(T_val), cp.asnumpy(A_val)
        return R_val, T_val, A_val

    def calculate_batch_angles(
        self, angles_deg_array: Any, polarization: Optional[str] = None, keep_on_gpu: bool = False
    ) -> Tuple[Any, Any, Any]:
        """
        Calculate R, T, A spectra for a 1D array of incidence angles in parallel.
        """
        xp = cp if (self._use_cuda and CUDA_AVAILABLE) else np
        angles = xp.asarray(angles_deg_array, dtype=xp.float64)

        N_medium, N_substrate, N_layers = self._get_cached_optical_constants(xp)
        thick = xp.asarray([layer["thickness_nm"] for layer in self.layers], dtype=xp.float64)

        rs, ts, rp, tp = self._calculate_tmm_batch_angles(
            N_medium, N_substrate, N_layers, thick, angles, keep_on_gpu=True
        )

        theta_rad = xp.radians(angles)
        sin_start = xp.sin(theta_rad)[:, None]
        sin_sub = (xp.asarray(N_medium)[None, :] * sin_start) / xp.asarray(N_substrate)[None, :]
        cos_sub = xp.sqrt(1.0 - sin_sub**2)
        cos_sub = _decaying_branch(xp.asarray(N_substrate)[None, :], cos_sub, xp)
        cos_med = xp.cos(theta_rad)[:, None]

        eta_med_s = self.admitt * xp.asarray(N_medium)[None, :] * cos_med
        eta_sub_s = self.admitt * xp.asarray(N_substrate)[None, :] * cos_sub
        eta_med_p = self.admitt * xp.asarray(N_medium)[None, :] / cos_med
        eta_sub_p = self.admitt * xp.asarray(N_substrate)[None, :] / cos_sub

        R_s = xp.abs(rs) ** 2
        T_s = xp.abs(ts) ** 2 * xp.real(eta_sub_s) / xp.real(eta_med_s)
        R_p = xp.abs(rp) ** 2
        T_p = xp.abs(tp) ** 2 * xp.real(eta_sub_p) / xp.real(eta_med_p)

        pol = polarization.lower() if polarization else self._polarization
        if pol == "s":
            R_val = R_s * 100.0
            T_val = T_s * 100.0
        elif pol == "p":
            R_val = R_p * 100.0
            T_val = T_p * 100.0
        else:
            R_val = 0.5 * (R_s + R_p) * 100.0
            T_val = 0.5 * (T_s + T_p) * 100.0

        A_val = xp.clip(100.0 - R_val - T_val, 0.0, 100.0)

        if self._use_cuda and not keep_on_gpu:
            return cp.asnumpy(R_val), cp.asnumpy(T_val), cp.asnumpy(A_val)
        return R_val, T_val, A_val

    def recalculate_from_thickness_array(self, thicknesses: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculates and returns a results dictionary using updated thicknesses.
        Used for fast optimization steps.
        """
        xp = cp if (self._use_cuda and CUDA_AVAILABLE) else np
        N_medium, N_substrate, N_layers = self._get_cached_optical_constants(xp)

        active_thicknesses = np.asarray(thicknesses[1:-1], dtype=float)

        if active_thicknesses.shape[0] != N_layers.shape[0]:
            N_medium, N_substrate, N_layers, _ = self._get_expanded_stack()
            active_thicknesses = np.array(
                [layer["thickness_nm"] for layer in self.layers], dtype=float
            )

        if self._method == "smatrix":
            from cuda_thinfilm.smatrix import calculate_smatrix

            rs, ts, rp, tp = calculate_smatrix(
                self._wavelengths,
                to_numpy(N_layers),
                to_numpy(N_medium),
                to_numpy(N_substrate),
                active_thicknesses,
                np.deg2rad(self._angle_deg),
                self._polarization,
                self._use_cuda,
                self.admitt,
            )
            xp_eval = np
        else:
            rs, ts, rp, tp = self._calculate_tmm(
                N_medium, N_substrate, N_layers, active_thicknesses
            )
            xp_eval = cp if self._use_cuda else np

        theta_0 = np.deg2rad(self._angle_deg)
        sin_sub = xp_eval.asarray(N_medium) * xp_eval.sin(theta_0) / xp_eval.asarray(N_substrate)
        cos_sub = xp_eval.sqrt(1.0 - sin_sub**2)
        cos_sub = _decaying_branch(xp_eval.asarray(N_substrate), cos_sub, xp_eval)
        cos_med = xp_eval.cos(theta_0)

        eta_med_s = self.admitt * xp_eval.asarray(N_medium) * cos_med
        eta_sub_s = self.admitt * xp_eval.asarray(N_substrate) * cos_sub
        eta_med_p = self.admitt * xp_eval.asarray(N_medium) / cos_med
        eta_sub_p = self.admitt * xp_eval.asarray(N_substrate) / cos_sub

        R_s = xp_eval.abs(rs) ** 2
        T_s = xp_eval.abs(ts) ** 2 * xp_eval.real(eta_sub_s) / xp_eval.real(eta_med_s)
        R_p = xp_eval.abs(rp) ** 2
        T_p = xp_eval.abs(tp) ** 2 * xp_eval.real(eta_sub_p) / xp_eval.real(eta_med_p)

        return {
            "wavelengths": self._wavelengths,
            "reflectance_s": to_numpy(R_s * 100.0),
            "reflectance_p": to_numpy(R_p * 100.0),
            "transmittance_s": to_numpy(T_s * 100.0),
            "transmittance_p": to_numpy(T_p * 100.0),
            "absorbance_s": to_numpy((1.0 - R_s - T_s) * 100.0),
            "absorbance_p": to_numpy((1.0 - R_p - T_p) * 100.0),
        }

    def batch_calculate(
        self, thicknesses_matrix: Union[np.ndarray, List[List[float]]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate reflectance, transmittance, and absorptance spectra for a batch of thickness configurations.
        """
        R, T, A = self.calculate_batch_thickness(thicknesses_matrix, keep_on_gpu=False)
        return to_numpy(R), to_numpy(T), to_numpy(A)

    # ==================== Public Spectrum Getters ====================

    def reflectance(self) -> np.ndarray:
        self.calculate()
        return self._cache["R"]

    def transmittance(self) -> np.ndarray:
        self.calculate()
        return self._cache["T"]

    def absorptance(self) -> np.ndarray:
        self.calculate()
        return self._cache["A"]

    def amplitude_coefficients(self) -> Dict[str, np.ndarray]:
        self.calculate()
        return {
            "rs": self._cache["rs"],
            "rp": self._cache["rp"],
            "ts": self._cache["ts"],
            "tp": self._cache["tp"],
        }

    # ==================== Advanced Analysis Delegators ====================

    def ellipsometry(self, degrees: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        self.calculate()
        from cuda_thinfilm.ellipsometry import calculate_ellipsometry

        return calculate_ellipsometry(self._cache["rs"], self._cache["rp"], degrees=degrees)

    def reflection_phase(
        self, polarization: str = "s", unwrap: bool = True, degrees: bool = False
    ) -> np.ndarray:
        self.calculate()
        from cuda_thinfilm.phase import calculate_phase

        pol = polarization.lower()
        coeff = self._cache["rs"] if pol == "s" else self._cache["rp"]
        return calculate_phase(coeff, unwrap=unwrap, degrees=degrees, use_cuda=self._use_cuda)

    def transmission_phase(
        self, polarization: str = "s", unwrap: bool = True, degrees: bool = False
    ) -> np.ndarray:
        self.calculate()
        from cuda_thinfilm.phase import calculate_phase

        pol = polarization.lower()
        coeff = self._cache["ts"] if pol == "s" else self._cache["tp"]
        if pol == "p":
            from cuda_thinfilm.materials import get_nk

            n_med, k_med = get_nk(self._incident_medium, self._wavelengths)
            N_med = n_med - 1j * k_med
            n_sub, k_sub = get_nk(self._substrate, self._wavelengths)
            N_sub = n_sub - 1j * k_sub
            coeff = coeff * (N_med / N_sub)
        return calculate_phase(coeff, unwrap=unwrap, degrees=degrees, use_cuda=self._use_cuda)

    def group_delay(self, polarization: str = "s") -> np.ndarray:
        self.calculate()
        from cuda_thinfilm.phase import calculate_group_delay

        pol = polarization.lower()
        coeff = self._cache["rs"] if pol == "s" else self._cache["rp"]
        return calculate_group_delay(self._wavelengths, coeff, use_cuda=self._use_cuda)

    def gdd(self, polarization: str = "s") -> np.ndarray:
        self.calculate()
        from cuda_thinfilm.phase import calculate_gdd

        pol = polarization.lower()
        coeff = self._cache["rs"] if pol == "s" else self._cache["rp"]
        return calculate_gdd(self._wavelengths, coeff, use_cuda=self._use_cuda)

    def field_distribution(
        self, wavelength_nm: float, polarization: str = "s", points_per_layer: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        from cuda_thinfilm.field import calculate_field_distribution

        return calculate_field_distribution(
            wavelength_nm,
            self.layers,
            self._incident_medium,
            self._substrate,
            self._angle_deg,
            polarization,
            points_per_layer,
            self.admitt,
            use_cuda=self._use_cuda,
        )

    def layer_absorption(self, wavelength_nm: float) -> Dict[str, list]:
        """Calculate fractional absorption in each layer (in %)."""
        from cuda_thinfilm.absorption import calculate_layer_absorption

        frac_abs = calculate_layer_absorption(
            wavelength_nm,
            self.layers,
            self._incident_medium,
            self._substrate,
            self._angle_deg,
            self._polarization,
            self.admitt,
            use_cuda=self._use_cuda,
        )
        layer_names = []
        for layer in self.layers:
            mat = layer["material"]
            if hasattr(mat, "name"):
                layer_names.append(mat.name)
            else:
                layer_names.append(str(mat))
        return {"layers": layer_names, "absorption": [float(val * 100.0) for val in frac_abs]}

    def admittance_locus(self, wavelength_nm: float) -> List[complex]:
        from cuda_thinfilm.admittance import calculate_admittance_locus

        return calculate_admittance_locus(
            wavelength_nm,
            self.layers,
            self._incident_medium,
            self._substrate,
            self._angle_deg,
            self._polarization,
            self.admitt,
        )

    def optimize(self, **kwargs) -> Dict[str, Any]:
        from cuda_thinfilm.optimize import optimize_stack

        return optimize_stack(self, **kwargs)

    def sensitivity(
        self, layer_index: int, quantity: str = "R", step_nm: float = 0.1
    ) -> np.ndarray:
        from cuda_thinfilm.sensitivity import calculate_sensitivity

        return calculate_sensitivity(self, layer_index, quantity=quantity, step_nm=step_nm)

    def tolerance_analysis(
        self, thickness_sigma_nm: float = 0.5, samples: int = 100, quantity: str = "R"
    ) -> Dict[str, Any]:
        from cuda_thinfilm.tolerance import run_monte_carlo_tolerance

        res = run_monte_carlo_tolerance(
            self,
            thickness_std_nm=thickness_sigma_nm,
            index_std=0.0,
            samples=samples,
            quantity=quantity,
        )
        res["worst_case_error"] = float(np.max(res["worst_case_deviation"]))
        res["sensitive_layer_ranking"] = res["layer_sensitivity_ranking"]
        return res

    def reflectance_color(self) -> Dict[str, Any]:
        from cuda_thinfilm.color import (
            spectrum_to_hex,
            spectrum_to_srgb,
            spectrum_to_xyz,
            xyz_to_lab,
        )

        R = self.reflectance() / 100.0
        xyz = spectrum_to_xyz(self._wavelengths, R, use_cuda=self._use_cuda)
        srgb = spectrum_to_srgb(self._wavelengths, R, use_cuda=self._use_cuda)
        hex_str = spectrum_to_hex(self._wavelengths, R, use_cuda=self._use_cuda)
        lab = xyz_to_lab(xyz, use_cuda=self._use_cuda)
        return {"XYZ": xyz, "sRGB": srgb, "hex": hex_str, "Lab": lab}

    def jones_matrix(self, mode: str = "reflection") -> np.ndarray:
        """Calculate the Jones matrix for reflection or transmission."""
        self.calculate()
        from cuda_thinfilm.polarization import jones_matrix

        coeffs = self.amplitude_coefficients()
        if mode.lower() == "reflection":
            return jones_matrix(coeffs["rp"], coeffs["rs"])
        elif mode.lower() == "transmission":
            return jones_matrix(coeffs["tp"], coeffs["ts"])
        else:
            raise ValueError("mode must be 'reflection' or 'transmission'")

    def mueller_matrix(self, mode: str = "reflection") -> np.ndarray:
        """Calculate the Mueller matrix for reflection or transmission."""
        self.calculate()
        from cuda_thinfilm.polarization import mueller_matrix

        coeffs = self.amplitude_coefficients()
        if mode.lower() == "reflection":
            return mueller_matrix(coeffs["rp"], coeffs["rs"])
        elif mode.lower() == "transmission":
            return mueller_matrix(coeffs["tp"], coeffs["ts"])
        else:
            raise ValueError("mode must be 'reflection' or 'transmission'")

    def scan_angle_wavelength(
        self, wavelengths: np.ndarray, angles_deg: np.ndarray, polarization: str = "unpolarized"
    ) -> Dict[str, np.ndarray]:
        """Scan reflectance, transmittance, and absorptance over a grid of wavelengths and angles."""
        from cuda_thinfilm.angle import scan_angle_wavelength

        return scan_angle_wavelength(self, wavelengths, angles_deg, polarization=polarization)

    def average_na_cone(
        self,
        wavelengths: np.ndarray,
        na: float,
        num_angles: int = 21,
        weighting: str = "pupil",
        polarization: str = "unpolarized",
    ) -> Dict[str, np.ndarray]:
        """Calculate NA cone averaged reflectance, transmittance, and absorptance."""
        from cuda_thinfilm.angle import average_na_cone

        return average_na_cone(
            self,
            wavelengths,
            na,
            num_angles=num_angles,
            weighting=weighting,
            polarization=polarization,
        )

    def analyze_stress(
        self,
        substrate_properties: Dict[str, float],
        deposition_temperature: float = 20.0,
        measurement_temperature: float = 20.0,
    ) -> Dict[str, Any]:
        """Analyze mechanical stress, thermal stress, and substrate curvature."""
        from cuda_thinfilm.stress import analyze_stack_stress

        return analyze_stack_stress(
            self.layers,
            substrate_properties,
            deposition_temperature=deposition_temperature,
            measurement_temperature=measurement_temperature,
        )

    def needle_optimization(
        self,
        merit_function: Any,
        candidate_materials: List[Any],
        max_iterations: int = 5,
        needle_thickness_nm: float = 1.0,
        threshold: float = 1e-4,
        local_method: str = "L-BFGS-B",
    ) -> Dict[str, Any]:
        """Perform Essential Macleod-style needle insertion optimization."""
        from cuda_thinfilm.needle import needle_optimization

        return needle_optimization(
            self,
            merit_function,
            candidate_materials,
            max_iterations=max_iterations,
            needle_thickness_nm=needle_thickness_nm,
            threshold=threshold,
            local_method=local_method,
        )

    def simulate_growth_curve(
        self,
        monitoring_wavelength: float,
        polarization: str = "unpolarized",
        angle_deg: float = 0.0,
        step_nm: float = 1.0,
    ) -> Dict[str, Any]:
        """Simulate single-wavelength growth monitoring curve."""
        from cuda_thinfilm.monitoring import simulate_growth_curve

        return simulate_growth_curve(
            self,
            monitoring_wavelength,
            polarization=polarization,
            angle_deg=angle_deg,
            step_nm=step_nm,
        )

    def simulate_broadband_growth(
        self,
        monitoring_wavelengths: ArrayLike,
        polarization: str = "unpolarized",
        angle_deg: float = 0.0,
        step_nm: float = 1.0,
    ) -> Dict[str, Any]:
        """Simulate broadband growth monitoring."""
        from cuda_thinfilm.monitoring import simulate_broadband_growth

        return simulate_broadband_growth(
            self,
            monitoring_wavelengths,
            polarization=polarization,
            angle_deg=angle_deg,
            step_nm=step_nm,
        )

    def export_csv_spectrum(
        self,
        filename: str,
        wavelengths: np.ndarray,
        reflectance: np.ndarray,
        transmittance: np.ndarray,
        absorptance: np.ndarray,
    ) -> None:
        """Export calculated spectra to CSV."""
        from cuda_thinfilm.export import export_csv_spectrum

        export_csv_spectrum(filename, wavelengths, reflectance, transmittance, absorptance)

    def export_json_design(self, filename: str) -> None:
        """Export stack configuration to JSON."""
        from cuda_thinfilm.export import export_json_design

        export_json_design(filename, self)

    def export_zemax_coating(self, filename: str, coating_name: str = "CUSTOM_COATING") -> None:
        """Export stack design as Zemax coating entry."""
        from cuda_thinfilm.export import export_zemax_coating

        export_zemax_coating(filename, self, coating_name)

    def export_codev_coating(self, filename: str, coating_name: str = "CUSTOM_COATING") -> None:
        """Export stack design as Code V coating entry."""
        from cuda_thinfilm.export import export_codev_coating

        export_codev_coating(filename, self, coating_name)

    def backend_info(self) -> Dict[str, Any]:
        return {
            "backend": self._backend_choice,
            "cuda_available": CUDA_AVAILABLE,
            "array_module": "cupy" if self._use_cuda else "numpy",
            "precision": "complex64",
        }

    def use_cpu(self) -> None:
        self._invalidate_cache()
        self._backend_choice = "cpu"
        self._setup_backend()

    def use_cuda(self) -> None:
        self._invalidate_cache()
        self._backend_choice = "cuda"
        self._setup_backend()

    def add_anisotropic_layer(
        self,
        material: Any,
        thickness_nm: float,
        orientation: tuple = (0, 0, 0),
        n_e: Optional[float] = None,
    ) -> None:
        """Add an anisotropic layer to the stack."""
        if thickness_nm < 0.0:
            raise InvalidLayerError("Thickness cannot be negative.")
        self._invalidate_cache()
        self.layers.append(
            {
                "material": material,
                "thickness_nm": float(thickness_nm),
                "anisotropy": True,
                "orientation": orientation,
                "n_e": n_e,
            }
        )

    def add_magneto_optic_layer(
        self, material: Any, gyration: Any, thickness_nm: float, orientation: tuple = (0, 0, 0)
    ) -> None:
        """Add a magneto-optic layer to the stack."""
        if thickness_nm < 0.0:
            raise InvalidLayerError("Thickness cannot be negative.")
        self._invalidate_cache()
        self.layers.append(
            {
                "material": material,
                "thickness_nm": float(thickness_nm),
                "magneto_optic": True,
                "gyration": gyration,
                "orientation": orientation,
            }
        )

    def add_graded_packing_layer(
        self,
        material: Any,
        thickness_nm: float,
        packing_start: float,
        packing_end: float,
        profile: Union[str, Any] = "linear",
        slices: int = 50,
    ) -> None:
        """Add a graded packing density layer by slicing it into sublayers."""
        from cuda_thinfilm.graded import slice_graded_packing_layer

        sublayers = slice_graded_packing_layer(
            material, thickness_nm, packing_start, packing_end, profile, slices
        )
        for s in sublayers:
            self.add_layer(
                material=s["material"],
                thickness_nm=s["thickness"],
                packing_density=s["packing_density"],
            )

    def add_chirped_bragg_mirror(
        self,
        high_index_material: Any,
        low_index_material: Any,
        center_wavelength_start_nm: float,
        center_wavelength_end_nm: float,
        periods: int,
    ) -> None:
        """Add a chirped Bragg mirror with quarter-wave layers centered at linearly varying wavelengths."""
        from cuda_thinfilm.materials import get_nk

        if periods <= 0:
            raise ValueError("Periods must be greater than 0.")

        for j in range(periods):
            if periods > 1:
                wl = center_wavelength_start_nm + (j / (periods - 1)) * (
                    center_wavelength_end_nm - center_wavelength_start_nm
                )
            else:
                wl = center_wavelength_start_nm

            n_H = float(get_nk(high_index_material, [wl])[0][0])
            n_L = float(get_nk(low_index_material, [wl])[0][0])

            d_H = wl / (4.0 * n_H)
            d_L = wl / (4.0 * n_L)

            self.add_layer(high_index_material, d_H)
            self.add_layer(low_index_material, d_L)

    def add_microcavity(
        self,
        mirror_high: Any,
        mirror_low: Any,
        mirror_periods_or_cavity: Any = None,
        cavity_material_or_wavelength: Any = None,
        last_arg: Any = None,
        **kwargs,
    ) -> None:
        """Add a symmetric DBR microcavity stack (DBR1 | Cavity | DBR2)."""
        mirror_periods = kwargs.get("mirror_periods", None)
        cavity_material = kwargs.get("cavity_material", None)
        cavity_wavelength = kwargs.get(
            "cavity_wavelength_nm", kwargs.get("cavity_wavelength", None)
        )

        if mirror_periods is None:
            if last_arg is None:
                raise TypeError(
                    "add_microcavity() requires 5 arguments: "
                    "mirror_high, mirror_low, mirror_periods, cavity_material, cavity_wavelength_nm"
                )
            if isinstance(mirror_periods_or_cavity, int):
                mirror_periods = mirror_periods_or_cavity
                cavity_material = cavity_material_or_wavelength
                cavity_wavelength = float(last_arg)
            else:
                cavity_material = mirror_periods_or_cavity
                cavity_wavelength = float(cavity_material_or_wavelength)
                mirror_periods = int(last_arg)
        else:
            if cavity_material is None:
                cavity_material = mirror_periods_or_cavity
            if cavity_wavelength is None:
                cavity_wavelength = float(cavity_material_or_wavelength)
            mirror_periods = int(mirror_periods)

        self._add_microcavity_impl(
            mirror_high, mirror_low, cavity_material, float(cavity_wavelength), mirror_periods
        )

    def _add_microcavity_impl(
        self,
        mirror_high: Any,
        mirror_low: Any,
        cavity_material: Any,
        cavity_wavelength_nm: float,
        mirror_periods: int,
    ) -> None:
        """Add a symmetric DBR microcavity stack (DBR1 | Cavity | DBR2)."""
        from cuda_thinfilm.materials import get_nk

        wl = float(cavity_wavelength_nm)
        n_H = float(get_nk(mirror_high, [wl])[0][0])
        n_L = float(get_nk(mirror_low, [wl])[0][0])
        n_C = float(get_nk(cavity_material, [wl])[0][0])

        d_H = wl / (4.0 * n_H)
        d_L = wl / (4.0 * n_L)
        d_C = wl / (2.0 * n_C)

        for _ in range(mirror_periods):
            self.add_layer(mirror_high, d_H)
            self.add_layer(mirror_low, d_L)

        self.add_layer(cavity_material, d_C)

        for _ in range(mirror_periods):
            self.add_layer(mirror_low, d_L)
            self.add_layer(mirror_high, d_H)

    def ellipsometry_rho(self) -> np.ndarray:
        """Calculate the complex ratio rho = rp / rs."""
        self.calculate()
        from cuda_thinfilm.ellipsometry import calculate_rho

        return calculate_rho(self._cache["rs"], self._cache["rp"])

    def _prepare_fitting_variables(self, variables: List[str]) -> Tuple[List[callable], np.ndarray]:
        from cuda_thinfilm.materials import _CUSTOM_REGISTRY

        parameter_setters = []
        initial_guess = []

        for var in variables:
            if var.startswith("thickness_"):
                idx = int(var.split("_")[1])

                def make_setter(i):
                    return lambda s, val: s.layers[i].__setitem__("thickness_nm", float(val))

                parameter_setters.append(make_setter(idx))
                initial_guess.append(self.layers[idx]["thickness_nm"])

            elif var.startswith("material_"):
                found_mat = None
                mat_name = None
                param_name = None

                for m_name in _CUSTOM_REGISTRY.keys():
                    prefix = f"material_{m_name}_"
                    if var.startswith(prefix):
                        found_mat = _CUSTOM_REGISTRY[m_name]
                        mat_name = m_name
                        param_name = var[len(prefix) :]
                        break

                if found_mat is None:
                    raise ValueError(
                        f"Could not find custom material for variable '{var}' in registry."
                    )

                if not hasattr(found_mat, "parameters"):
                    raise ValueError(f"Material '{mat_name}' does not support parameter fitting.")

                if param_name in found_mat.parameters:
                    initial_val = found_mat.parameters[param_name]

                    def make_scalar_setter(mat=found_mat, p=param_name):
                        return lambda s, val: mat.parameters.__setitem__(p, float(val))

                    parameter_setters.append(make_scalar_setter())
                    initial_guess.append(initial_val)
                elif "_" in param_name:
                    base_p, idx_str = param_name.rsplit("_", 1)
                    if base_p in found_mat.parameters and idx_str.isdigit():
                        idx = int(idx_str)
                        initial_val = found_mat.parameters[base_p][idx]

                        def make_list_setter(mat=found_mat, p=base_p, i=idx):
                            def setter_fn(s, val):
                                mat.parameters[p][i] = float(val)

                            return setter_fn

                        parameter_setters.append(make_list_setter())
                        initial_guess.append(initial_val)
                    else:
                        raise ValueError(
                            f"Unknown parameter '{param_name}' for material '{mat_name}'."
                        )
                else:
                    raise ValueError(f"Unknown parameter '{param_name}' for material '{mat_name}'.")

            elif var.startswith("layer_") and not var.startswith("layer_count"):
                parts = var.split("_")
                layer_idx = int(parts[1])
                param_name = "_".join(parts[2:])

                mat = self.layers[layer_idx]["material"]
                if not hasattr(mat, "parameters"):
                    raise ValueError(
                        f"Material in layer {layer_idx} does not support parameter fitting."
                    )

                if param_name in mat.parameters:
                    initial_val = mat.parameters[param_name]

                    def make_layer_scalar_setter(m=mat, p=param_name):
                        return lambda s, val: m.parameters.__setitem__(p, float(val))

                    parameter_setters.append(make_layer_scalar_setter())
                    initial_guess.append(initial_val)
                elif "_" in param_name:
                    base_p, idx_str = param_name.rsplit("_", 1)
                    if base_p in mat.parameters and idx_str.isdigit():
                        idx = int(idx_str)
                        initial_val = mat.parameters[base_p][idx]

                        def make_layer_list_setter(m=mat, p=base_p, i=idx):
                            def setter_fn(s, val):
                                m.parameters[p][i] = float(val)

                            return setter_fn

                        parameter_setters.append(make_layer_list_setter())
                        initial_guess.append(initial_val)
                    else:
                        raise ValueError(
                            f"Unknown parameter '{param_name}' for layer {layer_idx} material."
                        )
                else:
                    raise ValueError(
                        f"Unknown parameter '{param_name}' for layer {layer_idx} material."
                    )
            else:
                raise NotImplementedError(
                    f"Fitting variable '{var}' is not supported via class method."
                )

        return parameter_setters, np.array(initial_guess)

    def fit_ellipsometry(
        self,
        wavelengths: np.ndarray,
        psi_measured: np.ndarray,
        delta_measured: np.ndarray,
        variables: List[str],
        bounds: Any = None,
        method: str = "least_squares",
    ) -> Any:
        """Fit ellipsometry measurements to find layer or material parameters."""
        from cuda_thinfilm.ellipsometry import fit_ellipsometry

        parameter_setters, initial_guess = self._prepare_fitting_variables(variables)

        if bounds is not None:
            min_b = [b[0] for b in bounds]
            max_b = [b[1] for b in bounds]
            bounds_tup = (np.array(min_b), np.array(max_b))
        else:
            bounds_tup = None

        solver_method = "trf" if method == "least_squares" else method

        return fit_ellipsometry(
            stack=self,
            wavelengths=wavelengths,
            psi_measured=psi_measured,
            delta_measured=delta_measured,
            parameter_setters=parameter_setters,
            initial_guess=initial_guess,
            bounds=bounds_tup,
            method=solver_method,
        )

    def fit_multi_angle_ellipsometry(
        self,
        angles: List[float],
        wavelengths: np.ndarray,
        psi_measured: np.ndarray,
        delta_measured: np.ndarray,
        variables: List[str],
        bounds: Any = None,
    ) -> Any:
        """Fit multi-angle ellipsometry measurements."""
        from cuda_thinfilm.ellipsometry import fit_multi_angle_ellipsometry

        parameter_setters, initial_guess = self._prepare_fitting_variables(variables)

        if bounds is not None:
            min_b = [b[0] for b in bounds]
            max_b = [b[1] for b in bounds]
            bounds_tup = (np.array(min_b), np.array(max_b))
        else:
            bounds_tup = None

        return fit_multi_angle_ellipsometry(
            stack=self,
            wavelengths=wavelengths,
            angles_deg=np.array(angles),
            psi_measured=psi_measured,
            delta_measured=delta_measured,
            parameter_setters=parameter_setters,
            initial_guess=initial_guess,
            bounds=bounds_tup,
        )

    def tod(self, polarization: str = "s") -> np.ndarray:
        """Calculate the Third-Order Dispersion (TOD) in fs³."""
        self.calculate()
        from cuda_thinfilm.phase import calculate_tod

        pol = polarization.lower()
        coeff = self._cache["rs"] if pol == "s" else self._cache["rp"]
        return calculate_tod(self._wavelengths, coeff, use_cuda=self._use_cuda)

    def absorption_profile(
        self, wavelength_nm: float, polarization: str = "s", points_per_layer: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate spatial absorption profile p(z)."""
        from cuda_thinfilm.absorption import calculate_spatial_absorption_profile

        pol = polarization if polarization else self._polarization
        return calculate_spatial_absorption_profile(
            wavelength_nm,
            self.layers,
            self._incident_medium,
            self._substrate,
            self._angle_deg,
            pol,
            points_per_layer,
            use_cuda=self._use_cuda,
        )

    def absorbed_power_density(
        self, wavelength_nm: float, input_power_density: float = 1e6, polarization: str = "s"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate spatial absorbed power density in W/cm³."""
        from cuda_thinfilm.absorption import calculate_spatial_absorption_profile

        pol = polarization if polarization else self._polarization
        z, abs_density_nm = calculate_spatial_absorption_profile(
            wavelength_nm,
            self.layers,
            self._incident_medium,
            self._substrate,
            self._angle_deg,
            pol,
            points_per_layer=100,
            use_cuda=self._use_cuda,
        )
        power_w_cm3 = input_power_density * abs_density_nm * 1e7
        return z, power_w_cm3

    def laser_damage_analysis(
        self, wavelength_nm: float, input_power_density: float = 1e6, polarization: str = "s"
    ) -> Dict[str, Any]:
        """Analyze laser damage indicator metrics."""
        from cuda_thinfilm.absorption import laser_damage_diagnostic

        pol = polarization if polarization else self._polarization
        mw_cm2 = input_power_density / 1e6
        diag = laser_damage_diagnostic(
            wavelength_nm,
            self.layers,
            self._incident_medium,
            self._substrate,
            self._angle_deg,
            mw_cm2,
            pol,
        )
        layer_resolved = diag["layer_resolved_absorbed_power_w_cm2"]
        if len(layer_resolved) > 0:
            highest_risk_idx = int(np.argmax(layer_resolved))
            highest_risk_layer = self.layers[highest_risk_idx]["material"]
            if hasattr(highest_risk_layer, "name"):
                highest_risk_layer = highest_risk_layer.name
            else:
                highest_risk_layer = str(highest_risk_layer)
        else:
            highest_risk_idx = -1
            highest_risk_layer = "None"

        peak_pef = diag["peak_field_enhancement_factor"]
        peak_abs = diag["peak_absorbed_power_density_w_cm3"]
        normalized_damage_indicator = (
            (peak_pef * peak_abs) / input_power_density if input_power_density > 0 else 0.0
        )

        return {
            "peak_field_enhancement": peak_pef,
            "absorbed_power_per_layer": layer_resolved,
            "highest_risk_layer": highest_risk_layer,
            "highest_risk_layer_index": highest_risk_idx,
            "normalized_damage_indicator": normalized_damage_indicator,
            "note": "This is an engineering indicator, not a certified LIDT prediction.",
        }

    def polarization_properties(self, mode: str = "reflection") -> Dict[str, Any]:
        """Calculate polarization properties: diattenuation, retardance, PDL, DOP, depolarization."""
        self.calculate()
        from cuda_thinfilm.polarization import calculate_polarization_properties

        coeffs = self.amplitude_coefficients()
        if mode.lower() == "reflection":
            return calculate_polarization_properties(coeffs["rp"], coeffs["rs"])
        elif mode.lower() == "transmission":
            return calculate_polarization_properties(coeffs["tp"], coeffs["ts"])
        else:
            raise ValueError("mode must be 'reflection' or 'transmission'")

    def find_modes(
        self,
        wavelength_nm: float,
        beta_range: Tuple[float, float] = (1.0, 2.0),
        polarization: str = "p",
    ) -> List[dict]:
        """Find modes (surface plasmons, guided modes) of the stack."""
        from cuda_thinfilm.modes import find_modes

        return find_modes(self, wavelength_nm, beta_range, polarization)

    def cavity_analysis(
        self, wavelength_range: Tuple[float, float] = (500.0, 900.0), samples: int = 1000
    ) -> Dict[str, Any]:
        """Perform microcavity spectral resonance analysis."""
        from cuda_thinfilm.cavity import cavity_analysis

        return cavity_analysis(self, wavelength_range, samples)

    def find_resonances(
        self,
        wavelength_range: Tuple[float, float] = (400.0, 1000.0),
        samples: int = 2000,
        peak_threshold_pct: float = 10.0,
    ) -> List[dict]:
        """Automatically detect transmission peaks, compute free spectral range (FSR), finesse, and Q-factor."""
        from cuda_thinfilm.cavity import find_resonances

        return find_resonances(self, wavelength_range, samples, peak_threshold_pct)

    def photocurrent(
        self,
        spectrum_path: Optional[str] = None,
        active_layer_index: int = 0,
        iqe: float = 1.0,
        solar_spectrum: str = "AM1.5G",
        solar_data_path: Optional[str] = None,
    ) -> float:
        """Calculate short-circuit photocurrent density (Jsc) in mA/cm²."""
        from cuda_thinfilm.solar import photocurrent

        path = solar_data_path if solar_data_path is not None else spectrum_path
        return photocurrent(self, path, active_layer_index, iqe)

    def band_structure(
        self,
        unit_cell: List[Tuple[Any, float]],
        periods: int = 20,
        wavelength_range: Tuple[float, float] = (400.0, 1200.0),
        samples: int = 500,
    ) -> Dict[str, Any]:
        """Calculate 1D photonic crystal band structure from a unit cell specification."""
        from cuda_thinfilm.photonic_crystal import calculate_band_structure

        return calculate_band_structure(self, unit_cell, periods, wavelength_range, samples)

    def angle_scan(self, angles: np.ndarray, polarization: str = "s") -> Dict[str, np.ndarray]:
        """Scan R, T, A, psi, delta over angles."""
        from cuda_thinfilm.angle import scan_angle_wavelength

        res = scan_angle_wavelength(self, self._wavelengths, angles, polarization=polarization)
        return {
            "R": res["R"],
            "T": res["T"],
            "A": res["A"],
            "psi": res["psi"],
            "delta": res["delta"],
        }

    def reflection_map(
        self,
        angles: np.ndarray,
        wavelengths: Optional[np.ndarray] = None,
        polarization: str = "unpolarized",
    ) -> np.ndarray:
        """Calculate and return a 2D array of reflectance (R) over a grid of angles x wavelengths."""
        from cuda_thinfilm.angle import scan_angle_wavelength

        wls = self._wavelengths if wavelengths is None else np.asarray(wavelengths, dtype=float)
        res = scan_angle_wavelength(self, wls, angles, polarization=polarization)
        return res["R"]

    def cone_average(
        self,
        center_angle: float = 0.0,
        numerical_aperture: float = 0.25,
        polarization: str = "unpolarized",
        samples: int = 51,
        weighting: str = "solid_angle",
    ) -> Dict[str, np.ndarray]:
        """Calculate cone-averaged reflectance, transmittance, and absorptance spectra."""
        from cuda_thinfilm.angle import cone_average

        return cone_average(
            self, center_angle, numerical_aperture, polarization, samples, weighting
        )

    def gaussian_beam_average(
        self,
        center_angle: float = 0.0,
        divergence_deg: float = 2.0,
        polarization: str = "unpolarized",
        samples: int = 51,
    ) -> Dict[str, np.ndarray]:
        """Calculate Gaussian beam angularly-averaged reflectance, transmittance, and absorptance spectra."""
        from cuda_thinfilm.angle import gaussian_beam_average

        return gaussian_beam_average(self, center_angle, divergence_deg, polarization, samples)

    def angle_dependent_color(
        self, angles: List[float], illuminant: str = "D65"
    ) -> Dict[float, Dict[str, Any]]:
        """Calculate color coordinates for a list of incidence angles."""
        from cuda_thinfilm.color import (
            spectrum_to_hex,
            spectrum_to_srgb,
            spectrum_to_xyz,
            xyz_to_lab,
        )

        orig_angle = self.angle_deg
        results = {}
        try:
            for angle in angles:
                self.angle_deg = angle
                R = self.reflectance() / 100.0
                xyz = spectrum_to_xyz(self._wavelengths, R, illuminant=illuminant)
                srgb = spectrum_to_srgb(self._wavelengths, R)
                hex_str = spectrum_to_hex(self._wavelengths, R)
                lab = xyz_to_lab(xyz)
                results[float(angle)] = {"XYZ": xyz, "sRGB": srgb, "hex": hex_str, "Lab": lab}
        finally:
            self.angle_deg = orig_angle

        return results

    def color_difference(self, target_lab: Any) -> float:
        """Calculate color difference Delta E between the stack's reflection color and a target Lab color."""
        from cuda_thinfilm.color import delta_e_lab

        current_lab = self.reflectance_color()["Lab"]
        return delta_e_lab(current_lab, np.asarray(target_lab))

    def emissivity(
        self,
        temperature_K: float = 300.0,
        wavelength_range: Tuple[float, float] = (2500.0, 25000.0),
        angle_deg: float = 0.0,
        polarization: str = "unpolarized",
        samples: int = 200,
    ) -> float:
        """Calculate Planck-weighted average emissivity."""
        from cuda_thinfilm.thermal_radiation import planck_weighted_emissivity

        return planck_weighted_emissivity(
            self, temperature_K, wavelength_range, angle_deg, polarization, samples
        )

    def stress_analysis(
        self,
        substrate_thickness_mm: float = 1.0,
        substrate_youngs_modulus_gpa: float = 72.0,
        substrate_poisson_ratio: float = 0.17,
        deposition_temperature: float = 20.0,
        measurement_temperature: float = 20.0,
    ) -> Dict[str, Any]:
        """Analyze film stress and substrate curvature using Stoney's equation."""
        sub_props = {
            "youngs_modulus": substrate_youngs_modulus_gpa * 1e9,
            "poisson_ratio": substrate_poisson_ratio,
            "thickness": substrate_thickness_mm * 1e-3,
            "cte": 0.0,
        }
        return self.analyze_stress(
            sub_props,
            deposition_temperature=deposition_temperature,
            measurement_temperature=measurement_temperature,
        )

    def refine(
        self,
        merit_function: Any = None,
        variables: List[str] = None,
        bounds: List[Tuple[float, float]] = None,
        method: str = "L-BFGS-B",
        **kwargs,
    ) -> Dict[str, Any]:
        """Refine film thicknesses using SciPy local optimization."""
        from cuda_thinfilm.optimize import optimize_stack

        vars_str = "thickness"
        if variables is not None:
            if "thickness" in variables:
                vars_str = "thickness"
            else:
                raise NotImplementedError("Only thickness refinement is supported.")
        return optimize_stack(
            self,
            merit_function=merit_function,
            variables=vars_str,
            bounds=bounds,
            method=method,
            **kwargs,
        )

    def needle_optimize(self, *args, **kwargs) -> Dict[str, Any]:
        """Alias for needle_optimization."""
        return self.needle_optimization(*args, **kwargs)

    def monitoring_curve(
        self,
        layer_index: int,
        monitor_wavelength_nm: float,
        thickness_range_nm: Tuple[float, float],
        samples: int = 300,
        quantity: str = "R",
    ) -> Dict[str, Any]:
        """Calculate simulated single-wavelength monitoring curve."""
        from cuda_thinfilm.monitoring import monitoring_curve

        return monitoring_curve(
            self, layer_index, monitor_wavelength_nm, thickness_range_nm, samples, quantity
        )

    def growth_spectrum(
        self, layer_index: int, thickness_range_nm: Tuple[float, float], samples: int = 300
    ) -> Dict[str, Any]:
        """Calculate simulated broadband growth spectra vs thickness."""
        from cuda_thinfilm.monitoring import growth_spectrum

        return growth_spectrum(self, layer_index, thickness_range_nm, samples)

    def with_random_thickness_errors(self, sigma_nm: float) -> "ThinFilmStack":
        """Add Gaussian random errors to all layer thicknesses."""
        self._invalidate_cache()
        for layer in self.layers:
            err = np.random.normal(0.0, sigma_nm)
            layer["thickness_nm"] = max(0.0, layer["thickness_nm"] + err)
        return self

    def with_random_index_errors(self, sigma_n: float) -> "ThinFilmStack":
        """Add Gaussian random errors to all layer refractive indices."""
        self._invalidate_cache()
        from cuda_thinfilm.materials import Material, get_nk

        for layer in self.layers:
            err = np.random.normal(0.0, sigma_n)
            orig_mat = layer["material"]

            def make_perturbed_eval(omat=orig_mat, nerr=err):
                def eval_fn(w: np.ndarray, temp: Optional[float] = None) -> tuple:
                    n_vals, k_vals = get_nk(omat, w, temp)
                    n_pert = n_vals + nerr
                    n_pert = np.maximum(n_pert, 1.0)
                    return n_pert, k_vals

                return eval_fn

            layer["material"] = Material(
                name=f"pert_{orig_mat.name if hasattr(orig_mat, 'name') else str(orig_mat)}_{np.random.randint(1000000)}",
                material_type="perturbed",
                evaluate_fn=make_perturbed_eval(),
            )
        return self

    def simulate_deposition_errors(
        self, rate_error: float = 0.02, shutter_delay_s: float = 0.1
    ) -> "ThinFilmStack":
        """Simulate real-world deposition process errors on all layer thicknesses."""
        self._invalidate_cache()
        for layer in self.layers:
            d = layer["thickness_nm"]
            if d <= 0.0:
                continue
            r = 1.0 + np.random.normal(0.0, rate_error)
            t_actual = d + np.random.normal(0.0, shutter_delay_s)
            d_actual = max(0.0, r * t_actual)
            layer["thickness_nm"] = d_actual
        return self

    def export_csv(self, filename: str) -> None:
        """Export stack reflection/transmission spectrum to CSV."""
        self.calculate()
        from cuda_thinfilm.export import export_csv_spectrum

        export_csv_spectrum(
            filename, self._wavelengths, self._cache["R"], self._cache["T"], self._cache["A"]
        )

    def export_stack_json(self, filename: str) -> None:
        """Export stack layer configuration to JSON."""
        from cuda_thinfilm.export import export_json_design

        export_json_design(filename, self)

    def export_stack_yaml(self, filename: str) -> None:
        """Export stack layer configuration to YAML."""
        from cuda_thinfilm.export import export_yaml_design

        export_yaml_design(filename, self)

    @classmethod
    def from_json(
        cls, filename: str, wavelengths: Optional[ArrayLike] = None, **kwargs
    ) -> "ThinFilmStack":
        """Load a complete stack design from a JSON file."""
        import json

        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)

        def _parse_val(val):
            if val is None or (isinstance(val, str) and val.lower() in ["null", "none"]):
                return None
            try:
                return float(val)
            except ValueError:
                return val

        wls = wavelengths if wavelengths is not None else np.linspace(400, 800, 100)

        incident_medium = _parse_val(data.get("incident_medium", "Air"))
        substrate = _parse_val(data.get("substrate", 1.52))

        init_kwargs = {
            "wavelengths": wls,
            "incident_medium": incident_medium,
            "substrate": substrate,
        }
        init_kwargs.update(kwargs)

        stack = cls(**init_kwargs)

        temp = data.get("temperature_c", None)
        if temp is not None:
            stack.temperature = float(temp)

        layers = data.get("layers", [])
        layers_sorted = sorted(layers, key=lambda x: x.get("index", 0))
        for layer in layers_sorted:
            mat = _parse_val(layer["material"])
            thickness = float(layer["thickness_nm"])
            packing = float(layer.get("packing_density", 1.0))
            roughness = float(layer.get("roughness_nm", 0.0))
            stack.add_layer(mat, thickness, packing, roughness)

        return stack

    @classmethod
    def from_yaml(
        cls, filename: str, wavelengths: Optional[ArrayLike] = None, **kwargs
    ) -> "ThinFilmStack":
        """Load a complete stack design from a YAML file."""
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required for YAML stack import/export. Install 'pyyaml'."
            ) from exc

        with open(filename, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        if not isinstance(data, dict):
            raise ValueError("YAML stack data must be a mapping at the top level.")

        def _parse_val(val):
            if val is None or (isinstance(val, str) and val.lower() in ["null", "none"]):
                return None
            try:
                return float(val)
            except ValueError:
                return val

        wls = wavelengths if wavelengths is not None else np.linspace(400, 800, 100)

        incident_medium = _parse_val(data.get("incident_medium", "Air"))
        substrate = _parse_val(data.get("substrate", 1.52))

        init_kwargs = {
            "wavelengths": wls,
            "incident_medium": incident_medium,
            "substrate": substrate,
        }
        init_kwargs.update(kwargs)

        stack = cls(**init_kwargs)

        temp = data.get("temperature_c", None)
        if temp is not None:
            stack.temperature = float(temp)

        for layer_data in data.get("layers", []):
            if not isinstance(layer_data, dict):
                continue
            mat = _parse_val(layer_data.get("material"))
            thickness = float(layer_data.get("thickness_nm", 0.0))
            packing = float(layer_data.get("packing_density", 1.0))
            roughness = float(layer_data.get("roughness_nm", 0.0))
            stack.add_layer(mat, thickness, packing, roughness)

        return stack

    def export_rt_table(self, filename: str) -> None:
        """Export reflectance, transmittance, absorptance table to CSV."""
        from cuda_thinfilm.export import export_rt_table

        export_rt_table(filename, self)

    def calculate_berreman(self, angle_deg: Optional[float] = None) -> dict:
        from cuda_thinfilm.berreman import calculate_berreman

        ang = self.angle_deg if angle_deg is None else angle_deg
        temp = getattr(self, "_temperature", None)
        return calculate_berreman(
            self.wavelengths, self.layers, self.incident_medium, self.substrate, ang, temp
        )

    def calculate_magneto_optic(self, angle_deg: Optional[float] = None) -> dict:
        from cuda_thinfilm.magneto import calculate_magneto_optic

        ang = self.angle_deg if angle_deg is None else angle_deg
        temp = getattr(self, "_temperature", None)
        return calculate_magneto_optic(
            self.wavelengths, self.layers, self.incident_medium, self.substrate, ang, temp
        )

    def solve_nonlinear_kerr(
        self,
        wavelength_nm: float,
        input_intensity_w_m2: float,
        tolerance: float = 1e-5,
        max_iterations: int = 50,
        polarization: str = "s",
    ) -> dict:
        from cuda_thinfilm.nonlinear import solve_nonlinear_kerr

        return solve_nonlinear_kerr(
            self, wavelength_nm, input_intensity_w_m2, tolerance, max_iterations, polarization
        )

    def calculate_purcell_factor(
        self,
        wavelength_nm: float,
        active_layer_index: int,
        orientation: str = "isotropic",
        mode_volume_m3: Optional[float] = None,
        full_ldos: bool = False,
    ) -> float:
        from cuda_thinfilm.emitter import calculate_purcell_factor

        return calculate_purcell_factor(
            self, wavelength_nm, active_layer_index, orientation, mode_volume_m3, full_ldos
        )
