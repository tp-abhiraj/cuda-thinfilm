from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Union

import numpy as np

from cuda_thinfilm.materials import Material, get_nk


def slice_graded_layer(
    material_start: Any,
    material_end: Any,
    thickness: float,
    num_slices: int,
    profile_type: str = "linear",
    custom_fn: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Slices a graded index layer into a list of homogeneous sublayers.

    Parameters
    ----------
    material_start : Any
        Material representation at the start (z=0) of the layer.
    material_end : Any
        Material representation at the end (z=thickness) of the layer.
    thickness : float
        Total thickness of the graded layer in nanometers.
    num_slices : int
        Number of sublayers to slice the graded layer into.
    profile_type : str
        Type of gradient profile: 'linear', 'exponential', 'sinusoidal', or 'custom'.
    custom_fn : callable, optional
        A custom function f(x) where x ranges from 0 (start) to 1 (end).
        Must return a fraction between 0 and 1.

    Returns
    -------
    List[Dict[str, Any]]
        List of layer dictionaries representing the homogeneous slices.
    """
    if num_slices <= 0:
        raise ValueError("Number of slices must be greater than 0.")
    if thickness <= 0:
        raise ValueError("Thickness must be greater than 0.")

    slice_thickness = thickness / num_slices
    layers = []

    # Generate a unique ID for this graded layer to avoid name collisions in registry
    unique_id = str(uuid.uuid4())[:8]

    for i in range(num_slices):
        # Calculate midpoint fraction of the slice
        x = (i + 0.5) / num_slices

        # Calculate mixing fraction f (0 at start, 1 at end)
        if profile_type == "linear":
            f = x
        elif profile_type == "exponential":
            # f(x) = (exp(3*x) - 1) / (exp(3) - 1)
            f = (np.exp(3.0 * x) - 1.0) / (np.exp(3.0) - 1.0)
        elif profile_type == "sinusoidal":
            # f(x) = sin(pi * x / 2)
            f = np.sin(np.pi * x / 2.0)
        elif profile_type == "custom":
            if custom_fn is None:
                raise ValueError("custom_fn must be provided if profile_type is 'custom'.")
            f = custom_fn(x)
        else:
            raise ValueError(f"Unknown profile_type: {profile_type}")

        # Ensure fraction stays in [0, 1]
        f = float(np.clip(f, 0.0, 1.0))

        # Create a dynamic Material for this slice
        slice_name = f"graded_{unique_id}_{i}"

        # Capture variables in closure
        def make_eval_fn(fs=f, ms=material_start, me=material_end):
            def eval_fn(w: np.ndarray, temp: Optional[float] = None) -> tuple:
                n_start, k_start = get_nk(ms, w, temp)
                n_end, k_end = get_nk(me, w, temp)
                n_val = (1.0 - fs) * n_start + fs * n_end
                k_val = (1.0 - fs) * k_start + fs * k_end
                return n_val, k_val

            return eval_fn

        # Instantiate Material which registers itself in _CUSTOM_REGISTRY
        # We inherit dn_dT and thermal_expansion from start/end materials if available
        dn_dT_start = (
            getattr(material_start, "dn_dT", 0.0) if isinstance(material_start, Material) else 0.0
        )
        dn_dT_end = (
            getattr(material_end, "dn_dT", 0.0) if isinstance(material_end, Material) else 0.0
        )
        dn_dT_avg = (1.0 - f) * dn_dT_start + f * dn_dT_end

        alpha_start = (
            getattr(material_start, "thermal_expansion", 0.0)
            if isinstance(material_start, Material)
            else 0.0
        )
        alpha_end = (
            getattr(material_end, "thermal_expansion", 0.0)
            if isinstance(material_end, Material)
            else 0.0
        )
        alpha_avg = (1.0 - f) * alpha_start + f * alpha_end

        ref_temp_start = (
            getattr(material_start, "reference_temperature", 20.0)
            if isinstance(material_start, Material)
            else 20.0
        )
        ref_temp_end = (
            getattr(material_end, "reference_temperature", 20.0)
            if isinstance(material_end, Material)
            else 20.0
        )
        ref_temp_avg = (1.0 - f) * ref_temp_start + f * ref_temp_end

        Material(
            name=slice_name,
            material_type="graded_slice",
            evaluate_fn=make_eval_fn(),
            dn_dT=dn_dT_avg,
            thermal_expansion=alpha_avg,
            reference_temperature=ref_temp_avg,
        )

        layers.append({"material": slice_name, "thickness": slice_thickness})

    return layers


def slice_graded_packing_layer(
    material: Any,
    thickness: float,
    packing_start: float,
    packing_end: float,
    profile: Union[str, Any] = "linear",
    slices: int = 50,
) -> List[Dict[str, Any]]:
    """
    Slices a graded packing density layer into a list of homogeneous sublayers.
    """
    if slices <= 0:
        raise ValueError("Number of slices must be greater than 0.")
    if thickness <= 0:
        raise ValueError("Thickness must be greater than 0.")

    slice_thickness = thickness / slices
    layers = []

    for i in range(slices):
        x = (i + 0.5) / slices

        if callable(profile):
            f = profile(x)
        elif profile == "linear":
            f = x
        elif profile == "exponential":
            f = (np.exp(3.0 * x) - 1.0) / (np.exp(3.0) - 1.0)
        elif profile == "sinusoidal":
            f = np.sin(np.pi * x / 2.0)
        else:
            raise ValueError(f"Unknown profile: {profile}")

        f = float(np.clip(f, 0.0, 1.0))
        p_val = packing_start + f * (packing_end - packing_start)
        p_val = float(np.clip(p_val, 0.0, 1.0))

        layers.append(
            {"material": material, "thickness": slice_thickness, "packing_density": p_val}
        )

    return layers
