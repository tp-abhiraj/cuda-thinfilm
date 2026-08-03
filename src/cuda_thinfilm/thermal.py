from __future__ import annotations
import numpy as np
from typing import Any, Tuple

def calculate_thermal_thickness_shift(
    thickness_nm: float,
    thermal_expansion: float,
    temperature_change_k: float
) -> float:
    """
    Calculate thermal thickness change: d(T) = d0 * (1 + alpha * dT).
    """
    return thickness_nm * (1.0 + thermal_expansion * temperature_change_k)
