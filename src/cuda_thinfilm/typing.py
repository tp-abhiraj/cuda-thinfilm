from __future__ import annotations

import sys
from typing import Any, Dict, List, Tuple, Union

import numpy as np

# Python 3.10+ compatibility and standard type mappings
if sys.version_info >= (3, 9):
    pass
else:
    pass

# Type aliases
Numeric = Union[int, float, complex]
ArrayLike = Union[np.ndarray, List[float], Tuple[float, ...]]
LayerDict = Dict[str, Any]
LayerTuple = Tuple[str, float]
LayerSpec = Union[LayerDict, LayerTuple]
PrescriptionList = List[LayerSpec]
