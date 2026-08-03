from __future__ import annotations


class CudaThinFilmError(Exception):
    """Base exception for all cuda-thinfilm library errors."""

    pass


class MaterialNotFoundError(CudaThinFilmError):
    """Raised when a requested material is not found in the library."""

    pass


class InvalidLayerError(CudaThinFilmError):
    """Raised when a layer description is invalid (e.g. negative thickness, missing keys)."""

    pass


class InvalidPolarizationError(CudaThinFilmError):
    """Raised when an invalid polarization string is supplied (must be 's', 'p', or 'unpolarized')."""

    pass


class InvalidAngleError(CudaThinFilmError):
    """Raised when an incidence angle is outside the physically valid range."""

    pass


class BackendUnavailableError(CudaThinFilmError):
    """Raised when the GPU/CuPy backend is requested but unavailable."""

    pass


class WavelengthRangeError(CudaThinFilmError):
    """Raised when wavelengths requested or interpolated are out of valid bounds."""

    pass


class OptimizationTargetError(CudaThinFilmError):
    """Raised when optimization targets or metrics are invalid or omitted."""

    pass
