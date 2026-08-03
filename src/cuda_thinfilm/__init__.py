from __future__ import annotations

from cuda_thinfilm.angle import average_na_cone, scan_angle_wavelength
from cuda_thinfilm.anisotropy import create_epsilon_tensor
from cuda_thinfilm.berreman import calculate_berreman
from cuda_thinfilm.cavity import cavity_analysis, find_resonances
from cuda_thinfilm.ellipsometry import fit_ellipsometry, fit_multi_angle_ellipsometry
from cuda_thinfilm.emitter import calculate_purcell_factor
from cuda_thinfilm.engine import ThinFilmStack
from cuda_thinfilm.exceptions import (
    BackendUnavailableError,
    CudaThinFilmError,
    InvalidAngleError,
    InvalidLayerError,
    InvalidPolarizationError,
    MaterialNotFoundError,
    OptimizationTargetError,
    WavelengthRangeError,
)
from cuda_thinfilm.export import (
    export_codev_coating,
    export_csv_spectrum,
    export_json_design,
    export_rt_angle_table,
    export_rt_table,
    export_zemax_coating,
)
from cuda_thinfilm.gpu_utils import CUDA_AVAILABLE, get_xp, to_numpy
from cuda_thinfilm.graded import slice_graded_layer
from cuda_thinfilm.magneto import calculate_magneto_optic
from cuda_thinfilm.materials import (
    Material,
    fit_ellipsometry_material,
    fit_material_model,
    get_group_index,
    get_nk,
    list_materials,
    load_material,
)
from cuda_thinfilm.merit import MeritFunction
from cuda_thinfilm.modes import find_modes
from cuda_thinfilm.monitoring import (
    detect_turning_points,
    simulate_broadband_growth,
    simulate_growth_curve,
)
from cuda_thinfilm.needle import needle_optimization
from cuda_thinfilm.nonlinear import solve_nonlinear_kerr
from cuda_thinfilm.photonic_crystal import calculate_band_structure
from cuda_thinfilm.plotting import (
    plot_admittance_locus,
    plot_angle_map,
    plot_field,
    plot_growth_curve,
    plot_spectrum,
)
from cuda_thinfilm.polarization import jones_matrix, mueller_matrix
from cuda_thinfilm.rugate import slice_rugate_layer
from cuda_thinfilm.sensitivity import calculate_sensitivity, run_tolerance_analysis
from cuda_thinfilm.solar import photocurrent
from cuda_thinfilm.stress import (
    analyze_stack_stress,
    calculate_stoney_curvature,
    calculate_thermal_stress,
)
from cuda_thinfilm.targets import ColorTarget, PhysicalTarget, SpectralTarget
from cuda_thinfilm.thermal import calculate_thermal_thickness_shift
from cuda_thinfilm.thermal_radiation import (
    planck_radiance,
    planck_weighted_emissivity,
    spectral_emissivity,
)
from cuda_thinfilm.tolerance import run_monte_carlo_tolerance

__version__ = "1.0.0"

__all__ = [
    "ThinFilmStack",
    # GPU utilities
    "CUDA_AVAILABLE",
    "get_xp",
    "to_numpy",
    "Material",
    "list_materials",
    "load_material",
    "get_nk",
    "get_group_index",
    "fit_material_model",
    "fit_ellipsometry_material",
    "CudaThinFilmError",
    "MaterialNotFoundError",
    "InvalidLayerError",
    "InvalidPolarizationError",
    "InvalidAngleError",
    "BackendUnavailableError",
    "WavelengthRangeError",
    "OptimizationTargetError",
    "slice_graded_layer",
    "slice_rugate_layer",
    "jones_matrix",
    "mueller_matrix",
    "scan_angle_wavelength",
    "average_na_cone",
    "calculate_stoney_curvature",
    "calculate_thermal_stress",
    "analyze_stack_stress",
    "SpectralTarget",
    "ColorTarget",
    "PhysicalTarget",
    "MeritFunction",
    "needle_optimization",
    "simulate_growth_curve",
    "simulate_broadband_growth",
    "detect_turning_points",
    "calculate_sensitivity",
    "run_tolerance_analysis",
    "run_monte_carlo_tolerance",
    "export_csv_spectrum",
    "export_json_design",
    "export_zemax_coating",
    "export_codev_coating",
    "export_rt_table",
    "export_rt_angle_table",
    "create_epsilon_tensor",
    "find_modes",
    "cavity_analysis",
    "find_resonances",
    "photocurrent",
    "planck_radiance",
    "spectral_emissivity",
    "planck_weighted_emissivity",
    "calculate_thermal_thickness_shift",
    "calculate_band_structure",
    "calculate_berreman",
    "calculate_magneto_optic",
    "fit_ellipsometry",
    "fit_multi_angle_ellipsometry",
    "solve_nonlinear_kerr",
    "calculate_purcell_factor",
    "plot_spectrum",
    "plot_field",
    "plot_admittance_locus",
    "plot_growth_curve",
    "plot_angle_map",
]
