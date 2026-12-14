# cuda-thinfilm

[![CI](https://github.com/tp-abhiraj/cuda-thinfilm/actions/workflows/ci.yml/badge.svg)](https://github.com/tp-abhiraj/cuda-thinfilm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org)

**cuda-thinfilm: An Open-Source GPU-Accelerated Transfer Matrix Method Library for Optical Thin-Film Design**

`cuda-thinfilm` is an open-source GPU-accelerated Python library for optical thin-film design using the Transfer Matrix Method. It supports CUDA acceleration through CuPy, CPU fallback through NumPy, multilayer optical stacks, S/P polarization, oblique incidence, wavelength-dependent complex refractive indices, effective-medium corrections for porous and packed films, ellipsometry outputs, phase and dispersion analysis, electric-field distribution, color prediction, sensitivity analysis, and numerical optimization.

---

## Main Features

* **GPU Acceleration:** Wavelength-batched execution utilizing NVIDIA CUDA (via CuPy).
* **CPU Fallback:** Seamless automatic fallback to NumPy when a GPU or CuPy is unavailable.
* **Complex Refractive Indices:** Full support for the $N = n - ik$ convention.
* **Effective Medium Theory (EMT):** Built-in Lorentz-Lorenz and Bruggeman models for porous and granular films.
* **Interface Roughness:** Seamless modeling of interface roughness using effective transitions.
* **Advanced Analysis:**
  * Amplitude coefficients (complete complex $r_s, r_p, t_s, t_p$ outputs)
  * Ellipsometric parameters ($\psi, \Delta$) in degrees or radians
  * Phase analysis (reflection/transmission phase, group delay (GD), and group delay dispersion (GDD))
  * 1D spatial electric field intensity distribution ($|E(z)|^2$) for standing waves
  * Layer-resolved absorption calculation
  * Admittance locus diagram coordinates
* **Tolerance & Sensitivity:** Automatic sensitivity derivatives ($dR/dd, dT/dd$) and Monte Carlo tolerance analysis.
* **Photometry & Color:** CIE 1931 XYZ, sRGB, hex string, and CIELAB color coordinate conversions.
* **Numerical Optimization:** Global and local optimization solvers (`differential_evolution` and `minimize`) for thickness fitting to custom or built-in targets.
* Experimental S-matrix backend for improved numerical stability in advanced absorbing or metallic stacks.
---

## Installation

### Standard CPU Installation
```bash
pip install cuda-thinfilm
```

### GPU Acceleration Installation (Requires CUDA-compatible GPU & drivers)
```bash
pip install cuda-thinfilm[cuda]
```

### RefractiveIndex.INFO Database (800+ materials)
```bash
pip install cuda-thinfilm[ri]        # + refractiveindex.info database (800+ materials)
```

After installing `[ri]`, access materials with:
```python
from cuda_thinfilm.materials import Material
mat = Material.refractive_index_info('SiO2', shelf='main', book='SiO2', page='Malitson')
```

### Developer Installation
```bash
git clone https://github.com/tp-abhiraj/cuda-thinfilm.git
cd cuda-thinfilm
pip install -e ".[dev]"
```

### Installing from source in a virtual environment (recommended)
A virtual environment keeps the package and its dependencies separate from other
Python projects. Python 3.10 or newer is required.

**Windows (PowerShell or Command Prompt)**
```bat
git clone https://github.com/tp-abhiraj/cuda-thinfilm.git
cd cuda-thinfilm
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt          # CPU only
:: or: pip install -r requirements-gpu.txt   (NVIDIA GPU; installs CuPy with its CUDA libraries)
pip install -e .
pytest -q
```
If PowerShell refuses to run the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt.

**Linux / macOS**
```bash
git clone https://github.com/tp-abhiraj/cuda-thinfilm.git
cd cuda-thinfilm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt          # CPU only
# or: pip install -r requirements-gpu.txt   (NVIDIA GPU; installs CuPy with its CUDA libraries)
pip install -e .
pytest -q
```

Check that the GPU backend is available:
```bash
python -c "from cuda_thinfilm.engine import CUDA_AVAILABLE; print('CUDA available:', CUDA_AVAILABLE)"
```
Leave the environment with `deactivate`. The `.venv` folder is ignored by git.

---

## Quick Start

```python
import numpy as np
from cuda_thinfilm import ThinFilmStack

# 1. Define wavelength grid (nm)
wavelengths = np.linspace(400, 900, 1000)

# 2. Initialize stack configuration
stack = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate=1.52,
    angle_deg=0.0,
    polarization="unpolarized",
    backend="auto"
)

# 3. Add layers (material, thickness in nm)
stack.add_layer("TiO2", thickness_nm=80)
stack.add_layer("MgF2", thickness_nm=110)

# 4. Calculate R, T, A (returned in percentage, 0-100)
R, T, A = stack.calculate()

print(f"Reflectance at 550 nm: {R[np.argmin(abs(wavelengths - 550))]:.2f}%")
```

> [!NOTE]
> Most analysis methods are lazy. They automatically calculate missing optical results and reuse cached data when possible. Any structural change to the stack invalidates the cache.

---

## Physics Models

### Effective Medium Theory (EMT)
* **Lorentz-Lorenz:** Standard model for dense sputtered films where voids are small and isolated inclusions.
* **Bruggeman:** Symmetric model best for porous, granular, or columnarly mixed films.

### Dispersion Models
Includes built-in analytical models for refractive indices:
* **Cauchy:** $n(\lambda) = A + B/\lambda^2 + C/\lambda^4$ (wavelength in $\mu$m).
* **Sellmeier:** $n^2(\lambda) = 1 + \sum \frac{B_i \lambda^2}{\lambda^2 - C_i}$.
* **Drude (Metals):** $\varepsilon(\omega) = \varepsilon_{\infty} - \frac{\omega_p^2}{\omega^2 + i\gamma\omega}$.

### Sign convention and branch rule
Complex indices are written N = n - ik and plane waves as exp[i(wt - k0 q z)], with
q = sqrt(N^2 - (N0 sin theta0)^2). In the semi-infinite exit medium the decaying branch
Im(q) <= 0 is always selected (this matters beyond the critical angle, e.g. ATR /
Kretschmann geometries). Inside finite layers the 2x2 characteristic matrix is even in q,
so r and t do not depend on the branch there.

### Reproducing the benchmarks
```bash
python benchmarks/benchmark_revision.py            # writes results_<host>.json and .md
python benchmarks/benchmark_revision.py --quick    # smoke test
```
The script performs independent layer and wavelength scans, reports single-thread and
all-core NumPy baselines, CUDA-event kernel time and end-to-end time, excludes and reports
the first (cold) GPU call, and prints median and inter-quartile range over repeated runs.

### Coherence Models
| Model | Status |
|---|---|
| **Single thick-substrate incoherent model** | Implemented and analytically validated for normal-incidence air/glass/air. |
| **Full recursive Harbecke multilayer incoherence** | Future work / not implemented. |

---

## API Overview

```python
# Layer definitions
stack.add_layer(material, thickness_nm, packing_density=1.0, roughness_nm=0.0)
stack.add_roughness_layer(material, thickness_nm, void_fraction=0.5, model="Bruggeman")
stack.set_layers(layers)  # takes list of dicts or tuples
stack.clear_layers()

# Solvers and backends
stack.calculate()  # returns (R, T, A) in %
stack.backend_info()  # returns dict with CPU/GPU backend states
stack.use_cpu()  # force CPU (numpy)
stack.use_cuda()  # force GPU (cupy)

# Analysis getters
stack.reflectance()
stack.transmittance()
stack.absorptance()
stack.amplitude_coefficients()  # returns complex rs, rp, ts, tp
stack.ellipsometry(degrees=True)  # returns psi, delta
stack.reflection_phase(polarization="s", unwrap=True, degrees=False)
stack.transmission_phase(polarization="s", unwrap=True, degrees=False)
stack.group_delay(polarization="s")  # returns GD in fs
stack.gdd(polarization="s")  # returns GDD in fs^2
stack.field_distribution(wavelength_nm, polarization="s")  # returns z, |E(z)|^2
stack.layer_absorption(wavelength_nm)
stack.admittance_locus(wavelength_nm)
stack.reflectance_color()  # returns color coordinates (XYZ, sRGB, Hex, Lab)
stack.sensitivity(layer_index, quantity="R", step_nm=0.1)
stack.tolerance_analysis(thickness_sigma_nm=0.5, samples=100)
stack.optimize(target="anti_reflection", bounds=[(10, 200)])
```

---

## Example Scripts

You can run the examples provided in the `examples/` directory:
* `single_layer.py`: Air / TiO2 / glass reflection and transmission.
* `anti_reflection.py`: Single-layer MgF2 AR coating optimization.
* `bragg_mirror.py`: Alternate TiO2/SiO2 highly reflective mirror.
* `ellipsometry_demo.py`: Variable angle ellipsometry $\psi$ and $\Delta$.
* `phase_gdd_demo.py`: GD/GDD dispersion curve calculations.
* `field_distribution_demo.py`: Spatial electric standing-wave field profile $|E(z)|^2$.
* `color_demo.py`: Reflected color coordinates and RGB hex values.
* `admittance_locus_demo.py`: Complex optical admittance vector trajectory.
* `packing_density_demo.py`: Lorentz-Lorenz vs Bruggeman porous films.
* `optimization_demo.py`: Differential evolution thickness optimizer.
* `gpu_cpu_benchmark.py`: Timing comparisons for CPU/GPU backends.

---

## PyPI Build and Upload Instructions

To build the package wheel and source distribution:
```bash
python -m pip install --upgrade build twine
python -m build
twine check dist/*
```

Upload to TestPyPI:
```bash
twine upload --repository testpypi dist/*
```

Test installation from TestPyPI:
```bash
pip install --index-url https://test.pypi.org/simple/ cuda-thinfilm
```

Upload to official PyPI:
```bash
twine upload dist/*
```

---

## Citation

If you use `cuda-thinfilm` in your research or publications, please cite:

```bibtex
@software{cuda_thinfilm_2026,
  author = {Abhiraj T P , Dr. Rajesh Cheruku},
  title = {cuda-thinfilm: A GPU-Accelerated Open-Source Platform for Multilayer Optical Coating Design, Optimization, and Advanced Photonic Analysis},
  version = {1.0.0},
  year = {2026},
  url = {https://github.com/tp-abhiraj/cuda-thinfilm}
  note = {Archived on Zenodo: https://doi.org/10.5281/zenodo.21791451}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
