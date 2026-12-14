"""
Design-task benchmark for cuda-thinfilm (manuscript Table 8, v1.1.0).

Each task starts from a FRESH copy of the same 20-layer TiO2/SiO2 starting design, so the
CPU and GPU backends do the same work (an optimizer that ran before would otherwise start
from an already optimized stack). The amount of work is counted, not typed in:

  A  Local refinement      L-BFGS-B, finite-difference gradients, maxiter=50
                           -> reports optimizer iterations and merit-function calls (nfev)
  B  Global search         differential evolution, population 15 x 20 = 300 designs,
                           20 generations (tol=0, no polish) -> 21 batched calls of 300 spectra
  C  Multi-angle search    as B, but the merit function has reflectance targets at 0, 20 and
                           40 deg incidence (an angle-averaged antireflection target), 10 generations
  D  Needle synthesis      candidates TiO2/SiO2, 1 nm needle, up to 5 iterations
                           -> reports the needle iterations actually performed
  E  Monte Carlo tolerance 1000 thickness realizations (sigma = 1 nm) in one batched call

Wavelength grid: 400-900 nm, 1000 points (inside the range of the tabulated TiO2 data).
Timing: one warm-up run (fresh stack), then the median of REPEATS timed runs (fresh stack
each time); long CPU runs are timed once. The CPU baseline is the library's NumPy backend
(single thread). All arithmetic is complex128.

    python benchmarks/benchmark_design_tasks.py            # writes design_tasks_<host>.json/.md
    python benchmarks/benchmark_design_tasks.py --quick    # smaller settings, smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from cuda_thinfilm import MeritFunction, SpectralTarget, ThinFilmStack  # noqa: E402
from cuda_thinfilm.engine import CUDA_AVAILABLE  # noqa: E402

WL = np.linspace(400.0, 900.0, 1000)
N_LAYERS = 20
REPEATS = 3
LONG_S = 20.0  # CPU runs longer than this are timed once


def fresh_stack(backend: str) -> ThinFilmStack:
    st = ThinFilmStack(
        wavelengths=WL,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="unpolarized",
        backend=backend,
    )
    for i in range(N_LAYERS):
        if i % 2 == 0:
            st.add_layer("TiO2", thickness_nm=65.0)
        else:
            st.add_layer("SiO2", thickness_nm=100.0)
    return st


def ar_merit(angles=(0.0,)) -> MeritFunction:
    targets = [
        SpectralTarget(quantity="R", wavelengths=WL, target_values=np.zeros_like(WL),
                       weight=1.0, angle_deg=a, polarization="unpolarized")
        for a in angles
    ]
    return MeritFunction(targets=targets)


def bounds():
    return [(5.0, 250.0)] * N_LAYERS


def task_refine(backend, q):
    st = fresh_stack(backend)
    res = st.refine(merit_function=ar_merit(), bounds=bounds(), maxiter=10 if q else 50)
    return {"optimizer_iterations": res.get("nit"), "merit_calls": res.get("nfev"),
            "designs_evaluated": res.get("designs_evaluated"),
            "final_merit": float(res.get("final_error", np.nan))}


def task_de(backend, q, angles=(0.0,), gens=20):
    st = fresh_stack(backend)
    gens = 3 if q else gens
    res = st.optimize(merit_function=ar_merit(angles), bounds=bounds(),
                      method="differential_evolution", popsize=15, maxiter=gens,
                      tol=0.0, polish=False, seed=1)
    pop = 15 * N_LAYERS
    return {"generations": res.get("nit"), "batched_calls": res.get("nfev"),
            "designs_per_call": pop, "spectra_evaluated": pop * (int(res.get("nit", gens)) + 1) * len(angles),
            "final_merit": float(res.get("final_error", np.nan))}


def task_needle(backend, q):
    st = fresh_stack(backend)
    res = st.needle_optimization(merit_function=ar_merit(), candidate_materials=["TiO2", "SiO2"],
                                 max_iterations=2 if q else 5, needle_thickness_nm=1.0)
    return {"needle_iterations": res.get("iterations"), "final_merit": float(res.get("final_merit", np.nan)),
            "final_layers": len(res.get("layers", []))}


def task_tolerance(backend, q):
    st = fresh_stack(backend)
    res = st.tolerance_analysis(thickness_sigma_nm=1.0, samples=100 if q else 1000)
    return {"samples": 100 if q else 1000, "worst_case_error": float(res["worst_case_error"])}


TASKS = [
    ("A Local refinement (L-BFGS-B)", lambda b, q: task_refine(b, q)),
    ("B Global search (differential evolution)", lambda b, q: task_de(b, q)),
    ("C Multi-angle search (0/20/40 deg, DE)", lambda b, q: task_de(b, q, angles=(0.0, 20.0, 40.0), gens=10)),
    ("D Needle synthesis", lambda b, q: task_needle(b, q)),
    ("E Monte Carlo tolerance", lambda b, q: task_tolerance(b, q)),
]


def timed(fn):
    t0 = time.perf_counter()
    info = fn()
    return time.perf_counter() - t0, info


def run_backend(fn, backend, q):
    np.random.seed(0)
    _, _ = timed(lambda: fn(backend, q))  # warm-up (also JIT/compile on the GPU)
    times, info = [], None
    for _ in range(REPEATS):
        np.random.seed(0)
        t, info = timed(lambda: fn(backend, q))
        times.append(t)
        if t > LONG_S:
            break
    return float(np.median(times)), len(times), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    use_gpu = CUDA_AVAILABLE
    if not use_gpu:
        print("WARNING: CuPy/CUDA not available in " + sys.executable + "; only CPU times are measured.")

    rows = []
    for name, fn in TASKS:
        print(name, flush=True)
        t_cpu, n_cpu, info_cpu = run_backend(fn, "cpu", args.quick)
        row = {"task": name, "cpu_s": t_cpu, "cpu_runs": n_cpu, "cpu_info": info_cpu}
        print(f"  CPU {t_cpu:9.3f} s  ({n_cpu} run(s))  {info_cpu}", flush=True)
        if use_gpu:
            t_gpu, n_gpu, info_gpu = run_backend(fn, "cuda", args.quick)
            row.update({"gpu_s": t_gpu, "gpu_runs": n_gpu, "gpu_info": info_gpu, "speedup": t_cpu / t_gpu})
            print(f"  GPU {t_gpu:9.3f} s  ({n_gpu} run(s))  {info_gpu}  speed-up {t_cpu / t_gpu:.2f}x", flush=True)
        rows.append(row)

    host = socket.gethostname()
    stem = args.out or f"design_tasks_{host}"
    with open(stem + ".json", "w") as fh:
        json.dump({"host": host, "wavelengths": len(WL), "layers": N_LAYERS, "rows": rows}, fh, indent=2, default=str)
    lines = ["| Task | Work done | CPU (s) | GPU (s) | Speed-up |", "|---|---|---|---|---|"]
    for r in rows:
        work = ", ".join(f"{k}={v}" for k, v in r["cpu_info"].items() if k not in ("final_merit", "worst_case_error"))
        g = f"{r['gpu_s']:.3f}" if "gpu_s" in r else "-"
        s = f"{r['speedup']:.2f}x" if "speedup" in r else "-"
        lines.append(f"| {r['task']} | {work} | {r['cpu_s']:.3f} | {g} | {s} |")
    md = "\n".join(lines)
    with open(stem + ".md", "w") as fh:
        fh.write(md + "\n")
    print(md)
    print(f"\nWrote {stem}.json and {stem}.md")


if __name__ == "__main__":
    main()
