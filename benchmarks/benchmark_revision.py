"""
Reproducible CPU/GPU benchmark for cuda-thinfilm (manuscript revision, v1.1.0).

What it measures
----------------
Two *independent* scans (only one variable changes at a time):

  A. Layer scan      : N_layers in {10, 25, 50, 100, 200, 500, 1000}, N_lambda fixed (default 10 000)
  B. Wavelength scan : N_lambda in {100, 300, 1e3, 3e3, 1e4, 3e4, 1e5},  N_layers fixed (default 50)

For every point four timings are recorded:

  cpu_1t   : NumPy transfer-matrix kernel, single thread (the library's CPU backend)
  cpu_mt   : compiled multi-core CPU kernel (Numba, parallel over wavelengths, all cores),
             the same algorithm as the CUDA kernel. If Numba is not installed, a fallback
             splits the NumPy kernel over the physical cores with threads (reported as such).
  gpu_kern : CUDA kernel only (optical constants already resident on the GPU),
             timed with CUDA events
  gpu_e2e  : end-to-end ThinFilmStack.calculate() on the GPU backend, i.e. including
             dispersion look-up, host->device and device->host transfers

Timing protocol
---------------
* The first GPU call in the process (CUDA context creation, NVRTC compilation of the
  ElementwiseKernel, memory-pool allocation) is timed separately and reported as
  "cold start"; it is never included in the averages.
* Each configuration is then warmed up (CPU: WARMUP calls; GPU: repeated calls for at least
  0.5 s so that a laptop GPU reaches a steady clock state), followed by REPEATS timed calls
  (2 x REPEATS on the GPU).
* GPU timings are synchronised (cupy.cuda.Device().synchronize()) before the clock stops.
* The median and the inter-quartile range of the REPEATS calls are reported.
* All arithmetic is complex128 / float64 on both backends.

Usage
-----
    python benchmarks/benchmark_revision.py                  # full run, writes results_<host>.json/.csv/.md
    python benchmarks/benchmark_revision.py --quick          # smaller grid for a smoke test
    python benchmarks/benchmark_revision.py --no-gpu         # CPU only

The script also runs unchanged on cloud notebooks (e.g. Kaggle P100/T4, Google Colab),
which is how the FP64-capable comparison GPU in the manuscript was benchmarked.
"""

from __future__ import annotations

import argparse
import cmath
import json
import os
import platform
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import cuda_thinfilm  # noqa: E402
from cuda_thinfilm import ThinFilmStack  # noqa: E402
from cuda_thinfilm.engine import CUDA_AVAILABLE  # noqa: E402

try:
    import cupy as cp
except Exception:  # pragma: no cover
    cp = None

ADMITT = 0.0026544
WARMUP = 3
REPEATS = 10


# --------------------------------------------------------------------------------------
# Compiled multi-core CPU kernel (Numba). Same algorithm as the CUDA kernel: one loop
# iteration per wavelength, layers looped inside, complex128 throughout.
# --------------------------------------------------------------------------------------
try:
    import numba
    from numba import njit, prange
    NUMBA = True
except Exception:  # pragma: no cover
    NUMBA = False
    numba = None

    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]

    prange = range

@njit(parallel=True, fastmath=False, cache=False)
def tmm_compiled(N_lay, d, N_med, N_sub, wl, sin0, cos0):
    """One loop iteration per wavelength (like one CUDA thread); identical algebra."""
    L, W = N_lay.shape
    rs = np.empty(W, np.complex128)
    ts = np.empty(W, np.complex128)
    rp = np.empty(W, np.complex128)
    tp = np.empty(W, np.complex128)
    for w in prange(W):
        nm = N_med[w]
        kx = nm * sin0
        kx2 = kx * kx
        k0 = 2.0 * np.pi / wl[w]
        s00 = 1.0 + 0j
        s01 = 0j
        s10 = 0j
        s11 = 1.0 + 0j
        p00 = 1.0 + 0j
        p01 = 0j
        p10 = 0j
        p11 = 1.0 + 0j
        for j in range(L):
            N = N_lay[j, w]
            q = cmath.sqrt(N * N - kx2)
            es = ADMITT * q
            ep = ADMITT * N * N / q
            delta = k0 * d[j] * q
            c = cmath.cos(delta)
            s = cmath.sin(delta)
            a01 = 1j * s / es
            a10 = 1j * es * s
            t00 = s00 * c + s01 * a10
            t01 = s00 * a01 + s01 * c
            t10 = s10 * c + s11 * a10
            t11 = s10 * a01 + s11 * c
            s00 = t00
            s01 = t01
            s10 = t10
            s11 = t11
            a01 = 1j * s / ep
            a10 = 1j * ep * s
            t00 = p00 * c + p01 * a10
            t01 = p00 * a01 + p01 * c
            t10 = p10 * c + p11 * a10
            t11 = p10 * a01 + p11 * c
            p00 = t00
            p01 = t01
            p10 = t10
            p11 = t11
        ns = N_sub[w]
        ss = nm * sin0 / ns
        cs = cmath.sqrt(1.0 - ss * ss)
        if (ns * cs).imag > 0.0:
            cs = -cs
        em = ADMITT * nm * cos0
        esub = ADMITT * ns * cs
        B = s00 + s01 * esub
        C = s10 + s11 * esub
        rs[w] = (em * B - C) / (em * B + C)
        ts[w] = 2.0 * em / (em * B + C)
        em = ADMITT * nm / cos0
        esub = ADMITT * ns / cs
        B = p00 + p01 * esub
        C = p10 + p11 * esub
        rp[w] = (em * B - C) / (em * B + C)
        tp[w] = 2.0 * em / (em * B + C)
    return rs, ts, rp, tp


# --------------------------------------------------------------------------------------
# Hardware / software description
# --------------------------------------------------------------------------------------
def _cpu_name() -> str:
    try:
        if platform.system() == "Windows":
            import subprocess

            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
            )
            return out.strip()
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            import subprocess

            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def environment() -> dict:
    env = {
        "host": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cuda_thinfilm": getattr(cuda_thinfilm, "__version__", "unknown"),
        "cpu": _cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_all_core_baseline": (
            f"Numba {numba.__version__} compiled kernel, {numba.get_num_threads()} threads"
            if NUMBA
            else "NumPy kernel split over threads (Numba not installed)"
        ),
    }
    if CUDA_AVAILABLE and cp is not None:
        dev = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        name = props["name"]
        env.update(
            {
                "cupy": cp.__version__,
                "gpu": name.decode() if isinstance(name, bytes) else str(name),
                "gpu_compute_capability": f"{props['major']}.{props['minor']}",
                "gpu_memory_GB": round(props["totalGlobalMem"] / 1e9, 2),
                "gpu_SMs": props["multiProcessorCount"],
                "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
                "cuda_driver": cp.cuda.runtime.driverGetVersion(),
            }
        )
    return env


# --------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------
def tmm_numpy(N_lay, d, N_med, N_sub, wl, theta0):
    """Vectorised-over-wavelength NumPy TMM (identical algebra to the library CPU path)."""
    sin0 = np.sin(theta0)
    one = np.ones_like(wl, dtype=np.complex128)
    zero = np.zeros_like(one)
    ms = [one.copy(), zero.copy(), zero.copy(), one.copy()]
    mp = [one.copy(), zero.copy(), zero.copy(), one.copy()]
    kx2 = (N_med * sin0) ** 2
    for j in range(N_lay.shape[0]):
        N = N_lay[j]
        q = np.sqrt(N * N - kx2)
        es = ADMITT * q
        ep = ADMITT * N * N / q
        delta = (2.0 * np.pi / wl) * d[j] * q
        c, s = np.cos(delta), np.sin(delta)
        for m, eta in ((ms, es), (mp, ep)):
            a01 = 1j * s / eta
            a10 = 1j * eta * s
            m00 = m[0] * c + m[1] * a10
            m01 = m[0] * a01 + m[1] * c
            m10 = m[2] * c + m[3] * a10
            m11 = m[2] * a01 + m[3] * c
            m[0], m[1], m[2], m[3] = m00, m01, m10, m11
    sin_sub = N_med * sin0 / N_sub
    cos_sub = np.sqrt(1.0 - sin_sub**2)
    cos_sub = np.where(np.imag(N_sub * cos_sub) > 0, -cos_sub, cos_sub)
    cos0 = np.cos(theta0)
    out = []
    for m, emed, esub in (
        (ms, ADMITT * N_med * cos0, ADMITT * N_sub * cos_sub),
        (mp, ADMITT * N_med / cos0, ADMITT * N_sub / cos_sub),
    ):
        B = m[0] + m[1] * esub
        C = m[2] + m[3] * esub
        out.append((emed * B - C) / (emed * B + C))
        out.append(2.0 * emed / (emed * B + C))
    return out  # rs, ts, rp, tp


def tmm_numpy_threaded(N_lay, d, N_med, N_sub, wl, theta0, pool, n_chunks):
    idx = np.array_split(np.arange(wl.size), n_chunks)
    futs = [
        pool.submit(tmm_numpy, N_lay[:, ix], d, N_med[ix], N_sub[ix], wl[ix], theta0) for ix in idx
    ]
    parts = [f.result() for f in futs]
    return [np.concatenate([p[k] for p in parts]) for k in range(4)]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def build_stack(n_layers, n_wl, backend, angle=45.0):
    wl = np.linspace(400.0, 900.0, n_wl)
    st = ThinFilmStack(
        wavelengths=wl,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=angle,
        polarization="unpolarized",
        backend=backend,
    )
    for i in range(n_layers):
        if i % 2 == 0:
            st.add_layer("TiO2", thickness_nm=65.0)
        else:
            st.add_layer("SiO2", thickness_nm=100.0)
    return st


def stats(samples):
    a = np.asarray(samples) * 1e3  # ms
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {"median_ms": float(med), "iqr_ms": float(q3 - q1), "min_ms": float(a.min())}


def time_host(fn, warmup=WARMUP, repeats=REPEATS):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return stats(out)


GPU_SPINUP_S = 0.5  # sustained load before timing so that laptop GPUs reach a steady clock


def gpu_spinup(fn, seconds=GPU_SPINUP_S, min_calls=WARMUP):
    """Call fn repeatedly for at least `seconds` (and min_calls times), then synchronise.

    Laptop GPUs change clock state with load; without a sustained warm-up the first
    configurations of a scan are timed at idle clocks and the numbers jump between rows.
    """
    dev = cp.cuda.Device()
    t0 = time.perf_counter()
    n = 0
    while n < min_calls or time.perf_counter() - t0 < seconds:
        fn()
        n += 1
        if n % 8 == 0:
            dev.synchronize()
    dev.synchronize()


def time_gpu_e2e(fn, warmup=WARMUP, repeats=REPEATS):
    dev = cp.cuda.Device()
    gpu_spinup(fn, min_calls=warmup)
    dev.synchronize()
    out = []
    for _ in range(repeats):
        dev.synchronize()
        t0 = time.perf_counter()
        fn()
        dev.synchronize()
        out.append(time.perf_counter() - t0)
    return stats(out)


def time_gpu_events(fn, warmup=WARMUP, repeats=REPEATS):
    gpu_spinup(fn, min_calls=warmup)
    out = []
    for _ in range(repeats):
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        out.append(cp.cuda.get_elapsed_time(start, stop) / 1e3)
    return stats(out)


def run_point(n_layers, n_wl, use_gpu, pool, n_threads):
    rec = {"layers": n_layers, "wavelengths": n_wl}
    st_cpu = build_stack(n_layers, n_wl, "cpu")
    N_med, N_sub, N_lay, d = st_cpu._get_expanded_stack()
    N_med = np.asarray(N_med, dtype=np.complex128)
    N_sub = np.asarray(N_sub, dtype=np.complex128)
    N_lay = np.asarray(N_lay, dtype=np.complex128)
    d = np.asarray(d, dtype=np.float64)
    wl = st_cpu.wavelengths.astype(np.float64)
    th = np.deg2rad(st_cpu.angle_deg)

    # correctness of the stand-alone kernels against the library
    rs_lib, ts_lib, rp_lib, tp_lib = st_cpu._calculate_tmm(N_med, N_sub, N_lay, d)
    sin0, cos0 = float(np.sin(th)), float(np.cos(th))
    if NUMBA:
        def cpu_mt():
            return tmm_compiled(N_lay, d, N_med, N_sub, wl, sin0, cos0)
    else:
        def cpu_mt():
            return tmm_numpy_threaded(N_lay, d, N_med, N_sub, wl, th, pool, n_threads)
    rs_mt = cpu_mt()[0]
    rec["max_abs_diff_cpu_mt_vs_lib"] = float(np.max(np.abs(rs_mt - rs_lib)))

    rep = REPEATS if n_layers * n_wl <= 5e6 else max(3, REPEATS // 2)
    rec["cpu_1t"] = time_host(lambda: st_cpu._calculate_tmm(N_med, N_sub, N_lay, d), repeats=rep)
    rec["cpu_mt"] = time_host(cpu_mt, repeats=rep)

    def e2e_cpu():
        st_cpu._cache["valid"] = False
        st_cpu.calculate()

    rec["cpu_e2e"] = time_host(e2e_cpu, repeats=rep)

    if use_gpu:
        st_gpu = build_stack(n_layers, n_wl, "cuda")
        g = (cp.asarray(N_med), cp.asarray(N_sub), cp.asarray(N_lay), cp.asarray(d))
        rs_gpu = cp.asnumpy(st_gpu._calculate_tmm(*g)[0])
        rec["max_abs_diff_gpu_vs_cpu"] = float(np.max(np.abs(rs_gpu - rs_lib)))
        rec["gpu_kern"] = time_gpu_events(lambda: st_gpu._calculate_tmm(*g), repeats=2 * rep)

        def e2e_gpu():
            st_gpu._cache["valid"] = False
            st_gpu.calculate()

        rec["gpu_e2e"] = time_gpu_e2e(e2e_gpu, repeats=2 * rep)
        for key in ("cpu_1t", "cpu_mt"):
            rec[f"speedup_kern_vs_{key}"] = rec[key]["median_ms"] / rec["gpu_kern"]["median_ms"]
        rec["speedup_e2e"] = rec["cpu_e2e"]["median_ms"] / rec["gpu_e2e"]["median_ms"]
        rec["gpu_kern_Gupd_per_s"] = n_layers * n_wl / (rec["gpu_kern"]["median_ms"] * 1e-3) / 1e9
    rec["cpu_mt_Gupd_per_s"] = n_layers * n_wl / (rec["cpu_mt"]["median_ms"] * 1e-3) / 1e9
    return rec


def cold_start():
    """Time the very first GPU calculate() in this process (context + JIT + pool)."""
    st = build_stack(50, 1000, "cuda")
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    st.calculate()
    cp.cuda.Device().synchronize()
    t1 = time.perf_counter() - t0
    st._cache["valid"] = False
    t0 = time.perf_counter()
    st.calculate()
    cp.cuda.Device().synchronize()
    t2 = time.perf_counter() - t0
    return {"first_call_ms": t1 * 1e3, "second_call_ms": t2 * 1e3}


def to_markdown(results):
    lines = []
    for scan in ("layer_scan", "wavelength_scan"):
        lines.append(f"\n### {scan}\n")
        lines.append(
            "| Layers | N_lambda | CPU 1-thread NumPy (ms) | CPU all-core compiled (ms) | GPU kernel (ms) | "
            "GPU end-to-end (ms) | CPU end-to-end (ms) | Speed-up kernel vs 1T | "
            "Speed-up kernel vs all-core | Speed-up end-to-end |"
        )
        lines.append("|" + "---|" * 10)
        for r in results[scan]:

            def g(k):
                return f"{r[k]['median_ms']:.2f}" if k in r else "-"

            def s(k):
                return f"{r[k]:.2f}" if k in r else "-"

            lines.append(
                f"| {r['layers']} | {r['wavelengths']} | {g('cpu_1t')} | {g('cpu_mt')} | "
                f"{g('gpu_kern')} | {g('gpu_e2e')} | {g('cpu_e2e')} | {s('speedup_kern_vs_cpu_1t')} | "
                f"{s('speedup_kern_vs_cpu_mt')} | {s('speedup_e2e')} |"
            )
    return "\n".join(lines)


def main():
    global REPEATS
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--fixed-wavelengths", type=int, default=10000)
    ap.add_argument("--fixed-layers", type=int, default=50)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    use_gpu = CUDA_AVAILABLE and cp is not None and not args.no_gpu
    if not use_gpu and not args.no_gpu:
        print("WARNING: CuPy/CUDA not available in this Python (" + sys.executable + "); "
              "GPU columns will be empty. Activate the environment that has CuPy installed.")
    if not NUMBA:
        print("WARNING: Numba not installed; the all-core CPU baseline falls back to threaded NumPy. "
              "Install it with: pip install numba")
    layers = [10, 25, 50, 100, 200, 500, 1000]
    wls = [100, 300, 1000, 3000, 10000, 30000, 100000]
    fixed_wl, fixed_L = args.fixed_wavelengths, args.fixed_layers
    if args.quick:
        layers, wls, fixed_wl, REPEATS = [10, 50, 200], [100, 1000, 10000], 2000, 5

    env = environment()
    print(json.dumps(env, indent=2))
    n_threads = max(1, (os.cpu_count() or 2) // 2)  # physical cores for the fallback
    results = {"environment": env, "protocol": {"warmup": WARMUP, "repeats": REPEATS}}
    if NUMBA:
        t0 = time.perf_counter()
        st0 = build_stack(4, 16, "cpu")
        a, b, c, dd = st0._get_expanded_stack()
        tmm_compiled(np.asarray(c, np.complex128), np.asarray(dd, np.float64),
                     np.asarray(a, np.complex128), np.asarray(b, np.complex128),
                     st0.wavelengths.astype(np.float64), 0.5, 0.8)
        results["numba_compile_s"] = time.perf_counter() - t0
    if use_gpu:
        results["cold_start"] = cold_start()
        print("cold start:", results["cold_start"])

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        results["layer_scan"] = []
        for L in layers:
            r = run_point(L, fixed_wl, use_gpu, pool, n_threads)
            results["layer_scan"].append(r)
            print("layers", L, {k: v for k, v in r.items() if "speedup" in k or k == "cpu_mt"})
        results["wavelength_scan"] = []
        for n in wls:
            r = run_point(fixed_L, n, use_gpu, pool, n_threads)
            results["wavelength_scan"].append(r)
            print("wavelengths", n, {k: v for k, v in r.items() if "speedup" in k or k == "cpu_mt"})

    if use_gpu:
        try:
            import subprocess

            results["gpu_clocks_after_run"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu",
                 "--format=csv"], text=True).strip()
            print(results["gpu_clocks_after_run"])
        except Exception:
            pass

    stem = args.out or f"results_{env['host']}"
    with open(stem + ".json", "w") as fh:
        json.dump(results, fh, indent=2)
    md = to_markdown(results)
    with open(stem + ".md", "w") as fh:
        fh.write("# cuda-thinfilm benchmark\n\n```\n" + json.dumps(env, indent=2) + "\n```\n" + md)
    print(md)
    print(f"\nWrote {stem}.json and {stem}.md")


if __name__ == "__main__":
    main()
