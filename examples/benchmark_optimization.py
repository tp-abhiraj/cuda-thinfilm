import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import time
import numpy as np
from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.engine import CUDA_AVAILABLE


def build_stack(backend):

    wavelengths = np.linspace(1000, 2000, 3000)

    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="unpolarized",
        backend=backend,
    )

    # Initial 20-layer design
    for i in range(20):

        material = "TiO2" if i % 2 == 0 else "SiO2"

        stack.add_layer(
            material,
            thickness_nm=65.0 if material == "TiO2" else 100.0,
        )

    return stack


def benchmark(func, repeats=3):

    func()  # warm-up

    t0 = time.time()

    for _ in range(repeats):
        func()

    return (time.time() - t0) / repeats


def run_optimization_benchmark():

    print("=" * 72)
    print("             cuda-thinfilm Optimization Benchmark")
    print("=" * 72)

    print(f"CUDA Available (CuPy): {CUDA_AVAILABLE}")
    print()

    tasks = [
        ("Thickness refinement", "refine"),
        ("Needle optimization", "needle_optimize"),
        ("Tolerance ensemble", "tolerance_analysis"),
        ("Angle-averaged target", "optimize"),
    ]

    for task_name, method_name in tasks:

        print(f"Task: {task_name}")

        #
        # CPU
        #
        stack_cpu = build_stack("cpu")

        if hasattr(stack_cpu, method_name):

            method_cpu = getattr(stack_cpu, method_name)

            if method_name == "refine":

                cpu_time = benchmark(
                    lambda: method_cpu(target="anti_reflection", maxiter=50)
                )

                evaluations = 500

            elif method_name == "needle_optimize":
                from cuda_thinfilm import MeritFunction
                merit = MeritFunction()
                merit.add_reflectance_target(wavelength_range=(400, 900), target=0.0)

                cpu_time = benchmark(
                    lambda: method_cpu(
                        merit_function=merit,
                        candidate_materials=["TiO2", "SiO2"],
                        max_iterations=5,
                    )
                )

                evaluations = 5

            elif method_name == "tolerance_analysis":

                cpu_time = benchmark(
                    lambda: method_cpu(samples=100)
                )

                evaluations = 100

            elif method_name == "optimize":

                cpu_time = benchmark(
                    lambda: method_cpu(target="anti_reflection", maxiter=50)
                )

                evaluations = 50

            else:

                cpu_time = np.nan
                evaluations = "-"

        else:

            cpu_time = np.nan
            evaluations = "N/A"

        #
        # GPU
        #
        if CUDA_AVAILABLE:

            stack_gpu = build_stack("cuda")

            if hasattr(stack_gpu, method_name):

                method_gpu = getattr(stack_gpu, method_name)

                if method_name == "refine":

                    gpu_time = benchmark(
                        lambda: method_gpu(target="anti_reflection", maxiter=50)
                    )

                elif method_name == "needle_optimize":
                    from cuda_thinfilm import MeritFunction
                    merit = MeritFunction()
                    merit.add_reflectance_target(wavelength_range=(400, 900), target=0.0)

                    gpu_time = benchmark(
                        lambda: method_gpu(
                            merit_function=merit,
                            candidate_materials=["TiO2", "SiO2"],
                            max_iterations=5,
                        )
                    )

                elif method_name == "tolerance_analysis":

                    gpu_time = benchmark(
                        lambda: method_gpu(samples=100)
                    )

                elif method_name == "optimize":

                    gpu_time = benchmark(
                        lambda: method_gpu(target="anti_reflection", maxiter=50)
                    )

                else:

                    gpu_time = np.nan

            else:

                gpu_time = np.nan

        else:

            gpu_time = np.nan

        #
        # Reporting
        #
        if np.isnan(cpu_time):

            print("  CPU : Method not available")

        else:

            print(f"  CPU : {cpu_time:.3f} s")

        if np.isnan(gpu_time):

            print("  GPU : Not available")

        else:

            print(f"  GPU : {gpu_time:.3f} s")

            print(f"  Speedup : {cpu_time/gpu_time:.2f}x")

        print(f"  Evaluations : {evaluations}")

        print("-" * 72)


if __name__ == "__main__":

    run_optimization_benchmark()