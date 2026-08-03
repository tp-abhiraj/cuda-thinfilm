import time
import numpy as np
from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.engine import CUDA_AVAILABLE


def run_angle_benchmark():

    print("=" * 70)
    print("         cuda-thinfilm Angle-Scan Benchmark")
    print("=" * 70)
    print(f"CUDA Available (CuPy): {CUDA_AVAILABLE}\n")

    scenarios = [
        (25, 10000, 31),
        (50, 20000, 61),
        (100, 30000, 81),
    ]

    for num_layers, num_wl, num_angles in scenarios:

        wavelengths = np.linspace(400, 900, num_wl)

        angles = np.linspace(0, 80, num_angles)

        #
        # CPU
        #
        stack_cpu = ThinFilmStack(
            wavelengths=wavelengths,
            incident_medium="Air",
            substrate=1.52,
            angle_deg=0.0,
            polarization="unpolarized",
            backend="cpu",
        )

        for i in range(num_layers):

            material = "TiO2" if i % 2 == 0 else "SiO2"

            stack_cpu.add_layer(
                material,
                thickness_nm=65.0 if material == "TiO2" else 100.0,
            )

        #
        # Warm-up
        #
        stack_cpu.angle_scan(angles)

        t0 = time.time()

        for _ in range(5):
            stack_cpu.angle_scan(angles)

        t_cpu = (time.time() - t0) / 5.0

        #
        # GPU
        #
        if CUDA_AVAILABLE:

            stack_gpu = ThinFilmStack(
                wavelengths=wavelengths,
                incident_medium="Air",
                substrate=1.52,
                angle_deg=0.0,
                polarization="unpolarized",
                backend="cuda",
            )

            for i in range(num_layers):

                material = "TiO2" if i % 2 == 0 else "SiO2"

                stack_gpu.add_layer(
                    material,
                    thickness_nm=65.0 if material == "TiO2" else 100.0,
                )

            stack_gpu.angle_scan(angles)

            t0 = time.time()

            for _ in range(5):
                stack_gpu.angle_scan(angles)

            t_gpu = (time.time() - t0) / 5.0

            speedup = t_cpu / t_gpu

            print(
                f"Scenario: {num_layers:4d} layers, "
                f"{num_wl:5d} wavelengths, "
                f"{num_angles:3d} angles"
            )

            print(
                f"  CPU (NumPy): {t_cpu:8.3f} s"
            )

            print(
                f"  GPU (CuPy) : {t_gpu:8.3f} s"
            )

            print(
                f"  Speedup    : {speedup:8.2f}x"
            )

        else:

            print(
                f"Scenario: {num_layers:4d} layers, "
                f"{num_wl:5d} wavelengths, "
                f"{num_angles:3d} angles"
            )

            print(
                f"  CPU (NumPy): {t_cpu:8.3f} s"
            )

            print(
                "  GPU (CuPy) : Not available"
            )

        print("-" * 70)


if __name__ == "__main__":
    run_angle_benchmark()