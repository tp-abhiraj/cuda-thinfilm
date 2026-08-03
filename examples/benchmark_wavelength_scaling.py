import time
import numpy as np
from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.engine import CUDA_AVAILABLE


def run_wavelength_benchmark():

    print("=" * 70)
    print("        cuda-thinfilm Wavelength Scaling Benchmark")
    print("=" * 70)
    print(f"CUDA Available (CuPy): {CUDA_AVAILABLE}\n")

    wavelength_counts = [10000, 20000, 30000, 40000, 50000]
    num_layers = 50

    for num_wl in wavelength_counts:

        wavelengths = np.linspace(400, 900, num_wl)

        #
        # CPU Backend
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
        stack_cpu.calculate()

        t0 = time.time()

        for _ in range(5):
            stack_cpu._cache["valid"] = False
            stack_cpu.calculate()

        t_cpu = (time.time() - t0) / 5.0

        #
        # GPU Backend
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

            stack_gpu.calculate()

            t0 = time.time()

            for _ in range(5):
                stack_gpu._cache["valid"] = False
                stack_gpu.calculate()

            t_gpu = (time.time() - t0) / 5.0

            speedup = t_cpu / t_gpu

            print(
                f"Wavelengths: {num_wl:6d}"
            )

            print(
                f"  CPU (NumPy): {t_cpu*1000:8.2f} ms"
            )

            print(
                f"  GPU (CuPy) : {t_gpu*1000:8.2f} ms"
            )

            print(
                f"  Speedup    : {speedup:8.2f}x"
            )

        else:

            print(
                f"Wavelengths: {num_wl:6d}"
            )

            print(
                f"  CPU (NumPy): {t_cpu*1000:8.2f} ms"
            )

            print(
                "  GPU (CuPy) : Not available"
            )

        print("-" * 70)


if __name__ == "__main__":
    run_wavelength_benchmark()