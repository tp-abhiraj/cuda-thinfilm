import time
import numpy as np
from cuda_thinfilm import ThinFilmStack

from cuda_thinfilm.engine import CUDA_AVAILABLE

def run_benchmark():
    print("======================================================================")
    print("                    cuda-thinfilm Performance Benchmark               ")
    print("======================================================================")
    print(f"CUDA Available (CuPy): {CUDA_AVAILABLE}")
    print("Running calculations over different stack sizes and wavelength grids...\n")
    
    # Grid sizes: (num_layers, num_wavelengths)
    scenarios = [
        (500, 10000),      # Small design, typical spectrum
        (600, 20000),     # Large multilayer, high-resolution spectrum
        (700, 30000),    # Highly complex filter stack (500 layers!)
    ]
    
    for num_layers, num_wl in scenarios:
        wavelengths = np.linspace(400, 900, num_wl)
        
        # 1. CPU Backend
        stack_cpu = ThinFilmStack(
            wavelengths=wavelengths,
            incident_medium="Air",
            substrate=1.52,
            angle_deg=45.0,
            polarization="unpolarized",
            backend="cpu"
        )
        # Alternate TiO2 / SiO2 layers
        for i in range(num_layers):
            mat = "TiO2" if i % 2 == 0 else "SiO2"
            stack_cpu.add_layer(mat, thickness_nm=65.0 if mat == "TiO2" else 100.0)
            
        # Benchmark CPU
        # Warmup
        _, _, _ = stack_cpu.calculate()
        
        t0 = time.time()
        for _ in range(5):
            stack_cpu._cache["valid"] = False  # force recalculation
            _, _, _ = stack_cpu.calculate()
        t_cpu = (time.time() - t0) / 5.0
        
        # 2. GPU Backend (if available)
        if CUDA_AVAILABLE:
            stack_gpu = ThinFilmStack(
                wavelengths=wavelengths,
                incident_medium="Air",
                substrate=1.52,
                angle_deg=45.0,
                polarization="unpolarized",
                backend="cuda"
            )
            for i in range(num_layers):
                mat = "TiO2" if i % 2 == 0 else "SiO2"
                stack_gpu.add_layer(mat, thickness_nm=65.0 if mat == "TiO2" else 100.0)
                
            # Warmup
            _, _, _ = stack_gpu.calculate()
            
            t0 = time.time()
            for _ in range(5):
                stack_gpu._cache["valid"] = False
                _, _, _ = stack_gpu.calculate()
            t_gpu = (time.time() - t0) / 5.0
            
            speedup = t_cpu / t_gpu
            print(f"Scenario: {num_layers:4d} layers, {num_wl:5d} wavelengths")
            print(f"  CPU (NumPy): {t_cpu*1000.0:8.2f} ms")
            print(f"  GPU (CuPy) : {t_gpu*1000.0:8.2f} ms")
            print(f"  Speedup    : {speedup:8.1f}x")
        else:
            print(f"Scenario: {num_layers:4d} layers, {num_wl:5d} wavelengths")
            print(f"  CPU (NumPy): {t_cpu*1000.0:8.2f} ms")
            print("  GPU (CuPy) : Not available (install cupy to enable GPU speedups)")
        print("-" * 70)

if __name__ == "__main__":
    run_benchmark()
