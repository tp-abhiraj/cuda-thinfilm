# cuda-thinfilm benchmark

```
{
  "host": "Abhi",
  "os": "Windows 10 (AMD64)",
  "python": "3.11.9",
  "numpy": "2.4.6",
  "cuda_thinfilm": "1.1.0",
  "cpu": "AMD Ryzen 5 4600H with Radeon Graphics",
  "cpu_logical_cores": 12,
  "cpu_all_core_baseline": "Numba 0.68.1 compiled kernel, 12 threads",
  "cupy": "14.2.0",
  "gpu": "NVIDIA GeForce GTX 1650",
  "gpu_compute_capability": "7.5",
  "gpu_memory_GB": 4.29,
  "gpu_SMs": 14,
  "cuda_runtime": 12090,
  "cuda_driver": 13040
}
```

### layer_scan

| Layers | N_lambda | CPU 1-thread NumPy (ms) | CPU all-core compiled (ms) | GPU kernel (ms) | GPU end-to-end (ms) | CPU end-to-end (ms) | Speed-up kernel vs 1T | Speed-up kernel vs all-core | Speed-up end-to-end |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 10000 | 18.63 | 1.08 | 12.35 | 9.09 | 20.92 | 1.51 | 0.09 | 2.30 |
| 25 | 10000 | 42.88 | 2.57 | 3.17 | 22.04 | 51.01 | 13.52 | 0.81 | 2.31 |
| 50 | 10000 | 85.55 | 5.17 | 22.87 | 39.18 | 104.86 | 3.74 | 0.23 | 2.68 |
| 100 | 10000 | 187.82 | 10.67 | 12.00 | 63.91 | 206.40 | 15.65 | 0.89 | 3.23 |
| 200 | 10000 | 377.00 | 28.43 | 21.75 | 124.33 | 449.33 | 17.34 | 1.31 | 3.61 |
| 500 | 10000 | 890.55 | 66.22 | 44.86 | 341.70 | 1073.61 | 19.85 | 1.48 | 3.14 |
| 1000 | 10000 | 1676.37 | 124.84 | 89.67 | 614.63 | 1918.24 | 18.70 | 1.39 | 3.12 |

### wavelength_scan

| Layers | N_lambda | CPU 1-thread NumPy (ms) | CPU all-core compiled (ms) | GPU kernel (ms) | GPU end-to-end (ms) | CPU end-to-end (ms) | Speed-up kernel vs 1T | Speed-up kernel vs all-core | Speed-up end-to-end |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 100 | 3.28 | 0.10 | 0.91 | 14.71 | 4.30 | 3.62 | 0.11 | 0.29 |
| 50 | 300 | 4.99 | 0.17 | 0.89 | 14.80 | 5.81 | 5.58 | 0.19 | 0.39 |
| 50 | 1000 | 11.54 | 0.50 | 0.88 | 14.97 | 10.89 | 13.08 | 0.57 | 0.73 |
| 50 | 3000 | 20.87 | 1.47 | 4.49 | 20.99 | 23.76 | 4.65 | 0.33 | 1.13 |
| 50 | 10000 | 84.47 | 5.03 | 6.11 | 29.49 | 92.71 | 13.82 | 0.82 | 3.14 |
| 50 | 30000 | 346.60 | 16.06 | 17.23 | 60.06 | 329.20 | 20.12 | 0.93 | 5.48 |
| 50 | 100000 | 2377.60 | 53.47 | 42.46 | 189.23 | 2516.66 | 56.00 | 1.26 | 13.30 |