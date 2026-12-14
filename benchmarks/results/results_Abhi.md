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
| 10 | 10000 | 17.91 | 1.81 | 1.11 | 6.47 | 21.55 | 16.13 | 1.63 | 3.33 |
| 25 | 10000 | 52.62 | 2.92 | 2.83 | 11.13 | 56.44 | 18.58 | 1.03 | 5.07 |
| 50 | 10000 | 93.00 | 8.68 | 4.69 | 20.11 | 98.59 | 19.83 | 1.85 | 4.90 |
| 100 | 10000 | 175.09 | 10.07 | 9.28 | 38.02 | 188.41 | 18.87 | 1.09 | 4.96 |
| 200 | 10000 | 331.65 | 20.31 | 18.22 | 68.25 | 375.64 | 18.20 | 1.11 | 5.50 |
| 500 | 10000 | 860.07 | 50.69 | 44.98 | 160.68 | 925.59 | 19.12 | 1.13 | 5.76 |
| 1000 | 10000 | 1657.45 | 122.62 | 89.63 | 342.12 | 1855.95 | 18.49 | 1.37 | 5.42 |

### wavelength_scan

| Layers | N_lambda | CPU 1-thread NumPy (ms) | CPU all-core compiled (ms) | GPU kernel (ms) | GPU end-to-end (ms) | CPU end-to-end (ms) | Speed-up kernel vs 1T | Speed-up kernel vs all-core | Speed-up end-to-end |
|---|---|---|---|---|---|---|---|---|---|
| 50 | 100 | 3.40 | 0.13 | 0.92 | 2.92 | 4.26 | 3.69 | 0.15 | 1.46 |
| 50 | 300 | 5.04 | 0.16 | 0.89 | 3.05 | 5.83 | 5.65 | 0.18 | 1.91 |
| 50 | 1000 | 11.50 | 0.50 | 0.91 | 3.67 | 10.95 | 12.60 | 0.54 | 2.98 |
| 50 | 3000 | 20.82 | 1.47 | 1.65 | 6.61 | 25.07 | 12.61 | 0.89 | 3.80 |
| 50 | 10000 | 94.08 | 4.97 | 4.73 | 18.01 | 94.77 | 19.88 | 1.05 | 5.26 |
| 50 | 30000 | 308.34 | 14.95 | 13.02 | 48.98 | 332.72 | 23.68 | 1.15 | 6.79 |
| 50 | 100000 | 2231.08 | 51.32 | 42.67 | 238.52 | 2492.94 | 52.29 | 1.20 | 10.45 |