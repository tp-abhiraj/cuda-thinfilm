import platform
import sys

import numpy as np
import psutil

from cuda_thinfilm.gpu_utils import CUDA_AVAILABLE, cp, get_xp

# CPU
print("CPU:", platform.processor())

# System Memory
ram_gb = psutil.virtual_memory().total / (1024**3)
print(f"System memory: {ram_gb:.2f} GB")

# Operating System
print("Operating system:", platform.platform())

# Python
print("Python version:", sys.version.split()[0])

# NumPy
print("NumPy version:", np.__version__)

# CuPy
if not CUDA_AVAILABLE or cp is None:
    print("CuPy is not available; running in CPU-only mode.")
else:
    print("CuPy version:", cp.__version__)

    # CUDA Runtime Version
    v = cp.cuda.runtime.runtimeGetVersion()
    major = v // 1000
    minor = (v % 1000) // 10
    print(f"CUDA version: {major}.{minor}")

    # GPU
    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = props["name"].decode()
    gpu_mem_gb = props["totalGlobalMem"] / (1024**3)

    print("GPU:", gpu_name)
    print(f"GPU memory: {gpu_mem_gb:.2f} GB")

# Array backend info
xp = get_xp(use_cuda=False)
print("Default CPU array backend:", xp.__name__)
