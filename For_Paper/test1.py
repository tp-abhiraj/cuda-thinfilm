import numpy as np
from cuda_thinfilm import ThinFilmStack

wavelengths = np.linspace(400, 900, 1000)

stack = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate=1.52,
    angle_deg=0,
    polarization="unpolarized",
    backend="auto",
)

stack.add_layer("TiO2", thickness_nm=80)
stack.add_layer("SiO2", thickness_nm=120)

R, T, A = stack.calculate()
print("=== Test: Basic Thin Film Stack ===")
print(f"R at 550 nm: {R[np.argmin(np.abs(wavelengths - 550))]:.2f}%")   
print(f"T at 550 nm: {T[np.argmin(np.abs(wavelengths - 550))]:.2f}%")   
print(f"A at 550 nm: {A[np.argmin(np.abs(wavelengths - 550))]:.2f}%")