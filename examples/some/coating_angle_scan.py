"""
Example: multilayer AR coating, transmittance vs angle of incidence.

Stack (from air):
    Air | TiO2 (80 nm) | MgF2 (110 nm) | Glass substrate

Computes T(theta) at a fixed design wavelength by scanning angle of
incidence and plots incidence angle (x) vs transmittance (y).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from cuda_thinfilm import ThinFilmStack

# Save output next to this script, regardless of where it's run from
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "angle_vs_transmittance.png")

# 1. Wavelength grid (nm) -- only need the design wavelength, but keep
#    a small grid so ellipsometry/others don't choke on a 1-point array.
wavelengths = np.array([550.0])   # design wavelength = 550 nm

# 2. Build the stack
stack = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate="Glass",
    angle_deg=0.0,
    polarization="unpolarized",
    backend="auto",
)
stack.add_layer("TiO2", thickness_nm=80)
stack.add_layer("MgF2", thickness_nm=110)

print("Backend:", stack.backend_info())

# 3. Angle sweep
angles = np.linspace(0, 80, 81)   # degrees, 0-80 deg

result = stack.angle_scan(angles, polarization="unpolarized")
# result["T"] has shape (len(angles), len(wavelengths))
T = result["T"][:, 0]   # transmittance (%) at 550 nm for every angle
R = result["R"][:, 0]

# 4. Plot: incidence angle vs transmittance
plt.figure(figsize=(6, 4.5))
plt.plot(angles, T, color="#1f77b4", lw=2, label="Transmittance")
plt.plot(angles, R, color="#d62728", lw=1.5, ls="--", label="Reflectance")
plt.xlabel("Angle of incidence (deg)")
plt.ylabel("T / R (%)")
plt.title("TiO2/MgF2 AR coating on glass @ 550 nm")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=150)
plt.show()
print(f"Saved plot to {OUTPUT_PATH}")
print("T(0 deg) =", T[0], "  T(60 deg) =", T[np.argmin(abs(angles-60))])