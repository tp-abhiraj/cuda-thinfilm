"""
Multi-coated (multilayer) stack: transmittance vs angle of incidence,
plus code to FIND the angle(s) at which transmittance hits key values
(peak transmittance, and where it crosses a chosen threshold).

Stack (from air, alternating high/low index -> a simple multilayer AR/mirror-type coating):
    Air | TiO2 | SiO2 | TiO2 | SiO2 | TiO2 | SiO2 | Glass substrate
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from cuda_thinfilm import ThinFilmStack

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "multicoated_angle_vs_T.png")

# ---------------------------------------------------------------
# 1. Design wavelength(s). Use one wavelength for a clean T-vs-angle
#    curve; use several if you want to average or compare bands.
# ---------------------------------------------------------------
wavelengths = np.array([550.0])   # nm

# ---------------------------------------------------------------
# 2. Build the MULTI-LAYER (multi-coated) stack
# ---------------------------------------------------------------
stack = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate="Glass",
    angle_deg=0.0,
    polarization="unpolarized",
    backend="auto",
)

# Alternating high-index (TiO2) / low-index (SiO2) layers -> "multi-coated"
layers = [
    ("TiO2", 60),
    ("SiO2", 95),
    ("TiO2", 60),
    ("SiO2", 95),
    ("TiO2", 60),
    ("SiO2", 95),
]
for material, thickness_nm in layers:
    stack.add_layer(material, thickness_nm=thickness_nm)

print("Backend:", stack.backend_info())
print(f"Stack has {len(layers)} coated layers.")

# ---------------------------------------------------------------
# 3. Angle sweep (fine resolution so the "found" angle is accurate)
# ---------------------------------------------------------------
angles = np.linspace(0, 89, 890)   # 0.1 deg steps, avoid exactly 90

result = stack.angle_scan(angles, polarization="unpolarized")
T = result["T"][:, 0]   # transmittance (%) at the design wavelength, for every angle
R = result["R"][:, 0]

# ---------------------------------------------------------------
# 4. FIND the angle(s) of interest from the T(angle) curve
# ---------------------------------------------------------------

# (a) Angle of maximum transmittance
idx_max = np.argmax(T)
angle_at_Tmax = angles[idx_max]
Tmax = T[idx_max]
print(f"\nMax transmittance = {Tmax:.3f}% at angle = {angle_at_Tmax:.2f} deg")

# (b) Angle of minimum transmittance
idx_min = np.argmin(T)
angle_at_Tmin = angles[idx_min]
Tmin = T[idx_min]
print(f"Min transmittance = {Tmin:.3f}% at angle = {angle_at_Tmin:.2f} deg")

# (c) Angle(s) where T crosses a chosen threshold (e.g. 50%)
threshold = 50.0
crossings = []
for i in range(len(angles) - 1):
    if (T[i] - threshold) * (T[i + 1] - threshold) < 0:  # sign change -> crossing
        # linear interpolation between the two sample points
        frac = (threshold - T[i]) / (T[i + 1] - T[i])
        angle_cross = angles[i] + frac * (angles[i + 1] - angles[i])
        crossings.append(angle_cross)

if crossings:
    print(f"Transmittance crosses {threshold}% at angle(s): "
          f"{', '.join(f'{a:.2f} deg' for a in crossings)}")
else:
    print(f"Transmittance never crosses {threshold}% over the scanned range.")

# (d) Angle at which transmittance drops to half of its normal-incidence value
T0 = T[0]
half_T0 = T0 / 2.0
half_crossings = []
for i in range(len(angles) - 1):
    if (T[i] - half_T0) * (T[i + 1] - half_T0) < 0:
        frac = (half_T0 - T[i]) / (T[i + 1] - T[i])
        half_crossings.append(angles[i] + frac * (angles[i + 1] - angles[i]))
if half_crossings:
    print(f"Transmittance drops to half its normal-incidence value "
          f"({half_T0:.2f}%) at angle = {half_crossings[0]:.2f} deg")

# ---------------------------------------------------------------
# 5. Plot with the found angle(s) marked
# ---------------------------------------------------------------
plt.figure(figsize=(6.5, 4.8))
plt.plot(angles, T, color="#1f77b4", lw=2, label="Transmittance")
plt.plot(angles, R, color="#d62728", lw=1.3, ls="--", label="Reflectance", alpha=0.6)

plt.scatter([angle_at_Tmax], [Tmax], color="green", zorder=5,
            label=f"Max T = {Tmax:.1f}% @ {angle_at_Tmax:.1f}°")
for a in crossings:
    plt.axvline(a, color="gray", ls=":", lw=1)
    plt.annotate(f"{a:.1f}°", (a, threshold), textcoords="offset points",
                 xytext=(5, 5), fontsize=8)

plt.xlabel("Angle of incidence (deg)")
plt.ylabel("T / R (%)")
plt.title(f"Multi-coated stack ({len(layers)} layers) — T & R vs angle @ {int(wavelengths[0])} nm")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=150)
plt.show()
print(f"\nSaved plot to {OUTPUT_PATH}")
