"""
Example: two-layer antireflection (AR) coating on glass, and its
transmittance as a function of incidence angle.

Stack (light travels top -> bottom):
    Air (incident medium)
    MgF2   100 nm   (low index)
    TiO2    60 nm   (high index)
    Glass (substrate, semi-infinite)

Two things are computed:
  1. T vs. angle at a single design wavelength (550 nm), for s-, p-,
     and unpolarized light.
  2. A full T(wavelength, angle) map using scan_angle_wavelength(),
     which is handy for seeing how the AR band shifts/degrades off-axis.
"""

import numpy as np
import matplotlib.pyplot as plt

from cuda_thinfilm import ThinFilmStack, scan_angle_wavelength

# ---------------------------------------------------------------
# 1) Build the stack
# ---------------------------------------------------------------
wavelengths_nm = np.linspace(400, 800, 401)   # visible band

stack = ThinFilmStack(
    wavelengths=wavelengths_nm,
    incident_medium="Air",
    substrate="Glass",
    angle_deg=0.0,          # will be overwritten in the angle loop
    polarization="unpolarized",
    backend="auto",         # uses GPU if CuPy/CUDA is available, else CPU
)

stack.add_layer("MgF2", thickness_nm=100.0)   # low-index quarter-wave-ish layer
stack.add_layer("TiO2", thickness_nm=60.0)    # high-index layer

# ---------------------------------------------------------------
# 2) Transmittance vs. angle at a fixed design wavelength
# ---------------------------------------------------------------
design_wavelength_nm = 550.0
wl_idx = np.argmin(np.abs(wavelengths_nm - design_wavelength_nm))

angles_deg = np.linspace(0, 80, 81)   # 0 -> 80 deg, avoid exactly 90 deg (grazing)

T_s = np.empty_like(angles_deg)
T_p = np.empty_like(angles_deg)
T_u = np.empty_like(angles_deg)

for pol, T_out in (("s", T_s), ("p", T_p), ("unpolarized", T_u)):
    stack.polarization = pol
    for i, ang in enumerate(angles_deg):
        stack.angle_deg = ang
        R, T, A = stack.calculate()          # R, T, A are % spectra over wavelengths_nm
        T_out[i] = T[wl_idx]

# ---------------------------------------------------------------
# 3) Full T(wavelength, angle) map (also gives R, A, and ellipsometric psi/delta)
# ---------------------------------------------------------------
scan_angles_deg = np.linspace(0, 70, 36)
result = scan_angle_wavelength(
    stack,
    wavelengths=wavelengths_nm,
    angles_deg=scan_angles_deg,
    polarization="unpolarized",
)
T_map = result["T"]          # shape (n_angles, n_wavelengths), in %

# ---------------------------------------------------------------
# 4) Plot
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
ax.plot(angles_deg, T_s, label="s-pol")
ax.plot(angles_deg, T_p, label="p-pol")
ax.plot(angles_deg, T_u, label="unpolarized", linewidth=2, color="k")
ax.set_xlabel("Angle of incidence (deg)")
ax.set_ylabel(f"Transmittance at {design_wavelength_nm:.0f} nm (%)")
ax.set_title("MgF2/TiO2 AR coating on glass")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
extent = [wavelengths_nm.min(), wavelengths_nm.max(),
          scan_angles_deg.min(), scan_angles_deg.max()]
im = ax.imshow(T_map, origin="lower", aspect="auto", extent=extent,
               vmin=0, vmax=100, cmap="viridis")
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Angle of incidence (deg)")
ax.set_title("Transmittance map T(lambda, theta)")
fig.colorbar(im, ax=ax, label="T (%)")

fig.tight_layout()
fig.savefig("ar_coating_angle_scan.png", dpi=150)
print("Saved ar_coating_angle_scan.png")

# Quick text summary
print(f"\nT (unpolarized) at {design_wavelength_nm:.0f} nm:")
for ang in (0, 20, 40, 60, 80):
    idx = np.argmin(np.abs(angles_deg - ang))
    print(f"  theta = {ang:2d} deg -> T = {T_u[idx]:6.2f} %")
