"""
Figure 2 – High-Reflectance Bragg Mirror
=========================================
Two-panel figure:
  Panel (a): Reflectance spectrum R(λ) showing stopband
  Panel (b): Electric field intensity |E(z)|² at λ = 600 nm (inside stopband)

Output: fig2_bragg_mirror.pdf  +  fig2_bragg_mirror.png
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from cuda_thinfilm import ThinFilmStack

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 150,
})

# ── Design parameters ─────────────────────────────────────────────────────────
lambda_0   = 600.0   # nm  design wavelength
n_TiO2     = 2.30
n_SiO2     = 1.45
n_sub      = 1.52
n_periods  = 8       # (HL)^8

d_H = lambda_0 / (4 * n_TiO2)   # ~65 nm
d_L = lambda_0 / (4 * n_SiO2)   # ~103 nm

wavelengths = np.linspace(400, 900, 600)

# ── Reflectance spectrum ──────────────────────────────────────────────────────
stack_spec = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate=n_sub,
    angle_deg=0.0,
    polarization="unpolarized",
)
for _ in range(n_periods):
    stack_spec.add_layer("TiO2", thickness_nm=d_H)
    stack_spec.add_layer("SiO2", thickness_nm=d_L)

R, T, A = stack_spec.calculate()

idx_600 = np.argmin(np.abs(wavelengths - lambda_0))
print("=== Fig 2: Bragg Mirror ===")
print(f"Peak reflectance         : {R.max():.2f}% at {wavelengths[R.argmax()]:.1f} nm")
print(f"R at design wavelength   : {R[idx_600]:.2f}%")
print(f"d_H (TiO2)               : {d_H:.1f} nm")
print(f"d_L (SiO2)               : {d_L:.1f} nm")
print(f"Total layers             : {2 * n_periods}")

# ── Field distribution at λ = 600 nm ─────────────────────────────────────────
stack_field = ThinFilmStack(
    wavelengths=np.array([lambda_0]),
    incident_medium="Air",
    substrate=n_sub,
    angle_deg=0.0,
    polarization="s",
)
for _ in range(n_periods):
    stack_field.add_layer("TiO2", thickness_nm=d_H)
    stack_field.add_layer("SiO2", thickness_nm=d_L)

z, field = stack_field.field_distribution(lambda_0, polarization="s", points_per_layer=80)

# Layer boundaries
thicknesses = ([d_H, d_L] * n_periods)
boundaries  = np.concatenate([[0.0], np.cumsum(thicknesses)])

# ── Figure (two panels) ───────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

# Panel (a) — spectrum
ax1.plot(wavelengths, R, color="#3c2f8a", lw=2.0, label="Reflectance R")
ax1.plot(wavelengths, T, color="#c0392b", lw=1.4, ls="--", label="Transmittance T", alpha=0.7)
ax1.axvline(lambda_0, color="#888888", lw=0.9, ls=":")
ax1.annotate(f"$\\lambda_0$ = {lambda_0:.0f} nm", xy=(lambda_0, 50),
             xytext=(lambda_0 + 25, 52), fontsize=9, color="#555555",
             arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.7))
ax1.set_xlabel("Wavelength (nm)")
ax1.set_ylabel("Reflectance / Transmittance (%)")
ax1.set_title("(a)", loc="center", y=-0.25)
ax1.set_xlim(wavelengths[0], wavelengths[-1])
ax1.set_ylim(-2, 105)
ax1.legend(loc="lower right", framealpha=0.9)
ax1.text(0.03, 0.95, f"Peak R = {R.max():.1f}%\nat {wavelengths[R.argmax()]:.0f} nm",
         transform=ax1.transAxes, fontsize=9, va="top",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))

# Panel (b) — field distribution
for i in range(2 * n_periods):
    color = "#f5c97a" if i % 2 == 0 else "#a8d1f0"
    ax2.axvspan(boundaries[i], boundaries[i + 1], color=color, alpha=0.45)

ax2.plot(z, field, color="#c0392b", lw=1.6, label="|E(z)|²")
ax2.set_xlabel("Depth z (nm)")
ax2.set_ylabel("Normalized field intensity |E(z)|²")
ax2.set_title("(b)", loc="center", y=-0.25)
ax2.set_xlim(z.min(), z.max())
ax2.set_ylim(bottom=0)

patch_H = mpatches.Patch(color="#f5c97a", alpha=0.6, label=f"TiO$_2$  ({d_H:.0f} nm)")
patch_L = mpatches.Patch(color="#a8d1f0", alpha=0.6, label=f"SiO$_2$  ({d_L:.0f} nm)")
ax2.legend(handles=[patch_H, patch_L, ax2.lines[0]], loc="upper right",
           fontsize=9, framealpha=0.9)
ax2.text(0.03, 0.97,
         f"Max |E|² = {field.max():.2f}",
         transform=ax2.transAxes, fontsize=9, va="top",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))

fig.tight_layout()
fig.savefig("demonstration/fig2_bragg_mirror.pdf", bbox_inches="tight")
fig.savefig("demonstration/fig2_bragg_mirror.png", dpi=1080, bbox_inches="tight")
print("[OK] Saved fig2_bragg_mirror.pdf / .png")
