"""
Figure 6 – Advanced Photonic Analysis: DBR Microcavity
=======================================================
Two-panel figure:
  Panel (a): Transmittance spectrum showing sharp cavity resonance
  Panel (b): Electric field enhancement |E(z)|² at resonance wavelength

Output: fig6_microcavity.pdf  +  fig6_microcavity.png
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
lambda_cav  = 650.0      # nm  cavity resonance wavelength
n_TiO2      = 2.30
n_SiO2      = 1.45
n_sub       = 1.52
n_periods   = 6          # mirror periods each side

d_H = lambda_cav / (4 * n_TiO2)    # ~70.7 nm
d_L = lambda_cav / (4 * n_SiO2)    # ~112.1 nm
d_C = lambda_cav / (2 * n_SiO2)    # half-wave cavity spacer

wavelengths = np.linspace(580, 720, 3000)   # fine grid for Q factor

# ── Build cavity stack: (HL)^N  C  (LH)^N ───────────────────────────────────
def build_cavity(wls):
    s = ThinFilmStack(
        wavelengths=wls,
        incident_medium="Air",
        substrate=n_sub,
        angle_deg=0.0,
        polarization="unpolarized",
    )
    # Front mirror
    for _ in range(n_periods):
        s.add_layer("TiO2", thickness_nm=d_H)
        s.add_layer("SiO2", thickness_nm=d_L)
    # Cavity spacer (half-wave SiO2)
    s.add_layer("SiO2", thickness_nm=d_C)
    # Back mirror (reversed)
    for _ in range(n_periods):
        s.add_layer("SiO2", thickness_nm=d_L)
        s.add_layer("TiO2", thickness_nm=d_H)
    return s

stack_cav = build_cavity(wavelengths)
R, T, A = stack_cav.calculate()

# ── Cavity metrics ────────────────────────────────────────────────────────────
idx_res = T.argmax()
lambda_res = wavelengths[idx_res]
T_peak = T[idx_res]

# FWHM via half-maximum crossing
half_max = T_peak / 2.0
above = T > half_max
transitions = np.diff(above.astype(int))
left_idx  = np.where(transitions ==  1)[0]
right_idx = np.where(transitions == -1)[0]

if len(left_idx) > 0 and len(right_idx) > 0:
    lambda_L = wavelengths[left_idx[-1]]
    lambda_R = wavelengths[right_idx[0]]
    fwhm     = lambda_R - lambda_L
    Q        = lambda_res / fwhm
else:
    fwhm, Q = np.nan, np.nan
    lambda_L = lambda_res - 0.5
    lambda_R = lambda_res + 0.5

print("=== Fig 6: Microcavity ===")
print(f"Cavity design wavelength : {lambda_cav:.1f} nm")
print(f"Resonance wavelength     : {lambda_res:.2f} nm")
print(f"Peak transmittance       : {T_peak:.2f}%")
print(f"FWHM                     : {fwhm:.4f} nm")
print(f"Q factor                 : {Q:.1f}")
print(f"d_H / d_L / d_C          : {d_H:.1f} / {d_L:.1f} / {d_C:.1f} nm")
print(f"Mirror periods (each)    : {n_periods}")
print(f"Total layers             : {2 * 2 * n_periods + 1}")

# ── Field distribution at resonance ──────────────────────────────────────────
stack_field = build_cavity(np.array([lambda_res]))
z, field = stack_field.field_distribution(lambda_res, polarization="s", points_per_layer=60)

# Build layer list for shading
layer_list = []
for _ in range(n_periods):
    layer_list += [("TiO2", d_H), ("SiO2", d_L)]
layer_list += [("SiO2", d_C)]
for _ in range(n_periods):
    layer_list += [("SiO2", d_L), ("TiO2", d_H)]

boundaries = [0.0]
for _, d in layer_list:
    boundaries.append(boundaries[-1] + d)

# ── Figure ────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

# Panel (a) — transmittance spectrum
ax1.plot(wavelengths, T, color="#1a6faf", lw=1.8, label="Transmittance T")
ax1.plot(wavelengths, R, color="#888888", lw=1.0, ls="--", alpha=0.6, label="Reflectance R")
ax1.axvline(lambda_res, color="#c0392b", lw=1.0, ls=":", alpha=0.8)
ax1.axhline(half_max, color="#aaaaaa", lw=0.7, ls=":")
ax1.annotate(f"$\\lambda_{{res}}$ = {lambda_res:.2f} nm",
             xy=(lambda_res, T_peak * 0.6),
             xytext=(lambda_res + 8, T_peak * 0.55),
             fontsize=9, color="#c0392b",
             arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))
# FWHM arrow
if not np.isnan(fwhm):
    ax1.annotate("", xy=(lambda_R, half_max), xytext=(lambda_L, half_max),
                 arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.0))
    ax1.text((lambda_L + lambda_R) / 2, half_max * 1.08,
             f"FWHM = {fwhm:.3f} nm", ha="center", fontsize=8.5, color="#555555")

ax1.set_xlabel("Wavelength (nm)")
ax1.set_ylabel("Transmittance / Reflectance (%)")
ax1.set_title("(a)", loc="center", y=-0.25)
ax1.set_xlim(wavelengths[0], wavelengths[-1])
ax1.set_ylim(-2, 105)
ax1.legend(loc="upper left", framealpha=0.9)
ax1.text(0.97, 0.97,
         f"Q = {Q:.0f}\nFWHM = {fwhm:.3f} nm\n$T_{{peak}}$ = {T_peak:.1f}%",
         transform=ax1.transAxes, fontsize=9, va="top", ha="right",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.95))

# Panel (b) — field distribution
cavity_start = sum(d for _, d in layer_list[:2 * n_periods])
cavity_end   = cavity_start + d_C

for i, (mat, d) in enumerate(layer_list):
    x0 = boundaries[i]
    x1 = boundaries[i + 1]
    if mat == "TiO2":
        ax2.axvspan(x0, x1, color="#f5c97a", alpha=0.40)
    elif x0 >= cavity_start - 1 and x1 <= cavity_end + 1:
        ax2.axvspan(x0, x1, color="#d4edda", alpha=0.55)   # cavity in green
    else:
        ax2.axvspan(x0, x1, color="#a8d1f0", alpha=0.30)

ax2.plot(z, field, color="#c0392b", lw=1.5, label="|E(z)|²")
ax2.axvspan(cavity_start, cavity_end, color="#27ae60", alpha=0.18,
            label=f"Cavity spacer ({d_C:.0f} nm)")
ax2.set_xlabel("Depth z (nm)")
ax2.set_ylabel("Normalized field intensity |E(z)|²")
ax2.set_title("(b)", loc="center", y=-0.25)
ax2.set_xlim(z.min(), z.max())
ax2.set_ylim(bottom=0)

patch_H = mpatches.Patch(color="#f5c97a", alpha=0.6, label=f"TiO$_2$ ({d_H:.0f} nm)")
patch_L = mpatches.Patch(color="#a8d1f0", alpha=0.5, label=f"SiO$_2$ ({d_L:.0f} nm)")
patch_C = mpatches.Patch(color="#27ae60", alpha=0.35, label=f"Cavity  ({d_C:.0f} nm)")
ax2.legend(handles=[patch_H, patch_L, patch_C, ax2.lines[0]],
           loc="upper right", fontsize=8.5, framealpha=0.9)
ax2.text(0.03, 0.97,
         f"Max |E|² = {field.max():.1f}",
         transform=ax2.transAxes, fontsize=9, va="top",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))

fig.tight_layout()
fig.savefig("demonstration/fig6_microcavity.pdf", bbox_inches="tight")
fig.savefig("demonstration/fig6_microcavity.png", dpi=1080, bbox_inches="tight")
print("[OK] Saved fig6_microcavity.pdf / .png")
