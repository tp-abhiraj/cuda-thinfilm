"""
Figure 1 – Broadband Anti-Reflection Coating
=============================================
Produces a two-panel publication figure:
  Panel (a): Reflectance spectra — uncoated glass vs. single-layer MgF2 AR coating
  Panel (b): Table-style inset summarising key design parameters

Output: fig1_antireflection.pdf  +  fig1_antireflection.png
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

from cuda_thinfilm import ThinFilmStack

# ── Style ────────────────────────────────────────────────────────────────────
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

# ── Parameters ───────────────────────────────────────────────────────────────
wavelengths   = np.linspace(400, 700, 300)
n_substrate   = 1.52          # borosilicate glass
n_MgF2        = 1.38          # MgF2 at 550 nm
lambda_design = 550.0         # nm
d_QW          = lambda_design / (4 * n_MgF2)   # quarter-wave thickness

# ── Uncoated glass ───────────────────────────────────────────────────────────
stack_bare = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate=n_substrate,
    angle_deg=0.0,
    polarization="unpolarized",
)
R_bare, _, _ = stack_bare.calculate()

# ── Single-layer MgF2 AR coating ─────────────────────────────────────────────
stack_ar = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate=n_substrate,
    angle_deg=0.0,
    polarization="unpolarized",
)
stack_ar.add_layer("MgF2", thickness_nm=d_QW)
R_ar, _, _ = stack_ar.calculate()

# ── Key numbers for annotation ────────────────────────────────────────────────
idx_550 = np.argmin(np.abs(wavelengths - 550))
R_bare_550  = R_bare[idx_550]
R_ar_550    = R_ar[idx_550]
R_ar_min    = R_ar.min()
wl_ar_min   = wavelengths[R_ar.argmin()]
R_bare_mean = R_bare.mean()
R_ar_mean   = R_ar.mean()

print("=== Fig 1: Anti-Reflection Coating ===")
print(f"Uncoated R at 550 nm     : {R_bare_550:.4f} %")
print(f"AR-coated R at 550 nm    : {R_ar_550:.4f} %")
print(f"AR-coated R minimum      : {R_ar_min:.4f} % at {wl_ar_min:.1f} nm")
print(f"Mean R (bare)            : {R_bare_mean:.4f} %")
print(f"Mean R (coated)          : {R_ar_mean:.4f} %")
print(f"Quarter-wave thickness   : {d_QW:.1f} nm")

# ── Figure ───────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(7.0, 4.2))
gs  = gridspec.GridSpec(1, 1, figure=fig)
ax  = fig.add_subplot(gs[0])

ax.plot(wavelengths, R_bare, color="#555555", lw=1.8, ls="--",
        label=f"Uncoated glass (n = {n_substrate})")
ax.plot(wavelengths, R_ar,   color="#1a6faf", lw=2.0,
        label=f"MgF$_2$ AR coating ({d_QW:.0f} nm, n = {n_MgF2})")

ax.axvline(lambda_design, color="#aaaaaa", lw=0.8, ls=":")
ax.annotate(f"$\\lambda_0$ = {lambda_design:.0f} nm",
            xy=(lambda_design, R_ar_550),
            xytext=(lambda_design + 18, R_ar_550 + 0.6),
            fontsize=9, color="#444444",
            arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.8))

# Highlight minimum
ax.plot(wl_ar_min, R_ar_min, "o", color="#1a6faf", ms=5, zorder=5)
ax.annotate(f"R$_{{min}}$ = {R_ar_min:.2f}%\nat {wl_ar_min:.0f} nm",
            xy=(wl_ar_min, R_ar_min),
            xytext=(wl_ar_min - 70, R_ar_min + 1.0),
            fontsize=9, color="#1a6faf",
            arrowprops=dict(arrowstyle="->", color="#1a6faf", lw=0.9))

ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Reflectance (%)")
ax.set_title("(a) Broadband Anti-Reflection Coating — MgF$_2$/Glass", loc="left", y=-0.25)
ax.set_xlim(wavelengths[0], wavelengths[-1])
ax.set_ylim(-0.3, 5.5)
ax.legend(loc="upper right", framealpha=0.9)

# Parameter table inset
"""table_data = [
    ["Substrate index",        f"{n_substrate}"],
    ["Coating material",       "MgF$_2$"],
    ["Coating index",          f"{n_MgF2}"],
    ["Design wavelength",      f"{lambda_design:.0f} nm"],
    ["Layer thickness",        f"{d_QW:.1f} nm"],
    ["R at 550 nm (coated)",   f"{R_ar_550:.3f}%"],
    ["R at 550 nm (bare)",     f"{R_bare_550:.3f}%"],
]
col_labels = ["Parameter", "Value"]
ax_inset = ax.inset_axes([0.02, 0.42, 0.38, 0.52])
ax_inset.axis("off")
tbl = ax_inset.table(
    cellText=table_data,
    colLabels=col_labels,
    loc="center",
    cellLoc="left",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(7.5)
tbl.scale(1, 1.18)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#e8e8e8")
    else:
        cell.set_facecolor("#f8f8f8" if r % 2 == 0 else "white")"""

fig.tight_layout()
fig.savefig("demonstration/fig1_antireflection_without_table.pdf", bbox_inches="tight")
fig.savefig("demonstration/fig1_antireflection_without_table.png", dpi=2160, bbox_inches="tight")
print("[OK] Saved fig1_antireflection_without_table.pdf / .png")
