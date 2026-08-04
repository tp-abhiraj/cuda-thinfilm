"""
Figure 5 – Coherence and Thick-Substrate Modelling
====================================================
Two-panel figure:
  Panel (a): Coherent vs. incoherent vs. analytical R(λ) for a glass plate
  Panel (b): Zoom near 550 nm showing fringe washing

Output: fig5_coherence.pdf  +  fig5_coherence.png
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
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

# ── Parameters ───────────────────────────────────────────────────────────────
n_air       = 1.00027
n_glass     = 1.5
wls_broad   = np.linspace(400, 800, 2000)   # dense grid — coherent fringes need this
wls_zoom    = np.linspace(540, 560, 500)
sub_um      = 1000.0   # 1 mm glass substrate

# ── Analytical two-surface incoherent limit ──────────────────────────────────
R01 = ((n_air - n_glass) / (n_air + n_glass)) ** 2
R12 = R01
R_analytical_frac = R01 + ((1 - R01) ** 2 * R12) / (1 - R01 * R12)
R_analytical_pct  = R_analytical_frac * 100.0

print("=== Fig 5: Coherence Demo ===")
print(f"R01 (single interface)   : {R01*100:.4f}%")
print(f"R_analytical (two-surf.) : {R_analytical_pct:.4f}%")

# ── Coherent model (full wavelength) ─────────────────────────────────────────
# For a plain substrate with no added layers, coherent = single Fresnel surface
# To show fringes, we model the glass as an explicit thick layer
def make_coherent_stack(wls):
    s = ThinFilmStack(
        wavelengths=wls,
        incident_medium=n_air,
        substrate=n_air,           # exit medium = air
        angle_deg=0.0,
        polarization="unpolarized",
    )
    # Represent 1 mm glass as one thick layer (coherent — will show dense fringes)
    s.add_layer(n_glass, thickness_nm=sub_um * 1000.0)
    return s

stack_coh = make_coherent_stack(wls_broad)
R_coh, _, _ = stack_coh.calculate()

# ── Incoherent model ─────────────────────────────────────────────────────────
def make_incoherent_stack(wls):
    s = ThinFilmStack(
        wavelengths=wls,
        incident_medium=n_air,
        substrate=n_glass,
        angle_deg=0.0,
        polarization="unpolarized",
    )
    return s

stack_inc = make_incoherent_stack(wls_broad)
R_inc, _, _ = stack_inc.calculate(
    coherence="single_substrate_incoherent",
    substrate_thickness_um=sub_um,
    backside_medium=n_air,
)

# Zoom versions
stack_coh_z = make_coherent_stack(wls_zoom)
R_coh_z, _, _ = stack_coh_z.calculate()

stack_inc_z = make_incoherent_stack(wls_zoom)
R_inc_z, _, _ = stack_inc_z.calculate(
    coherence="single_substrate_incoherent",
    substrate_thickness_um=sub_um,
    backside_medium=n_air,
)

# Validation
simulated_frac = R_inc[np.argmin(np.abs(wls_broad - 550))] / 100.0
difference = abs(simulated_frac - R_analytical_frac)
print(f"Incoherent R at 550 nm   : {simulated_frac*100:.6f}%")
print(f"Analytical R             : {R_analytical_pct:.6f}%")
print(f"Absolute difference      : {difference:.2e}")
assert difference < 1e-4, f"Difference {difference} exceeds tolerance"
print("[OK] Incoherent model validated against analytical limit")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

# Panel (a) — full spectrum
ax1.plot(wls_broad, R_coh, color="#a8c4e0", lw=0.6, alpha=0.8,
         label="Coherent (dense fringes)")
ax1.plot(wls_broad, R_inc, color="#1a6faf", lw=2.2,
         label="Incoherent (simulated)")
ax1.axhline(R_analytical_pct, color="#c0392b", lw=1.6, ls="--",
            label=f"Analytical  = {R_analytical_pct:.4f}%")
ax1.set_xlabel("Wavelength (nm)")
ax1.set_ylabel("Reflectance (%)")
ax1.set_title("(a)", loc="center", y=-0.25)
ax1.set_xlim(wls_broad[0], wls_broad[-1])
ax1.set_ylim(0, R_coh.max() * 1.15)
ax1.legend(loc="upper right", framealpha=0.95)
ax1.text(0.03, 0.08,
         f"Glass n = {n_glass},  thickness = {sub_um/1000:.0f} mm\n"
         f"$n_{{air}}$ = {n_air}",
         transform=ax1.transAxes, fontsize=9,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))

# Panel (b) — zoom near 550 nm
ax2.plot(wls_zoom, R_coh_z, color="#a8c4e0", lw=0.8, alpha=0.9,
         label="Coherent (fringes visible)")
ax2.plot(wls_zoom, R_inc_z, color="#1a6faf", lw=2.2,
         label="Incoherent (flat)")
ax2.axhline(R_analytical_pct, color="#c0392b", lw=1.6, ls="--",
            label=f"Analytical = {R_analytical_pct:.4f}%")
ax2.set_xlabel("Wavelength (nm)")
ax2.set_ylabel("Reflectance (%)")
ax2.set_title("(b)", loc="center", y=-0.25)
ax2.set_xlim(wls_zoom[0], wls_zoom[-1])
ax2.set_ylim(0, R_coh_z.max() * 1.2)
ax2.legend(loc="upper right", framealpha=0.95)

# Validation annotation
ax2.text(0.03, 0.10,
         f"$|R_{{sim}} - R_{{analytical}}|$ < {difference:.0e}",
         transform=ax2.transAxes, fontsize=9,
         bbox=dict(boxstyle="round,pad=0.3", fc="#eaffea", ec="#99cc99", alpha=0.95))

fig.tight_layout()
fig.savefig("demonstration/fig5_coherence.pdf", bbox_inches="tight")
fig.savefig("demonstration/fig5_coherence.png", dpi=1080, bbox_inches="tight")
print("[OK] Saved fig5_coherence.pdf / .png")
