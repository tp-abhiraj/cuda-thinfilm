"""
Figure 2 (revised manuscript) - Broadband multilayer anti-reflection coating
============================================================================
Panel (a): reflectance of uncoated glass, a single quarter-wave MgF2 layer (the
           starting/reference design) and a six-layer MgF2/(TiO2/SiO2)^2/TiO2 design whose
           thicknesses were optimised with ThinFilmStack.optimize (differential evolution,
           merit function Eq. (87): mean of R^2 over 400-800 nm).
Panel (b): refractive-index profile n(z) at 550 nm of the optimised design.

Run from the repository root:
    python demonstration/fig1_antireflection_multilayer.py
Output: demonstration/fig2_antireflection_multilayer.pdf / .png and a JSON summary.
"""

import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from cuda_thinfilm import ThinFilmStack  # noqa: E402
from cuda_thinfilm.materials import get_nk  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "legend.fontsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    }
)

OUT = os.path.dirname(os.path.abspath(__file__))
wl = np.linspace(400.0, 800.0, 401)
band = (400.0, 800.0)
n_sub = 1.52
lam0 = 550.0


def new_stack():
    return ThinFilmStack(
        wavelengths=wl,
        incident_medium="Air",
        substrate=n_sub,
        angle_deg=0.0,
        polarization="unpolarized",
        backend="auto",
    )


# uncoated
bare = new_stack()
R_bare = bare.calculate()[0]

# single quarter-wave MgF2 (reference / starting design)
n_mgf2 = float(get_nk("MgF2", np.array([lam0]))[0][0])
d_qw = lam0 / (4.0 * n_mgf2)
single = new_stack()
single.add_layer("MgF2", thickness_nm=d_qw)
R_single = single.calculate()[0]

# six-layer design, first layer = air side
materials = ["MgF2", "TiO2", "SiO2", "TiO2", "SiO2", "TiO2"]
start = [d_qw, 20.0, 40.0, 30.0, 40.0, 15.0]
multi = new_stack()
for m, d in zip(materials, start):
    multi.add_layer(m, thickness_nm=d)
res = multi.optimize(
    target="anti_reflection",
    wavelength_range=band,
    method="differential_evolution",
    bounds=[(2.0, 250.0)] * len(materials),
    seed=3,
    popsize=40,
    maxiter=600,
    tol=1e-12,
    polish=False,
)
R_multi = multi.calculate()[0]
d_opt = [layer["thickness_nm"] for layer in multi.layers]


def mean_R(R):
    return float(np.mean(R))


def merit(R):  # Eq. (87), R as a fraction
    return float(np.mean((np.asarray(R) / 100.0) ** 2))


summary = {
    "band_nm": band,
    "mean_R_percent": {
        "uncoated": mean_R(R_bare),
        "single_MgF2": mean_R(R_single),
        "six_layer_optimised": mean_R(R_multi),
    },
    "max_R_percent_in_band": {
        "single_MgF2": float(R_single.max()),
        "six_layer_optimised": float(R_multi.max()),
    },
    "merit_Eq87": {"single_MgF2": merit(R_single), "six_layer_optimised": merit(R_multi)},
    "materials_air_to_substrate": materials,
    "optimised_thickness_nm": d_opt,
    "single_MgF2_thickness_nm": d_qw,
    "optimizer": {"method": "differential_evolution", "seed": 3, "popsize": 40, "maxiter": 600, "result": res},
}
print(json.dumps(summary, indent=2, default=str))
with open(os.path.join(OUT, "fig2_antireflection_multilayer.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=str)

# ---------------- figure ----------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 3.4), gridspec_kw={"width_ratios": [1.45, 1]})
ax.plot(wl, R_bare, "--", color="#555555", lw=1.5, label=f"Uncoated glass (n = {n_sub})")
ax.plot(wl, R_single, color="#d98c1f", lw=1.6, label=f"Single MgF$_2$ layer ({d_qw:.0f} nm)")
lab = "MgF$_2$/TiO$_2$/SiO$_2$/..."
ax.plot(wl, R_multi, color="#1a6faf", lw=2.0, label=f"Optimised 6-layer {lab}")
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Reflectance (%)")
ax.set_xlim(*band)
ax.set_ylim(0, 6.6)
ax.legend(loc="upper center", framealpha=0.95, ncol=1, bbox_to_anchor=(0.5, 1.0))
ax.text(0.01, -0.22, "(a)", transform=ax.transAxes, fontsize=11)

# index profile at 550 nm
z = [0.0]
n_prof = []
for m, d in zip(materials, d_opt):
    n_val = float(get_nk(m, np.array([lam0]))[0][0])
    n_prof.append(n_val)
    z.append(z[-1] + d)
zz, nn = [-20.0, 0.0], [1.0, 1.0]
for j in range(len(materials)):
    zz += [z[j], z[j + 1]]
    nn += [n_prof[j], n_prof[j]]
zz += [z[-1], z[-1] + 40.0]
nn += [n_sub, n_sub]
bx.plot(zz, nn, color="#1a6faf", lw=1.8)
for j, m in enumerate(materials):
    bx.text(0.5 * (z[j] + z[j + 1]), n_prof[j] + 0.04, m.replace("2", "$_2$"), ha="center", fontsize=8)
bx.text(-10, 1.04, "Air", ha="center", fontsize=8)
bx.text(z[-1] + 20, n_sub + 0.04, "Glass", ha="center", fontsize=8)
bx.set_xlabel("Depth z (nm)")
bx.set_ylabel("n at 550 nm")
bx.set_ylim(0.9, max(n_prof) + 0.25)
bx.text(0.01, -0.22, "(b)", transform=bx.transAxes, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_antireflection_multilayer.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fig2_antireflection_multilayer.png"), dpi=300, bbox_inches="tight")
print("saved")
