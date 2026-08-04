"""
Figure 3 – Rugate / Graded-Index Filter
=========================================
Two-panel figure:
  Panel (a): Refractive-index profile n(z) for rugate vs. discrete stack
  Panel (b): Reflectance spectra R(λ) comparing rugate vs. abrupt multilayer

Output: fig3_rugate_filter.pdf  +  fig3_rugate_filter.png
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

# ── Rugate parameters ─────────────────────────────────────────────────────────
n_mean      = 1.80
delta_n     = 0.40          # index amplitude (n_high = 2.2, n_low = 1.4)
n_high      = n_mean + delta_n
n_low       = n_mean - delta_n
n_periods   = 6
lambda_stop = 700.0         # nm  target stopband centre
Lambda      = lambda_stop / (2 * n_mean)   # modulation period
total_thick = n_periods * Lambda
num_slices  = 200

wavelengths = np.linspace(400, 1000, 601)

# ── Rugate stack ──────────────────────────────────────────────────────────────
stack_rugate = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate=1.52,
)
stack_rugate.add_rugate_layer(
    n_mean=n_mean,
    delta_n=2 * delta_n,
    thickness_nm=total_thick,
    num_slices=num_slices,
    num_periods=n_periods,
)
R_rug, _, _ = stack_rugate.calculate()

# ── Equivalent discrete (HL)^N stack ─────────────────────────────────────────
d_H = Lambda / 2
d_L = Lambda / 2
stack_disc = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium="Air",
    substrate=1.52,
)
for _ in range(n_periods):
    stack_disc.add_layer(n_high, thickness_nm=d_H)
    stack_disc.add_layer(n_low,  thickness_nm=d_L)

R_disc, _, _ = stack_disc.calculate()

# ── n(z) profile ─────────────────────────────────────────────────────────────
z_profile   = np.linspace(0, total_thick, 500)
n_rugate_z  = n_mean + delta_n * np.cos(2 * np.pi * z_profile / Lambda)

# Discrete step profile
z_disc_list, n_disc_list = [], []
for i in range(n_periods):
    z0 = i * Lambda
    z_disc_list += [z0, z0 + d_H, z0 + d_H, z0 + Lambda]
    n_disc_list += [n_high, n_high, n_low, n_low]

z_disc   = np.array(z_disc_list)
n_disc_p = np.array(n_disc_list)

print("=== Fig 3: Rugate Filter ===")
print(f"Modulation period Lambda : {Lambda:.1f} nm")
print(f"Total thickness          : {total_thick:.1f} nm  ({n_periods} periods)")
print(f"n_mean / delta_n         : {n_mean} / {delta_n}")
print(f"Rugate peak R            : {R_rug.max():.2f}% at {wavelengths[R_rug.argmax()]:.1f} nm")
print(f"Discrete peak R          : {R_disc.max():.2f}% at {wavelengths[R_disc.argmax()]:.1f} nm")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

# Panel (a) — index profile
ax1.plot(z_profile, n_rugate_z, color="#1a6faf", lw=1.8, label="Rugate profile")
ax1.plot(z_disc,    n_disc_p,   color="#c0392b", lw=1.4, ls="--",
         label="Discrete (HL)$^N$ stack")
ax1.set_xlabel("Depth z (nm)")
ax1.set_ylabel("Refractive index n(z)")
ax1.set_title("(a)", loc="center", y=-0.25)
ax1.set_xlim(0, total_thick)
ax1.set_ylim(n_low - 0.15, n_high + 0.15)
ax1.legend(loc="upper right", framealpha=0.9)
ax1.text(0.03, 0.10,
         f"$n_{{mean}}$ = {n_mean},  $\\Delta n$ = {delta_n}\n"
         f"$\\Lambda$ = {Lambda:.1f} nm,  {n_periods} periods",
         transform=ax1.transAxes, fontsize=9,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))

# Panel (b) — spectra
ax2.plot(wavelengths, R_rug,  color="#1a6faf", lw=2.0, label="Rugate filter")
ax2.plot(wavelengths, R_disc, color="#c0392b", lw=1.6, ls="--", label="Discrete (HL)$^N$ stack")
ax2.axvline(lambda_stop, color="#999999", lw=0.8, ls=":")
ax2.annotate(f"$\\lambda_{{stop}}$ = {lambda_stop:.0f} nm",
             xy=(lambda_stop, 20), xytext=(lambda_stop + 30, 22),
             fontsize=9, color="#555555",
             arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.7))
ax2.set_xlabel("Wavelength (nm)")
ax2.set_ylabel("Reflectance (%)")
ax2.set_title("(b)", loc="center", y=-0.25)
ax2.set_xlim(wavelengths[0], wavelengths[-1])
ax2.set_ylim(-2, 102)
ax2.legend(loc="upper left", framealpha=0.9)

fig.tight_layout()
fig.savefig("demonstration/fig3_rugate_filter.pdf", bbox_inches="tight")
fig.savefig("demonstration/fig3_rugate_filter.png", dpi=1080, bbox_inches="tight")
print("[OK] Saved fig3_rugate_filter.pdf / .png")
