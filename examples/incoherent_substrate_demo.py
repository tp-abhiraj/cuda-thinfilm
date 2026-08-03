import matplotlib.pyplot as plt
import numpy as np

from cuda_thinfilm import ThinFilmStack

wavelengths = np.linspace(400, 900, 500)
n_air = 1.00027
n_glass = 1.5

# Coherent model
stack_coh = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium=n_air,
    substrate=n_glass,
    angle_deg=0.0,
    polarization="unpolarized",
)
R_coh, _, _ = stack_coh.calculate()

# Incoherent model
stack_inc = ThinFilmStack(
    wavelengths=wavelengths,
    incident_medium=n_air,
    substrate=n_glass,
    angle_deg=0.0,
    polarization="unpolarized",
)
R_inc, _, _ = stack_inc.calculate(
    coherence="single_substrate_incoherent", substrate_thickness_um=1000.0, backside_medium=n_air
)

# Analytical two-surface limit (wavelength-independent for constant n)
R01 = ((n_air - n_glass) / (n_air + n_glass)) ** 2
R_analytical = R01 + ((1 - R01) ** 2 * R01) / (1 - R01**2)

plt.figure(figsize=(7, 4))
plt.plot(wavelengths, R_coh, label="Coherent (dense fringes)", alpha=0.6)
plt.plot(wavelengths, R_inc, label="Incoherent (simulated)", linewidth=2)
plt.axhline(
    R_analytical * 100, color="k", linestyle="--", label=f"Analytical = {R_analytical * 100:.4f}%"
)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Reflectance (%)")
plt.title("Coherent vs. incoherent thick-substrate model")
plt.legend()
plt.tight_layout()
plt.savefig("incoherent_model.png", dpi=300)
plt.show()
