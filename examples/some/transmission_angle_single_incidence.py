"""
Given a 550 nm ray hitting a multi-coated (multilayer) stack at a
SPECIFIC angle of incidence, find:

  1. The angle at which the ray is transmitted out the far side
     (the refraction/exit angle into the substrate), via Snell's law.
  2. The refraction angle inside EACH intermediate coating layer.
  3. The transmittance (%) of the ray at that exact incidence angle.

Physics note: for a stack of parallel flat layers, the transverse
wavevector component is conserved at every interface (generalized
Snell's law):

    n0 * sin(theta0) = n_1 * sin(theta_1) = ... = n_sub * sin(theta_sub)

So the FINAL exit angle into the substrate depends only on the
incident-medium index, the substrate index, and theta0 -- the
intermediate layers only bend the ray back and forth internally,
they don't change the final exit angle (only the beam's lateral
walk-off and the transmitted intensity).
"""
import numpy as np
from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.materials import get_nk

# ---------------------------------------------------------------
# 1. Inputs: wavelength and the SPECIFIC incidence angle you want
# ---------------------------------------------------------------
wavelength_nm = 550.0
theta0_deg = 0.0         # <-- set your specific incidence angle here

# ---------------------------------------------------------------
# 2. Build the multi-coated stack (edit materials/thicknesses as needed)
# ---------------------------------------------------------------
stack = ThinFilmStack(
    wavelengths=np.array([wavelength_nm]),
    incident_medium="Air",
    substrate="Glass",
    angle_deg=theta0_deg,
    polarization="unpolarized",
    backend="auto",
)

layers = [
    ("C", 60),
    ("SiO2", 95),
    ("TiO2", 60),
    ("SiO2", 95),
    ("TiO2", 60),
    ("SiO2", 95),
]
for material, thickness_nm in layers:
    stack.add_layer(material, thickness_nm=thickness_nm)

# ---------------------------------------------------------------
# 3. Get real refractive index of every medium at 550 nm
#    (incident medium -> each layer -> substrate)
# ---------------------------------------------------------------
n_incident, _ = get_nk("Air", wavelength_nm)
n_substrate, k_substrate = get_nk("Glass", wavelength_nm)

layer_indices = []
for material, _ in layers:
    n_layer, k_layer = get_nk(material, wavelength_nm)
    layer_indices.append((material, n_layer, k_layer))

theta0_rad = np.deg2rad(theta0_deg)

# ---------------------------------------------------------------
# 4. Snell's law -> refraction angle in every layer + final exit angle
#    sin(theta_j) = (n0 / n_j) * sin(theta0)
# ---------------------------------------------------------------
print(f"Incidence angle theta0 = {theta0_deg:.2f} deg, wavelength = {wavelength_nm} nm")
print(f"Incident medium (Air): n = {n_incident:.4f}\n")

for material, n_layer, k_layer in layer_indices:
    sin_theta = (n_incident / n_layer) * np.sin(theta0_rad)
    if abs(sin_theta) <= 1.0:
        theta_layer_deg = np.rad2deg(np.arcsin(sin_theta))
        print(f"  {material:6s} (n={n_layer:.4f}, k={k_layer:.4f}) "
              f"-> refraction angle = {theta_layer_deg:.3f} deg")
    else:
        print(f"  {material:6s} (n={n_layer:.4f}) -> TOTAL INTERNAL REFLECTION "
              f"(sin(theta) = {sin_theta:.3f} > 1)")

# Final transmission (exit) angle into the substrate
sin_theta_sub = (n_incident / n_substrate) * np.sin(theta0_rad)
if abs(sin_theta_sub) <= 1.0:
    theta_transmit_deg = np.rad2deg(np.arcsin(sin_theta_sub))
    print(f"\n>>> Transmission (exit) angle into substrate = {theta_transmit_deg:.3f} deg")
else:
    theta_transmit_deg = None
    print(f"\n>>> No transmission: total internal reflection before reaching the substrate "
          f"(sin(theta) = {sin_theta_sub:.3f} > 1)")

# ---------------------------------------------------------------
# 5. Transmittance (intensity, %) of the ray at this exact angle
# ---------------------------------------------------------------
R, T, A = stack.calculate()
print(f"\nAt theta0 = {theta0_deg:.2f} deg, wavelength = {wavelength_nm} nm:")
print(f"  Reflectance   R = {R[0]:.3f} %")
print(f"  Transmittance T = {T[0]:.3f} %")
print(f"  Absorptance   A = {A[0]:.3f} %")
