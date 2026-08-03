"""
Multi-coated stack: compute AND visualize the actual geometric ray path
of a 550 nm ray through the coating stack at a specific incidence angle.

For each interface the transverse (lateral) wavevector is conserved
(Snell's law):   n0*sin(theta0) = n_j*sin(theta_j)

Inside each layer the ray travels in a straight line at the local
refraction angle theta_j. The lateral (x) displacement while crossing
a layer of physical thickness d_j is:

    dx_j = d_j * tan(theta_j)

Stacking these up layer-by-layer gives the full zig-zag ray path from
the incident medium, through every coating layer, into the substrate.
The incident ray and the specularly-reflected ray (off the top surface)
are also drawn for context.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.materials import get_nk

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "ray_path_through_stack.png")

# ---------------------------------------------------------------
# 1. Inputs
# ---------------------------------------------------------------
wavelength_nm = 532.0
theta0_deg = 90.0     # <-- specific incidence angle

incident_medium = "Air"
substrate_material = "Glass"

layers = [   # (material, thickness_nm)
    ("Rh6G", 30),
    ("C", 30),
    ("Ag", 50),
]

# ---------------------------------------------------------------
# 2. Build the stack and get R/T/A at this exact angle+wavelength
# ---------------------------------------------------------------
stack = ThinFilmStack(
    wavelengths=np.array([wavelength_nm]),
    incident_medium=incident_medium,
    substrate=substrate_material,
    angle_deg=theta0_deg,
    polarization="unpolarized",
    backend="auto",
)
for material, thickness_nm in layers:
    stack.add_layer(material, thickness_nm=thickness_nm)

R, T, A = stack.calculate()
R, T, A = float(R[0]), float(T[0]), float(A[0])

# ---------------------------------------------------------------
# 3. Refractive indices at 550 nm for every medium
# ---------------------------------------------------------------
n0, _ = get_nk(incident_medium, wavelength_nm)
n_sub, k_sub = get_nk(substrate_material, wavelength_nm)
layer_n = [get_nk(mat, wavelength_nm) for mat, _ in layers]  # [(n,k), ...]

theta0_rad = np.deg2rad(theta0_deg)

# ---------------------------------------------------------------
# 4. Snell's law -> refraction angle in every layer + substrate
# ---------------------------------------------------------------
angles_rad = []
for n_layer, k_layer in layer_n:
    sin_t = (n0 / n_layer) * np.sin(theta0_rad)
    angles_rad.append(np.arcsin(np.clip(sin_t, -1, 1)))

sin_t_sub = (n0 / n_sub) * np.sin(theta0_rad)
theta_sub_rad = np.arcsin(np.clip(sin_t_sub, -1, 1))

# ---------------------------------------------------------------
# 5. Build ray-path geometry (x, z) through the stack
#    z = 0 at top surface, increasing DOWNWARD through the stack.
# ---------------------------------------------------------------
z = 0.0
x = 0.0
path_x = [x]
path_z = [z]

for (material, thickness_nm), theta_j in zip(layers, angles_rad):
    dz = thickness_nm
    dx = dz * np.tan(theta_j)
    x += dx
    z += dz
    path_x.append(x)
    path_z.append(z)

# Small stub of the ray continuing into the substrate (for the picture only)
substrate_stub = 60.0  # nm, just for drawing
x_end = x + substrate_stub * np.tan(theta_sub_rad)
z_end = z + substrate_stub
path_x.append(x_end)
path_z.append(z_end)

# Incident ray stub (coming from above-left into the top surface)
incident_stub = 60.0
x_start = 0.0 - incident_stub * np.tan(theta0_rad)
z_start = 0.0 - incident_stub

# Specularly reflected ray stub (mirrors the incident ray about the normal)
x_refl_end = 0.0 - incident_stub * np.tan(theta0_rad)
z_refl_end = 0.0 - incident_stub

# ---------------------------------------------------------------
# 6. Plot: layer stack (to scale) + full ray path
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 7))

colors = {"TiO2": "#f4a261", "SiO2": "#a8dadc"}
x_span = max(abs(x_start), abs(x_end)) + 40
z_cursor = 0.0
for material, thickness_nm in layers:
    ax.add_patch(Rectangle((-x_span, z_cursor), 2 * x_span, thickness_nm,
                            facecolor=colors.get(material, "#cccccc"),
                            edgecolor="k", linewidth=0.5, alpha=0.6))
    ax.text(x_span * 0.82, z_cursor + thickness_nm / 2,
            f"{material}\n{thickness_nm} nm", fontsize=7, va="center")
    z_cursor += thickness_nm

# incident medium (above z=0) and substrate (below stack) shading
ax.add_patch(Rectangle((-x_span, z_start - 10), 2 * x_span, -z_start + 10,
                        facecolor="#f1faee", edgecolor="none"))
ax.add_patch(Rectangle((-x_span, z_cursor), 2 * x_span, z_end - z_cursor,
                        facecolor="#e0e0e0", edgecolor="none"))
ax.text(-x_span * 0.95, z_start * 0.5, incident_medium, fontsize=9, style="italic")
ax.text(-x_span * 0.95, z_cursor + (z_end - z_cursor) * 0.5,
        substrate_material, fontsize=9, style="italic")

# Incident ray
ax.plot([x_start, path_x[0]], [z_start, path_z[0]], color="crimson", lw=2)
ax.annotate("Incident ray", (x_start, z_start), fontsize=8, color="crimson",
            textcoords="offset points", xytext=(0, -12))

# Reflected ray (specular, off top surface)
ax.plot([path_x[0], x_refl_end], [path_z[0], z_refl_end], color="crimson",
         lw=1.4, ls="--")
ax.annotate(f"Reflected  R={R:.1f}%", (x_refl_end, z_refl_end), fontsize=8,
            color="crimson", textcoords="offset points", xytext=(-5, -12))

# Transmitted ray path through every layer + into substrate
ax.plot(path_x, path_z, color="navy", lw=2.2, marker="o", markersize=3)
ax.annotate(f"Transmitted  T={T:.1f}%\nexit angle={np.rad2deg(theta_sub_rad):.2f} deg",
            (path_x[-1], path_z[-1]), fontsize=8, color="navy",
            textcoords="offset points", xytext=(5, 5))

# interface lines + angle labels
z_cursor = 0.0
ax.axhline(0.0, color="k", lw=1)
for (material, thickness_nm), theta_j in zip(layers, angles_rad):
    z_cursor += thickness_nm
    ax.axhline(z_cursor, color="k", lw=0.5, alpha=0.5)

ax.set_xlim(-x_span, x_span)
ax.set_ylim(z_end + 20, z_start - 20)   # inverted y: z increases downward
ax.set_xlabel("Lateral position, x (nm)")
ax.set_ylabel("Depth into stack, z (nm)")
ax.set_title(f"Ray path through {len(layers)}-layer coating\n"
             f"lambda = {wavelength_nm} nm, theta0 = {theta0_deg} deg  "
             f"(R={R:.1f}%, T={T:.1f}%, A={A:.2f}%)")
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=150)
plt.show()

# ---------------------------------------------------------------
# 7. Print the numeric ray-path table
# ---------------------------------------------------------------
print(f"Incidence angle theta0 = {theta0_deg} deg @ {wavelength_nm} nm\n")
print(f"{'Layer':<8}{'n':>8}{'thickness(nm)':>16}{'angle(deg)':>13}{'dx(nm)':>10}")
z_cursor = 0.0
for (material, thickness_nm), theta_j, (n_layer, k_layer) in zip(layers, angles_rad, layer_n):
    dx = thickness_nm * np.tan(theta_j)
    print(f"{material:<8}{n_layer:>8.4f}{thickness_nm:>16.1f}"
          f"{np.rad2deg(theta_j):>13.3f}{dx:>10.2f}")
print(f"\nExit angle into substrate ({substrate_material}) = "
      f"{np.rad2deg(theta_sub_rad):.3f} deg")
print(f"Total lateral walk-off through coating stack = {path_x[-2]:.2f} nm")
print(f"R = {R:.3f}%   T = {T:.3f}%   A = {A:.3f}%")
print(f"\nSaved figure to {OUTPUT_PATH}")
