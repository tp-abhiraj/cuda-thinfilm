import numpy as np

from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def run_demo():
    wavelength = 600.0  # Design wavelength (nm)

    stack = ThinFilmStack(
        wavelengths=np.array([wavelength]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="s",
    )

    # Let's build a Bragg Reflector (5 periods TiO2/SiO2)
    # total physical stack thickness = 5 * (65 + 103) = 840 nm
    for _ in range(5):
        stack.add_layer("TiO2", thickness_nm=65)
        stack.add_layer("SiO2", thickness_nm=103)

    # Calculate standing wave field distribution
    z, field = stack.field_distribution(wavelength, polarization="s", points_per_layer=100)

    print("--- Electric Field Distribution in Bragg Mirror ---")
    print(f"Sampling points: {len(z)}")
    print(f"Max field intensity: {field.max():.4f} (relative to incident intensity = 1.0)")

    # Layer boundaries for reference lines
    thicknesses = [65, 103] * 5
    boundaries = [0.0]
    for d in thicknesses:
        boundaries.append(boundaries[-1] + d)

    if HAS_MATPLOTLIB:
        plt.figure(figsize=(9, 5))
        plt.plot(z, field, color="crimson", lw=2, label="|E(z)|^2")

        # Shade the layers
        for i in range(10):
            color = "bisque" if i % 2 == 0 else "lightblue"
            label = "TiO2" if i % 2 == 0 else "SiO2"
            plt.axvspan(
                boundaries[i],
                boundaries[i + 1],
                color=color,
                alpha=0.3,
                label=label if i < 2 else "",
            )

        plt.title("Standing Wave Electric Field Intensity |E(z)|^2 (lambda = 600 nm)")
        plt.xlabel("Position z (nm) [0 corresponds to Incident Interface]")
        plt.ylabel("Normalized Electric Field Intensity")
        plt.xlim(z.min(), z.max())
        plt.legend(loc="upper right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("field_distribution_plot.png")
        print("[OK] Plot saved to field_distribution_plot.png")
        plt.close()


if __name__ == "__main__":
    run_demo()
