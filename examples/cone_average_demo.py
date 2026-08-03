import numpy as np

from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def main():
    print("--- Finite NA Cone & Gaussian Beam Averaging Demo ---")
    wavelengths = np.linspace(500, 700, 201)

    stack = ThinFilmStack(wavelengths=wavelengths, incident_medium="Air", substrate=1.52)
    # 5 layer stack
    for _ in range(2):
        stack.add_layer("TiO2", thickness_nm=65)
        stack.add_layer("SiO2", thickness_nm=103)
    stack.add_layer("TiO2", thickness_nm=65)

    # 1. Normal incidence nominal
    R_nom, _, _ = stack.calculate()

    # 2. Cone average at center_angle = 0.0 with NA = 0.25 (approx 14.5 deg half-angle)
    cone = stack.cone_average(
        center_angle=0.0,
        numerical_aperture=0.25,
        polarization="unpolarized",
        samples=51,
        weighting="solid_angle",
    )

    # 3. Gaussian beam average with center_angle = 45.0 deg and divergence = 5.0 deg
    g_beam = stack.gaussian_beam_average(
        center_angle=45.0, divergence_deg=5.0, polarization="unpolarized", samples=51
    )

    print(f"Nominal R at 600 nm: {R_nom[100]:.2f}%")
    print(f"Cone-averaged R at 600 nm: {cone['R'][100]:.2f}%")
    print(f"Gaussian-beam averaged R at 600 nm: {g_beam['R'][100]:.2f}%")

    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.plot(wavelengths, R_nom, label="Nominal (0 deg)", color="black")
        plt.plot(
            wavelengths, cone["R"], label="Cone Averaged (NA=0.25)", color="blue", linestyle="--"
        )
        plt.plot(
            wavelengths,
            g_beam["R"],
            label="Gaussian Beam Averaged (45 deg +/- 5 deg)",
            color="red",
            linestyle=":",
        )
        plt.title("Averaging Effects on Reflectance Spectrum")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("cone_average_demo.png")
        print("Saved plot to 'cone_average_demo.png'")
    else:
        print("Install matplotlib to view cone/beam averaging plots.")


if __name__ == "__main__":
    main()
