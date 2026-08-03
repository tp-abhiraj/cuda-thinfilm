import numpy as np

from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def run_demo():
    wavelengths = np.linspace(400, 800, 300)

    # 1. Bulk Stack (P=1.0)
    stack_bulk = ThinFilmStack(wavelengths=wavelengths, incident_medium="Air", substrate=1.52)
    stack_bulk.add_layer("TiO2", thickness_nm=80, packing_density=1.0)
    R_bulk, _, _ = stack_bulk.calculate()

    # 2. Porous Stack (P=0.85, Lorentz-Lorenz)
    stack_porous_ll = ThinFilmStack(wavelengths=wavelengths, incident_medium="Air", substrate=1.52)
    stack_porous_ll.set_layers(
        [
            {
                "material": "TiO2",
                "thickness_nm": 80,
                "packing_density": 0.85,
                "emt_model": "Lorentz-Lorenz",
            }
        ]
    )
    R_porous_ll, _, _ = stack_porous_ll.calculate()

    # 3. Porous Stack (P=0.85, Bruggeman)
    stack_porous_br = ThinFilmStack(wavelengths=wavelengths, incident_medium="Air", substrate=1.52)
    stack_porous_br.set_layers(
        [
            {
                "material": "TiO2",
                "thickness_nm": 80,
                "packing_density": 0.85,
                "emt_model": "Bruggeman",
            }
        ]
    )
    R_porous_br, _, _ = stack_porous_br.calculate()

    # Print numerical comparison
    idx_center = np.argmin(np.abs(wavelengths - 550))
    print("--- Packing Density / EMT Comparison at 550 nm ---")
    print(f"Bulk TiO2 (P=1.00) Reflectance: {R_bulk[idx_center]:.2f}%")
    print(f"Porous TiO2 (P=0.85, Lorentz-Lorenz) Reflectance: {R_porous_ll[idx_center]:.2f}%")
    print(f"Porous TiO2 (P=0.85, Bruggeman) Reflectance: {R_porous_br[idx_center]:.2f}%")

    if HAS_MATPLOTLIB:
        plt.figure(figsize=(8, 5))
        plt.plot(wavelengths, R_bulk, label="Bulk TiO2 (P=1.0)", color="crimson", lw=2)
        plt.plot(
            wavelengths, R_porous_ll, label="Porous (P=0.85, Lorentz-Lorenz)", color="blue", lw=2
        )
        plt.plot(
            wavelengths,
            R_porous_br,
            label="Porous (P=0.85, Bruggeman)",
            color="teal",
            lw=2,
            ls="--",
        )

        plt.title("Effect of Packing Density and EMT Models on TiO2 (80 nm) on Glass")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.ylim(-0.5, 40.0)
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("packing_density_plot.png")
        print("[OK] Plot saved to packing_density_plot.png")
        plt.close()


if __name__ == "__main__":
    run_demo()
