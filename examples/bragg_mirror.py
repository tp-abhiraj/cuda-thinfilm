import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def run_demo():
    # Design wavelength: 600 nm
    # Alternating high (TiO2) and low (SiO2) index layers
    # n_TiO2 ≈ 2.3, d_TiO2 = 600 / (4 * 2.3) ≈ 65 nm
    # n_SiO2 ≈ 1.45, d_SiO2 = 600 / (4 * 1.45) ≈ 103 nm
    wavelengths = np.linspace(400, 800, 400)
    
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="unpolarized"
    )
    
    # 5 periods of (H, L)
    for _ in range(5):
        stack.add_layer("TiO2", thickness_nm=65)
        stack.add_layer("SiO2", thickness_nm=103)
        
    R, T, A = stack.calculate()
    
    print("--- Bragg Mirror (HL)^5 on Glass (Summary) ---")
    print(f"Maximum reflectance: {R.max():.2f}% near design wavelength")
    print(f"Reflectance at 600 nm: {R[np.argmin(np.abs(wavelengths - 600))]:.2f}%")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(8, 5))
        plt.plot(wavelengths, R, label="Reflectance (R)", color="indigo", lw=2)
        plt.title("Quarter-Wave Bragg Mirror (10 layers, TiO2/SiO2)")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.ylim(-2, 102)
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("bragg_mirror_plot.png")
        print("[OK] Plot saved to bragg_mirror_plot.png")

        plt.show()

if __name__ == "__main__":
    run_demo()
