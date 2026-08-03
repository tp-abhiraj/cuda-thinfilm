import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def run_demo():
    # Design wavelength: 550 nm (quarter-wave optical thickness: d = 550 / (4 * 1.38) ≈ 99.6 nm)
    wavelengths = np.linspace(400, 700, 300)
    
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="unpolarized"
    )
    
    # Add MgF2 layer (index ~ 1.38 at 550nm)
    stack.add_layer("MgF2", thickness_nm=100)
    
    R, T, A = stack.calculate()
    
    print("--- MgF2 Anti-Reflection Coating on Glass (Summary) ---")
    print(f"Reflectance at design wavelength (550 nm): {R[np.argmin(np.abs(wavelengths - 550))]:.2f}% (uncoated glass ~ 4.26%)")
    print(f"Minimum reflectance: {R.min():.2f}% at {wavelengths[R.argmin()]:.1f} nm")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(8, 5))
        plt.plot(wavelengths, R, label="Coated (MgF2/Glass)", color="darkgreen", lw=2)
        # Uncoated glass comparison
        glass_stack = ThinFilmStack(wavelengths=wavelengths, incident_medium="Air", substrate=1.52)
        R_glass, _, _ = glass_stack.calculate()
        plt.plot(wavelengths, R_glass, label="Uncoated Glass", color="gray", ls="--")
        
        plt.title("MgF2 Single-Layer Anti-Reflection Coating")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.ylim(-0.5, 6.0)
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("anti_reflection_plot.png")
        print("[OK] Plot saved to anti_reflection_plot.png")
        plt.close()

if __name__ == "__main__":
    run_demo()
