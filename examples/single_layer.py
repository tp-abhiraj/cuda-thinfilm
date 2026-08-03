import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def run_demo():
    wavelengths = np.linspace(400, 900, 500)
    
    # 1. Initialize stack
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="unpolarized",
        backend="auto"
    )
    
    # 2. Add TiO2 layer
    stack.add_layer("TiO2", thickness_nm=80)
    
    # 3. Calculate spectra
    R, T, A = stack.calculate()
    
    # Print numerical summaries
    print("--- Single Layer TiO2 on Glass (Summary) ---")
    print(f"Reflectance at 550 nm: {R[np.argmin(np.abs(wavelengths - 550))]:.2f}%")
    print(f"Transmittance at 550 nm: {T[np.argmin(np.abs(wavelengths - 550))]:.2f}%")
    print(f"Minimum reflectance: {R.min():.2f}% at {wavelengths[R.argmin()]:.1f} nm")
    print(f"Maximum reflectance: {R.max():.2f}% at {wavelengths[R.argmax()]:.1f} nm")
    
    # Plot if matplotlib is available
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(8, 5))
        plt.plot(wavelengths, R, label="Reflectance (R)", color="crimson", lw=2)
        plt.plot(wavelengths, T, label="Transmittance (T)", color="dodgerblue", lw=2)
        plt.plot(wavelengths, A, label="Absorptance (A)", color="dimgray", lw=1.5, ls="--")
        plt.title("Single Layer TiO2 (80 nm) on Glass")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Optical Response (%)")
        plt.ylim(-2, 102)
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("single_layer_plot.png")
        print("[OK] Plot saved to single_layer_plot.png")
        plt.close()
    else:
        print("[INFO] Matplotlib not installed; skipping graphical plotting.")

if __name__ == "__main__":
    run_demo()
