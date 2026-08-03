import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def run_demo():
    wavelengths = np.linspace(400, 800, 300)
    
    # Ellipsometry is usually measured at oblique angles (e.g. 70 deg)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=70.0,
        polarization="unpolarized"
    )
    
    # TiO2 (80 nm) on Glass
    stack.add_layer("TiO2", thickness_nm=80)
    
    # Calculate psi and delta in degrees
    psi, delta = stack.ellipsometry(degrees=True)
    
    print("--- Ellipsometry (TiO2 on Glass @ 70 deg) ---")
    print(f"Psi (average): {np.mean(psi):.2f} deg")
    print(f"Delta (average): {np.mean(delta):.2f} deg")
    print(f"Psi @ 550nm: {psi[np.argmin(np.abs(wavelengths - 550))]:.2f} deg")
    print(f"Delta @ 550nm: {delta[np.argmin(np.abs(wavelengths - 550))]:.2f} deg")
    
    if HAS_MATPLOTLIB:
        fig, ax1 = plt.subplots(figsize=(8, 5))
        
        color = 'darkblue'
        ax1.set_xlabel('Wavelength (nm)')
        ax1.set_ylabel('Psi (deg)', color=color)
        ax1.plot(wavelengths, psi, color=color, lw=2, label='Psi')
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.grid(True, alpha=0.3)
        
        ax2 = ax1.twinx()
        color = 'darkred'
        ax2.set_ylabel('Delta (deg)', color=color)
        ax2.plot(wavelengths, delta, color=color, lw=2, ls='--', label='Delta')
        ax2.tick_params(axis='y', labelcolor=color)
        
        plt.title("Ellipsometric Parameters Psi & Delta (TiO2 on Glass @ 70 deg)")
        fig.tight_layout()
        plt.savefig("ellipsometry_plot.png")
        print("[OK] Plot saved to ellipsometry_plot.png")
        plt.close()

if __name__ == "__main__":
    run_demo()
