import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Chirped Bragg Mirror Simulation Demo ---")
    wavelengths = np.linspace(600, 1200, 600)
    
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52
    )
    
    # Add chirped Bragg mirror
    stack.add_chirped_bragg_mirror(
        high_index_material="TiO2",
        low_index_material="SiO2",
        center_wavelength_start_nm=700.0,
        center_wavelength_end_nm=1100.0,
        periods=24
    )
    
    R, T, A = stack.calculate()
    
    print(f"Total layer count: {len(stack.layers)}")
    print(f"Average reflectance in the chirped band (700-1100 nm): {np.mean(R[(wavelengths >= 700) & (wavelengths <= 1100)]):.2f}%")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.plot(wavelengths, R, label="Reflectance (R)", color="crimson")
        plt.title("Chirped Bragg Mirror Reflectance Spectrum (700 nm to 1100 nm)")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("chirped_mirror_plot.png")
        print("Saved plot to 'chirped_mirror_plot.png'")
    else:
        print("Install matplotlib to view chirped mirror plot.")

if __name__ == "__main__":
    main()
