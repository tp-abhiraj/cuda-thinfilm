import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Thermal Radiation & Planck-Weighted Emissivity Demo ---")
    
    # We construct a simple metal-dielectric stack designed as a selective emitter
    stack = ThinFilmStack(
        wavelengths=np.linspace(2500, 25000, 200),
        incident_medium="Air",
        substrate=1.52
    )
    # Add a thin chromium layer and a silicon dioxide layer
    # Intrinsic materials at infrared: we can use constant indices as an engineering estimation
    stack.add_layer(1.5, thickness_nm=300.0) # SiO2-like
    stack.add_layer(3.0 - 4j, thickness_nm=50.0) # Cr-like absorber
    
    # Calculate Planck-weighted average emissivity at 300 K (room temp) and 600 K
    eps_300 = stack.emissivity(temperature_K=300.0, wavelength_range=(2500.0, 25000.0))
    eps_600 = stack.emissivity(temperature_K=600.0, wavelength_range=(2500.0, 25000.0))
    
    print(f"Planck-weighted average emissivity at 300 K: {eps_300:.4f}")
    print(f"Planck-weighted average emissivity at 600 K: {eps_600:.4f}")
    
    if HAS_MATPLOTLIB:
        # Calculate spectral emissivity vs wavelength
        wavelengths = np.linspace(2500, 25000, 200)
        from cuda_thinfilm.thermal_radiation import planck_radiance, spectral_emissivity
        eps_spectrum = spectral_emissivity(stack, wavelengths)
        
        plt.figure(figsize=(10, 5))
        plt.plot(wavelengths / 1000.0, eps_spectrum, label="Spectral Emissivity", color="orangered", lw=2)
        plt.title("Spectral Emissivity in the Mid-Infrared")
        plt.xlabel("Wavelength (µm)")
        plt.ylabel("Emissivity / Absorptance")
        plt.ylim(0, 1)
        plt.legend()
        plt.grid(True)
        plt.savefig("emissivity_spectrum.png")
        print("Saved plot to 'emissivity_spectrum.png'")
    else:
        print("Install matplotlib to view mid-IR emissivity spectrum plots.")

if __name__ == "__main__":
    main()
