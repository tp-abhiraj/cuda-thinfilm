import numpy as np
from cuda_thinfilm import ThinFilmStack, Material

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Rugate Filter Simulation Demo ---")
    
    n_mean = Material.constant("Mean", 1.8)
    delta_n = Material.constant("Modulation", 0.4)
    
    # Construct stack with rugate index layer
    # Sliced into 100 slices, 5 periods, 500 nm total thickness
    stack = ThinFilmStack(wavelengths=np.linspace(400, 1000, 201))
    stack.add_rugate_layer(
        n_mean=n_mean,
        delta_n=delta_n,
        thickness_nm=600.0,
        num_slices=120,
        num_periods=6
    )
    
    R, T, A = stack.calculate()
    
    # A rugate filter acts as a narrow-band reflection filter (stopband)
    peak_idx = np.argmax(R)
    print(f"Rugate Filter Stopband Peak: {R[peak_idx]:.2f}% at {stack.wavelengths[peak_idx]:.1f} nm")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.plot(stack.wavelengths, R, label="Reflectance", color="blue")
        plt.plot(stack.wavelengths, T, label="Transmittance", color="red")
        plt.title("Rugate Filter Spectral Response (6 periods)")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Percentage (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("rugate_filter_demo.png")
        print("Saved plot to 'rugate_filter_demo.png'")
    else:
        print("Install matplotlib to view the visual spectra plot.")

if __name__ == "__main__":
    main()
