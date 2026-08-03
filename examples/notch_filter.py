import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Notch Filter Simulation Demo ---")
    wavelengths = np.linspace(450, 650, 500)
    
    # Notch filter centered at 550 nm using rugate index profiles to suppress side lobes
    # We will construct a rugate notch filter
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0
    )
    
    # n_mean = 1.8, delta_n = 0.3, period = 153 nm, physical thickness = 3060 nm (20 periods)
    stack.add_rugate_layer(
        n_mean=1.8,
        delta_n=0.3,
        thickness_nm=3060.0,
        num_slices=150,
        period=153.0,
        phase=0.0,
        material_name="RugateNotch"
    )
    
    R, T, A = stack.calculate()
    
    idx_center = np.argmin(np.abs(wavelengths - 550.0))
    print(f"Reflectance at 550 nm: {R[idx_center]:.2f}%")
    print(f"Transmittance at 550 nm: {T[idx_center]:.2f}%")
    print(f"Minimum transmission in notch: {np.min(T):.2f}% at {wavelengths[np.argmin(T)]:.2f} nm")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.plot(wavelengths, T, label="Transmittance (T)", color="blue")
        plt.plot(wavelengths, R, label="Reflectance (R)", color="red", linestyle="--")
        plt.title("Rugate Notch Filter Spectrum")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Spectrum (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("notch_filter_plot.png")
        print("Saved plot to 'notch_filter_plot.png'")
    else:
        print("Install matplotlib to view notch filter spectrum plot.")

if __name__ == "__main__":
    main()
