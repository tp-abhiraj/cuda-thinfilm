import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Bandpass Filter Simulation Demo ---")
    wavelengths = np.linspace(450, 650, 500)
    
    # 3-cavity Fabry-Perot bandpass filter centered at 550 nm
    # Substrate | (HL)^4 H 2L H (LH)^4 L (HL)^4 H 2L H (LH)^4 | Air
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0
    )
    
    # Let's add layers
    wl = 550.0
    # n_H = 2.30 (TiO2), n_L = 1.45 (SiO2)
    n_H, n_L = 2.30, 1.45
    d_H = wl / (4.0 * n_H)
    d_L = wl / (4.0 * n_L)
    
    # DBR 1
    for _ in range(4):
        stack.add_layer("TiO2", d_H)
        stack.add_layer("SiO2", d_L)
    stack.add_layer("TiO2", d_H)
    stack.add_layer("SiO2", 2.0 * d_L)  # cavity 1 (half-wave low index)
    stack.add_layer("TiO2", d_H)
    for _ in range(4):
        stack.add_layer("SiO2", d_L)
        stack.add_layer("TiO2", d_H)
        
    R, T, A = stack.calculate()
    
    print(f"Reflectance at 550 nm: {R[250]:.2f}%")
    print(f"Transmittance at 550 nm: {T[250]:.2f}%")
    print(f"Peak transmittance: {np.max(T):.2f}% at {wavelengths[np.argmax(T)]:.2f} nm")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.plot(wavelengths, T, label="Transmittance (T)", color="blue")
        plt.plot(wavelengths, R, label="Reflectance (R)", color="red", linestyle="--")
        plt.title("Three-Cavity Fabry-Perot Bandpass Filter")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Spectrum (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("bandpass_filter_plot.png")
        print("Saved plot to 'bandpass_filter_plot.png'")
    else:
        print("Install matplotlib to view bandpass spectrum plot.")

if __name__ == "__main__":
    main()
