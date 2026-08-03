import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- DBR Microcavity Demo ---")
    wavelengths = np.linspace(500, 800, 1000)
    
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52
    )
    
    # Add symmetric microcavity (8 periods, SiO2 cavity, cavity wavelength 650 nm)
    stack.add_microcavity(
        mirror_high="TiO2",
        mirror_low="SiO2",
        mirror_periods=8,
        cavity_material="SiO2",
        cavity_wavelength_nm=650.0
    )
    
    # Run cavity analysis delegator
    cav_res = stack.cavity_analysis(wavelength_range=(600.0, 700.0), samples=2000)
    
    print("--- Cavity Resonance Metrics ---")
    print(f"Resonance Wavelength: {cav_res['resonance_wavelength_nm']:.2f} nm")
    print(f"FWHM: {cav_res['fwhm_nm']:.4f} nm")
    print(f"Q Factor: {cav_res['q_factor']:.2f}")
    print(f"Finesse: {cav_res['finesse']:.2f}")
    print(f"Peak Field Enhancement Factor (|E/E_0|^2): {cav_res['field_enhancement']:.2f}")
    
    if HAS_MATPLOTLIB:
        R, T, A = stack.calculate()
        plt.figure(figsize=(10, 5))
        plt.plot(wavelengths, T, label="Transmittance (T)", color="blue")
        plt.axvline(cav_res["resonance_wavelength_nm"], color="red", linestyle="--", label="Resonance Peak")
        plt.title("DBR Microcavity Transmittance Profile")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Transmittance (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("microcavity_demo_plot.png")
        print("Saved plot to 'microcavity_demo_plot.png'")
    else:
        print("Install matplotlib to view microcavity plots.")

if __name__ == "__main__":
    main()
