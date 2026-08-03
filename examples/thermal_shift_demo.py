import numpy as np
from cuda_thinfilm import ThinFilmStack, Material

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Temperature Effects on Dispersion & Thermal Expansion Demo ---")
    
    # Define a high dn/dT material: e.g. Silicon at telecom wavelengths has dn/dT ~ 1.8e-4 /K,
    # and thermal expansion coefficient alpha ~ 2.6e-6 /K
    telecom_wls = np.linspace(1500, 1600, 101)
    
    si_temp = Material.constant(
        name="Si_Thermal",
        n=3.45,
        k=0.0,
        dn_dT=1.8e-4,          # dn/dT
        thermal_expansion=2.6e-6, # physical thermal expansion alpha
        reference_temperature=20.0
    )
    
    # We construct a simple high-index cavity filter
    # Silicon cavity layer: 450 nm physical thickness
    stack = ThinFilmStack(
        wavelengths=telecom_wls,
        incident_medium="Air",
        substrate="Si_Thermal"
    )
    stack.add_layer("Si_Thermal", 450.0)
    
    # 1. Calculate at Reference Temperature (20 °C)
    stack.set_temperature(20.0)
    R_ref, _, _ = stack.calculate()
    
    # 2. Calculate at Heated Temperature (300 °C)
    stack.set_temperature(300.0)
    R_heated, _, _ = stack.calculate()
    
    # Find resonance valley shift (reflectance minima)
    min_ref = telecom_wls[np.argmin(R_ref)]
    min_heated = telecom_wls[np.argmin(R_heated)]
    
    print(f"Resonance peak valley at 20 °C: {min_ref:.2f} nm")
    print(f"Resonance peak valley at 300 °C: {min_heated:.2f} nm")
    print(f"Thermal shift: {min_heated - min_ref:+.2f} nm")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.plot(telecom_wls, R_ref, label="Reference Temperature (20 °C)", color="blue")
        plt.plot(telecom_wls, R_heated, label="Heated (300 °C)", color="red", linestyle="--")
        plt.title("Thermal Tuning of Silicon Thin-Film Resonance")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("thermal_shift_demo.png")
        print("Saved plot to 'thermal_shift_demo.png'")
    else:
        print("Install matplotlib to view thermal tuning shift visually.")

if __name__ == "__main__":
    main()
