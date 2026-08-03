import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Optical Monitoring Growth Curve Demo ---")
    wavelengths = np.linspace(400, 800, 100)
    
    # 4 layer antireflection coating design:
    # Air | SiO2 (85nm) | TiO2 (120nm) | SiO2 (30nm) | TiO2 (15nm) | Substrate
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52
    )
    stack.add_layer("TiO2", thickness_nm=15.0)
    stack.add_layer("SiO2", thickness_nm=30.0)
    stack.add_layer("TiO2", thickness_nm=120.0)
    stack.add_layer("SiO2", thickness_nm=85.0)
    
    # We want to simulate the growth curve of layer index 2 (TiO2 layer) at monitor wavelength 550 nm
    # growing from 0 to 150 nm
    print("Simulating growth curve for layer 2 at 550 nm...")
    curve = stack.monitoring_curve(
        layer_index=2,
        monitor_wavelength_nm=550.0,
        thickness_range_nm=(0.0, 150.0),
        samples=300,
        quantity="R"
    )
    
    print("\n--- Monitoring Curve Results ---")
    print(f"Thickness range sampled: {curve['thickness'][0]:.1f} to {curve['thickness'][-1]:.1f} nm")
    print(f"First 5 signal values (reflectance %): {curve['signal'][:5]}")
    print(f"Layer 2 estimated QWOT (Quarter-Wave) physical thickness: {curve['qwot_estimate_nm']:.2f} nm")
    print(f"Detected turning points thicknesses (nm): {curve['turning_points']['thicknesses']}")
    print(f"Detected turning points values (%): {curve['turning_points']['values']}")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.plot(curve["thickness"], curve["signal"], label="550 nm Reflectance", color="blue")
        tp = curve["turning_points"]
        plt.scatter(tp["thicknesses"], tp["values"], color="red", zorder=5, label="Turning Points")
        plt.title("Simulated Single-Wavelength Optical Monitoring Growth Curve (Layer 2)")
        plt.xlabel("Deposited Thickness (nm)")
        plt.ylabel("Reflectance (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("monitoring_growth_curve.png")
        print("\nSaved plot to 'monitoring_growth_curve.png'")
    else:
        print("\nInstall matplotlib to view growth curve plots.")

if __name__ == "__main__":
    main()
