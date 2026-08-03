import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Layer-Resolved Absorption & Laser-Damage Analysis Demo ---")
    
    # We construct a metal-dielectric stack on glass:
    # Air | SiO2 (80 nm) | Ag (30 nm) | TiO2 (40 nm) | Glass substrate
    stack = ThinFilmStack(
        wavelengths=np.array([550.0]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0
    )
    
    stack.add_layer("SiO2", thickness_nm=80.0)
    stack.add_layer("Ag", thickness_nm=30.0)
    stack.add_layer("TiO2", thickness_nm=40.0)
    
    # Calculate fractional absorption
    abs_data = stack.layer_absorption(wavelength_nm=550.0)
    print("--- Layer-Resolved Fractional Absorption (%) ---")
    for name, value in zip(abs_data["layers"], abs_data["absorption"]):
        print(f"Layer {name}: {value:.4f}%")
        
    # Laser damage engineering analysis
    # Target wavelength 1064 nm (common Nd:YAG laser), input power density 1e6 W/cm² (1 MW/cm²)
    damage = stack.laser_damage_analysis(wavelength_nm=1064.0, input_power_density=1e6)
    
    print("\n--- Laser Damage Diagnostic (1064 nm, 1 MW/cm²) ---")
    print(f"Peak Field Enhancement Factor (|E/E_inc|^2): {damage['peak_field_enhancement']:.2f}")
    print(f"Highest-risk Layer: {damage['highest_risk_layer']}")
    print(f"Normalized Damage Indicator: {damage['normalized_damage_indicator']:.4e}")
    
    if HAS_MATPLOTLIB:
        # Save absorption profile vs depth z
        z, p_z = stack.absorption_profile(wavelength_nm=550.0)
        plt.figure(figsize=(10, 5))
        plt.plot(z, p_z, label="Absorbed Power Density profile (normalized)", color="purple")
        plt.title("Spatial Absorption Profile in Stack (550 nm)")
        plt.xlabel("Depth z (nm)")
        plt.ylabel("Normalized Absorption Profile")
        plt.legend()
        plt.grid(True)
        plt.savefig("layer_absorption_profile.png")
        print("\nSaved plot to 'layer_absorption_profile.png'")
    else:
        print("\nInstall matplotlib to view spatial absorption plots.")

if __name__ == "__main__":
    main()
