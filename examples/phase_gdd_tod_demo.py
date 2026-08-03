import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def run_demo():
    # Use a dense grid for smooth derivatives (important for GDD and TOD)
    wavelengths = np.linspace(500, 700, 1000)
    
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="s"
    )
    
    # 5 periods TiO2/SiO2
    for _ in range(5):
        stack.add_layer("TiO2", thickness_nm=65)
        stack.add_layer("SiO2", thickness_nm=103)
        
    # Phase, GD, GDD, and TOD
    phase = stack.reflection_phase(polarization="s", unwrap=True, degrees=False)
    gd = stack.group_delay(polarization="s")
    gdd = stack.gdd(polarization="s")
    tod = stack.tod(polarization="s")
    
    # Design center wavelength is ~600 nm
    idx_center = np.argmin(np.abs(wavelengths - 600))
    print("--- Reflection Dispersion Characteristics @ 600 nm ---")
    print(f"Phase: {phase[idx_center]:.4f} rad")
    print(f"Group Delay (GD): {gd[idx_center]:.4f} fs")
    print(f"Group Delay Dispersion (GDD): {gdd[idx_center]:.4f} fs^2")
    print(f"Third-Order Dispersion (TOD): {tod[idx_center]:.4f} fs^3")
    
    if HAS_MATPLOTLIB:
        fig, axs = plt.subplots(4, 1, figsize=(8, 12), sharex=True)
        
        axs[0].plot(wavelengths, phase, color="darkcyan", lw=2)
        axs[0].set_ylabel("Phase (rad)")
        axs[0].set_title("Bragg Reflector Phase and Dispersion Characteristics")
        axs[0].grid(True, alpha=0.3)
        
        axs[1].plot(wavelengths, gd, color="purple", lw=2)
        axs[1].set_ylabel("Group Delay (fs)")
        axs[1].grid(True, alpha=0.3)
        
        axs[2].plot(wavelengths, gdd, color="crimson", lw=2)
        axs[2].set_ylabel("GDD (fs^2)")
        axs[2].grid(True, alpha=0.3)
        
        axs[3].plot(wavelengths, tod, color="forestgreen", lw=2)
        axs[3].set_ylabel("TOD (fs^3)")
        axs[3].set_xlabel("Wavelength (nm)")
        axs[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("phase_gdd_tod_plot.png")
        print("[OK] Plot saved to phase_gdd_tod_plot.png")
        plt.close()
    else:
        print("Install matplotlib to view phase, GD, GDD, and TOD plots visually.")

if __name__ == "__main__":
    run_demo()
