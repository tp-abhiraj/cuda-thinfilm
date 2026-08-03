import numpy as np
from cuda_thinfilm import ThinFilmStack


try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def run_demo():
    wavelength = 550.0  # Design wavelength (nm)
    
    stack = ThinFilmStack(
        wavelengths=np.array([wavelength]),
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="s"
    )
    
    # 2-layer bilayer: TiO2 (80 nm) / SiO2 (120 nm)
    stack.add_layer("TiO2", thickness_nm=80)
    stack.add_layer("SiO2", thickness_nm=120)
    
    # Get complex optical admittance after each layer
    Y = stack.admittance_locus(wavelength)
    
    print("--- Admittance Locus (Complex Admittance Y = H_t/E_t) ---")
    print(f"Y after substrate (Air/Substrate interface): {stack.admitt * 1.52:.6f}")
    for idx, y_val in enumerate(Y):
        print(f"Y after layer {idx} ({stack.layers[idx]['material']}): {y_val.real:.6f} + {y_val.imag:.6f}j")
        
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(7, 5))
        # Plot coordinates
        real_parts = [stack.admitt * 1.52] + [y.real for y in Y]
        imag_parts = [0.0] + [y.imag for y in Y]
        
        plt.plot(real_parts, imag_parts, 'o-', color="darkorange", lw=2)
        # Label interfaces
        plt.text(real_parts[0], imag_parts[0] + 0.0001, " Substrate", color="blue", va="bottom")
        plt.text(real_parts[1], imag_parts[1] + 0.0001, " TiO2", color="blue", va="bottom")
        plt.text(real_parts[2], imag_parts[2] + 0.0001, " SiO2 (Top)", color="blue", va="bottom")
        
        # Incident medium admittance
        plt.axvline(x=stack.admitt * 1.0, color="gray", ls="--", label="Incident Medium (Air)")
        
        plt.title("Admittance Locus at 550 nm (Bilayer on Glass)")
        plt.xlabel("Real Admittance (Re(Y))")
        plt.ylabel("Imaginary Admittance (Im(Y))")
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("admittance_locus_plot.png")
        print("[OK] Plot saved to admittance_locus_plot.png")
        plt.close()

if __name__ == "__main__":
    run_demo()
