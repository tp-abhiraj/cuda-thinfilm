import numpy as np
from cuda_thinfilm import ThinFilmStack, Material

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Graded-Index Layer Slicing Demo ---")
    
    # Define start and end materials
    mat_start = Material.constant("SiO2", 1.45)
    mat_end = Material.constant("TiO2", 2.30)
    
    # 1. Stack with linear graded index layer
    stack = ThinFilmStack(wavelengths=np.linspace(400, 800, 101))
    stack.add_graded_layer(
        material_start=mat_start,
        material_end=mat_end,
        thickness_nm=200.0,
        num_slices=40,
        profile_type="linear"
    )
    
    R_lin, T_lin, _ = stack.calculate()
    
    # 2. Stack with sinusoidal graded index layer
    stack_sin = ThinFilmStack(wavelengths=np.linspace(400, 800, 101))
    stack_sin.add_graded_layer(
        material_start=mat_start,
        material_end=mat_end,
        thickness_nm=200.0,
        num_slices=40,
        profile_type="sinusoidal"
    )
    R_sin, T_sin, _ = stack_sin.calculate()
    
    print(f"Linear Graded R at 550nm: {R_lin[37]:.3f}%")
    print(f"Sinusoidal Graded R at 550nm: {R_sin[37]:.3f}%")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        plt.plot(stack.wavelengths, R_lin, label="Linear Profile")
        plt.plot(stack_sin.wavelengths, R_sin, label="Sinusoidal Profile")
        plt.title("Reflectance of Graded-Index Layers")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.legend()
        plt.grid(True)
        # Save figure to file
        plt.savefig("graded_layer_demo.png")
        print("Saved plot to 'graded_layer_demo.png'")
    else:
        print("Install matplotlib to view the visual reflectance plot.")

if __name__ == "__main__":
    main()
