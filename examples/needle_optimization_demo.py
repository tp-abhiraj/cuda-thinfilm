import numpy as np
from cuda_thinfilm import ThinFilmStack, SpectralTarget, MeritFunction, needle_optimization

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Essential Macleod-style Needle Optimization Demo ---")
    
    # We will design a simple anti-reflection coating on Glass (n=1.52)
    # Wavelength range: 450 to 650 nm
    wls = np.linspace(450, 650, 41)
    stack = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate=1.52)
    
    # Start with a simple 100 nm layer of SiO2 (n=1.45)
    stack.add_layer(1.45, 100.0)
    
    # Target: R = 0.0% across the wavelength band
    target = SpectralTarget(
        quantity="R",
        wavelengths=wls,
        target_values=np.zeros_like(wls),
        weight=1.0
    )
    
    merit_fn = MeritFunction(targets=[target], metric="mse")
    
    initial_merit = merit_fn.evaluate(stack)
    print(f"Initial Merit Function Index (MSE): {initial_merit:.6f}")
    
    # Candidates for needle insertion: high-index TiO2 (2.30) and low-index SiO2 (1.45)
    candidates = [2.30, 1.45]
    
    # Run needle optimization search
    result = needle_optimization(
        stack,
        merit_function=merit_fn,
        candidate_materials=candidates,
        max_iterations=3,
        needle_thickness_nm=2.0,
        threshold=1e-5
    )
    
    print("\nNeedle Insertion Summary:")
    print(f"  Final Merit Function Index (MSE): {result['final_merit']:.6f}")
    print(f"  Total Needle Iterations Executed: {result['iterations']}")
    print(f"  Final Layer Count: {len(stack.layers)}")
    print("\nOptimized Layer Prescription:")
    for idx, layer in enumerate(stack.layers):
        print(f"  Layer {idx}: {layer['material']} - {layer['thickness_nm']:.2f} nm")
        
    if HAS_MATPLOTLIB:
        # Evaluate initial reflectance profile
        stack_init = ThinFilmStack(wavelengths=wls, incident_medium="Air", substrate=1.52)
        stack_init.add_layer(1.45, 100.0)
        R_init, _, _ = stack_init.calculate()
        
        # Evaluate final optimized reflectance profile
        R_final, _, _ = stack.calculate()
        
        plt.figure(figsize=(10, 5))
        plt.plot(wls, R_init, label="Initial Design (1 layer SiO2)", color="red", linestyle="--")
        plt.plot(wls, R_final, label=f"Needle Optimized ({len(stack.layers)} layers)", color="blue")
        plt.title("Anti-Reflective Coating Design via Needle Insertion")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("needle_optimization_demo.png")
        print("Saved plot to 'needle_optimization_demo.png'")
    else:
        print("Install matplotlib to view visual design progression plot.")

if __name__ == "__main__":
    main()
