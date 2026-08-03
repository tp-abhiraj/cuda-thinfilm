import numpy as np
from cuda_thinfilm import ThinFilmStack

def main():
    print("--- Ellipsometry Fitting Demo ---")
    wavelengths = np.linspace(400, 800, 81)
    
    # We construct a nominal stack
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=55.0  # oblique angle typical for ellipsometry
    )
    stack.add_layer("TiO2", thickness_nm=80.0)
    
    # Calculate nominal Psi / Delta as mock measured data
    psi_exp, delta_exp = stack.ellipsometry(degrees=True)
    
    print("Simulated nominal Psi (first 5 points):", psi_exp[:5])
    print("Simulated nominal Delta (first 5 points):", delta_exp[:5])
    
    # Try calling the fit_ellipsometry scaffold to demonstrate correct NotImplementedError behavior
    try:
        print("\nAttempting to run fit_ellipsometry with invalid variable...")
        stack.fit_ellipsometry(
            wavelengths=wavelengths,
            psi_measured=psi_exp,
            delta_measured=delta_exp,
            variables=["thickness"],
            bounds=[(10.0, 200.0)],
            method="least_squares"
        )
    except NotImplementedError as e:
        print(f"[OK] Caught expected NotImplementedError: {e}")

    # Run actual fit of layer thickness
    print("\nRunning actual fit for 'thickness_0'...")
    # Perturb the thickness first
    stack.layers[0]["thickness_nm"] = 50.0
    print(f"Perturbed thickness: {stack.layers[0]['thickness_nm']} nm")

    res = stack.fit_ellipsometry(
        wavelengths=wavelengths,
        psi_measured=psi_exp,
        delta_measured=delta_exp,
        variables=["thickness_0"],
        bounds=[(10.0, 200.0)],
        method="least_squares"
    )
    print("Fit success:", res["success"])
    print(f"Optimized thickness: {stack.layers[0]['thickness_nm']:.2f} nm (Target: 80.00 nm)")

if __name__ == "__main__":
    main()
