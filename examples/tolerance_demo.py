import numpy as np

from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def main():
    print("--- Manufacturing Error Tolerance Analysis Demo ---")
    wavelengths = np.linspace(500, 700, 201)

    stack = ThinFilmStack(wavelengths=wavelengths, incident_medium="Air", substrate=1.52)
    # Add a 5 period Bragg mirror
    for _ in range(5):
        stack.add_layer("TiO2", thickness_nm=65)
        stack.add_layer("SiO2", thickness_nm=103)

    print("Running Monte Carlo tolerance analysis (thickness sigma = 2.0 nm, trials = 100)...")
    res = stack.tolerance_analysis(thickness_sigma_nm=2.0, samples=100, quantity="R")

    print("\n--- Tolerance Results Summary ---")
    print("Nominal R first 5 wavelengths:", res["nominal"][:5])
    print("Mean perturbed R first 5 wavelengths:", res["mean"][:5])
    print("Worst-case deviation:", max(res["worst_case_deviation"]))
    print("\nLayer Sensitivity Ranking (average % change in R per 1nm thickness error):")
    for idx, sens in enumerate(res["layer_sensitivity_ranking"]):
        print(f"Layer {idx}: {sens:.4f}%")

    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 5))
        w = res["wavelengths"]
        plt.plot(w, res["nominal"], label="Nominal Design", color="black", lw=2)
        plt.plot(w, res["mean"], label="MC Mean", color="blue", linestyle="--")
        plt.fill_between(
            w,
            res["min_envelope"],
            res["max_envelope"],
            color="blue",
            alpha=0.15,
            label="5% - 95% Envelope",
        )
        plt.title("Monte Carlo Tolerance Analysis on Bragg Reflector")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Reflectance (%)")
        plt.legend()
        plt.grid(True)
        plt.savefig("tolerance_analysis_plot.png")
        print("\nSaved plot to 'tolerance_analysis_plot.png'")
    else:
        print("\nInstall matplotlib to view Monte Carlo error envelope plots.")


if __name__ == "__main__":
    main()
