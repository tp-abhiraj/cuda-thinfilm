"""
Solar photocurrent demo for cuda-thinfilm.

This example demonstrates how to estimate the short-circuit photocurrent
density Jsc of an absorbing active layer using the bundled AM1.5G spectrum.

No external solar CSV file is required.
"""

from __future__ import annotations

import numpy as np

from cuda_thinfilm import ThinFilmStack
from cuda_thinfilm.solar import photocurrent, _load_bundled_am15g


def main() -> None:
    # Solar-cell-relevant wavelength range.
    wavelengths = np.linspace(300.0, 1100.0, 300)

    # Create a simple optical stack:
    # Air / thin absorbing Si active layer / Si substrate.
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate="Si",
        angle_deg=0.0,
        polarization="unpolarized",
        backend="cpu",
    )

    # Active absorbing layer.
    # active_layer_index=0 below refers to this first added layer.
    stack.add_layer("Si", thickness_nm=200.0)

    # Normal optical calculation.
    R, T, A = stack.calculate()

    # Photocurrent calculation.
    # spectrum_path=None means: use bundled AM1.5G data automatically.
    jsc = photocurrent(
        stack,
        spectrum_path=None,
        active_layer_index=0,
        iqe=1.0,
    )

    # Load bundled AM1.5G spectrum just to show it exists.
    wl_solar, irr_solar = _load_bundled_am15g()

    print("=" * 72)
    print("cuda-thinfilm solar photocurrent demo")
    print("=" * 72)
    print(f"Wavelength grid: {wavelengths[0]:.1f}–{wavelengths[-1]:.1f} nm")
    print(f"Stack: Air / Si active layer 200 nm / Si substrate")
    print(f"Bundled AM1.5G points: {len(wl_solar)}")
    print(f"AM1.5G range: {wl_solar.min():.1f}–{wl_solar.max():.1f} nm")
    print("-" * 72)
    print(f"Mean reflectance:     {np.mean(R):8.3f} %")
    print(f"Mean transmittance:   {np.mean(T):8.3f} %")
    print(f"Mean absorptance:     {np.mean(A):8.3f} %")
    print("-" * 72)
    print(f"Estimated Jsc:        {jsc:8.3f} mA/cm^2")
    print("=" * 72)

    # Optional plotting.
    try:
        import matplotlib.pyplot as plt

        fig, ax1 = plt.subplots(figsize=(8, 5))

        ax1.plot(wavelengths, R, label="R")
        ax1.plot(wavelengths, T, label="T")
        ax1.plot(wavelengths, A, label="A")
        ax1.set_xlabel("Wavelength (nm)")
        ax1.set_ylabel("Optical response (%)")
        ax1.set_title("Simple Si active layer under AM1.5G spectrum")
        ax1.legend(loc="best")
        ax1.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    except ImportError:
        print("matplotlib not installed; skipping plot.")


if __name__ == "__main__":
    main()