import numpy as np

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _check_matplotlib():
    if not HAS_MATPLOTLIB:
        raise ImportError(
            "Plotting requires matplotlib. Install with: pip install cuda-thinfilm[plot]"
        )


def plot_spectrum(
    wavelengths, R, T, A=None, title="Reflection & Transmission Spectrum", save_path=None, show=True
):
    """
    Plot reflectance, transmittance, and optionally absorptance spectra.
    """
    _check_matplotlib()
    plt.figure(figsize=(8, 5))
    plt.plot(wavelengths, R, label="Reflectance (R)", color="crimson", lw=2)
    plt.plot(wavelengths, T, label="Transmittance (T)", color="dodgerblue", lw=2)
    if A is not None:
        plt.plot(wavelengths, A, label="Absorptance (A)", color="dimgray", lw=1.5, ls="--")
    plt.title(title)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Optical Response (%)")
    plt.ylim(-2, 102)
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close()


def plot_field(
    z,
    E2,
    boundaries=None,
    layer_names=None,
    title="Standing Wave Electric Field Intensity",
    save_path=None,
    show=True,
):
    """
    Plot spatial electric standing-wave field intensity profile |E(z)|^2.
    """
    _check_matplotlib()
    plt.figure(figsize=(9, 5))
    plt.plot(z, E2, color="crimson", lw=2, label="|E(z)|^2")
    if boundaries is not None:
        for i in range(len(boundaries) - 1):
            color = "bisque" if i % 2 == 0 else "lightblue"
            name = (
                layer_names[i]
                if (layer_names is not None and i < len(layer_names))
                else f"Layer {i + 1}"
            )
            plt.axvspan(
                boundaries[i],
                boundaries[i + 1],
                color=color,
                alpha=0.3,
                label=name if i < 2 or layer_names is not None else "",
            )
    plt.title(title)
    plt.xlabel("Position z (nm)")
    plt.ylabel("Normalized Electric Field Intensity")
    plt.xlim(z.min(), z.max())
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close()


def plot_admittance_locus(
    y_real, y_imag, labels=None, title="Admittance Locus", save_path=None, show=True
):
    """
    Plot complex admittance locus trajectory Im(Y) vs Re(Y).
    """
    _check_matplotlib()
    plt.figure(figsize=(7, 5))
    plt.plot(y_real, y_imag, "o-", color="darkorange", lw=2)
    if labels is not None:
        for idx, label in enumerate(labels):
            if idx < len(y_real):
                plt.text(y_real[idx], y_imag[idx] + 0.0001, f" {label}", color="blue", va="bottom")
    plt.title(title)
    plt.xlabel("Real Admittance (Re(Y))")
    plt.ylabel("Imaginary Admittance (Im(Y))")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close()


def plot_growth_curve(
    thicknesses,
    signal,
    turning_points_thicknesses=None,
    turning_points_values=None,
    quantity_name="Reflectance",
    title="Optical Monitoring Growth Curve",
    save_path=None,
    show=True,
):
    """
    Plot single-wavelength growth curve monitoring signal.
    """
    _check_matplotlib()
    plt.figure(figsize=(10, 5))
    plt.plot(thicknesses, signal, label=quantity_name, color="blue")
    if turning_points_thicknesses is not None and turning_points_values is not None:
        plt.scatter(
            turning_points_thicknesses,
            turning_points_values,
            color="red",
            zorder=5,
            label="Turning Points",
        )
    plt.title(title)
    plt.xlabel("Deposited Thickness (nm)")
    plt.ylabel(f"{quantity_name} (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close()


def plot_angle_map(
    angles,
    wavelengths,
    R_map,
    quantity_name="Reflectance",
    title="Angular and Spectral Map",
    save_path=None,
    show=True,
):
    """
    Plot 2D angular and spectral map of reflection or transmission.
    """
    _check_matplotlib()
    plt.figure(figsize=(9, 5))
    X, Y = np.meshgrid(wavelengths, angles)
    cp = plt.contourf(X, Y, R_map, 100, cmap="viridis")
    plt.colorbar(cp, label=f"{quantity_name} (%)")
    plt.title(title)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Angle of Incidence (deg)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
    else:
        plt.close()
