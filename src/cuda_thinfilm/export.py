from __future__ import annotations

import csv
import json

import numpy as np

from cuda_thinfilm.engine import ThinFilmStack


def export_csv_spectrum(
    filename: str,
    wavelengths: np.ndarray,
    reflectance: np.ndarray,
    transmittance: np.ndarray,
    absorptance: np.ndarray,
) -> None:
    """
    Export calculated spectra (reflectance, transmittance, absorptance) to a CSV file.

    Parameters
    ----------
    filename : str
        Target file path.
    wavelengths : ndarray
        1D array of wavelengths.
    reflectance : ndarray
        1D array of reflectance values (%).
    transmittance : ndarray
        1D array of transmittance values (%).
    absorptance : ndarray
        1D array of absorptance values (%).
    """
    w = np.asarray(wavelengths)
    r = np.asarray(reflectance)
    t = np.asarray(transmittance)
    a = np.asarray(absorptance)

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Wavelength (nm)", "Reflectance (%)", "Transmittance (%)", "Absorptance (%)"]
        )
        for idx in range(len(w)):
            writer.writerow([w[idx], r[idx], t[idx], a[idx]])


def export_json_design(filename: str, stack: ThinFilmStack) -> None:
    """
    Export the thin film stack layer structure to a JSON file.

    Parameters
    ----------
    filename : str
        Target file path.
    stack : ThinFilmStack
        The thin film stack to export.
    """
    design_data = {
        "incident_medium": str(stack.incident_medium),
        "substrate": str(stack.substrate),
        "temperature_c": getattr(stack, "_temperature", None),
        "layers": [],
    }

    for idx, layer in enumerate(stack.layers):
        mat = layer["material"]
        if hasattr(mat, "name"):
            mat_name = mat.name
        else:
            mat_name = str(mat)

        design_data["layers"].append(
            {
                "index": idx,
                "material": mat_name,
                "thickness_nm": layer["thickness_nm"],
                "packing_density": layer.get("packing_density", 1.0),
                "roughness_nm": layer.get("roughness_nm", 0.0),
            }
        )

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(design_data, f, indent=4)


def export_zemax_coating(
    filename: str, stack: ThinFilmStack, coating_name: str = "CUSTOM_COATING"
) -> None:
    """
    Export the thin film stack layer structure as a Zemax coating.dat format entry.

    Parameters
    ----------
    filename : str
        Target file path.
    stack : ThinFilmStack
        The thin film stack to export.
    coating_name : str, optional
        Name of the coating in the Zemax file (default: "CUSTOM_COATING").
    """
    lines = []
    lines.append("! Zemax coating.dat entry exported from cuda-thinfilm")
    lines.append(f"! Coating: {coating_name}")
    lines.append("")
    lines.append(f"COATING {coating_name}")

    for layer in stack.layers:
        mat = layer["material"]
        if hasattr(mat, "name"):
            mat_name = mat.name
        else:
            mat_name = str(mat)

        thickness_um = layer["thickness_nm"] * 0.001
        lines.append(f"M {mat_name} {thickness_um:.8f}")

    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def export_codev_coating(
    filename: str, stack: ThinFilmStack, coating_name: str = "CUSTOM_COATING"
) -> None:
    """
    Export the thin film stack layer structure as a Code V coating sequence (.seq) entry.

    Parameters
    ----------
    filename : str
        Target file path.
    stack : ThinFilmStack
        The thin film stack to export.
    coating_name : str, optional
        Name of the coating (default: "CUSTOM_COATING").
    """
    lines = []
    lines.append("! Code V coating sequence file exported from cuda-thinfilm")
    lines.append(f"! Coating: {coating_name}")
    lines.append("")
    lines.append(f"CCT {coating_name}")

    for layer in stack.layers:
        mat = layer["material"]
        if hasattr(mat, "name"):
            mat_name = mat.name
        else:
            mat_name = str(mat)
        thickness_um = layer["thickness_nm"] * 0.001
        lines.append(f"  {thickness_um:.8f} {mat_name}")

    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def export_yaml_design(filename: str, stack: ThinFilmStack) -> None:
    """Export the thin film stack layer structure to a YAML file."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError("PyYAML is required for YAML stack export. Install 'pyyaml'.") from exc

    design_data = {
        "incident_medium": stack.incident_medium,
        "substrate": stack.substrate,
        "temperature_c": getattr(stack, "_temperature", None),
        "layers": [],
    }

    for idx, layer in enumerate(stack.layers):
        mat = layer["material"]
        if hasattr(mat, "name"):
            mat_name = mat.name
        else:
            mat_name = str(mat)

        design_data["layers"].append(
            {
                "index": idx,
                "material": mat_name,
                "thickness_nm": layer["thickness_nm"],
                "packing_density": layer.get("packing_density", 1.0),
                "roughness_nm": layer.get("roughness_nm", 0.0),
            }
        )

    with open(filename, "w", encoding="utf-8") as f:
        yaml.safe_dump(design_data, f, sort_keys=False)


def export_rt_table(filename: str, stack: ThinFilmStack) -> None:
    """Export R/T/A vs wavelength table to a CSV file."""
    R, T, A = stack.calculate()
    export_csv_spectrum(filename, stack.wavelengths, R, T, A)


def export_rt_angle_table(filename: str, stack: ThinFilmStack, angles: np.ndarray) -> None:
    """Export R/T/A vs wavelength/angle table to a CSV file."""
    scan = stack.scan_angle_wavelength(stack.wavelengths, angles)
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Angle (deg)", "Wavelength (nm)", "R (%)", "T (%)", "A (%)"])
        for a_idx, angle in enumerate(angles):
            for w_idx, wl in enumerate(stack.wavelengths):
                r_val = scan["R"][a_idx, w_idx]
                t_val = scan["T"][a_idx, w_idx]
                a_val = scan["A"][a_idx, w_idx]
                writer.writerow([angle, wl, r_val, t_val, a_val])
