from __future__ import annotations

from typing import List, Tuple, Union

import numpy as np


def cauchy(
    wavelength_nm: Union[float, np.ndarray], A: float, B: float = 0.0, C: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cauchy dispersion model: n(λ) = A + B/λ² + C/λ⁴

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    A : float
        A coefficient (dimensionless).
    B : float
        B coefficient (in micrometers squared).
    C : float
        C coefficient (in micrometers fourth).

    Returns
    -------
    n : ndarray
        Real refractive index.
    k : ndarray
        Extinction coefficient (zero).
    """
    wl_um = np.asarray(wavelength_nm, dtype=float) / 1000.0
    n = A + B / (wl_um**2) + C / (wl_um**4)
    k = np.zeros_like(n)
    return n, k


def sellmeier(
    wavelength_nm: Union[float, np.ndarray], B: List[float], C: List[float]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sellmeier dispersion model: n²(λ) = 1 + Σ B_i * λ² / (λ² - C_i)

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    B : list of float
        B_i coefficients.
    C : list of float
        C_i coefficients (in micrometers squared).

    Returns
    -------
    n : ndarray
        Real refractive index.
    k : ndarray
        Extinction coefficient (zero).
    """
    wl_um = np.asarray(wavelength_nm, dtype=float) / 1000.0
    wl2 = wl_um**2
    n2 = np.ones_like(wl_um, dtype=float)

    for bi, ci in zip(B, C):
        denom = wl2 - ci
        # Avoid division by zero
        denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
        n2 += bi * wl2 / denom

    n = np.sqrt(np.maximum(n2, 1.0))
    k = np.zeros_like(n)
    return n, k


def drude(
    wavelength_nm: Union[float, np.ndarray], eps_inf: float, plasma_frequency: float, gamma: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Drude model for metals/free carriers: ε(ω) = ε_inf - ω_p² / (ω² + i * γ * ω)

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    eps_inf : float
        High-frequency permittivity limit.
    plasma_frequency : float
        Plasma frequency (in rad/s).
    gamma : float
        Damping factor / scattering rate (in rad/s).

    Returns
    -------
    n : ndarray
        Real refractive index.
    k : ndarray
        Extinction coefficient.
    """
    c = 2.998e8  # m/s
    wl_m = np.asarray(wavelength_nm, dtype=float) * 1e-9
    omega = 2.0 * np.pi * c / wl_m

    # Complex permittivity ε = eps_inf - omega_p^2 / (omega^2 + 1j * gamma * omega)
    denom = omega**2 + 1j * gamma * omega
    epsilon = eps_inf - (plasma_frequency**2) / denom

    N = np.sqrt(epsilon)
    n = np.real(N)
    k = np.abs(np.imag(N))
    return n, k


def lorentz(
    wavelength_nm: Union[float, np.ndarray],
    eps_inf: float,
    A: List[float],
    E0: List[float],
    Gamma: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lorentz oscillator model: ε(E) = ε_inf + Σ A_i / (E0_i² - E² - 1j * Gamma_i * E)

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    eps_inf : float
        High-frequency dielectric constant.
    A : list of float
        Amplitude of each oscillator (in eV²).
    E0 : list of float
        Resonance energy of each oscillator (in eV).
    Gamma : list of float
        Broadening/damping of each oscillator (in eV).
    """
    wl_nm = np.asarray(wavelength_nm, dtype=float)
    # Energy in eV (hc = 1239.84193 eV nm)
    E = 1239.84193 / wl_nm

    epsilon = np.full_like(E, eps_inf, dtype=complex)
    for ai, e0i, gammai in zip(A, E0, Gamma):
        denom = e0i**2 - E**2 - 1j * gammai * E
        denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
        epsilon += ai / denom

    N = np.sqrt(epsilon)
    n = np.real(N)
    k = np.abs(np.imag(N))
    return n, k


def drude_lorentz(
    wavelength_nm: Union[float, np.ndarray],
    eps_inf: float,
    plasma_energy: float,
    damping_energy: float,
    A: List[float],
    E0: List[float],
    Gamma: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Drude-Lorentz model: ε(E) = ε_inf - Ep² / (E² + 1j * Ed * E) + Σ A_i / (E0_i² - E² - 1j * Gamma_i * E)

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    eps_inf : float
        High-frequency dielectric constant.
    plasma_energy : float
        Drude plasma energy (in eV).
    damping_energy : float
        Drude damping/scattering energy (in eV).
    A : list of float
        Lorentz oscillator strengths (in eV²).
    E0 : list of float
        Lorentz resonance energies (in eV).
    Gamma : list of float
        Lorentz damping coefficients (in eV).
    """
    wl_nm = np.asarray(wavelength_nm, dtype=float)
    E = 1239.84193 / wl_nm

    # Drude term
    denom_drude = E**2 + 1j * damping_energy * E
    denom_drude = np.where(np.abs(denom_drude) < 1e-9, 1e-9, denom_drude)
    epsilon = eps_inf - (plasma_energy**2) / denom_drude

    # Lorentz terms
    for ai, e0i, gammai in zip(A, E0, Gamma):
        denom_lor = e0i**2 - E**2 - 1j * gammai * E
        denom_lor = np.where(np.abs(denom_lor) < 1e-9, 1e-9, denom_lor)
        epsilon += ai / denom_lor

    N = np.sqrt(epsilon)
    n = np.real(N)
    k = np.abs(np.imag(N))
    return n, k


def _tauc_lorentz_single_eps1(
    E: np.ndarray, Eg: float, A: float, E0: float, C: float
) -> np.ndarray:
    """Analytical Kramers-Kronig calculation of the real part of Tauc-Lorentz oscillator."""
    E_safe = np.where(E == 0, 1e-12, E)

    # Using complex sqrt to safely handle any sign inside the sqrt
    gamma2 = np.real(np.sqrt(E0**2 - C**2 / 2.0 + 0j)) ** 2
    alpha = np.real(np.sqrt(4.0 * E0**2 - C**2 + 0j))

    aL = (Eg**2 - E0**2) * E_safe**2 + Eg**2 * C**2 - E0**2 * (E0**2 + 3.0 * Eg**2)
    aA = (E_safe**2 - E0**2) * (E0**2 + Eg**2) + Eg**2 * C**2
    zeta4 = (E_safe**2 - gamma2) ** 2 + alpha**2 * C**2 / 4.0

    # Avoid zero division inside logs/arctans
    denom1 = E0**2 + Eg**2 - alpha * Eg
    denom1 = np.where(np.abs(denom1) < 1e-9, 1e-9, denom1)

    term1 = (
        A
        * C
        * aL
        / (2.0 * np.pi * zeta4 * alpha * E0)
        * np.log((E0**2 + Eg**2 + alpha * Eg) / denom1)
    )
    term2 = (
        -A
        * aA
        / (np.pi * zeta4 * E0)
        * (np.pi - np.arctan((2.0 * Eg + alpha) / C) + np.arctan((alpha - 2.0 * Eg) / C))
    )
    term3 = (
        2.0
        * A
        * E0
        * Eg
        / (np.pi * zeta4 * alpha)
        * (E_safe**2 - gamma2)
        * (np.pi + 2.0 * np.arctan(2.0 / (alpha * C) * (gamma2 - Eg**2)))
    )
    term4 = (
        -A
        * E0
        * C
        * (E_safe**2 + Eg**2)
        / (np.pi * zeta4 * E_safe)
        * np.log(np.abs(E_safe - Eg) / (E_safe + Eg))
    )

    denom5 = np.sqrt((E0**2 - Eg**2) ** 2 + Eg**2 * C**2)
    denom5 = np.where(denom5 < 1e-9, 1e-9, denom5)
    term5 = (
        2.0
        * A
        * E0
        * C
        * Eg
        / (np.pi * zeta4)
        * np.log(np.abs(E_safe - Eg) * (E_safe + Eg) / denom5)
    )

    return term1 + term2 + term3 + term4 + term5


def tauc_lorentz(
    wavelength_nm: Union[float, np.ndarray],
    eps_inf: float,
    Eg: float,
    A: List[float],
    E0: List[float],
    C: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tauc-Lorentz dispersion model (vectorized, supporting multiple oscillators).

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    eps_inf : float
        High-frequency dielectric constant.
    Eg : float
        Optical band gap (in eV).
    A : list of float
        Amplitude of each oscillator.
    E0 : list of float
        Resonance energy of each oscillator (in eV).
    C : list of float
        Broadening term of each oscillator (in eV).
    """
    wl_nm = np.asarray(wavelength_nm, dtype=float)
    E = 1239.84193 / wl_nm

    eps1 = np.full_like(E, eps_inf, dtype=float)
    eps2 = np.zeros_like(E, dtype=float)

    for ai, e0i, ci in zip(A, E0, C):
        # Calculate real part contribution
        eps1 += _tauc_lorentz_single_eps1(E, Eg, ai, e0i, ci)

        # Calculate imaginary part contribution
        mask = (E > Eg) & (E > 0)
        if np.any(mask):
            denom = ((E[mask] ** 2 - e0i**2) ** 2 + ci**2 * E[mask] ** 2) * E[mask]
            denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
            eps2[mask] += (ai * e0i * ci * (E[mask] - Eg) ** 2) / denom

    # Complex permittivity ε = eps1 + 1j * eps2 or eps1 - 1j * eps2
    # In either case, N = sqrt(eps1 + 1j*eps2) yields:
    N = np.sqrt(eps1 + 1j * eps2)
    n = np.real(N)
    k = np.abs(np.imag(N))
    return n, k


def forouhi_bloomer(
    wavelength_nm: Union[float, np.ndarray],
    n_inf: float,
    Eg: float,
    A: List[float],
    B: List[float],
    C: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Forouhi-Bloomer dispersion model for amorphous materials (supporting multiple oscillators).

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    n_inf : float
        Refractive index at high photon energy.
    Eg : float
        Optical energy band gap (in eV).
    A : list of float
        Amplitudes of the oscillators.
    B : list of float
        B parameters of the oscillators (related to band structure).
    C : list of float
        C parameters of the oscillators (related to band structure).
    """
    wl_nm = np.asarray(wavelength_nm, dtype=float)
    E = 1239.84193 / wl_nm

    n = np.full_like(E, n_inf, dtype=float)
    k = np.zeros_like(E, dtype=float)

    for ai, bi, ci in zip(A, B, C):
        if 4.0 * ci - bi**2 <= 0:
            raise ValueError(f"Forouhi-Bloomer model requires 4C - B² > 0. Got B={bi}, C={ci}.")

        Q = 0.5 * np.sqrt(4.0 * ci - bi**2)

        B0 = (ai / Q) * (-0.5 * bi**2 + Eg * bi - Eg**2 + ci)
        C0 = (ai / Q) * (0.5 * (Eg**2 + ci) * bi - 2.0 * Eg * ci)

        # Extinction coefficient k
        mask = (E > Eg) & (E > 0)
        if np.any(mask):
            denom_k = E[mask] ** 2 - bi * E[mask] + ci
            denom_k = np.where(np.abs(denom_k) < 1e-9, 1e-9, denom_k)
            k[mask] += (ai * (E[mask] - Eg) ** 2) / denom_k

        # Refractive index n
        denom_n = E**2 - bi * E + ci
        denom_n = np.where(np.abs(denom_n) < 1e-9, 1e-9, denom_n)
        n += (B0 * E + C0) / denom_n

    return n, k


def gaussian_oscillator(
    wavelength_nm: Union[float, np.ndarray],
    eps_inf: float,
    A: List[float],
    E0: List[float],
    Sigma: List[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gaussian absorption line shape with Kramers-Kronig relation.

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    eps_inf : float
        High-frequency permittivity limit.
    A : list of float
        Amplitude of each oscillator.
    E0 : list of float
        Resonance energy of each oscillator (in eV).
    Sigma : list of float
        Standard deviation / width of each oscillator (in eV).
    """
    from scipy.special import dawsn

    wl_nm = np.asarray(wavelength_nm, dtype=float)
    E = 1239.84193 / wl_nm

    eps1 = np.full_like(E, eps_inf, dtype=float)
    eps2 = np.zeros_like(E, dtype=float)

    for ai, e0i, sigmai in zip(A, E0, Sigma):
        sig = max(sigmai, 1e-9)

        val_p = np.exp(-(((E - e0i) / sig) ** 2))
        val_n = np.exp(-(((E + e0i) / sig) ** 2))
        eps2 += ai * (val_p - val_n)

        eps1 += (2.0 * ai / np.sqrt(np.pi)) * (dawsn((e0i - E) / sig) + dawsn((e0i + E) / sig))

    N = np.sqrt(eps1 + 1j * eps2)
    n = np.real(N)
    k = np.abs(np.imag(N))
    return n, k


def urbach_tail(
    wavelength_nm: Union[float, np.ndarray], Eg: float, k0: float, E0: float, Eu: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Urbach tail exponential absorption model for energy below the bandgap.

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Wavelength in nanometers.
    Eg : float
        Optical energy band gap (in eV).
    k0 : float
        Amplitude factor.
    E0 : float
        Reference transition energy (in eV).
    Eu : float
        Urbach energy (in eV).
    """
    wl_nm = np.asarray(wavelength_nm, dtype=float)
    E = 1239.84193 / wl_nm
    k = np.where(E < Eg, k0 * np.exp((E - E0) / Eu), k0 * np.exp((Eg - E0) / Eu))
    n = np.zeros_like(k)
    return n, k


def thin_metal_correction(
    wavelength_nm: Union[float, np.ndarray],
    eps_inf: float,
    plasma_frequency: float,
    gamma_bulk: float,
    thickness_nm: float,
    fermi_velocity: float = 1.4e6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Drude model with size-dependent correction for thin metal films.

    gamma_eff = gamma_bulk + v_f / d
    """
    d_m = thickness_nm * 1e-9
    if d_m <= 0:
        d_m = 1e-12
    gamma_eff = gamma_bulk + fermi_velocity / d_m
    return drude(wavelength_nm, eps_inf, plasma_frequency, gamma_eff)
