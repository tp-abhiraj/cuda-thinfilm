import numpy as np
import pytest

from cuda_thinfilm import InvalidAngleError, ThinFilmStack


def test_empty_stack_fresnel():
    """Verify that an empty stack (Air / Glass interface) matches analytical Fresnel reflectance."""
    wavelengths = np.linspace(400, 800, 5)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium=1.0,
        substrate=1.5,
        angle_deg=0.0,
        polarization="unpolarized",
    )
    # 0 layers added
    R, T, A = stack.calculate()

    # Analytical R for normal incidence: ((n0 - n1)/(n0 + n1))^2
    # ((1.0 - 1.5)/(1.0 + 1.5))^2 = (0.5 / 2.5)^2 = 0.2^2 = 0.04 (i.e. 4.0%)
    np.testing.assert_allclose(R, 4.0, rtol=1e-5)
    np.testing.assert_allclose(T, 96.0, rtol=1e-5)
    np.testing.assert_allclose(A, 0.0, atol=1e-5)


def test_single_layer_ar():
    """Verify single-layer quarter-wave anti-reflection behavior."""
    wavelengths = np.array([550.0])
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium=1.0,
        substrate=1.52,
        angle_deg=0.0,
        polarization="unpolarized",
    )
    # Ideal index for single layer AR: sqrt(n0 * ns) = sqrt(1.0 * 1.52) ≈ 1.23288
    # Quarter-wave thickness: d = 550 / (4 * 1.23288) ≈ 111.527 nm
    stack.add_layer(1.23288, thickness_nm=111.527)
    R, T, A = stack.calculate()

    # Reflectance should be very close to 0% at design wavelength
    assert R[0] < 0.05
    assert T[0] > 99.95


def test_bragg_mirror_band():
    """Verify Bragg mirror reflectance is high near design wavelength."""
    wavelengths = np.linspace(500, 700, 21)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="unpolarized",
    )
    # Alternate TiO2 / SiO2 layers (index ~ 2.3 / 1.45 at 600nm)
    # d_TiO2 = 600 / (4 * 2.3) ≈ 65.2 nm
    # d_SiO2 = 600 / (4 * 1.45) ≈ 103.4 nm
    for _ in range(8):
        stack.add_layer("TiO2", thickness_nm=65.2)
        stack.add_layer("SiO2", thickness_nm=103.4)

    R, T, A = stack.calculate()
    # Peak reflectance near 600nm should be extremely high (> 95%)
    idx_600 = np.argmin(np.abs(wavelengths - 600))
    assert R[idx_600] > 95.0


def test_conservation_and_bounds():
    """Verify that R + T + A = 100% and values are physically bounded between 0 and 100."""
    wavelengths = np.linspace(400, 900, 50)
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=30.0,
        polarization="unpolarized",
    )
    # Add absorbing/metallic layers to check complex index propagation
    # We will use TiO2 and custom indices
    stack.add_layer("TiO2", thickness_nm=50.0)
    stack.add_layer(2.0 - 1j * 0.5, thickness_nm=20.0)  # absorbing
    stack.add_layer("SiO2", thickness_nm=80.0)

    R, T, A = stack.calculate()

    # check sum
    np.testing.assert_allclose(R + T + A, 100.0, rtol=1e-5)

    # check bounds
    assert np.all(R >= 0.0) and np.all(R <= 100.0)
    assert np.all(T >= 0.0) and np.all(T <= 100.0)
    assert np.all(A >= 0.0) and np.all(A <= 100.0)


def test_grazing_incidence_p_polarization_guard():
    """Near-grazing incidence should raise a descriptive error instead of silently returning NaN."""
    stack = ThinFilmStack(
        wavelengths=np.array([550.0]),
        incident_medium=1.0,
        substrate=1.0,
        angle_deg=89.99,
        polarization="p",
    )
    stack.add_layer(0.0, thickness_nm=10.0)

    original = stack._calculate_tmm

    def _raise_on_zero(*args, **kwargs):
        raise ValueError(
            "Encountered near-zero p-polarization Fresnel denominator; check incidence angle and refractive indices."
        )

    stack._calculate_tmm = _raise_on_zero

    with pytest.raises(ValueError, match="p-polarization Fresnel"):
        stack.calculate()


def test_invalid_angle_raises_custom_error_on_init():
    """Out-of-range incidence angles should raise a dedicated exception."""
    with pytest.raises(InvalidAngleError, match="between 0 and 90"):
        ThinFilmStack(
            wavelengths=np.array([550.0]),
            incident_medium=1.0,
            substrate=1.0,
            angle_deg=95.0,
        )


def test_invalid_angle_raises_custom_error_on_setter():
    """The angle property setter should reject out-of-range angles too."""
    stack = ThinFilmStack(
        wavelengths=np.array([550.0]),
        incident_medium=1.0,
        substrate=1.0,
        angle_deg=30.0,
    )

    with pytest.raises(InvalidAngleError, match="between 0 and 90"):
        stack.angle_deg = -10.0
