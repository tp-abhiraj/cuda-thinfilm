from cuda_thinfilm import analyze_stack_stress, calculate_stoney_curvature, calculate_thermal_stress


def test_stoney_curvature():
    # Test flat substrate limit
    curvature, radius = calculate_stoney_curvature([], 70e9, 0.17, 0.001)
    assert curvature == 0.0
    assert radius == float("inf")

    # Test positive stress (tensile -> concave -> positive radius)
    curvature, radius = calculate_stoney_curvature([(100.0, 1e8)], 70e9, 0.17, 0.001)
    assert curvature > 0.0
    assert radius > 0.0

    # Test negative stress (compressive -> convex -> negative radius)
    curvature, radius = calculate_stoney_curvature([(100.0, -1e8)], 70e9, 0.17, 0.001)
    assert curvature < 0.0
    assert radius < 0.0


def test_thermal_stress():
    # If CTE film > CTE sub and dT > 0 (heating up), film is under compression (negative stress)
    # Wait, CTE sub - CTE film. If CTE sub < CTE film, sub - film is negative. Heating (dT > 0) -> negative stress.
    stress = calculate_thermal_stress(70e9, 0.17, 8e-6, 4e-6, 100.0)
    assert stress < 0.0


def test_analyze_stack_stress():
    layers = [
        {
            "material": "SiO2",
            "thickness_nm": 100.0,
            "intrinsic_stress": -1e8,
            "youngs_modulus": 70e9,
            "poisson_ratio": 0.17,
            "cte": 0.5e-6,
        },
        {
            "material": "TiO2",
            "thickness_nm": 100.0,
            "intrinsic_stress": 2e8,
            "youngs_modulus": 120e9,
            "poisson_ratio": 0.22,
            "cte": 8.0e-6,
        },
    ]
    sub_prop = {"youngs_modulus": 70e9, "poisson_ratio": 0.17, "thickness": 0.001, "cte": 4.0e-6}

    res = analyze_stack_stress(
        layers, sub_prop, deposition_temperature=20.0, measurement_temperature=120.0
    )
    assert "curvature_m1" in res
    assert "radius_of_curvature_m" in res
    assert len(res["layer_details"]) == 2
