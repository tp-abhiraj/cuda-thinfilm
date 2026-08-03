from cuda_thinfilm import analyze_stack_stress

def main():
    print("--- Mechanical/Thermal Mismatch Stress and Curvature Demo ---")
    
    # 2-layer dielectric coating on a Silicon wafer substrate
    # Substrate thickness is 0.5 mm = 0.0005 m
    # Intrinsic stresses: SiO2 compressive (-150 MPa), TiO2 tensile (250 MPa)
    layers = [
        {
            "material": "SiO2", 
            "thickness_nm": 200.0, 
            "intrinsic_stress": -150e6, # -150 MPa
            "youngs_modulus": 70e9, 
            "poisson_ratio": 0.17, 
            "cte": 0.5e-6
        },
        {
            "material": "TiO2", 
            "thickness_nm": 150.0, 
            "intrinsic_stress": 250e6, # +250 MPa
            "youngs_modulus": 130e9, 
            "poisson_ratio": 0.22, 
            "cte": 8.0e-6
        }
    ]
    
    substrate_properties = {
        "youngs_modulus": 130e9, # Silicon (100) typical
        "poisson_ratio": 0.28,
        "thickness": 0.0005, # 0.5 mm substrate
        "cte": 2.6e-6 # Silicon CTE
    }
    
    # Analyze stress after deposition at 250 °C and measurement at room temperature 20 °C (dT = -230 K)
    stress_analysis = analyze_stack_stress(
        layers,
        substrate_properties,
        deposition_temperature=250.0,
        measurement_temperature=20.0
    )
    
    print(f"Substrate Curvature: {stress_analysis['curvature_m1']:.6f} m^-1")
    print(f"Substrate Radius of Curvature: {stress_analysis['radius_of_curvature_m']:.2f} meters")
    print("\nLayer details:")
    for detail in stress_analysis["layer_details"]:
        print(f"  Layer {detail['index']} ({detail['material']}):")
        print(f"    Intrinsic Stress: {detail['intrinsic_stress_pa']/1e6:.1f} MPa")
        print(f"    Thermal Mismatch Stress: {detail['thermal_stress_pa']/1e6:.1f} MPa")
        print(f"    Total Combined Stress: {detail['total_stress_pa']/1e6:.1f} MPa")

if __name__ == "__main__":
    main()
