import numpy as np
from cuda_thinfilm import ThinFilmStack, get_nk, Material

def main():
    print("=========================================================================")
    print("        Semiconductor Materials & Advanced Optical Matrix Demo")
    print("=========================================================================\n")

    # -------------------------------------------------------------------------
    # 1. Inspect Default Semiconductor Tauc-Lorentz Materials
    # -------------------------------------------------------------------------
    print("--- 1. Inspecting Default Semiconductor Tauc-Lorentz Materials ---")
    test_wls = np.linspace(400, 800, 5)
    materials = ["a-Si", "a-SiN", "ITO"]
    
    for mat in materials:
        print(f"\nMaterial: {mat}")
        n, k = get_nk(mat, test_wls)
        for w, nv, kv in zip(test_wls, n, k):
            print(f"  Wavelength: {w:5.1f} nm -> n = {nv:.4f}, k = {kv:.4f}")
    print()

    # -------------------------------------------------------------------------
    # 2. Build a Multilayer Stack & Compute Polarization Matrices
    # -------------------------------------------------------------------------
    print("--- 2. Building Multilayer Semiconductor Stack & Computing Matrices ---")
    # Setup a stack on a glass substrate
    wavelengths = np.linspace(400, 800, 91)
    stack = ThinFilmStack(wavelengths=wavelengths, incident_medium="air", substrate="Glass")
    
    # Add layers: ITO transparent conductor / a-Si active layer / a-SiN passivation
    stack.add_layer("ITO", thickness_nm=80.0)
    stack.add_layer("a-Si", thickness_nm=120.0)
    stack.add_layer("a-SiN", thickness_nm=50.0)
    
    print(f"Stack layers: {[l['material'] for l in stack.layers]}")
    
    # Compute the Jones matrix for reflection
    # Shape of Jones matrix: (num_wavelengths, 2, 2)
    j_matrix = stack.jones_matrix(mode="reflection")
    print(f"\nJones Matrix Shape: {j_matrix.shape}")
    print("Sample Jones Matrix at 600.0 nm (reflection):")
    idx_600 = np.argmin(np.abs(wavelengths - 600.0))
    print(j_matrix[idx_600])

    # Compute the Mueller matrix for reflection
    # Shape of Mueller matrix: (num_wavelengths, 4, 4)
    m_matrix = stack.mueller_matrix(mode="reflection")
    print(f"\nMueller Matrix Shape: {m_matrix.shape}")
    print("Sample Mueller Matrix at 600.0 nm (reflection):")
    print(m_matrix[idx_600])
    print()

    # -------------------------------------------------------------------------
    # 3. Berreman 4x4 Transfer Matrix Calculation
    # -------------------------------------------------------------------------
    print("--- 3. Berreman 4x4 Propagation Matrix (M_matrix) ---")
    # Calculate Berreman 4x4 transfer matrix at 45 degrees incidence angle
    berreman_results = stack.calculate_berreman(angle_deg=45.0)
    
    # Retrieve the accumulated 4x4 transfer matrix
    # Shape: (num_wavelengths, 4, 4)
    berreman_M = berreman_results["M_matrix"]
    print(f"Berreman M_matrix Shape: {berreman_M.shape}")
    print("Sample 4x4 Stack Transfer Matrix M at 600.0 nm:")
    print(berreman_M[idx_600])
    print()

    # -------------------------------------------------------------------------
    # 4. Dynamic RefractiveIndex.INFO Database Integration
    # -------------------------------------------------------------------------
    print("--- 4. Dynamic RefractiveIndex.INFO Integration ---")
    print("Demonstrating how to dynamically access and evaluate materials from RefractiveIndex.INFO.")
    
    # Defining wavelengths to query
    demo_wls = np.array([500.0, 632.8, 700.0])
    
    # Check if the refractiveindex package is installed
    try:
        import refractiveindex
        package_installed = True
        print("[Status] 'refractiveindex' package is installed. Querying data...")
    except ImportError:
        package_installed = False
        print("[Status] 'refractiveindex' package is NOT installed. Demonstrating graceful error handling.")

    # 4a. Query via Python Material classmethod
    print("\nMethod A: Defining material programmatically using Material.refractive_index_info:")
    try:
        sio2_rii = Material.refractive_index_info(
            name="SiO2_dynamic", 
            shelf="main", 
            book="SiO", 
            page="Hass"
        )
        n, k = get_nk(sio2_rii, demo_wls)
        for w, nv, kv in zip(demo_wls, n, k):
            print(f"  SiO2_dynamic (Hass) at {w:.1f} nm -> n = {nv:.4f}, k = {kv:.4f}")
    except ImportError as e:
        print(f"  [Graceful Catch] Raised expected ImportError: {e}")

    # 4b. Query via raw dictionary input to get_nk()
    print("\nMethod B: Accessing material directly using a dictionary:")
    dict_material = {
        "shelf": "main",
        "book": "Si",
        "page": "Green-2008"
    }
    try:
        n, k = get_nk(dict_material, demo_wls)
        for w, nv, kv in zip(demo_wls, n, k):
            print(f"  Si (Green-2008) at {w:.1f} nm -> n = {nv:.4f}, k = {kv:.4f}")
    except ImportError as e:
        print(f"  [Graceful Catch] Raised expected ImportError: {e}")

    # 4c. Query via JSON database dynamic link entry
    print("\nMethod C: Accessing a pre-configured database link entry ('SiO2_RII'):")
    try:
        n, k = get_nk("SiO2_RII", demo_wls)
        for w, nv, kv in zip(demo_wls, n, k):
            print(f"  SiO2_RII at {w:.1f} nm -> n = {nv:.4f}, k = {kv:.4f}")
    except ImportError as e:
        print(f"  [Graceful Catch] Raised expected ImportError: {e}")

    print("\n=========================================================================")
    print("Demo execution finished successfully!")
    print("=========================================================================")

if __name__ == "__main__":
    main()
