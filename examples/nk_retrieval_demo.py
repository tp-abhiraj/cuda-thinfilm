import numpy as np
from cuda_thinfilm import get_nk, Material

def run_demo():
    print("=========================================================================")
    # Format according to premium visual/information standards
    print("         Retrieving n and k Refractive Index Values Demo")
    print("=========================================================================\n")

    # We will query refractive index values at a set of wavelengths
    wavelengths = np.array([400.0, 550.0, 700.0])
    print(f"Target wavelengths for query: {wavelengths} nm\n")

    # -------------------------------------------------------------------------
    # 1. Built-in Constant Refractive Indices & Shortcuts
    # -------------------------------------------------------------------------
    print("--- 1. Constants & Shortcuts ---")
    
    # Air shortcut (returns n=1.00027, k=0)
    n, k = get_nk("air", wavelengths)
    print(f"Air ('air') -> n: {n}, k: {k}")

    # Constant real index using a float
    n, k = get_nk(1.52, wavelengths)
    print(f"Constant Float (1.52) -> n: {n}, k: {k}")

    # Constant real index using a float-like string
    n, k = get_nk("1.45", wavelengths)
    print(f"Constant String ('1.45') -> n: {n}, k: {k}")

    # Constant complex refractive index (Note: k is negative imaginary part)
    n, k = get_nk(1.52 - 0.05j, wavelengths)
    print(f"Constant Complex (1.52 - 0.05j) -> n: {n}, k: {k}")
    print()

    # -------------------------------------------------------------------------
    # 2. Packaged Tabulated Database Materials (from materialLibrary.json)
    # -------------------------------------------------------------------------
    print("--- 2. Tabulated Packaged Materials ---")
    for mat_name in ["SiO2", "TiO2", "Ag", "GeO2"]:
        try:
            n, k = get_nk(mat_name, wavelengths)
            print(f"{mat_name:4s} -> n: {n}, k: {k}")
        except Exception as e:
            print(f"Could not load {mat_name}: {e}")
    print()

    # -------------------------------------------------------------------------
    # 3. Default Semiconductor Tauc-Lorentz Materials
    # -------------------------------------------------------------------------
    print("--- 3. Semiconductor Tauc-Lorentz Registry ---")
    for mat_name in ["a-Si", "a-SiN", "ITO"]:
        n, k = get_nk(mat_name, wavelengths)
        print(f"{mat_name:4s} -> n: {n}, k: {k}")
    print()

    # -------------------------------------------------------------------------
    # 4. Custom Programmatic Dispersion Models
    # -------------------------------------------------------------------------
    print("--- 4. Custom Analytical Dispersion Models ---")
    
    # Cauchy model: n(lambda) = A + B/lambda^2 + C/lambda^4
    cauchy_mat = Material.cauchy("MyCauchy", A=1.5, B=0.005, C=0.0001)
    n, k = get_nk(cauchy_mat, wavelengths)
    print(f"Cauchy ('MyCauchy') -> n: {n}, k: {k}")

    # Sellmeier model
    sellmeier_mat = Material.sellmeier(
        "MySellmeier", 
        B=[1.03961212, 0.231792344, 1.01046945], 
        C=[0.00600069867, 0.0200179144, 103.560653]
    )
    n, k = get_nk(sellmeier_mat, wavelengths)
    print(f"Sellmeier ('MySellmeier') -> n: {n}, k: {k}")

    # Tabulated Material from custom arrays
    tabulated_mat = Material.tabulated(
        "MyTabulated", 
        wavelength=[400.0, 600.0, 800.0], 
        n=[1.60, 1.55, 1.50], 
        k=[0.01, 0.00, 0.00]
    )
    n, k = get_nk(tabulated_mat, wavelengths)
    print(f"Custom Tabulated ('MyTabulated') -> n: {n}, k: {k}")
    print()

    # -------------------------------------------------------------------------
    # 5. Dynamic queries from RefractiveIndex.INFO database
    # -------------------------------------------------------------------------
    print("--- 5. Dynamic queries from RefractiveIndex.INFO ---")
    
    # Option A: Querying using a pre-configured dictionary
    dict_ref = {"shelf": "main", "book": "Si", "page": "Green-2008"}
    try:
        n, k = get_nk(dict_ref, wavelengths)
        print(f"Si (Green-2008) via dictionary -> n: {n}, k: {k}")
    except ImportError as e:
        print(f"Skipped Si: {e}")

    # Option B: Programmatically defining via Material class
    try:
        sio2_rii = Material.refractive_index_info("SiO2_Hass", "main", "SiO", "Hass")
        n, k = get_nk(sio2_rii, wavelengths)
        print(f"SiO2 (Hass) via refractive_index_info -> n: {n}, k: {k}")
    except ImportError as e:
        print(f"Skipped SiO2: {e}")

    # Option C: Accessing pre-configured library key 'SiO2_RII'
    try:
        n, k = get_nk("SiO2_RII", wavelengths)
        print(f"SiO2_RII -> n: {n}, k: {k}")
    except ImportError as e:
        print(f"Skipped SiO2_RII: {e}")
    print()

    # -------------------------------------------------------------------------
    # 6. Custom Direct Tuple Arrays
    # -------------------------------------------------------------------------
    print("--- 6. Custom Direct Tuple Arrays ---")
    
    # If you already have n and k arrays matching the target wavelengths
    n_array = np.array([1.62, 1.60, 1.58])
    k_array = np.array([0.05, 0.02, 0.01])
    
    n, k = get_nk((n_array, k_array), wavelengths)
    print(f"Direct Tuple -> n: {n}, k: {k}")
    print()

    # -------------------------------------------------------------------------
    # 7. Scalar (Single Wavelength) Queries
    # -------------------------------------------------------------------------
    print("--- 7. Scalar Queries ---")
    
    # Passing a single float instead of an array returns float values directly
    n_val, k_val = get_nk("SiO2", 550.0)
    print(f"SiO2 at 550.0 nm -> n = {n_val:.4f} (type: {type(n_val).__name__}), k = {k_val:.4f} (type: {type(k_val).__name__})")
    
    print("\n=========================================================================")
    print("Retrieval Demo finished successfully!")
    print("=========================================================================")

if __name__ == "__main__":
    run_demo()
