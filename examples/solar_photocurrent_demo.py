import numpy as np
from cuda_thinfilm import ThinFilmStack

def main():
    print("--- Solar Cell Photocurrent (Jsc) Analysis Demo ---")
    
    # Simple thin-film solar cell active layer model on glass:
    # Air | ITO (100nm) | active layer (150nm) | Ag back contact (200nm)
    stack = ThinFilmStack(
        wavelengths=np.linspace(350, 850, 101),
        incident_medium="Air",
        substrate=1.52
    )
    stack.add_layer(1.8, thickness_nm=100.0) # ITO
    stack.add_layer(3.5 - 0.1j, thickness_nm=150.0) # absorbing semiconductor
    stack.add_layer(0.1 - 6.0j, thickness_nm=200.0) # silver reflector
    
    # Try calling photocurrent to demonstrate FileNotFoundError handling when solar dataset is not supplied
    try:
        print("Attempting to calculate active layer photocurrent (Jsc)...")
        # index 1 is active layer
        jsc = stack.photocurrent(
            solar_spectrum="AM1.5G",
            active_layer_index=1,
            iqe=0.95,
            solar_data_path="missing_solar_spectrum_am1.5g.csv"
        )
    except FileNotFoundError as e:
        print(f"[OK] Caught expected FileNotFoundError: {e}")

if __name__ == "__main__":
    main()
