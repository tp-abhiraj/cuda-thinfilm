import numpy as np
from cuda_thinfilm import ThinFilmStack

def run_demo():
    # CIE grid goes from 360 to 780 nm. Let's cover this visible range
    wavelengths = np.linspace(380, 780, 400)
    
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52,
        angle_deg=0.0,
        polarization="unpolarized"
    )
    
    # 1. TiO2 (80 nm) on Glass (should appear slightly yellowish/bluish in reflection)
    stack.add_layer("TiO2", thickness_nm=80)
    
    color_tio2 = stack.reflectance_color()
    print("--- Reflected Color of TiO2 (80 nm) on Glass ---")
    print(f"XYZ: {color_tio2['XYZ']}")
    print(f"sRGB: {color_tio2['sRGB']}")
    print(f"Hex Code: {color_tio2['hex']}")
    print(f"CIELAB (Lab): {color_tio2['Lab']}")
    print()
    
    # 2. Add SiO2 (120 nm)
    stack.add_layer("SiO2", thickness_nm=120)
    color_bilayer = stack.reflectance_color()
    print("--- Reflected Color of TiO2 (80 nm)/SiO2 (120 nm) on Glass ---")
    print(f"XYZ: {color_bilayer['XYZ']}")
    print(f"sRGB: {color_bilayer['sRGB']}")
    print(f"Hex Code: {color_bilayer['hex']}")
    print(f"CIELAB (Lab): {color_bilayer['Lab']}")

if __name__ == "__main__":
    run_demo()
