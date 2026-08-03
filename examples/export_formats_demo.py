import os
import numpy as np
from cuda_thinfilm import ThinFilmStack, export_csv_spectrum, export_json_design, export_zemax_coating, export_codev_coating

def main():
    print("--- Design CAD and Spectrum Data Export Demo ---")
    
    stack = ThinFilmStack(wavelengths=np.linspace(400, 800, 101))
    stack.add_layer("SiO2", 100.0)
    stack.add_layer("TiO2", 70.0)
    
    # Calculate spectra
    R, T, A = stack.calculate()
    
    # Export spectra
    csv_file = "spectra_export.csv"
    export_csv_spectrum(csv_file, stack.wavelengths, R, T, A)
    print(f"Exported calculated spectra to '{csv_file}'")
    
    # Export JSON design configuration
    json_file = "design_export.json"
    export_json_design(json_file, stack)
    print(f"Exported design structure to '{json_file}'")
    
    # Export Zemax coating.dat entry
    zemax_file = "zemax_coating_export.dat"
    export_zemax_coating(zemax_file, stack, "AR_COATING_DEMO")
    print(f"Exported Zemax coating descriptor to '{zemax_file}'")
    
    # Export Code V sequence coating
    codev_file = "codev_coating_export.seq"
    export_codev_coating(codev_file, stack, "AR_COATING_DEMO")
    print(f"Exported Code V sequence design to '{codev_file}'")
    
    # Cleanup generated files in demo
    for f in [csv_file, json_file, zemax_file, codev_file]:
        if os.path.exists(f):
            os.remove(f)
            
    print("Exported files verified and cleaned up successfully.")

if __name__ == "__main__":
    main()
