import numpy as np
from cuda_thinfilm import ThinFilmStack

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

def main():
    print("--- Angle Resolved Spectral Scan Demo ---")
    wavelengths = np.linspace(400, 800, 200)
    angles = np.linspace(0.0, 75.0, 76)
    
    # 5 layer TiO2/SiO2 DBR
    stack = ThinFilmStack(
        wavelengths=wavelengths,
        incident_medium="Air",
        substrate=1.52
    )
    for _ in range(3):
        stack.add_layer("Si", thickness_nm=65)
        stack.add_layer("SiO2", thickness_nm=103)
        
    # Scan angles
    scan = stack.angle_scan(angles=angles, polarization="unpolarized")
    
    # Shape of R is (len(angles), len(wavelengths))
    print(f"Scan shape: {scan['R'].shape}")
    print(f"Reflectance at 0 deg, 600 nm: {scan['R'][0, 100]:.2f}%")
    print(f"Reflectance at 45 deg, 600 nm: {scan['R'][45, 100]:.2f}%")
    
    if HAS_MATPLOTLIB:
        plt.figure(figsize=(10, 6))
        # 2D contour plot of reflectance vs wavelength and angle
        X, Y = np.meshgrid(wavelengths, angles)
        cp = plt.contourf(X, Y, scan["R"], cmap="viridis", levels=50)
        plt.colorbar(cp, label="Reflectance (%)")
        plt.title("Reflectance vs Wavelength & Incident Angle")
        plt.xlabel("Wavelength (nm)")
        plt.ylabel("Angle of Incidence (deg)")
        plt.savefig("angle_scan_contour.png")
        print("Saved contour plot to 'angle_scan_contour.png'")
    else:
        print("Install matplotlib to view 2D angle-wavelength contour maps.")

if __name__ == "__main__":
    main()
