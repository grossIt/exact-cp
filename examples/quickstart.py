"""Critical plane of one material point and of a small set of points."""
import numpy as np

import exact_cp as ecp

# Two load cases (MPa) and the strain range between them (tensor shear strains)
sigma_1 = ecp.from_voigt([72.7, 120.5, 50.5, 80.4, 78.8, 126.7])
sigma_2 = ecp.from_voigt([-50.0, -85.0, -40.0, 30.0, -80.0, 45.0])
strain_range = np.diag([7.30e-3, 7.19e-3, -6.02e-3])

one = ecp.fatemi_socie([sigma_1, sigma_2], strain_range, k=0.4, yield_strength=300.0)
print(one)

# The same criterion on a set of points, each with its own load cases and range
rng = np.random.default_rng(0)
stresses = np.array([[sigma_1 * s, sigma_2 * s] for s in rng.uniform(0.5, 1.5, size=6)])
ranges = np.array([strain_range * s for s in rng.uniform(0.5, 1.5, size=6)])

if __name__ == "__main__":
    field = ecp.fatemi_socie(stresses, ranges, k=0.4, yield_strength=300.0)
    print(field)
    print("damage per point:", np.array2string(field.damage, precision=6))
