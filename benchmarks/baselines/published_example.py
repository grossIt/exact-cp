"""The published example of Sgamma et al., Int. J. Fatigue 182 (2024) 108191 (Table 3), searched with `exact_cp`.

Elastic-plastic FE histories of the critical node of a notched S355 specimen, one proportional and two non-proportional
loadings, from the public SeAn-CP repository (commit a3ade97). The range is the pair of states of the published MATLAB
script (load steps 36 and 40, 1-based). Their Findley factor is Delta tau + k sigma_nn,max with k = 0.67, i.e. twice the
Findley parameter of `exact_cp` with k = 0.335.

usage (from this folder, with the benchmarks dependency group):
  uv run --group benchmarks python published_example.py <path to a SeAn-CP clone at a3ade97>
"""
import os
import sys

import numpy as np
import exact_cp as ecp
from exact_cp.reference import grid_maximum

A, B = 35, 39
SY, K_FS, K_FI = 300.0, 0.4, 0.67
# maxima and the two conjugate planes (theta, psi, rad) of Table 3, "Novel" columns
PUBLISHED = {
    "PROP": (0.0128, 663.0, ((1.411, -2.25), (1.41, -0.87)), ((1.403, -2.19), (1.403, -0.93))),
    "NON_PROP_1": (0.0123, 657.0, ((1.576, -2.25), (1.576, -0.893)), ((1.574, -2.18), (1.574, -0.943))),
    "NON_PROP_2": (0.0042, 536.0, ((1.725, -2.28), (1.725, -0.858)), ((1.724, -0.945), (1.706, -2.19))),
}


def tensors(c, shear):
    T = np.zeros((len(c), 3, 3))
    for a in range(3):
        T[:, a, a] = c[:, a]
    for (a, b), k in (((0, 1), 3), ((1, 2), 4), ((0, 2), 5)):  # ANSYS order xy, yz, xz
        T[:, a, b] = T[:, b, a] = shear * c[:, k]
    return T


def normal(theta, psi):
    return np.array([np.sin(theta) * np.cos(psi), np.sin(theta) * np.sin(psi), np.cos(theta)])


def three_circles(criterion, H, D, families, n=20001):
    """Best value of `criterion` on the three SeAn-CP circles (span of the extreme eigenvectors of each tensor)."""
    t = np.linspace(0, np.pi, n)[:, None]
    best = 0.0
    for T in families:
        v = np.linalg.eigh(T)[1]
        best = max(best, criterion.damage(np.cos(t) * v[:, 0] + np.sin(t) * v[:, 2], H, D).max())
    return best


if __name__ == "__main__":
    for name, (fs_pub, fi_pub, fs_planes, fi_planes) in PUBLISHED.items():
        rows = np.loadtxt(os.path.join(sys.argv[1], f"Results_2D_TE_TO_{name}", "risultati_368.csv"), delimiter=",", skiprows=2)
        eps = tensors(rows[:, 1:7], 0.5) + tensors(rows[:, 7:13], 0.5)
        sig = tensors(rows[:, 13:19], 1.0)
        H, de, ds = sig[[A, B]], eps[A] - eps[B], sig[A] - sig[B]
        for label, crit, D, factor, pub, planes in (("FS", ecp.FatemiSocie(K_FS, SY), de, 1.0, fs_pub, fs_planes),
                                                    ("Findley", ecp.Findley(K_FI / 2), ds, 2.0, fi_pub, fi_planes)):
            r = crit.critical_plane(H, D)
            ref = grid_maximum(crit, H, D)
            ref = getattr(ref, "damage", ref[0] if isinstance(ref, tuple) else ref)
            at_pub = max(crit.damage(normal(*p)[None], H, D)[0] for p in planes)
            angle = min(np.degrees(np.arccos(min(1.0, abs(r.normal @ normal(*p))))) for p in planes)
            circles = three_circles(crit, H, D, (D if label == "Findley" else de, *H))
            print(f"{name:11s} {label:8s} exact {factor * r.damage:.6g}  published {pub:.6g} ({pub / (factor * r.damage) - 1:+.2%})  "
                  f"on the published plane {factor * at_pub:.6g}  angle {angle:.2f} deg  refined scan/exact-1 {ref / r.damage - 1:+.1e}  "
                  f"three circles deficit {1 - circles / r.damage:.1e}")
