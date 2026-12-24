"""Rough life error of a deficit of the damage parameter.

The S-N curve is the axial one of the study's material (42CrMo4+QT, heat T46157), Eq. (1) of Nesladek et al., IJF 189 (2024) 108575,
with the parameters printed in its Table 3 for FAB007: s = A (C (N + B)/(N + C))^beta, fatigue limit A C^beta. The load is
scaled until the exact search predicts N0 cycles; a method whose damage parameter is short by e reads the curve at (1 - e) s(N0).
This holds for a parameter proportional to the load (Findley, Carpinteri-Spagnoli); for FS it neglects the change of the
normal stress term with the load, and for the energy parameters (proportional to its square) the stress is short by
1 - sqrt(1 - e): pass ``degree=2``. An order of magnitude, not a prediction."""
import numpy as np

A, B, C, BETA = 1087040.8, 56520.0, 97524.0, -0.665
LIMIT = A*C**BETA


def stress(N):
    return A*(C*(N + B)/(N + C))**BETA


def cycles(s):
    """Cycles to failure at stress amplitude s (MPa); inf at or below the fatigue limit."""
    s = np.asarray(s, float); x = (s/A)**(1/BETA)/C                    # (N + B)/(N + C)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(s <= LIMIT, np.inf, (x*C - B)/(1 - x))


def life_factor(e, N0=1e5, degree=1):
    """Predicted life over the life from the exact search, for a relative deficit e of the damage parameter."""
    return cycles(stress(N0)*(1 - np.asarray(e, float))**(1/degree))/N0


def deficit_for(factor, N0=1e5):
    """Deficit that multiplies the life by ``factor``."""
    return 1 - stress(factor*N0)/stress(N0)


if __name__ == '__main__':
    assert abs(cycles(stress(1e5)) - 1e5) < 1e-3 and abs(life_factor(deficit_for(2.0)) - 2) < 1e-9
    print('fatigue limit %.1f MPa, s(1e5) %.1f, s(1e6) %.1f' % (LIMIT, stress(1e5), stress(1e6)))
    print('deficit for life x 1.01, 1.1, 2, infinite: %.4f %.4f %.4f %.4f' % (*deficit_for(np.array([1.01, 1.1, 2])), 1 - LIMIT/stress(1e5)))
