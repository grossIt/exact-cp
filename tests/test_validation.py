"""Exact search against a dense grid polished by Nelder-Mead, on generic and degenerate data, for every criterion.

Set EXACT_CP_FULL=1 for the full sizes (tens of minutes; run it on a workstation). The default sizes take a few
minutes. The gap (true - found) of the quantity that selects the plane, over the largest |value| on the grid, must stay
below GAP: the exact search may only beat the grid. A case is skipped only when the maximizer found by the grid
violates the criterion's hypothesis sigma_nn,max >= sigma_floor; a note on the result does not exempt it (modified KBM
needs no hypothesis, so its compressive cases are compared too).
"""
import os
import zlib

import numpy as np
import pytest

pytest.importorskip("scipy")

import exact_cp as ecp
from exact_cp.reference import grid_maximum, hemisphere_grid

FULL = os.environ.get("EXACT_CP_FULL") == "1"
N = 20 if FULL else 2
GAP = 1e-9
GRID = hemisphere_grid(2.0)


def sym(rng, s):
    a = rng.normal(size=(3, 3))
    return (a + a.T) / 2 * s


def rand_d(rng):
    d = np.sort(rng.normal(size=3))[::-1]
    return np.diag(d / np.abs(d).max())


def rotation(rng):
    return np.linalg.qr(rng.normal(size=(3, 3)))[0]


# Each generator returns (strain-like range D, [stress tensors], stress-like range W) in dimensionless form; W follows D
# exactly in the degenerate classes and loosely otherwise. The test scales them per criterion.
def _w(rng, D, exact):
    return D.copy() if exact else D + 0.4 * sym(rng, 1.0)


GENERATORS = {
    "generic": lambda r: (lambda D: (D, [sym(r, 1.0), sym(r, 1.0)], _w(r, D, False)))(rand_d(r)),
    "generic, strong stress": lambda r: (lambda D: (D, [sym(r, 10.0), sym(r, 10.0)], _w(r, D, False)))(rand_d(r)),
    "one load case at zero stress": lambda r: (lambda D: (D, [sym(r, 1.0), np.zeros((3, 3))], _w(r, D, False)))(rand_d(r)),
    "coaxial": lambda r: (lambda D: (D, [np.diag(r.normal(size=3))], np.diag(r.normal(size=3))))(rand_d(r)),
    "proportional": lambda r: (lambda D: (D, [r.uniform(0.1, 1) * D + r.uniform(-0.5, 0.5) * np.eye(3)], D))(rand_d(r)),
    "pure torsion": lambda r: (np.diag([1.0, 0.0, -1.0]), [r.uniform(0.05, 1) * np.diag([1.0, 0.0, -1.0])], np.diag([1.0, 0.0, -1.0])),
    "repeated d2 = d3": lambda r: (np.diag([1.0, -0.4, -0.4]), [sym(r, 1.0)], np.diag([1.0, -0.4, -0.4])),
    "repeated d1 = d2": lambda r: (np.diag([1.0, 1.0, -0.4]), [sym(r, 1.0)], np.diag([1.0, 1.0, -0.4])),
    "nearly repeated (1e-9)": lambda r: (np.diag([1.0, -0.4, -0.4 - 1e-9]), [sym(r, 1.0)], np.diag([1.0, -0.4, -0.4])),
    "zero stress": lambda r: (lambda D: (D, [np.zeros((3, 3))], _w(r, D, False)))(rand_d(r)),
    "hydrostatic stress": lambda r: (lambda D: (D, [r.uniform(-0.5, 0.5) * np.eye(3)], _w(r, D, False)))(rand_d(r)),
    "uniaxial": lambda r: (np.diag([1.0, -0.3, -0.3]), [np.diag([r.uniform(0.05, 1), 0.0, 0.0])], np.diag([1.0, 0.0, 0.0])),
    "equibiaxial": lambda r: (np.diag([0.5, 0.5, -1.0]), [np.diag([1.0, 1.0, 0.0]) * r.uniform(0.05, 1)], np.diag([1.0, 1.0, 0.0])),
    "nearly uniaxial (1e-10)": lambda r: (np.diag([1.0, -0.3 + 1e-10, -0.3]), [np.diag([0.5, 0, 0]) + sym(r, 1e-10)], np.diag([1.0, 0.0, 0.0])),
    "nearly hydrostatic stress (1e-12)": lambda r: (lambda D: (D, [0.3 * np.eye(3) + sym(r, 1e-12)], _w(r, D, False)))(rand_d(r)),
    "compressive": lambda r: (lambda D: (D, [-5.0 * np.eye(3) + sym(r, 0.5)], _w(r, D, False)))(rand_d(r)),
    "maximizer close to a coordinate circle": lambda r: (np.diag([1.0, -0.9, -1.0]), [np.diag([0.0, 0.0, -5.0]) + sym(r, 0.02)], np.diag([1.0, -0.9, -1.0])),
}

# criterion, scale of D, scale of the stresses, scale of W, primary range is "D" or "W", criterion takes W as second range
CRITERIA = {
    "FS": (ecp.FatemiSocie(0.4, 300.0), 1e-3, 375.0, None, "D", False),
    "SWT": (ecp.SmithWatsonTopper(), 1e-3, 200.0, None, "D", False),
    "Findley": (ecp.Findley(0.3), None, 200.0, 200.0, "W", False),
    "Carpinteri-Spagnoli": (ecp.CarpinteriSpagnoli(250.0, 160.0), None, 200.0, 200.0, "W", False),
    "Liu I": (ecp.LiuVSE("I"), 1e-3, None, 200.0, "D", True),
    "Liu II": (ecp.LiuVSE("II"), 1e-3, None, 200.0, "D", True),
    "MKBM": (ecp.ModifiedKBM(300.0), 1e-3, 150.0, None, "D", False),
    "Modified SWT": (ecp.ModifiedSWT(0.5), 1e-3, 200.0, 200.0, "D", True),
    "GSE": (ecp.GeneralizedStrainEnergy(1.0), 1e-3, 150.0, None, "D", False),
}
SLOW = {"Modified SWT", "GSE"}


@pytest.mark.parametrize("gen", list(GENERATORS))
@pytest.mark.parametrize("crit_name", list(CRITERIA))
def test_against_grid(crit_name, gen):
    crit, sD, sS, sW, primary, second = CRITERIA[crit_name]
    rng = np.random.default_rng(zlib.crc32(f"{crit_name}|{gen}".encode()))
    compared = 0
    for _ in range(N if (FULL or crit_name not in SLOW) else 1):
        D, S, W = GENERATORS[gen](rng)
        Q = rotation(rng)
        D, W = Q @ D @ Q.T, Q @ W @ Q.T
        S = [Q @ M @ Q.T for M in S]
        stresses = None if sS is None else [sS * M for M in S]
        rng_primary = (sD * D) if primary == "D" else (sW * W)
        rng_second = (sW * W) if second else None
        found = crit.critical_plane(stresses, rng_primary, rng_second)
        truth, _, n_true = grid_maximum(crit, stresses, rng_primary, rng_second, step_deg=1.0, polish=True, starts=8)
        if crit.sigma_floor is not None:
            s_scale = max(np.abs(M).max() for M in stresses) + 1e-300
            if max(n_true @ M @ n_true for M in stresses) < crit.sigma_floor - 1e-9 * s_scale:
                continue  # the maximizer lies outside the hypothesis of the method: nothing is claimed
        compared += 1
        found_obj = float(crit.objective(found.normal[None], stresses, rng_primary, rng_second)[0])
        scale = np.abs(crit.objective(GRID, stresses, rng_primary, rng_second)).max() + 1e-300
        assert (truth - found_obj) / scale <= GAP, (gen, truth, found_obj)
    if compared == 0:
        pytest.skip("the maximizer violates sigma_floor in every case of this class")
