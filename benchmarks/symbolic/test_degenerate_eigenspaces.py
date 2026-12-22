"""Verification of exact critical plane search under degenerate range tensors.

Tests:
1. Repeated eigenvalues d1 = d2 != d3 (great circle of eigenvectors at Z = 0)
2. Repeated eigenvalues d2 = d3 != d1 (great circle of eigenvectors at X = 0)
3. Hydrostatic range tensor d1 = d2 = d3 (rho == 0 on the entire sphere)

Verifies that pooling 1D circle stationary candidates alongside isolated principal directions
and chart roots guarantees that the exact algebraic maximum is >= the dense grid maximum.
"""
from __future__ import annotations

import sys
import numpy as np
import sympy as sp

sys.stdout.reconfigure(line_buffering=True)

from generality_systems import (
    CRITERIA,
    TRUE_DAMAGE,
    boundary_and_degenerate_candidates,
    forms,
    rand_sym,
    sphere_grid,
    system,
    to_np,
)
from generality_endtoend import real_candidates

GRID = sphere_grid(0.5)  # 0.5 degree dense grid standard


def test_case(name: str, D_sym: sp.Matrix, description: str):
    rng = np.random.default_rng(42)
    S_sym = [rand_sym(rng, scale=1.0), rand_sym(rng, scale=1.0)]
    W_sym = rand_sym(rng, scale=1.0)

    _, builder = CRITERIA[name]
    branches = builder(D_sym, S_sym, W_sym)
    Dn = to_np(D_sym)
    Sn = [to_np(M) for M in S_sym]
    Wn = to_np(W_sym)

    # Dense grid benchmark
    F_grid = forms(GRID, Dn, Sn, Wn)
    damage = TRUE_DAMAGE[name](F_grid)
    pi = int(np.argmax(damage))
    grid_max = float(damage[pi])
    bi = int(np.argmin([abs(float(b[3](F_grid)[pi]) - grid_max) for b in branches]))

    # Exact solve of active branch
    active_branch = branches[bi]
    eqs, label = system(active_branch[1], active_branch[2])
    deg, chart_roots = real_candidates(eqs)

    cand_normals = []
    for xr, yr in chart_roots:
        v = np.array([xr, yr, 1.0])
        cand_normals.append(v / np.linalg.norm(v))

    # Add 1D circle and boundary candidates
    b_cands = boundary_and_degenerate_candidates(active_branch[1], active_branch[2], D_sym)
    cand_normals.extend(b_cands)

    best_val = -np.inf
    best_n = None
    for n in cand_normals:
        F = forms(n.reshape(1, 3), Dn, Sn, Wn)
        val = float(TRUE_DAMAGE[name](F)[0])
        if val > best_val:
            best_val = val
            best_n = n

    diff = best_val - grid_max
    print(f"[{name:4s}] {description}", flush=True)
    print(f"       Grid max: {grid_max:.8f} | Exact: {best_val:.8f} | Diff: {diff:+.2e} | Candidates: {len(cand_normals)}", flush=True)
    assert diff >= -1e-6, f"Exact value {best_val} is smaller than grid maximum {grid_max}"


def main():
    print("=== Testing Degenerate Eigenvalues and Eigenspace Great Circles ===", flush=True)

    # 1. d1 = d2 != d3 (Z = 0 is a 1D circle of eigenvectors)
    D_d12 = sp.diag(4, 4, -2)
    for crit in ["FS", "SWT", "FIN"]:
        test_case(crit, D_d12, "d1 = d2 = 4, d3 = -2 (equator circle Z = 0)")

    # 2. d2 = d3 != d1 (X = 0 is a 1D circle of eigenvectors)
    D_d23 = sp.diag(6, -1, -1)
    for crit in ["FS", "SWT", "FIN"]:
        test_case(crit, D_d23, "d2 = d3 = -1, d1 = 6 (circle X = 0)")

    # 3. Hydrostatic D (d1 = d2 = d3)
    D_hyd = sp.diag(3, 3, 3)
    for crit in ["FS", "FIN"]:
        test_case(crit, D_hyd, "d1 = d2 = d3 = 3 (hydrostatic, rho == 0 everywhere)")

    print("\nALL DEGENERATE EIGENSPACE TESTS PASSED!")


if __name__ == "__main__":
    main()
