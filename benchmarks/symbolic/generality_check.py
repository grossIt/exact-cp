"""Root test and degree table for the criteria listed in docs/generality-notes.md.

For each criterion and random instance: find the global maximizer on a 0.5 degree sphere grid, build the
polynomial stationarity system of the branch that is active there, polish the maximizer with Newton on the
system, and check that it converges back to the same plane (the maximizer is a root of the system). The
degree table reports deg_y of the two polynomials and the entry-degree bound on the resultant degree.

Usage:  python benchmarks/symbolic/generality_check.py [CRITERION ...] [--seeds N]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import sympy as sp
from scipy.optimize import fsolve

from generality_systems import CRITERIA, GRID_STEP, degree_bound, forms, instance, sphere_grid, system, to_np, x, y

GRID = sphere_grid(GRID_STEP)


def run(name: str, seeds: int) -> None:
    cls, builder = CRITERIA[name]
    t0 = time.time()
    ok = total = skipped = 0
    degrees = None
    for seed in range(seeds):
        D, S, W = instance(seed)
        branches = builder(D, S, W)
        F = forms(GRID, to_np(D), [to_np(M) for M in S], to_np(W))
        values = np.array([b[3](F) for b in branches])
        bi, pi = np.unravel_index(np.argmax(values), values.shape)
        nstar = GRID[pi]
        if nstar[2] < 0.15:          # maximizer near the equator belongs to another chart
            skipped += 1
            continue
        D_h, R = branches[bi][1], branches[bi][2]  # builders return 4- to 6-tuples
        eqs, label = system(D_h, R)
        if degrees is None:
            degrees = degree_bound(eqs[0], eqs[1])
        f = sp.lambdify((x, y), eqs, "numpy")
        sol, _, ier, _ = fsolve(lambda v: f(v[0], v[1]), [nstar[0] / nstar[2], nstar[1] / nstar[2]],
                                full_output=True, xtol=1e-13)
        n = np.array([sol[0], sol[1], 1.0])
        n /= np.linalg.norm(n)
        total += 1
        ok += int(ier == 1 and np.linalg.norm(n - nstar) < 0.02)
    print(f"{name:7s} class {cls}  maximizer is a root of the system: {ok}/{total}  (skipped near equator: {skipped})  "
          f"deg_y/resultant bound: {degrees}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("criteria", nargs="*", default=list(CRITERIA))
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    for name in args.criteria:
        run(name, args.seeds)
