"""End-to-end exact solve of the polynomial system (resultant in y) against the dense-grid maximum.

Exact rational arithmetic throughout (sympy gcd and resultant, 60-digit roots), so no numerical conditioning issue
enters; the double-precision route of the package is exercised by test_edge_cases.py, part A. For each
instance the system of the branch active at the grid maximizer is solved, every real candidate (x, y) is
evaluated with the true damage parameter (maximum over all branches), and the best value is compared with
the grid maximum. The difference should be non-negative and of the size of a 0.5 degree grid.

Usage:  python benchmarks/symbolic/generality_endtoend.py [CRITERION ...]      (default: SWT CARSPA FIN)
"""
from __future__ import annotations

import argparse
import time

import mpmath
import numpy as np
import sympy as sp

from generality_systems import (
    CRITERIA,
    GRID_STEP,
    IMAG_TOL,
    TRUE_DAMAGE,
    boundary_and_degenerate_candidates,
    forms,
    instance,
    sphere_grid,
    system,
    to_np,
    transition_polys,
    x,
    y,
)

GRID = sphere_grid(GRID_STEP)


def real_roots(poly: sp.Poly) -> list[float]:
    """Real roots of a univariate rational polynomial: square-free part, 60 digits."""
    if poly.is_zero or poly.degree() < 1:
        return []
    sqf = poly.quo(poly.gcd(poly.diff()))
    if sqf.degree() < 1:
        return []
    with mpmath.workdps(60):
        coeffs = [mpmath.mpf(sp.Rational(c).p) / sp.Rational(c).q for c in sqf.all_coeffs()]
        roots = mpmath.polyroots(coeffs, maxsteps=5000, extraprec=2000)
        return [float(mpmath.re(r)) for r in roots if abs(mpmath.im(r)) < mpmath.mpf(10) ** -20 * (1 + abs(r))]


def y_roots(poly_xy: sp.Poly, xr: float) -> list[float]:
    """Real y of poly_xy(xr, y) = 0. A section that vanishes identically contributes nothing."""
    coeffs = np.array([float(c) for c in sp.Poly(poly_xy.as_expr().subs(x, sp.Float(xr, 40)), y).all_coeffs()])
    if coeffs.size < 2 or np.abs(coeffs).max() == 0.0:
        return []
    coeffs = np.trim_zeros(np.where(np.abs(coeffs) < 1e-20 * np.abs(coeffs).max(), 0.0, coeffs), "f")
    if coeffs.size < 2:
        return []
    r = np.roots(coeffs)
    return [float(v) for v in r[np.abs(r.imag) < IMAG_TOL * (1 + np.abs(r))].real]


def real_candidates(eqs, transitions=()):
    """Real candidates (x, y) of E1 = E2 = 0, with the common factor h = gcd(E1, E2) divided out.

    Points off h = 0 are common roots of the cofactors C1, C2, whose resultant does not vanish identically. On
    h = 0 the function is constant along an arc of stationary planes, which ends at a plane with n_z = 0 or
    rho = 0 (candidates of their own), at a turning point (a root of Res_y(f, df/dy) on an irreducible factor f),
    or at a zero of one of the ``transitions`` (see generality_systems.transition_polys). A vertical line x = c
    leaves the chart through e_2 and needs only its transition points.
    """
    E1, E2 = eqs
    P1, P2 = sp.Poly(E1, x, y), sp.Poly(E2, x, y)
    if P1.is_zero and P2.is_zero:
        return 0, []
    if P1.is_zero or P2.is_zero:
        h, C1, C2 = (P2 if P1.is_zero else P1), None, None
    else:
        h = sp.gcd(P1, P2)
        C1, C2 = sp.quo(P1, h), sp.quo(P2, h)

    degree, out = 0, []
    if C1 is not None:
        resultant = sp.Poly(sp.resultant(C1.as_expr(), C2.as_expr(), y), x)
        degree = resultant.degree()
        for xr in real_roots(resultant):
            out += [(xr, yr) for C in (C1, C2) for yr in y_roots(C, xr)]

    if h.total_degree() > 0:
        extra = [sp.Poly(e, x, y) for e in transitions if sp.expand(e) != 0]
        for factor, _ in sp.factor_list(h.as_expr(), x, y)[1]:
            f = sp.Poly(factor, x, y)
            if sp.degree(factor, y) == 0:
                for c in real_roots(sp.Poly(factor, x)):
                    out += [(c, yr) for e in extra for yr in y_roots(e, c)]
                continue
            turning = sp.Poly(sp.resultant(factor, sp.diff(factor, y), y), x)
            out += [(xr, yr) for xr in real_roots(turning) for yr in y_roots(f, xr)]
            for e in extra:
                crossing = sp.Poly(sp.resultant(factor, e.as_expr(), y), x)
                out += [(xr, yr) for xr in real_roots(crossing) for yr in y_roots(f, xr)]
    return degree, out


def active_branch(name, branches, Dn, Sn, Wn):
    """Grid values of the damage parameter and index of a branch active at the grid maximizer."""
    F = forms(GRID, Dn, Sn, Wn)
    values = np.array([b[3](F) for b in branches])
    if name not in TRUE_DAMAGE:  # maximum over the branches, the only definition available for these builders
        bi, pi = np.unravel_index(np.argmax(values), values.shape)
        return values.max(axis=0), bi, pi
    damage = TRUE_DAMAGE[name](F)
    pi = int(np.argmax(damage))
    return damage, int(np.argmin(np.abs(values[:, pi] - damage[pi]))), pi


def run(name: str, want: int = 3, max_seeds: int = 14) -> None:
    _, builder = CRITERIA[name]
    done = 0
    for seed in range(max_seeds):
        if done >= want:
            break
        D, S, W = instance(seed)
        branches = builder(D, S, W)
        Dn, Sn, Wn = to_np(D), [to_np(M) for M in S], to_np(W)
        values, bi, pi = active_branch(name, branches, Dn, Sn, Wn)
        done += 1
        t0 = time.time()
        eqs, _ = system(branches[bi][1], branches[bi][2])
        degree, candidates = real_candidates(eqs, transition_polys(branches[bi][1], branches[bi][2], D))
        cand_normals = []
        for xr, yr in candidates:
            n = np.array([xr, yr, 1.0])
            cand_normals.append(n / np.linalg.norm(n))
        second = branches[bi][4] if len(branches[bi]) > 4 else ()
        cand_normals.extend(boundary_and_degenerate_candidates(branches[bi][1], branches[bi][2], D, second))

        best = -np.inf
        for n in cand_normals:
            F = forms(n.reshape(1, 3), Dn, Sn, Wn)
            best = max(best, float(TRUE_DAMAGE[name](F)[0]) if name in TRUE_DAMAGE else max(float(b[3](F)[0]) for b in branches))
        print(f"{name} seed {seed}: grid max {values.max():.8f}  exact (resultant degree {degree}, "
              f"{len(cand_normals)} candidates) {best:.8f}  difference {best - values.max():+.2e}  [{time.time() - t0:.0f}s]",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("criteria", nargs="*", default=["SWT", "CARSPA", "FIN"])
    args = parser.parse_args()
    for name in args.criteria:
        run(name)
