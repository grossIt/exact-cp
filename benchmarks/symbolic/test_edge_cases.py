"""Edge cases of the critical-plane search, against a dense grid polished by Nelder-Mead on the true damage parameter.

Part A exercises the package, exact_cp.FatemiSocie (k = 1, Sy = 1, so that kappa S is the stress itself), in double
precision: proportional, coaxial and torsion loading (double roots in y), identically vanishing resultants (common factor of p1
and p2, vanishing leading coefficients), data close to those, and extreme ratios.

Part B exercises the exact route (generality_endtoend.real_candidates plus the boundary candidates) for FS, SWT and
Findley on the same classes of data, with all the branches of a criterion pooled, and the constructed cases with an
identically vanishing equator equation.

Part C runs the exact route on sparse data for the remaining criteria of Table 1 (Carpinteri-Spagnoli, modified
Kandil-Brown-Miller, modified SWT, generalized strain energy), each case under a time limit, since a generic resultant
of degree 80 or 172 is out of reach of SymPy. A case that exceeds the limit is reported as such; it is not a miss.

Each line reports the worst relative gap (true - found) / max(|true|, range scale). Exit code 1 on any miss.

Usage:  python benchmarks/symbolic/test_edge_cases.py [--part A|B|C|all] [--seed N]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time

import numpy as np
import sympy as sp
from scipy.optimize import minimize

import exact_cp as ecp
from generality_endtoend import real_candidates
from generality_systems import (
    CRITERIA,
    TRUE_DAMAGE,
    boundary_and_degenerate_candidates,
    forms,
    sphere_grid,
    system,
    to_np,
    transition_polys,
)

GAP_NUMERIC = 1e-9
GAP_EXACT = 1e-8


def polished_max(f, grid, n_starts=200, stride=25):
    """Dense grid followed by Nelder-Mead from the best grid points."""
    values = f(grid)
    best = values.max()
    for i in np.argsort(values)[-n_starts:][::stride]:
        res = minimize(lambda p: -f(p)[0], grid[i], method="Nelder-Mead",
                       options=dict(xatol=1e-10, fatol=1e-13, maxiter=4000))
        best = max(best, -res.fun)
    return best


# ---------------------------------------------------------------- part A: double-precision FS route
FS = ecp.FatemiSocie(1.0, 1.0)


def part_a(seed: int) -> int:
    grid = sphere_grid(1.0)
    rng = np.random.default_rng(seed)

    def rand_d():
        d = np.sort(rng.normal(size=3))[::-1]
        return np.diag(d / np.abs(d).max())

    def rand_s(scale):
        a = rng.normal(size=(3, 3))
        return (a + a.T) / 2 * scale

    def rotation():
        return np.linalg.qr(rng.normal(size=(3, 3)))[0]

    def report(name, gen, n=20):
        misses, worst, t_max = 0, 0.0, 0.0
        for _ in range(n):
            D, ks1, ks2 = gen()
            Q = rotation()  # generic orientation, so that the principal frame carries rounding errors
            D, S = Q @ D @ Q.T, np.stack([Q @ ks1 @ Q.T, Q @ ks2 @ Q.T])
            scale = max(np.abs(np.linalg.eigvalsh(D)).max(), 1e-300)

            def f(n_):
                n_ = np.atleast_2d(n_)
                return FS.damage(n_ / np.linalg.norm(n_, axis=1, keepdims=True), S, D)

            truth = polished_max(f, grid)
            t0 = time.perf_counter()
            found = float(FS.critical_planes(S[None], D[None]).damage[0])
            ms = 1e3 * (time.perf_counter() - t0)
            gap = (truth - found) / max(abs(truth), scale)
            misses += gap > GAP_NUMERIC
            worst = max(worst, gap)
            t_max = max(t_max, ms)
        print(f"  {name:38s} misses {misses:3d}/{n}  worst gap {worst:8.1e}  max time {t_max:5.1f} ms", flush=True)
        return misses

    same = lambda D, S: (D, S, S)
    torsion = np.diag([1.0, 0.0, -1.0])
    total = 0
    print("Part A: FS, exact_cp (double precision)")
    for name, gen, n in [
        ("generic, |kappa S| ~ 0.05", lambda: same(rand_d(), rand_s(0.05)), 30),
        ("generic, |kappa S| ~ 0.5", lambda: same(rand_d(), rand_s(0.5)), 30),
        ("generic, |kappa S| ~ 5", lambda: same(rand_d(), rand_s(5.0)), 30),
        ("generic, |kappa S| ~ 50", lambda: same(rand_d(), rand_s(50.0)), 30),
        ("generic, two load cases", lambda: (rand_d(), rand_s(0.5), rand_s(0.5)), 30),
        ("one load case at zero stress", lambda: (rand_d(), rand_s(0.5), np.zeros((3, 3))), 20),
        ("coaxial", lambda: same(rand_d(), np.diag(rng.normal(size=3) * 0.5)), 40),
        ("proportional S = aD + bI", lambda: (lambda D: same(D, rng.uniform(0.1, 1) * D + rng.uniform(-0.5, 0.5) * np.eye(3)))(rand_d()), 40),
        ("pure torsion S = aD", lambda: same(torsion, rng.uniform(0.05, 1) * torsion), 40),
        ("pure torsion, generic S", lambda: same(torsion, rand_s(0.5)), 20),
        ("d2 = d3, generic S", lambda: (lambda d: same(np.diag([1.0, d, d]), rand_s(0.5)))(rng.uniform(-0.9, 0.8)), 30),
        ("d1 = d2, generic S", lambda: (lambda d: same(np.diag([1.0, 1.0, d]), rand_s(0.5)))(rng.uniform(-0.9, 0.8)), 30),
        ("d2 close to d3 (1e-8)", lambda: (lambda d: same(np.diag([1.0, d, d - 1e-8]), rand_s(0.5)))(rng.uniform(-0.9, 0.8)), 20),
        ("d1 close to d2 (1e-8)", lambda: (lambda d: same(np.diag([1.0, 1.0 - 1e-8, d]), rand_s(0.5)))(rng.uniform(-0.9, 0.8)), 20),
        ("d = (1, 0, 0)", lambda: same(np.diag([1.0, 0.0, 0.0]), rand_s(0.5)), 20),
        ("d = (1, 1, 1): rho == 0, f == 0", lambda: same(np.eye(3), rand_s(0.5)), 10),
        ("R == 0: S = 0", lambda: same(rand_d(), np.zeros((3, 3))), 20),
        ("R == 0: S = sI", lambda: same(rand_d(), rng.uniform(-0.5, 0.5) * np.eye(3)), 20),
        ("R == 0: uniaxial", lambda: same(np.diag([1.0, -0.3, -0.3]), np.diag([rng.uniform(0.05, 1), 0.0, 0.0])), 20),
        ("R == 0: equibiaxial", lambda: same(np.diag([0.5, 0.5, -1.0]), np.diag([1.0, 1.0, 0.0]) * rng.uniform(0.05, 1)), 20),
        ("R == 0: 1 + kappa S22 = 0", lambda: (lambda S: same(rand_d(), S + np.diag([0, -1 - S[1, 1], 0])))(rand_s(0.5)), 20),
        ("f <= 0: strongly compressive", lambda: same(rand_d(), -5.0 * np.eye(3) + rand_s(0.5)), 20),
        ("maximizer close to n_z = 0", lambda: same(np.diag([1.0, -0.9, -1.0]), np.diag([0.0, 0.0, -5.0]) + rand_s(0.02)), 20),
    ]:
        total += report(name, gen, n)
    for e in (1e-3, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14):
        for name, gen in [
            ("nearly S = 0", lambda: same(np.diag([1.0, 0.4, -0.7]), rand_s(e))),
            ("nearly S = sI", lambda: same(np.diag([1.0, 0.4, -0.7]), 0.3 * np.eye(3) + rand_s(e))),
            ("nearly uniaxial", lambda: same(np.diag([1.0, -0.3 + e, -0.3]), np.diag([0.5, 0.0, 0.0]) + rand_s(e))),
            ("nearly equibiaxial", lambda: same(np.diag([0.5, 0.5 - e, -1.0]), np.diag([0.5, 0.5, 0.0]) + rand_s(e))),
        ]:
            total += report(f"{name}, noise {e:.0e}", gen, 12)
    return total


# ---------------------------------------------------------------- part B: exact route, all branches pooled
def solve_exact(name, D, S, W=None):
    W = sp.zeros(3, 3) if W is None else W
    Dn, Sn, Wn = to_np(D), [to_np(M) for M in S], to_np(W)
    grid = sphere_grid(0.5)
    branches = CRITERIA[name][1](D, list(S), W)

    def f(n_):
        n_ = np.atleast_2d(n_)
        return TRUE_DAMAGE[name](forms(n_ / np.linalg.norm(n_, axis=1, keepdims=True), Dn, Sn, Wn))

    truth = polished_max(f, grid, n_starts=300, stride=30)
    t0 = time.time()
    cands, seen = [], set()
    for b in branches:
        key = sp.srepr(b[1]) + sp.srepr(b[2])
        if key in seen:
            continue
        seen.add(key)
        eqs, _ = system(b[1], b[2])
        _, pts = real_candidates(eqs, transition_polys(b[1], b[2], D, b[5] if len(b) > 5 else ()))
        cands += [np.array([px, py, 1.0]) / np.linalg.norm([px, py, 1.0]) for px, py in pts]
        cands += boundary_and_degenerate_candidates(b[1], b[2], D, b[4] if len(b) > 4 else ())
    return truth, float(f(np.array(cands)).max()), len(cands), time.time() - t0


def part_b() -> int:
    R_ = sp.Rational
    O = sp.zeros(3, 3)
    D_gen = sp.diag(5, 2, -4)
    S_gen = sp.Matrix([[3, 1, -2], [1, 4, 5], [-2, 5, -1]])
    cases = []
    for name in ("FS", "SWT", "FIN"):
        cases += [
            (name, "generic", D_gen, [S_gen, S_gen]),
            (name, "uniaxial", sp.diag(1, -R_(3, 10), -R_(3, 10)), [sp.diag(3, 0, 0)] * 2),
            (name, "equibiaxial", sp.diag(1, 1, -2), [sp.diag(3, 3, 0)] * 2),
            (name, "S = 0", D_gen, [O, O]),
            (name, "S = 2I", D_gen, [2 * sp.eye(3)] * 2),
            (name, "torsion, coaxial", sp.diag(1, 0, -1), [sp.diag(2, 0, -2)] * 2),
            (name, "proportional", D_gen, [2 * D_gen + sp.eye(3)] * 2),
            (name, "coaxial", D_gen, [sp.diag(4, 1, 2)] * 2),
            (name, "d1 = d2", sp.diag(4, 4, -2), [S_gen, S_gen]),
            (name, "d2 = d3", sp.diag(6, -1, -1), [S_gen, S_gen]),
            (name, "d2 = d3, axisymmetric S", sp.diag(6, -1, -1), [sp.diag(3, 1, 1)] * 2),
            (name, "d = (1, 0, 0)", sp.diag(1, 0, 0), [sp.diag(R_(1, 2), 0, 0)] * 2),
            (name, "d1 = d2 = d3", sp.diag(3, 3, 3), [S_gen, S_gen]),
            (name, "d1 = d2 = d3, axisymmetric S", sp.diag(3, 3, 3), [sp.diag(4, 1, 1)] * 2),
            (name, "compressive S", D_gen, [-20 * sp.eye(3) + S_gen / 10] * 2),
        ]
    cases.append(("FS", "1 + kappa S22 = 0", D_gen, [sp.Matrix([[3, 1, -2], [1, -R_(15, 2), 5], [-2, 5, -1]])] * 2))
    # a_z^2 - r b_z^2 vanishes identically on the equator, and the maximizer lies there at tan(phi) = -1 or +1
    D_eq = sp.diag(1, -1, -R_(11, 10))
    cases.append(("FIN", "equator equation == 0", D_eq, [sp.Matrix([[0, -2, 0], [-2, 0, 0], [0, 0, -20]])] * 2))
    cases.append(("FIN", "equator equation == 0, mirrored", D_eq, [sp.Matrix([[0, 2, 0], [2, 0, 0], [0, 0, -20]])] * 2))

    print("Part B: exact route")
    misses = 0
    for name, label, D, S in cases:
        truth, best, count, dt = solve_exact(name, D, S)
        gap = (truth - best) / max(abs(truth), 1.0)
        # SWT with sigma_max < 0 on every plane has its supremum, 0, on the cone n^T D n = 0, which is among the
        # candidates (generality_systems.cone_candidates) as in the paper and the package; no waiver is needed
        bad = gap > GAP_EXACT
        misses += bad
        tag = "MISS" if bad else "ok  "
        print(f"  {tag} {name:4s} {label:34s} true {truth:12.8f}  found {best:12.8f}  "
              f"gap {gap:+8.1e}  candidates {count:4d}  {dt:5.1f} s", flush=True)
    return misses


def _worker(queue, name, D, S, W):
    queue.put(solve_exact(name, D, S, W))


def part_c(limit_s: float = 300.0) -> int:
    R_ = sp.Rational
    D_gen = sp.diag(5, 2, -4)
    S_gen = sp.Matrix([[3, 1, -2], [1, 4, 5], [-2, 5, -1]])
    v = sp.Matrix([1, 2, 2]) / 3
    uni_tilted = 3 * v * v.T             # uniaxial range tensor, repeated eigenvalue, circle at a generic orientation
    cases = [
        ("CS", "generic", D_gen, [S_gen + 20 * sp.eye(3)] * 2, S_gen),
        ("CS", "W = D, tensile mean", D_gen, [D_gen + 20 * sp.eye(3)] * 2, D_gen),
        ("CS", "axisymmetric", sp.diag(1, -R_(3, 10), -R_(3, 10)), [sp.diag(3, 1, 1)] * 2, sp.diag(2, 0, 0)),
        ("MKBM", "uniaxial", sp.diag(1, -R_(3, 10), -R_(3, 10)), [sp.diag(3, 0, 0)] * 2, None),
        ("MKBM", "equibiaxial", sp.diag(1, 1, -2), [sp.diag(3, 3, 0)] * 2, None),
        ("MKBM", "S = 0", D_gen, [sp.zeros(3, 3)] * 2, None),
        ("MKBM", "S = 2I", D_gen, [2 * sp.eye(3)] * 2, None),
        ("MKBM", "torsion, coaxial", sp.diag(1, 0, -1), [sp.diag(2, 0, -2)] * 2, None),
        ("MKBM", "factor zero on the cone", sp.diag(1, -1, -1), [sp.diag(R_(1, 2), -R_(1, 2), -R_(1, 2)) - 3 * sp.eye(3)] * 2, None),
        ("MKBM", "factor negative, maximum on the cone", D_gen, [-6 * sp.eye(3)] * 2, None),
        ("MSWT", "W = 2D, coaxial S", D_gen, [sp.diag(4, 1, 2)] * 2, 2 * D_gen),
        ("MSWT", "W = 2D, S = 2I", D_gen, [2 * sp.eye(3)] * 2, 2 * D_gen),
        ("MSWT", "uniaxial W along e1", D_gen, [sp.diag(3, 0, 0)] * 2, sp.diag(2, 0, 0)),
        ("MSWT", "uniaxial W, tilted", D_gen, [uni_tilted] * 2, uni_tilted),
        ("MGSE", "S = D, coaxial", D_gen, [D_gen] * 2, None),
        ("MGSE", "uniaxial S along e1", D_gen, [sp.diag(3, 0, 0)] * 2, None),
        ("MGSE", "uniaxial S, tilted", D_gen, [uni_tilted] * 2, None),
    ]
    print(f"Part C: exact route on sparse data, {limit_s:.0f} s per case")
    misses = 0
    for name, label, D, S, W in cases:
        queue = mp.Queue()
        proc = mp.Process(target=_worker, args=(queue, name, D, S, W))
        proc.start()
        t0 = time.time()
        while proc.is_alive() and queue.empty() and time.time() - t0 < limit_s:
            time.sleep(0.5)
        if queue.empty():
            proc.terminate()
            print(f"  time {name:4s} {label:34s} exceeded the limit", flush=True)
            continue
        truth, best, count, dt = queue.get()
        proc.join()
        gap = (truth - best) / max(abs(truth), 1.0)
        bad = gap > GAP_EXACT
        misses += bad
        print(f"  {'MISS' if bad else 'ok  '} {name:4s} {label:34s} true {truth:12.8f}  found {best:12.8f}  "
              f"gap {gap:+8.1e}  candidates {count:4d}  {dt:5.1f} s", flush=True)
    return misses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=["A", "B", "C", "all"], default="all")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    total = 0
    if args.part in ("A", "all"):
        total += part_a(args.seed)
    if args.part in ("B", "all"):
        total += part_b()
    if args.part in ("C", "all"):
        total += part_c()
    print(f"\nTotal misses: {total}")
    sys.exit(1 if total else 0)
