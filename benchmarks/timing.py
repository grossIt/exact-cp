"""Time per material point of the critical-plane search, serial and with worker processes.

Usage:  python benchmarks/timing.py [P] [workers ...]      (default: 2048 points, workers 1)

The criteria of the Chebyshev route (MKBM, modified SWT, generalized strain energy) run on P / 32 points.
"""
import sys
import time

import numpy as np

import exact_cp as ecp


def main():
    P = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    workers = [int(w) for w in sys.argv[2:]] or [1]
    rng = np.random.default_rng(0)

    def sym(s):
        a = rng.normal(size=(3, 3))
        return (a + a.T) / 2 * s

    S = np.array([[sym(150), sym(150)] for _ in range(P)])
    D = np.array([sym(1e-3) for _ in range(P)])
    W = np.array([sym(100) for _ in range(P)])
    cases = [
        ("Fatemi-Socie", ecp.FatemiSocie(0.4, 300), S, D, None, P),
        ("SWT", ecp.SmithWatsonTopper(), S, D, None, P),
        ("Findley", ecp.Findley(0.3), S, W, None, P),
        ("Carpinteri-Spagnoli", ecp.CarpinteriSpagnoli(250, 160), S, W, None, P),
        ("Liu VSE mode I", ecp.LiuVSE("I"), None, D, W, P),
        ("Modified KBM", ecp.ModifiedKBM(300), S, D, None, P // 32),
        ("Modified SWT", ecp.ModifiedSWT(0.5), S, D, W, P // 32),
        ("Generalized strain energy", ecp.GeneralizedStrainEnergy(1.0), S, D, None, P // 32),
    ]
    for name, crit, St, R, R2, n in cases:
        St_n = None if St is None else St[:n]
        R2_n = None if R2 is None else R2[:n]
        for w in workers:
            t = time.perf_counter()
            crit.critical_planes(St_n, R[:n], R2_n, workers=w)
            per = (time.perf_counter() - t) / n * 1e3
            print(f"{name:26s} 2 load cases, {n:5d} points, workers {w:2d}: {per:8.3f} ms/point", flush=True)


if __name__ == "__main__":
    main()
