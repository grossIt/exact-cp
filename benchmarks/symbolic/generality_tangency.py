"""Check of lemma L2 (tangency) of docs/generality-notes.md.

For a damage parameter Phi(sigma_n, s^2) that is NOT polynomial (a power-law mixture, in the spirit of the
stress-level dependent factor of Margetin-Durka-Chmelko), the tangential gradients of sigma_n and of the
squared shear range s^2 must be parallel at a critical plane:

    n . [ (S n x n) x ((D^2 n - 2 (n^T D n) D n) x n) ] = 0     (unit sphere)

Reports the largest sine of the angle between the two tangential gradients at the numerically found
maximizer, over random instances whose maximizer has sigma_n > 0 (otherwise the damage depends on s alone).
The residual is limited by the accuracy of the derivative-free maximizer (about 1e-5).

Usage:  python benchmarks/symbolic/generality_tangency.py [--trials N]
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.optimize import minimize


def main(trials: int) -> None:
    rng = np.random.default_rng(2)
    sym = lambda a: (a + a.T) / 2
    residuals = []
    for _ in range(trials):
        D = np.diag(np.sort(rng.normal(size=3))[::-1]) * 1e-2
        S = sym(rng.normal(size=(3, 3))) * 100

        def forms(v):
            n = v / np.linalg.norm(v)
            return n, n @ S @ n, n @ D @ D @ n - (n @ D @ n) ** 2

        def phi(sigma, s2):
            p = max(sigma, 0.0)
            return np.sqrt(s2 * 1e4 + 2e-3 * p**1.37 * np.sqrt(p) + 1e-6 * p**2)

        best = None
        for start in rng.normal(size=(30, 3)):
            r = minimize(lambda v: -phi(*forms(v)[1:]), start, method="Nelder-Mead",
                         options={"xatol": 1e-12, "fatol": 1e-16, "maxiter": 4000})
            if best is None or r.fun < best.fun:
                best = r
        n = best.x / np.linalg.norm(best.x)
        if n @ S @ n <= 1e-3 * np.abs(S).max():
            continue
        t_shear = np.cross(D @ D @ n - 2 * (n @ D @ n) * (D @ n), n)
        t_normal = np.cross(S @ n, n)
        residuals.append(abs(n @ np.cross(t_shear, t_normal)) / (np.linalg.norm(t_shear) * np.linalg.norm(t_normal)))
    print(f"instances with sigma_n > 0 at the maximizer: {len(residuals)}")
    print(f"largest |sin(angle between the tangential gradients)|: {max(residuals):.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=20)
    main(parser.parse_args().trials)
