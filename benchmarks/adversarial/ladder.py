"""Degenerate bases with a ladder of perturbation sizes (the band between 'exactly degenerate' and 'generic').

Usage: python ladder.py KIND[,KIND] [seeds] [out.pkl]
"""
import pickle
import sys
import time
import zlib

import numpy as np

import cases as C
import harness as H

kinds = sys.argv[1].split(",")
seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
out_path = sys.argv[3] if len(sys.argv) > 3 else f"ladder_{'_'.join(kinds)}.pkl"

SD, SS, SW = 1e-3, 200.0, 200.0
d, off, tt, Z, I = C.diag, C.off, C.tt, C.Z, C.I
EPS = [0.0, 1e-15, 1e-13, 1e-11, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def elastic_strain(S, nu=0.3):
    return (1 + nu) * S - nu * np.trace(S) * I


BASES = {
    "uniax single": ([d(1, 0, 0)], d(1, -0.3, -0.3), d(1, 0, 0)),
    "uniax reversed": ([d(1, 0, 0), d(-1, 0, 0)], d(1, -0.3, -0.3), d(1, 0, 0)),
    "uniax pulsating": ([d(1, 0, 0), Z], d(1, -0.3, -0.3), d(1, 0, 0)),
    "uniax compressive": ([d(-1, 0, 0), Z], d(1, -0.3, -0.3), d(1, 0, 0)),
    "uniax incompressible": ([d(1, 0, 0), d(-1, 0, 0)], d(1, -0.5, -0.5), d(1, 0, 0)),
    "equibiax single": ([d(1, 1, 0)], d(0.5, 0.5, -1), d(1, 1, 0)),
    "equibiax reversed": ([d(1, 1, 0), d(-1, -1, 0)], d(1, 1, -6 / 7), d(1, 1, 0)),
    "torsion single": ([off(0, 1)], off(0, 1), off(0, 1)),
    "torsion reversed": ([off(0, 1), -off(0, 1)], off(0, 1), off(0, 1)),
    "torsion + static tension": ([off(0, 1) + d(1, 0, 0), -off(0, 1) + d(1, 0, 0)], off(0, 1), off(0, 1)),
    "zero stress": ([Z], d(1, 0.2, -0.6), d(1, 0.3, -0.5)),
    "hydro tension": ([I], d(1, 0.2, -0.6), d(1, 0.3, -0.5)),
    "hydro compression": ([-3.0 * I], d(1, 0.2, -0.6), d(1, 0.3, -0.5)),
    "coaxial distinct": ([d(0.7, -0.2, 0.4)], d(1, 0.2, -0.6), d(1, 0.3, -0.5)),
    "coaxial reversed": ([d(0.7, -0.2, 0.4), -d(0.7, -0.2, 0.4)], d(1, 0.2, -0.6), d(1, 0.3, -0.5)),
    "proportional": ([0.6 * d(1, 0.2, -0.6) + 0.2 * I], d(1, 0.2, -0.6), d(1, 0.2, -0.6)),
    "spherical ranges": ([np.array([[0.7, 0.3, -0.4], [0.3, -0.2, 0.5], [-0.4, 0.5, 0.1]])], I, I),
    "tens-tors in phase": ([tt(1, 0.6), -tt(1, 0.6)], elastic_strain(tt(1, 0.6)), tt(1, 0.6)),
    "pure shear diag": ([d(1, -1, 0), d(-1, 1, 0)], d(1, -1, 0), d(1, -1, 0)),
    "plane strain shear": ([d(1, 0, -1)], d(1, 0, -1), d(1, 0, -1)),
    "D rank one": ([d(1, 0.3, 0)], d(1, 0, 0), d(1, 0, 0)),
    "D repeated top, generic S": ([np.array([[0.7, 0.3, -0.4], [0.3, -0.2, 0.5], [-0.4, 0.5, 0.1]])], d(1, 1, -0.4), d(1, 1, -0.4)),
    "D repeated low, generic S": ([np.array([[0.7, 0.3, -0.4], [0.3, -0.2, 0.5], [-0.4, 0.5, 0.1]])], d(1, -0.4, -0.4), d(1, -0.4, -0.4)),
    "two cases differing by hydro": ([tt(1, 0.6), tt(1, 0.6) + 0.5 * I], elastic_strain(tt(1, 0.6)), tt(1, 0.6)),
    "duplicate load cases": ([tt(1, 0.6), tt(1, 0.6)], elastic_strain(tt(1, 0.6)), tt(1, 0.6)),
}


def sym(rng):
    a = rng.normal(size=(3, 3))
    return (a + a.T) / 2


outs = []
t0 = time.perf_counter()
for kind in kinds:
    tk = time.perf_counter()
    n0 = len(outs)
    for bn, (S0, D0, W0) in BASES.items():
        for noise in ("S", "ranges", "both"):
            for eps in EPS:
                for seed in range(seeds):
                    if eps == 0.0 and (noise != "S" or seed > 1):
                        continue
                    rng = np.random.default_rng(zlib.crc32(f"{bn}|{noise}|{eps}|{seed}".encode()))
                    # eps = 0: seed 0 keeps the exact aligned tensors, seed 1 a random frame
                    Q = np.eye(3) if (eps == 0.0 and seed == 0) else np.linalg.qr(rng.normal(size=(3, 3)))[0]
                    S = [C.rot(Q, s) + (eps * sym(rng) if noise in ("S", "both") else 0.0) for s in S0]
                    D = C.rot(Q, D0) + (eps * sym(rng) if noise in ("ranges", "both") else 0.0)
                    W = C.rot(Q, W0) + (eps * sym(rng) if noise in ("ranges", "both") else 0.0)
                    outs.append(H.run(kind, [SS * s for s in S], SD * D, SW * W,
                                      label=f"{bn}|noise={noise}|eps={eps:g}|seed={seed}"))
    print(f"{kind}: {len(outs) - n0} cases in {time.perf_counter() - tk:.0f}s", flush=True)
    with open(out_path, "wb") as fh:
        pickle.dump(outs, fh)
H.summarize(outs, f"ladder {kinds}")
print(f"total {time.perf_counter() - t0:.0f}s")
