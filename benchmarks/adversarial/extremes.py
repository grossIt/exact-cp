"""Extreme material constants, extreme ratios between stresses and ranges, extreme units.

Usage: python extremes.py KIND[,KIND] [out.pkl]
"""
import pickle
import sys
import time
import zlib

import numpy as np

import cases as C
import harness as H

kinds = sys.argv[1].split(",")
out_path = sys.argv[2] if len(sys.argv) > 2 else f"extremes_{'_'.join(kinds)}.pkl"
d, off, tt, Z, I = C.diag, C.off, C.tt, C.Z, C.I
G1 = np.array([[0.7, 0.3, -0.4], [0.3, -0.2, 0.5], [-0.4, 0.5, 0.1]])
G2 = np.array([[-0.3, 0.6, 0.2], [0.6, 0.5, -0.1], [0.2, -0.1, 0.4]])
GD = np.array([[0.9, 0.35, -0.26], [0.35, 0.64, 0.29], [-0.26, 0.29, -0.36]])
GW = np.array([[1.0, -0.2, 0.3], [-0.2, 0.1, 0.45], [0.3, 0.45, -0.7]])


def el(S, nu=0.3):
    return (1 + nu) * S - nu * np.trace(S) * I


BASES = {
    "generic": ([G1, G2], GD, GW),
    "generic single": ([G1], GD, GW),
    "uniax reversed": ([d(1, 0, 0), d(-1, 0, 0)], d(1, -0.3, -0.3), d(1, 0, 0)),
    "uniax pulsating": ([d(1, 0, 0), Z], d(1, -0.3, -0.3), d(1, 0, 0)),
    "torsion reversed": ([off(0, 1), -off(0, 1)], off(0, 1), off(0, 1)),
    "tens-tors in phase": ([tt(1, 0.6), -tt(1, 0.6)], el(tt(1, 0.6)), tt(1, 0.6)),
    "tens-tors oop 4": ([tt(1, 0), tt(0, 0.6), tt(-1, 0), tt(0, -0.6)], el(tt(1, 0.6)), tt(1, 0.6)),
    "high mean generic": ([G1 + 0.05 * G2, G1 - 0.05 * G2], el(0.1 * G2), 0.1 * G2),
    "coaxial": ([d(0.7, -0.2, 0.4)], d(1, 0.2, -0.6), d(1, 0.3, -0.5)),
}
LADDER = [1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e6, 1e9, 1e12]
PARAMS = {
    "FS": [dict(k=k, sy=300.0) for k in [0.0] + [0.4 * c for c in LADDER]],
    "SWT": [{}],
    "Findley": [dict(k=0.3 * c) for c in LADDER],
    "CS": [dict(f=250.0, t=160.0 * c) for c in LADDER],
    "LiuI": [{}],
    "LiuII": [{}],
    "MKBM": [dict(sy=300.0 * c) for c in LADDER],
    "MSWT": [dict(a=a) for a in [0.0, 1e-12, 1e-9, 1e-6, 1e-3, 0.1, 0.5, 0.9, 1 - 1e-3, 1 - 1e-6, 1 - 1e-9, 1 - 1e-12, 1.0]],
    "GSE": [dict(k=k) for k in [0.0] + LADDER],
}
SD, SS, SW = 1e-3, 200.0, 200.0
outs = []
t0 = time.perf_counter()
for kind in kinds:
    tk = time.perf_counter()
    n0 = len(outs)
    for bn, (S0, D0, W0) in BASES.items():
        for frame in ("aligned", "rotated"):
            rng = np.random.default_rng(zlib.crc32(f"{bn}|{frame}".encode()))
            Q = np.eye(3) if frame == "aligned" else np.linalg.qr(rng.normal(size=(3, 3)))[0]
            S = [C.rot(Q, s) for s in S0]
            D, W = C.rot(Q, D0), C.rot(Q, W0)
            for par in PARAMS[kind]:  # material constants
                outs.append(H.run(kind, [SS * s for s in S], SD * D, SW * W, par=par, label=f"{bn}|{frame}|par={par}"))
            for c in LADDER:  # stresses scaled against the ranges and the constants
                if c == 1.0:
                    continue
                outs.append(H.run(kind, [SS * c * s for s in S], SD * D, SW * W, label=f"{bn}|{frame}|stress x{c:g}"))
                outs.append(H.run(kind, [SS * s for s in S], SD * D, SW * c * W, label=f"{bn}|{frame}|W x{c:g}"))
                outs.append(H.run(kind, [SS * s for s in S], SD * c * D, SW * W, label=f"{bn}|{frame}|D x{c:g}"))
            for u in (1e-150, 1e-100, 1e-30, 1e30, 1e100, 1e150):  # absurd units: must not crash or return nonsense
                outs.append(H.run(kind, [SS * u * s for s in S], SD * u * D, SW * u * W, label=f"{bn}|{frame}|all x{u:g}"))
    print(f"{kind}: {len(outs) - n0} cases in {time.perf_counter() - tk:.0f}s", flush=True)
    with open(out_path, "wb") as fh:
        pickle.dump(outs, fh)
H.summarize(outs, f"extremes {kinds}")
print(f"total {time.perf_counter() - t0:.0f}s")
