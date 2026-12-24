"""Canonical fatigue histories x special range tensors x frames, every case against the oracle.

Usage: python structured.py KIND[,KIND] [rotations] [hist_step] [out.pkl] [offset]
  rotations: comma-separated among aligned, perm, rot45z, generic (default aligned,generic)
  hist_step: take every hist_step-th history (default 1: all, about 100 minutes for the six fast criteria)
  offset: first history taken (default 0); offsets 0 to hist_step - 1 split the histories among processes
"""
import pickle
import sys
import time

import numpy as np

import cases as C
import harness as H

kinds = sys.argv[1].split(",")
rot_names = sys.argv[2].split(",") if len(sys.argv) > 2 else ["aligned", "generic"]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 1
out_path = sys.argv[4] if len(sys.argv) > 4 else f"structured_{'_'.join(kinds)}.pkl"

SD, SS, SW = 1e-3, 200.0, 200.0
ROT = C.rotations()
HIST = C.histories()
hist_names = list(HIST)[(int(sys.argv[5]) if len(sys.argv) > 5 else 0)::step]
outs = []
t0 = time.perf_counter()
for kind in kinds:
    _, primary, second, uses_S = H.SPEC[kind]
    tk = time.perf_counter()
    n0 = len(outs)
    for rn in rot_names:
        Q = ROT[rn]
        if not uses_S:  # Liu: D x W
            for dn, D in C.RANGE_SHAPES.items():
                for wn, W in C.RANGE_SHAPES.items():
                    for rel in ("coax", "noncoax"):
                        Q2 = Q if rel == "coax" else Q @ ROT["generic"]
                        outs.append(H.run(kind, [C.Z], SD * C.rot(Q, D), SW * C.rot(Q2, W),
                                          label=f"{rn}|D={dn}|W={wn}|{rel}"))
            continue
        for hn in hist_names:
            S = [SS * C.rot(Q, s) for s in HIST[hn]]
            for dn, R in C.RANGE_SHAPES.items():
                for rel in ("coax", "noncoax"):
                    Q2 = Q if rel == "coax" else Q @ ROT["generic"]
                    if second:  # modified SWT: stress range of the same shape, of a rank-one shape, and spherical
                        for wn in (dn, "tens_tors", "spherical"):
                            outs.append(H.run(kind, S, SD * C.rot(Q2, R), SW * C.rot(Q2, C.RANGE_SHAPES[wn]),
                                              label=f"{rn}|{hn}|D={dn}|W={wn}|{rel}"))
                    else:
                        M = (SD if primary == "D" else SW) * C.rot(Q2, R)
                        outs.append(H.run(kind, S, M, M, label=f"{rn}|{hn}|R={dn}|{rel}"))
            print(f"  {kind} {rn} {hn}: {len(outs)} cases, {time.perf_counter() - tk:.0f}s", flush=True)
    print(f"{kind}: {len(outs) - n0} cases in {time.perf_counter() - tk:.0f}s", flush=True)
    with open(out_path, "wb") as fh:
        pickle.dump(outs, fh)
H.summarize(outs, f"structured {kinds} {rot_names}")
print(f"total {time.perf_counter() - t0:.0f}s")
