"""Metamorphic relations. The maximum must not change under a rotation of the frame, a permutation or a
duplication of the load cases, a sign flip of the ranges, a change of units, or the company a point keeps in a chunk.

Usage: python metamorphic.py KIND[,KIND]
"""
import sys
import time
import zlib

import numpy as np

import cases as C
import harness as H
import oracle

kinds = sys.argv[1].split(",")
SD, SS, SW = 1e-3, 200.0, 200.0
TOL = 1e-9
HIST = C.histories()
names = ["uniax_x|reversed", "uniax_x|pulsating", "torsion_xy|reversed", "tens_tors_1_1|reversed", "equibiax_xy|pulsating",
         "full_generic|reversed", "full_generic|single", "hydro|single", "zero", "pair:uniax_x+torsion_xy",
         "oop90_tens_tors_8", "rotating_uniax_8", "box_tens_tors", "duplicates", "hydro_steps", "tie_on_circle",
         "dev_uniax|rev-hydro", "plane_generic|R0.5", "shear_diag_xy|rev+hydro", "biax_circle_8"]
ranges = ["uniax_nu03", "torsion_xy", "tens_tors", "distinct_mixed", "equibiax_nu03", "full_generic", "middle_zero"]


def objective_max(kind, par, crit, S, M, M2, uses_S):
    res = crit.critical_plane(S if uses_S else None, M, M2)
    S_ev = S if uses_S else [np.zeros((3, 3))]
    return float(oracle.objective(kind, par, res.normal[None], S_ev, M, M2)[0]), oracle.natural_scale(kind, par, None, S_ev, M, M2)


t0 = time.perf_counter()
for kind in kinds:
    make, primary, second, uses_S = H.SPEC[kind]
    par = dict(H.DEFAULT_PAR[kind])
    crit = make(par)
    bad, n = [], 0
    pool = []
    for hn in names:
        for rn in ranges:
            rng = np.random.default_rng(zlib.crc32(f"{hn}|{rn}".encode()))
            S = [SS * s for s in HIST[hn]]
            D, W = SD * C.RANGE_SHAPES[rn], SW * C.RANGE_SHAPES[rn]
            M, M2 = (D, W if second else None) if primary == "D" else (W, None)
            base, nat = objective_max(kind, par, crit, S, M, M2, uses_S)
            pool.append((S, M, M2, base, nat, f"{hn}|{rn}"))
            Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            variants = {
                "rotation": ([C.rot(Q, s) for s in S], C.rot(Q, M), None if M2 is None else C.rot(Q, M2), par, 1.0),
                "permutation": (S[::-1], M, M2, par, 1.0),
                "duplication": (S + S[:1] + S[-1:], M, M2, par, 1.0),
                "range sign": (S, -M, None if M2 is None else -M2, par, 1.0),
                "dominated extra": (S + [S[0] - 0.3 * SS * np.eye(3)], M, M2, par, 1.0),
            }
            # units: stresses in Pa, strains in percent
            c_s, c_e = 1e6, 1e2
            p2 = dict(par)
            for key in ("sy", "f", "t"):
                if key in p2:
                    p2[key] *= c_s
            if primary == "D":
                factor = {"FS": c_e, "SWT": c_s * c_e, "LiuI": c_s * c_e, "LiuII": c_s * c_e, "MKBM": c_e,
                          "MSWT": c_s * c_e, "GSE": c_s * c_e}[kind]
                variants["units"] = ([c_s * s for s in S], c_e * M, None if M2 is None else c_s * M2, p2, factor)
            else:
                factor = {"Findley": c_s, "CS": 1.0}[kind]
                variants["units"] = ([c_s * s for s in S], c_s * M, None, p2, factor)
            for vn, (S2, Mv, M2v, pv, fac) in variants.items():
                if kind == "GSE" and vn == "dominated extra":
                    continue  # tau_max also sees the extra load case: not an invariance for GSE
                n += 1
                val, _ = objective_max(kind, pv, make(pv), S2, Mv, M2v, uses_S)
                if abs(val / fac - base) > TOL * nat:
                    bad.append((vn, f"{hn}|{rn}", base, val / fac, (val / fac - base) / nat))
    # chunk composition: all points of the pool in one call, in chunks of 7 (mixed numbers of load cases, padding)
    if uses_S:
        res = crit.critical_planes([np.array(p[0]) for p in pool], np.array([p[1] for p in pool]),
                                   None if not second else np.array([p[2] for p in pool]), chunk_size=7)
    else:
        res = crit.critical_planes(None, np.array([p[1] for p in pool]), np.array([p[2] for p in pool]), chunk_size=7)
    for (S, M, M2, base, nat, lab), nrm in zip(pool, res.normals):
        n += 1
        S_ev = S if uses_S else [np.zeros((3, 3))]
        val = float(oracle.objective(kind, par, nrm[None], S_ev, M, M2)[0])
        if abs(val - base) > TOL * nat:
            bad.append(("chunk", lab, base, val, (val - base) / nat))
    print(f"{kind}: {n} relations, {len(bad)} violated, {time.perf_counter() - t0:.0f}s", flush=True)
    for b in sorted(bad, key=lambda b: -abs(b[4]))[:25]:
        print(f"   !! {b[0]:16s} [{b[1]}] base={b[2]:.10g} variant={b[3]:.10g} rel diff={b[4]:.2e}")
