"""Run one case through the package and the oracle; classify the outcome."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

import exact_cp as ecp
import oracle

# kind -> (package object factory, primary range "D" (strain-like) or "W" (stress-like), needs second range, uses stresses)
SPEC = {
    "FS": (lambda p: ecp.FatemiSocie(p["k"], p["sy"]), "D", False, True),
    "SWT": (lambda p: ecp.SmithWatsonTopper(), "D", False, True),
    "Findley": (lambda p: ecp.Findley(p["k"]), "W", False, True),
    "CS": (lambda p: ecp.CarpinteriSpagnoli(p["f"], p["t"]), "W", False, True),
    "LiuI": (lambda p: ecp.LiuVSE("I"), "D", True, False),
    "LiuII": (lambda p: ecp.LiuVSE("II"), "D", True, False),
    "MKBM": (lambda p: ecp.ModifiedKBM(p["sy"]), "D", False, True),
    "MSWT": (lambda p: ecp.ModifiedSWT(p["a"]), "D", True, True),
    "GSE": (lambda p: ecp.GeneralizedStrainEnergy(p["k"]), "D", False, True),
}
DEFAULT_PAR = {
    "FS": dict(k=0.4, sy=300.0), "SWT": {}, "Findley": dict(k=0.3), "CS": dict(f=250.0, t=160.0), "LiuI": {},
    "LiuII": {}, "MKBM": dict(sy=300.0), "MSWT": dict(a=0.5), "GSE": dict(k=1.0),
}
FAST = ["FS", "SWT", "Findley", "CS", "LiuI", "LiuII"]
SLOW = ["MKBM", "MSWT", "GSE"]


@dataclass
class Outcome:
    kind: str
    label: str
    status: str  # ok | MISS | miss-outside-hypothesis(noted) | MISS-UNNOTED | ERROR | MISMATCH
    gap: float = 0.0
    found: float = np.nan
    truth: float = np.nan
    scale: float = np.nan
    notes: tuple = ()
    detail: str = ""
    data: dict = field(default_factory=dict)


def eig_dirs(*tensors):
    out = []
    for T in tensors:
        if T is None:
            continue
        T = np.asarray(T, dtype=float)
        for t in T.reshape(-1, 3, 3):
            out.append(np.linalg.eigh(t)[1].T)
    return np.vstack(out) if out else None


def run(kind: str, S, D, W, par: dict | None = None, label: str = "", gap_tol: float = 1e-9, starts: int = 24,
        keep_data: bool = True, strict: bool = True) -> Outcome:
    """S: list of stress tensors; D: strain-like range; W: stress-like range (already in the units to be used)."""
    par = dict(DEFAULT_PAR[kind]) if par is None else par
    make, primary, second, uses_S = SPEC[kind]
    crit = make(par)
    S = [np.asarray(s, dtype=float) for s in S]
    M = np.asarray(D if primary == "D" else W, dtype=float)
    M2 = np.asarray(W, dtype=float) if second else None
    data = dict(S=np.array(S), M=M, M2=M2, par=par) if keep_data else {}
    S_arg = S if uses_S else None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error" if strict else "ignore")
            res = crit.critical_plane(S_arg, M, M2)
    except Exception as exc:  # noqa: BLE001
        return Outcome(kind, label, "ERROR", detail=f"{type(exc).__name__}: {exc}", data=data)
    S_ev = S if uses_S else [np.zeros((3, 3))]
    f = lambda n: oracle.objective(kind, par, n, S_ev, M, M2)
    found = float(f(res.normal[None])[0])
    truth, n_true, scale = oracle.maximum(f, extra_dirs=eig_dirs(M, M2, np.array(S_ev)), starts=starts)
    out = Outcome(kind, label, "ok", found=found, truth=truth, scale=scale, notes=tuple(res.notes), data=data)
    nat = oracle.natural_scale(kind, par, oracle.GRID[::8], S_ev, M, M2)  # rounding of the evaluation scales with this
    out.data["nat"] = nat
    if scale <= 1e-12 * nat:  # the objective vanishes identically up to rounding
        scale = 0.0
        res_small = abs(res.damage) <= 1e-9 * nat if kind not in ("LiuI", "LiuII") else True
        if not np.isfinite(res.damage) or not res_small:
            out.status, out.detail = "MISMATCH", f"objective zero to rounding but damage={res.damage} (natural scale {nat})"
        return out
    if scale == 0.0:
        if not np.isfinite(res.damage) or res.damage != 0.0:
            out.status, out.detail = "MISMATCH", f"zero objective everywhere but damage={res.damage}"
        return out
    # the package's own objective and damage must agree with the independent formulas
    pk_obj = float(crit.objective(res.normal[None], S_arg, M, M2)[0])
    if not np.isfinite(res.damage) or abs(pk_obj - found) > 1e-9 * scale + 1e-12 * nat:
        out.status, out.detail = "MISMATCH", f"package objective {pk_obj} vs independent {found}; damage {res.damage}"
        return out
    if kind in ("LiuI", "LiuII"):
        total = float(oracle.objective("LiuI", par, res.normal[None], S_ev, M, M2)[0]
                      + oracle.objective("LiuII", par, res.normal[None], S_ev, M, M2)[0])
        if abs(res.damage - total) > 1e-9 * nat:
            out.status, out.detail = "MISMATCH", f"Liu damage {res.damage} vs total work {total}"
            return out
    elif abs(res.damage - found) > 1e-9 * scale + 1e-12 * nat:
        out.status, out.detail = "MISMATCH", f"damage {res.damage} vs objective at normal {found}"
        return out
    if abs(np.linalg.norm(res.normal) - 1) > 1e-12:
        out.status, out.detail = "MISMATCH", "normal is not a unit vector"
        return out
    out.gap = (truth - found) / scale
    if out.gap > gap_tol and (truth - found) > 1e-12 * nat:
        floor = crit.sigma_floor
        if floor is not None:
            smax_true = max(float(n_true @ s @ n_true) for s in S_ev)
            s_scale = max(np.abs(s).max() for s in S_ev) + 1e-300
            if smax_true < floor - 1e-9 * s_scale:
                noted = any("not certified" in t or "outside the hypothesis" in t for t in res.notes)
                out.status = "outside-hypothesis(noted)" if noted else "MISS-UNNOTED"
                out.detail = f"sigma_max at true maximizer {smax_true:.3g}; n_true={n_true}"
                return out
        out.status = "MISS"
        out.detail = f"n_found={res.normal}, n_true={n_true}, angle={np.degrees(np.arccos(min(1.0, abs(res.normal @ n_true)))):.4f} deg"
    return out


def summarize(outs, title=""):
    from collections import Counter
    c = Counter((o.kind, o.status) for o in outs)
    kinds = sorted({o.kind for o in outs}, key=lambda k: list(SPEC).index(k))
    print(f"== {title}: {len(outs)} cases")
    for k in kinds:
        row = {s: n for (kk, s), n in c.items() if kk == k}
        worst = max((o.gap for o in outs if o.kind == k and o.status == "ok"), default=0.0)
        print(f"   {k:8s} {row}  worst ok gap {worst:.2e}")
    bad = [o for o in outs if o.status not in ("ok", "outside-hypothesis(noted)")]
    for o in sorted(bad, key=lambda o: -abs(o.gap))[:40]:
        print(f"   !! {o.kind:8s} {o.status:14s} gap={o.gap:.3e} found={o.found:.9g} truth={o.truth:.9g} [{o.label}] {o.detail}")
    return bad
