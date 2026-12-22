"""Re-run the non-ok outcomes of a sweep through the current harness (rounding-aware) and group what remains.

Usage: triage.py results.pkl [more.pkl ...]
"""
import pickle
import re
import sys
from collections import Counter, defaultdict

import numpy as np

import harness as H


def rerun(o):
    _, primary, second, uses_S = H.SPEC[o.kind]
    M, M2, S, par = o.data["M"], o.data["M2"], o.data["S"], o.data["par"]
    D, W = (M, M2) if primary == "D" else (None, M)
    return H.run(o.kind, list(S), D, W, par=par, label=o.label)


def family(label):
    lab = re.sub(r"seed=\d+", "", label)
    lab = re.sub(r"^(aligned|generic|perm|rot45z)\|", "", lab)
    return lab


if __name__ == "__main__":
    outs = []
    for p in sys.argv[1:]:
        with open(p, "rb") as fh:
            outs += pickle.load(fh)
    bad = [o for o in outs if o.status not in ("ok", "outside-hypothesis(noted)")]
    print(f"{len(outs)} cases, {len(bad)} flagged by the sweep; re-running those")
    again = [rerun(o) for o in bad]
    real = [o for o in again if o.status not in ("ok", "outside-hypothesis(noted)")]
    print(f"{len(real)} remain after the rounding-aware classification")
    c = Counter((o.kind, o.status) for o in real)
    for k, v in sorted(c.items()):
        print("  ", k, v)
    groups = defaultdict(list)
    for o in real:
        groups[(o.kind, o.status, family(o.label))].append(o)
    for (kind, status, fam), g in sorted(groups.items(), key=lambda kv: -max(abs(o.gap) for o in kv[1]))[:int(__import__('os').environ.get('TOP','70'))]:
        w = max(g, key=lambda o: abs(o.gap))
        print(f"  {kind:8s} {status:13s} n={len(g):3d} worst gap={w.gap:.3e} found={w.found:.6g} truth={w.truth:.6g} nat={w.data.get('nat', float('nan')):.3g} [{fam}] {w.detail[-60:]}")
    with open("triage_real.pkl", "ab") as fh:
        pickle.dump(real, fh)
