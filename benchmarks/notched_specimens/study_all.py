"""SeAn-CP deficit for every criterion of the study over a population of load histories.
usage: python study_all.py <geo> <first> <last> [workers] [criteria]   -> results/study_<geo>_<first>_<last>.json

Reference: the exact search. Where exact_cp attaches a note on hypothesis (iv) (Carpinteri-Spagnoli, generalized strain
energy) the reference is max(exact, scan) and the record says so (``n_noted``, ``n_scan_above``). The scan (2 deg grid
with four zooms) is kept as an independent check of the exact search (``exact_vs_scan``). A history with no damage on
any plane (reference <= 0, e.g. compressive on every plane for SWT) has a zero deficit."""
import os, sys, json, time
import numpy as np
from scipy.stats import qmc
from common import MAT, CRITERIA, load, unit_norms, coef_from_unit, scaled_history, ranges, von_mises, res
from cp_exact import exact
from scans import scan_many
from seancp_table1 import seancp_many


def deficit(f_sean, f_ref):
    return 0.0 if f_ref <= 0 else float(1 - f_sean/f_ref)



def main():
    geo, h0, h1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); M = 10
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    crits = sys.argv[5].split(',') if len(sys.argv) > 5 else CRITERIA
    D = load(geo); cnorm = unit_norms(D['sig'])
    X = qmc.Sobol(9, scramble=True, seed=7).random(256)          # same sequence as the FS screening
    out = res(f'study_{geo}_{h0}_{h1}.json'); rows = []; t0 = time.time()
    # a subset of criteria updates an existing chunk in place (e.g. after a change of the constants of one criterion)
    old = {r['h']: r for r in json.load(open(out))} if len(crits) < len(CRITERIA) and os.path.exists(out) else {}
    for h in range(h0, h1):
        coef, q, psi, sig, eps = scaled_history(D, coef_from_unit(X[h], cnorm))
        a, b, de, ds = ranges(sig, eps)
        # candidate nodes: the most stressed over the cycle and those with the largest stress range
        r1 = np.argsort(von_mises(sig).max(1))[::-1]; r2 = np.argsort(von_mises(ds))[::-1]
        sel = np.array(list(dict.fromkeys(list(r1[:M//2]) + list(r2[:M//2]) + list(r1[:M])))[:M])
        rec = old.get(h, dict(h=h, coef=coef.tolist()))
        for name in crits:
            ex = exact(name, de[sel], ds[sel], sig[sel], MAT, workers=workers); fex = ex['objective']
            fsc = scan_many(name, de[sel], ds[sel], sig[sel], MAT, step_deg=2.0, nzoom=4)[0]
            fsn = seancp_many(name, de[sel], ds[sel], sig[sel], eps[sel], MAT)[0]
            noted = np.array([len(n) > 0 for n in ex['notes']])
            fref = np.where(noted, np.maximum(fex, fsc), fex)
            ok = np.abs(fsc) > 1e-12*np.abs(fsc).max()
            dev = (fex[ok]/fsc[ok] - 1) if ok.any() else np.zeros(1)
            j = int(fref.argmax())
            rec[name] = dict(f_ref=float(fref.max()), f_sean=float(fsn.max()), e_reg=deficit(fsn.max(), fref.max()),
                             e_loc=deficit(fsn[j], fref[j]), exact_vs_scan=[float(dev.min()), float(dev.max())],
                             elem=int(D['elem'][sel[j]]), n_noted=int(noted.sum()),
                             n_scan_above=int((noted & (fsc > fex)).sum()), notes=sorted({s for n in ex['notes'] for s in n}))
        rows.append(rec)
        if (h-h0) % 8 == 0: print(h, '%.0fs' % (time.time()-t0), flush=True)
        json.dump(rows + [r for k, r in old.items() if k > h], open(out, 'w'))     # not yet updated: kept as they were


if __name__ == '__main__':      # the worker processes re-import this module
    main()
