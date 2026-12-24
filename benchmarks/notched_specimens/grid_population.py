"""Plane scans of common angular spacing and SeAn-CP over the population of study_all.py, against the exact search.
usage: python grid_population.py <geo> <first> <last>   -> results/gridpop_<geo>_<first>_<last>.npz
       python grid_population.py regions                -> results/gridregion_<case>.npz

Per history and criterion: the regional deficit (maximum over the ten candidate nodes) of a Fibonacci scan of mean spacing
10, 5, 2 and 1 deg and of SeAn-CP. For FS and Findley also, at the critical node of the exact search, the deficit and the
angle to the nearest exact critical plane (planes whose damage is within 1e-9 of the maximum count as tied)."""
import sys, json
import numpy as np
from scipy.stats import qmc
from common import MAT, CRITERIA, load, unit_norms, coef_from_unit, scaled_history, history, ranges, von_mises, res, SPEC
from cp_exact import exact
from scans import scan_fib, fibonacci_normals
import evaluate as evaluate_mod
from seancp_table1 import seancp_many

STEPS = (10.0, 5.0, 2.0, 1.0)
NPL = [int(round(2*np.pi/np.radians(s)**2)) for s in STEPS]          # 206, 825, 5157, 20626 planes on the half sphere
FULL = ('FS', 'Findley')
ang = lambda U, v: np.degrees(np.arccos(np.clip(np.abs(U @ v), 0, 1)))


def scans_all(names, de, ds, sig, mat):
    """fmax (criteria, steps, B) and normals: scan_fib for several criteria, the plane quantities computed once."""
    B = len(de); F = np.zeros((len(names), len(NPL), B)); W = np.zeros(F.shape + (3,)); compute = evaluate_mod.plane_quantities
    for m, N in enumerate(NPL):
        g = fibonacci_normals(N)
        for p in range(B):
            sl = slice(p, p+1); q = compute(g[None], de[sl], ds[sl], sig[sl], need_tau=True)
            evaluate_mod.plane_quantities = lambda *a, **k: q
            try:
                for c, name in enumerate(names):
                    f = evaluate_mod.evaluate(name, None, None, None, None, mat)[0]; j = f.argmax(); F[c, m, p], W[c, m, p] = f[j], g[j]
            finally:
                evaluate_mod.plane_quantities = compute
    return F, W


def methods(name, de, ds, sig, eps, mat):
    out = [scan_fib(name, de, ds, sig, mat, nplanes=n) for n in NPL]
    s = seancp_many(name, de, ds, sig, eps, mat)
    return np.array([o[0] for o in out] + [s[0]]), np.array([o[1] for o in out] + [s[2]])


def run(geo, h0, h1):
    D = load(geo); cnorm = unit_norms(D['sig']); M = 10
    X = qmc.Sobol(9, scramble=True, seed=7).random(256)
    ref = {r['h']: r for r in json.load(open(res(f'study_all_specimen{SPEC[geo]}.json')))}
    H = np.arange(h0, h1); nm = len(STEPS) + 1
    ereg = np.zeros((len(H), len(CRITERIA), nm)); eloc = np.full((len(H), 2, nm), np.nan); angle = eloc.copy()
    fcrit = np.zeros((len(H), 2)); pt = np.zeros((len(H), 2, M, nm)); pa = pt.copy()
    for i, h in enumerate(H):
        coef, q, psi, sig, eps = scaled_history(D, coef_from_unit(X[h], cnorm)); a, b, de, ds = ranges(sig, eps)
        r1 = np.argsort(von_mises(sig).max(1))[::-1]; r2 = np.argsort(von_mises(ds))[::-1]
        sel = np.array(list(dict.fromkeys(list(r1[:M//2]) + list(r2[:M//2]) + list(r1[:M])))[:M])
        F, W = scans_all(CRITERIA, de[sel], ds[sel], sig[sel], MAT)
        if i == 0:                                    # the shared-quantity scan is scan_fib, on every criterion
            for c, name in enumerate(CRITERIA):
                assert np.allclose(scan_fib(name, de[sel], ds[sel], sig[sel], MAT, nplanes=NPL[1])[0], np.maximum(F[c, 1], 0), rtol=1e-13, atol=0)
        for c, name in enumerate(CRITERIA):
            fr = ref[int(h)][name]['f_ref']           # SeAn-CP's regional deficit is the stored one of study_all.py
            ereg[i, c, :4] = 0 if fr <= 0 else 1 - F[c].max(1)/fr; ereg[i, c, 4] = ref[int(h)][name]['e_reg']
            if name in FULL:
                fs, _, ns, _ = seancp_many(name, de[sel], ds[sel], sig[sel], eps[sel], MAT)
                f, n = np.vstack([F[c], fs[None]]), np.concatenate([W[c], ns[None]])
                assert abs(1 - fs.max()/fr - ereg[i, c, 4]) < 1e-9
            if name in FULL:
                k = FULL.index(name); ex = exact(name, de[sel], ds[sel], sig[sel], MAT, return_candidates=True)
                assert abs(ex['damage'].max()/fr - 1) < 1e-9
                for p in range(M):
                    C, fc = ex['candidates'][p], ex['candidate_damage'][p]
                    T = np.vstack([C[fc > ex['damage'][p]*(1 - 1e-9)], ex['normal'][p][None]])
                    pt[i, k, p] = 1 - f[:, p]/ex['damage'][p]
                    pa[i, k, p] = [ang(T, n[m, p]).min() for m in range(nm)]
                j = int(ex['damage'].argmax()); fcrit[i, k] = ex['damage'][j]
                eloc[i, k], angle[i, k] = pt[i, k, j], pa[i, k, j]
        print(geo, h, flush=True)
    np.savez(res(f'gridpop_{geo}_{h0}_{h1}.npz'), h=H, steps=STEPS, nplanes=NPL, criteria=CRITERIA, ereg=ereg, eloc=eloc,
             angle=angle, fcrit=fcrit, point_err=pt, point_angle=pa)


def regions():
    for tag in ('A1', 'A3', 'B1', 'B3', 'FA', 'FB'):
        s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo']); name = s.get('criterion', 'FS')
        mat = dict(MAT, kFS=s['k']) if name == 'FS' else dict(MAT, kF=s['kF'])
        reg = np.genfromtxt(res(f'region_{tag}.csv'), delimiter=',', names=True)
        ids = np.array([int(np.flatnonzero(D['elem'] == int(e))[0]) for e in reg['elem']])
        _, _, sig, eps = history({'sig': D['sig'][ids], 'eps': D['eps'][ids]}, s['coef']); a, b, de, ds = ranges(sig, eps)
        ex = exact(name, de, ds, sig, mat); f, n = methods(name, de, ds, sig, eps, mat)
        an = np.array([[ang(ex['normal'][p][None], n[m, p])[0] for p in range(len(ids))] for m in range(len(n))])
        np.savez(res(f'gridregion_{tag}.npz'), elem=reg['elem'], exact=ex['damage'], f=f, angle=an)
        print(tag, len(ids), 100*(1 - f.max(1)/ex['damage'].max()), 100*(1 - f/ex['damage']).max(1), flush=True)


if __name__ == '__main__':
    regions() if sys.argv[1] == 'regions' else run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
