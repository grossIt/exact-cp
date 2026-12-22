"""How often the common practice, a plane scan followed by a local optimization, misses the maximum.
usage: python nm_misses.py <geo> <first> <last> [nplanes, default 1000]   -> results/nm_misses_<geo>_<first>_<last>.npz
       python nm_misses.py summary                                          -> results/nm_misses.csv

The points are those of the all-criteria study (study_all.py): the ten candidate nodes of every history of the
population. At each point, FS (k_FS = 1) and Findley (k_F = 0.30): the exact search, and a Fibonacci scan of
``nplanes`` planes followed by Nelder-Mead from its best plane (as in timing.py, method ``scan_nm``). The error of the
scan + Nelder-Mead is 1 - f/f_exact; a miss is an error above 1e-10 (well above the tolerances of Nelder-Mead). The
summary gives it per point and for the maximum over the ten nodes of each history."""
import sys, glob
import numpy as np
from scipy.stats import qmc
from scipy.optimize import minimize
from common import MAT, load, unit_norms, coef_from_unit, scaled_history, ranges, von_mises, res, GEOS
from cp_exact import exact
from scans import scan_fib
from evaluate import evaluate

CRITS = ('FS', 'Findley')
MISS = 1e-10


def scan_nm(name, de, ds, sig, mat, nplanes):
    f0, n0 = scan_fib(name, de, ds, sig, mat, nplanes=nplanes)
    out = f0.copy()
    for p in range(len(de)):
        g = lambda v: -evaluate(name, (v/np.linalg.norm(v))[None, None], de[p:p+1], ds[p:p+1], sig[p:p+1], mat)[0, 0]
        r = minimize(g, n0[p], method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-12*abs(f0[p]), maxiter=4000))
        out[p] = max(f0[p], -r.fun)
    return out


def run(geo, h0, h1, nplanes):
    D = load(geo); cnorm = unit_norms(D['sig']); M = 10
    X = qmc.Sobol(9, scramble=True, seed=7).random(256)          # the population of study_all.py
    ex = {c: [] for c in CRITS}; nm = {c: [] for c in CRITS}; hist = []
    for h in range(h0, h1):
        coef, q, psi, sig, eps = scaled_history(D, coef_from_unit(X[h], cnorm))
        a, b, de, ds = ranges(sig, eps)
        r1 = np.argsort(von_mises(sig).max(1))[::-1]; r2 = np.argsort(von_mises(ds))[::-1]
        sel = np.array(list(dict.fromkeys(list(r1[:M//2]) + list(r2[:M//2]) + list(r1[:M])))[:M])
        for c in CRITS:
            ex[c].append(exact(c, de[sel], ds[sel], sig[sel], MAT)['objective'])
            nm[c].append(scan_nm(c, de[sel], ds[sel], sig[sel], MAT, nplanes))
        hist.append(np.full(len(sel), h))
        print(h, flush=True)
    np.savez(res(f'nm_misses_{geo}_{h0}_{h1}.npz'), h=np.concatenate(hist), nplanes=nplanes,
             **{f'exact_{c}': np.concatenate(ex[c]) for c in CRITS}, **{f'nm_{c}': np.concatenate(nm[c]) for c in CRITS})


def summary():
    rows = ['criterion,specimen,n_points,n_miss,share_pct,share_above_1e-4_pct,err_median,err_p99,err_max,'
            'n_hist,hist_miss_pct,hist_above_1e-4_pct,hist_err_max']
    for c in CRITS:
        for S, geo in GEOS.items():
            parts = [np.load(f) for f in sorted(glob.glob(res(f'nm_misses_{geo}_*.npz')))]
            fx = np.concatenate([p[f'exact_{c}'] for p in parts]); fn = np.concatenate([p[f'nm_{c}'] for p in parts])
            h = np.concatenate([p['h'] for p in parts])
            err = np.clip(1 - fn/fx, 0, None); miss = err > MISS
            H = np.unique(h)                       # error of the maximum over the ten nodes of each history
            eh = np.clip(np.array([1 - fn[h == k].max()/fx[h == k].max() for k in H]), 0, None)
            rows.append(f'{c},{S},{len(err)},{int(miss.sum())},{100*miss.mean():.2f},{100*(err > 1e-4).mean():.2f},'
                        f'{np.median(err):.2e},{np.percentile(err, 99):.2e},{err.max():.2e},'
                        f'{len(H)},{100*(eh > MISS).mean():.1f},{100*(eh > 1e-4).mean():.1f},{eh.max():.2e}')
    open(res('nm_misses.csv'), 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
    # Fig. 12 point of scan + Nelder-Mead: time per point from timing.py, largest error over the whole population
    # (the 60 timing points per case happen to miss none of the far maxima for Findley)
    for c in CRITS:
        t = [r.split(',') for r in open(res(f'timing_{c}.csv')).read().split('\n')[1:] if r.startswith('scan_nm,')][0]
        emax = max(float(r.split(',')[8]) for r in rows[1:] if r.startswith(c + ','))
        open(res(f'timing_{c}_nm.csv'), 'w').write(f'time_ms,err_max,lab\n{t[3]},{emax:.4g},{t[6]}\n')


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        summary()
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1000)
