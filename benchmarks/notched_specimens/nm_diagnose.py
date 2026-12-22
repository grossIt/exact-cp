"""Why scan + Nelder-Mead misses: the missed points of nm_misses.py, classified.
usage: python nm_diagnose.py [nsmall, default 150]   -> results/nm_diagnose.csv (one row per point), summary printed

Every miss above 1e-4 and a random sample of ``nsmall`` smaller misses per criterion and specimen (seed 0) are rerun:
exact search, 1e3-plane Fibonacci scan, Nelder-Mead from its best plane (as in nm_misses.py), then
- the angle between the Nelder-Mead plane and the exact one, and between the scan's best plane and the exact one;
- a restart of Nelder-Mead from where it stopped;
- the best relative gain on rings of 64 planes at 1e-7 ... 1e-2 rad around the Nelder-Mead plane (none: a local
  maximum);
- the gap between the two largest sigma_nn of the load cases at both planes (a tie: a kink of sigma_nn,max)."""
import sys, glob
import numpy as np
from scipy.stats import qmc
from scipy.optimize import minimize
from common import MAT, load, unit_norms, coef_from_unit, scaled_history, ranges, von_mises, res, GEOS
from cp_exact import exact
from scans import scan_fib
from evaluate import evaluate

rng = np.random.default_rng(0)
NSMALL = int(sys.argv[1]) if len(sys.argv) > 1 else 150


def nm_from(name, n0, de, ds, sig, f0):
    g = lambda v: -evaluate(name, (v/np.linalg.norm(v))[None, None], de[None], ds[None], sig[None], MAT)[0, 0]
    r = minimize(g, n0, method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-12*abs(f0), maxiter=4000))
    return -r.fun, r.x/np.linalg.norm(r.x), r.nit


def f_at(name, n, de, ds, sig):
    return evaluate(name, np.atleast_2d(n)[None], de[None], ds[None], sig[None], MAT)[0]


def ring_best(name, n, de, ds, sig, radii=(1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2), m=64):
    """Best relative gain over rings of m planes around n at each radius."""
    t1 = np.cross(n, [1, 0, 0]); t1 = t1 if np.linalg.norm(t1) > 0.1 else np.cross(n, [0, 1, 0])
    t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    a = np.linspace(0, 2*np.pi, m, endpoint=False)
    f0 = f_at(name, n, de, ds, sig)[0]
    gains = []
    for r in radii:
        p = n[None]*np.cos(r) + np.sin(r)*(np.cos(a)[:, None]*t1 + np.sin(a)[:, None]*t2)
        gains.append(f_at(name, p, de, ds, sig).max()/f0 - 1)
    return np.array(gains)


def ties(n, sig, rel=1e-6):
    snn = np.einsum('i,nij,j->n', n, sig, n)
    s = np.sort(snn)[::-1]
    return s[0] - s[1], int(np.sum(snn >= s[0] - rel*max(abs(s[0]), 1.0)))


def angle(a, b):
    return np.degrees(np.arccos(min(1.0, abs(float(a @ b)))))


rows = []
for S, geo in GEOS.items():
    parts = [np.load(f) for f in sorted(glob.glob(res(f'nm_misses_{geo}_*.npz')))]
    h_all = np.concatenate([p['h'] for p in parts])
    D = load(geo); cnorm = unit_norms(D['sig']); M = 10
    X = qmc.Sobol(9, scramble=True, seed=7).random(256)
    pick = {}
    for c in ('FS', 'Findley'):
        fx = np.concatenate([p[f'exact_{c}'] for p in parts]); fn = np.concatenate([p[f'nm_{c}'] for p in parts])
        err = np.clip(1 - fn/fx, 0, None)
        big = np.flatnonzero(err > 1e-4); small = np.flatnonzero((err > 1e-10) & (err <= 1e-4))
        small = rng.choice(small, min(NSMALL, len(small)), replace=False) if len(small) else small
        for i in np.concatenate([big, small]):
            pick.setdefault(int(h_all[i]), []).append((c, int(i), float(err[i])))
    first_idx = {h: np.flatnonzero(h_all == h)[0] for h in pick}
    for h in sorted(pick):
        coef, q, psi, sig, eps = scaled_history(D, coef_from_unit(X[h], cnorm))
        a, b, de, ds = ranges(sig, eps)
        r1 = np.argsort(von_mises(sig).max(1))[::-1]; r2 = np.argsort(von_mises(ds))[::-1]
        sel = np.array(list(dict.fromkeys(list(r1[:M//2]) + list(r2[:M//2]) + list(r1[:M])))[:M])
        for c, i, err in pick[h]:
            k = sel[i - first_idx[h]]
            e = exact(c, de[k:k+1], ds[k:k+1], sig[k:k+1], MAT)
            fx, nx = e['objective'][0], e['normal'][0]
            f0, n0 = scan_fib(c, de[k:k+1], ds[k:k+1], sig[k:k+1], MAT, nplanes=1000)
            fn, nn, nit = nm_from(c, n0[0], de[k], ds[k], sig[k], f0[0])
            fr, nr, _ = nm_from(c, nn, de[k], ds[k], sig[k], fn)          # restart from where it stopped
            gx = ring_best(c, nn, de[k], ds[k], sig[k])
            gap_nm, nt_nm = ties(nn, sig[k]); gap_ex, nt_ex = ties(nx, sig[k])
            rows.append((S, c, h, k, err, 1 - fn/fx, 1 - fr/fx, angle(nn, nx), angle(n0[0], nx), nit,
                         *gx, gap_nm/max(abs(fx), 1e-30), nt_nm, gap_ex/max(abs(fx), 1e-30), nt_ex))
        print(S, h, len(rows), flush=True)

cols = ['spec', 'crit', 'h', 'node', 'err_saved', 'err_nm', 'err_restart', 'ang_nm_ex', 'ang_scan_ex', 'nit',
        'g1e-7', 'g1e-6', 'g1e-5', 'g1e-4', 'g1e-3', 'g1e-2', 'tie_gap_nm', 'ntie_nm', 'tie_gap_ex', 'ntie_ex']
fmt = lambda v: v if isinstance(v, str) else (f'{v:d}' if isinstance(v, (int, np.integer)) else f'{v:.6e}')
open(res('nm_diagnose.csv'), 'w').write(','.join(cols) + '\n' + ''.join(','.join(fmt(v) for v in r) + '\n' for r in rows))

R = {c: np.array([r[j] for r in rows]) for j, c in enumerate(cols)}
far = R['ang_nm_ex'].astype(float) > 1.0
locmax = np.max([R[k].astype(float) for k in cols[10:16]], 0) <= 1e-12
for c in ('FS', 'Findley'):
    for S in GEOS:
        m = (R['crit'] == c) & (R['spec'] == S)
        print(f"{c} {S}: {m.sum()} points; other local maximum (>1 deg, no higher plane nearby) "
              f"{(m & far & locmax).sum()}, median angle {np.median(R['ang_nm_ex'][m].astype(float)):.0f} deg; "
              f"stalled {(m & ~(far & locmax)).sum()}; on a tie of sigma_nn,max: "
              f"{(m & (R['tie_gap_nm'].astype(float) < 1e-6)).sum()} (Nelder-Mead), "
              f"{(m & (R['tie_gap_ex'].astype(float) < 1e-6)).sum()} (exact)")
