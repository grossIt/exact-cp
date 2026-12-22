"""SeAn-CP deficit (FS and Findley) over a large independent sample of load histories, for the convergence of the
population statistics with the number of histories.
The sample is the two base matrices A and B of the former Saltelli design (18-dimensional scrambled Sobol sequence,
seed 11), i.e. 2 x NB histories; the reference is the exact search for both criteria.
usage: python population_run.py <geo> [NB, default 512]   -> results/population_<geo>.npz (Y of shape (2, NB, 2))"""
import sys, os, time
import numpy as np
from scipy.stats import qmc
from common import MAT, load, unit_norms, coef_from_unit, harmonic_cases, superpose, ranges, von_mises, VM_PEAK, res
from cp_exact import exact
from seancp_table1 import seancp_many

geo = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 512; M = 10; D_ = 9
D = load(geo); sig_u, eps_u = D['sig'], D['eps']; cnorm = unit_norms(sig_u)
X = qmc.Sobol(2*D_, scramble=True, seed=11).random(NB); mats = [X[:, :D_], X[:, D_:]]


def deficit(x):
    coef = coef_from_unit(x, cnorm)
    q, _ = harmonic_cases(coef, 36); sig = superpose(sig_u, q); vm = von_mises(sig).max(1)
    lam = VM_PEAK/vm.max(); q *= lam; vm *= lam; coef = coef*lam
    # candidate nodes: the most stressed over the cycle and those with the largest cyclic stress amplitude
    # (the ranges are computed on this subset only)
    amp = np.hypot(von_mises(np.einsum('ebij,b->eij', sig_u, coef[:, 1])), von_mises(np.einsum('ebij,b->eij', sig_u, coef[:, 2])))
    sub = np.union1d(np.argsort(vm)[::-1][:300], np.argsort(amp)[::-1][:300])
    sig = sig[sub]*lam; eps = superpose(eps_u[sub], q); a, b, de, ds = ranges(sig, eps)
    r1 = np.argsort(vm[sub])[::-1]; r2 = np.argsort(von_mises(ds))[::-1]
    sel = np.array(list(dict.fromkeys(list(r1[:M//2]) + list(r2[:M//2]) + list(r1[:M])))[:M])
    out = []
    for name in ('FS', 'Findley'):
        fsn = seancp_many(name, de[sel], ds[sel], sig[sel], eps[sel], MAT)[0]
        fref = exact(name, de[sel], ds[sel], sig[sel], MAT)['damage']
        out.append(max(0.0, 1 - fsn.max()/fref.max()))
    return out


fn = res(f'population_{geo}.npz')
Y = np.load(fn)['Y'] if os.path.exists(fn) else np.full((2, NB, 2), np.nan)
t0 = time.time()
for n in range(NB):                                    # row-wise, so that partial results are usable
    if not np.isnan(Y[:, n, 0]).any(): continue
    for m in (0, 1): Y[m, n] = deficit(mats[m][n])
    if n % 16 == 0: np.savez(fn, Y=Y); print(n, '%.0fs' % (time.time()-t0), flush=True)
np.savez(fn, Y=Y)
