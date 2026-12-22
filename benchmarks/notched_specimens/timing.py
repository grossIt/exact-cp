"""Work-precision comparison: plane scanning (Fibonacci set) against SeAn-CP and the exact search.
Same language (NumPy, vectorized over material points), single thread, same inputs: the 60 most damaged nodes of each
case. Errors are relative to the exact search; the exact search's own error is measured against
exact_cp.reference.grid_maximum.
Methods (column ``method``): ``scan`` (Fibonacci set, no refinement), ``scan_nm`` (1e3-plane scan, then Nelder-Mead from
its best plane at every point: the common practice), ``seancp``, ``exact`` (exact_cp, the 60 points of a case in one
call) and ``exact_pp`` (one call per point). The info file adds, per case, the share of branches that the upper bound
prunes and the time of the exact search with pruning switched off.
usage: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python timing.py <FS|Findley>   -> results/timing_<crit>.csv, *_info.json
Run on an idle machine; timings depend on implementation and hardware."""
import sys, json, time, platform
import numpy as np
from scipy.optimize import minimize
from exact_cp.reference import grid_maximum
from exact_cp._base import _prepare                                                # pruning share (benchmark only)
from common import MAT, load, history, ranges, res
from cp_exact import exact, criterion, range_args
from scans import scan_fib
from evaluate import evaluate
from seancp_table1 import seancp_many

crit = sys.argv[1]; NPT = 60; REP = 3
tags = ['A1', 'A3', 'B1', 'B3'] if crit == 'FS' else ['FA', 'FB']
sets = []
for tag in tags:
    s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo'])
    mat = dict(MAT, kFS=s['k']) if crit == 'FS' else dict(MAT, kF=s['kF'])
    reg = np.loadtxt(res(f'region_{tag}.csv'), delimiter=',', skiprows=1)
    idx = np.flatnonzero(np.isin(D['elem'], reg[:NPT, 0].astype(int)))          # most damaged nodes of the case
    q, psi, sig, eps = history({'sig': D['sig'][idx], 'eps': D['eps'][idx]}, s['coef'])
    a, b, de, ds = ranges(sig, eps); sets.append((mat, de, ds, sig, eps))
npts = sum(len(s[1]) for s in sets)


def cpu_name():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
        return winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
    except ImportError:
        try:
            return next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
        except (OSError, StopIteration):
            return platform.processor() or platform.machine()


def _timed(f):
    t0 = time.perf_counter(); f(); return time.perf_counter() - t0


def run(fun):
    best = np.inf
    for _ in range(REP):
        t0 = time.perf_counter(); out = [fun(*s) for s in sets]; best = min(best, time.perf_counter()-t0)
    return np.concatenate(out), 1e3*best/npts                                    # values, ms per material point


fref, t_ex = run(lambda mat, de, ds, sig, eps: exact(crit, de, ds, sig, mat)['objective'])
_, t_pp = run(lambda mat, de, ds, sig, eps: np.array([exact(crit, de[p:p+1], ds[p:p+1], sig[p:p+1], mat)['objective'][0]
                                                       for p in range(len(de))]))
rows = []


def add(method, param, nplanes, f, t):
    err = np.clip(1 - f/fref, 0, None)
    rows.append((method, param, nplanes, t, np.median(err), err.max())); print(rows[-1], flush=True)


for npl in [100, 300, 1000, 3000, 10000, 30000, 100000]:
    f, t = run(lambda mat, de, ds, sig, eps: scan_fib(crit, de, ds, sig, mat, nplanes=npl)[0])
    add('scan', np.degrees(np.sqrt(2*np.pi/npl)), npl, f, t)                     # param = mean angular spacing (deg)
def scan_nm(mat, de, ds, sig, eps, nplanes=1000):
    f0, n0 = scan_fib(crit, de, ds, sig, mat, nplanes=nplanes)
    out = f0.copy()
    for p in range(len(de)):
        g = lambda v: -evaluate(crit, (v/np.linalg.norm(v))[None, None], de[p:p+1], ds[p:p+1], sig[p:p+1], mat)[0, 0]
        r = minimize(g, n0[p], method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-12*abs(f0[p]), maxiter=4000))
        out[p] = max(f0[p], -r.fun)
    return out


f, t = run(scan_nm)
add('scan_nm', np.degrees(np.sqrt(2*np.pi/1000)), 1000, f, t)
for nb in [36, 180]:
    f, t = run(lambda mat, de, ds, sig, eps: seancp_many(crit, de, ds, sig, eps, mat, nbeta=nb, nzoom=0)[0])
    add('seancp', 180/nb, 3*nb, f, t)
ref = []
for mat, de, ds, sig, eps in sets:                                                # exact search against the reference
    c = criterion(crit, mat)
    for p in range(len(de)):
        first, second = range_args(c, de[p], ds[p])
        ref.append(grid_maximum(c, sig[p], first, second)[0])
err = np.clip(1 - fref/np.maximum(fref, np.array(ref)), 0, None)
rows.append(('exact', 0, 0, t_ex, np.median(err), err.max())); print(rows[-1])
rows.append(('exact_pp', 0, 0, t_pp, np.median(err), err.max())); print(rows[-1])

prune = {}                                                                        # branches pruned, time without pruning
for tag, (mat, de, ds, sig, eps) in zip(tags, sets):
    c = criterion(crit, mat); first, second = range_args(c, de, ds)
    ch = _prepare(list(sig), first, second); a0 = int(ch.active.sum()); a1 = int(c._pruned(ch).active.sum())
    t_on = min(_timed(lambda: c.critical_planes(sig, first, second)) for _ in range(REP))
    c.prune_branches = False
    t_off = min(_timed(lambda: c.critical_planes(sig, first, second)) for _ in range(REP))
    prune[tag] = dict(branches=a0, pruned_share=1 - a1/a0, ms_per_point=1e3*t_on/len(de),
                      ms_per_point_no_pruning=1e3*t_off/len(de))
    print(tag, prune[tag], flush=True)


def lab(r):
    if r[0] in ('scan', 'scan_nm'):
        e = int(np.floor(np.log10(r[2]))); m = r[2]/10**e
        return ('$10^{%d}$' % e) if abs(m-1) < 1e-9 else ('$%g{\\cdot}10^{%d}$' % (m, e))
    return ('$%g^\\circ$' % r[1]) if r[0] == 'seancp' else '{}'


with open(res(f'timing_{crit}.csv'), 'w') as fh:
    fh.write('method,param,nplanes,time_ms,err_med,err_max,lab\n')
    for r in rows: fh.write('%s,%g,%d,%.5g,%.4g,%.4g,%s\n' % (r + (lab(r),)))
json.dump(dict(n_points=npts, n_cases=len(sets[0][3][0]), machine=cpu_name(),
               platform=platform.platform(), python=platform.python_version(), numpy=np.__version__, pruning=prune),
          open(res(f'timing_{crit}_info.json'), 'w'), indent=1)
