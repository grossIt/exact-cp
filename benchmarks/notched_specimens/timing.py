"""Work-precision comparison: plane scanning (Fibonacci set) against SeAn-CP and the exact search.
Same language (NumPy, vectorized over material points), single thread, same inputs: the 60 most damaged nodes of each
case. Errors are relative to the exact search; the exact search's own error is measured against
exact_cp.reference.grid_maximum.
Methods (column ``method``): ``scan`` (Fibonacci set, no refinement), ``scan_nm`` (1e3-plane scan, then Nelder-Mead from
its best plane at every point: the common practice), ``seancp``, ``exact`` (exact_cp, the 60 points of a case in one
call), ``exact_pp`` (one call per point), ``exact_nostop`` (the branches left by the upper bound are always solved:
``stop_at_bound`` off) and ``exact_noprune`` (every branch solved). The info file adds, per case, the share of branches
that the upper bound prunes, the share of points settled by the bound without a solve, and the three times.
Time against the number of load cases: timing_loadcases.py.
usage: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python timing.py <FS|Findley|SWT>
       -> results/timing_<crit>.csv, timing_<crit>_info.json
SWT is timed on the histories of the four Fatemi-Socie cases.
``python timing.py <crit> exact`` reruns the exact search only and keeps the other rows of the existing file (the
scans and SeAn-CP do not depend on the package): same machine only, the script stops if the info file names another.
Run on an idle machine; timings depend on implementation and hardware."""
import sys, json, time, platform
import numpy as np
import exact_cp as ecp
from scipy.optimize import minimize
from exact_cp.reference import grid_maximum
from exact_cp._base import _prepare                                                # pruning share (benchmark only)
from common import MAT, load, history, ranges, res
from cp_exact import criterion, range_args
from scans import scan_fib
from evaluate import evaluate
from seancp_table1 import seancp_many

crit = sys.argv[1]; NPT = 60; REP = 3
ONLY_EXACT = sys.argv[2:3] == ['exact']
tags = ['FA', 'FB'] if crit == 'Findley' else ['A1', 'A3', 'B1', 'B3']
sets = []
for tag in tags:
    s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo'])
    mat = dict(MAT, kF=s['kF']) if crit == 'Findley' else dict(MAT, kFS=s['k'])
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


def exact(mat, de, ds, sig, eps=None, **flags):
    """The maxima of the exact search (for FS, SWT and Findley the damage is the plane-selecting quantity)."""
    c = criterion(crit, mat)
    for k, v in flags.items(): setattr(c, k, v)
    first, second = range_args(c, de, ds)
    return np.asarray(c.critical_planes(sig, first, second).damage)


fref, t_ex = run(exact)
f_pp, t_pp = run(lambda mat, de, ds, sig, eps: np.concatenate([exact(mat, de[p:p+1], ds[p:p+1], sig[p:p+1])
                                                              for p in range(len(de))]))
f_ns, t_ns = run(lambda *a: exact(*a, stop_at_bound=False))
f_np, t_np = run(lambda *a: exact(*a, prune_branches=False))
dev = max(np.abs(f/fref - 1).max() for f in (f_pp, f_ns, f_np))                  # the four exact runs against each other
print('exact %.4g ms, per point %.4g, no stop %.4g, no pruning %.4g; largest deviation %.2g' % (t_ex, t_pp, t_ns, t_np, dev),
      flush=True)
rows, kept = [], []
if ONLY_EXACT:
    was = json.load(open(res(f'timing_{crit}_info.json')))['machine']
    if was != cpu_name(): sys.exit(f'the existing rows were timed on "{was}", this is "{cpu_name()}": run every method')
    kept = [l for l in open(res(f'timing_{crit}.csv')).read().splitlines()[1:] if not l.startswith('exact')]


def add(method, param, nplanes, f, t):
    err = np.clip(1 - f/fref, 0, None)
    rows.append((method, param, nplanes, t, np.median(err), err.max())); print(rows[-1], flush=True)


for npl in [] if ONLY_EXACT else [100, 300, 1000, 3000, 10000, 30000, 100000]:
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


if not ONLY_EXACT:
    f, t = run(scan_nm)
    add('scan_nm', np.degrees(np.sqrt(2*np.pi/1000)), 1000, f, t)
for nb in [] if ONLY_EXACT else [36, 180]:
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
rows.append(('exact_nostop', 0, 0, t_ns, np.median(err), err.max())); print(rows[-1])
rows.append(('exact_noprune', 0, 0, t_np, np.median(err), err.max())); print(rows[-1])

prune = {}                                                 # branches pruned, points settled, times without each
for tag, (mat, de, ds, sig, eps) in zip(tags, sets):
    c = criterion(crit, mat); first, second = range_args(c, de, ds)
    ch = _prepare(sig, first, second, dominate=False)       # as the search prepares it: every load case active
    a0 = int(ch.active.sum()); a1 = int(c._pruned(ch).active.sum())
    ad = int(_prepare(sig, first, second).active.sum())    # load cases left by the domination test alone
    left, done, _ = c._screen(ch)
    t = {}
    for key, flags in [('', {}), ('_no_stop', dict(stop_at_bound=False)), ('_no_pruning', dict(prune_branches=False))]:
        t[key] = 1e3*min(_timed(lambda: exact(mat, de, ds, sig, **flags)) for _ in range(REP))/len(de)
    prune[tag] = dict(points=len(de), branches=a0, not_dominated=ad, pruned_share=1 - a1/a0, branches_left_per_point=a1/len(de),
                      settled_share=float(done.mean()), branches_solved_per_point=int(left.active.sum())/len(de),
                      ms_per_point=t[''], ms_per_point_no_stop=t['_no_stop'], ms_per_point_no_pruning=t['_no_pruning'])
    print(tag, prune[tag], flush=True)


def lab(r):
    if r[0] in ('scan', 'scan_nm'):
        e = int(np.floor(np.log10(r[2]))); m = r[2]/10**e
        return ('$10^{%d}$' % e) if abs(m-1) < 1e-9 else ('$%g{\\cdot}10^{%d}$' % (m, e))
    return ('$%g^\\circ$' % r[1]) if r[0] == 'seancp' else '{}'


with open(res(f'timing_{crit}.csv'), 'w') as fh:
    fh.write('method,param,nplanes,time_ms,err_med,err_max,lab\n')
    for l in kept: fh.write(l + '\n')
    for r in rows: fh.write('%s,%g,%d,%.5g,%.4g,%.4g,%s\n' % (r + (lab(r),)))
json.dump(dict(n_points=npts, n_cases=len(sets[0][3][0]), machine=cpu_name(), exact_cp=ecp.__version__,
               exact_runs_largest_deviation=dev,
               platform=platform.platform(), python=platform.python_version(), numpy=np.__version__, pruning=prune),
          open(res(f'timing_{crit}_info.json'), 'w'), indent=1)
