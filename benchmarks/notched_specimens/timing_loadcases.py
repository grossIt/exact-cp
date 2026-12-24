"""Time per node against the number of load cases: the exact search and plane scans.
The histories of the timing set (timing.py: the 60 most damaged nodes of each case) are sampled with N load cases
per cycle, N from 2 to 360, and the range pair is found again for each N (longest chord). Single thread, best of REP.
Columns: ``exact_ms`` (the package as it is), ``exact_nostop_ms`` (``stop_at_bound`` off: the branches left by the
upper bound are always solved), ``scan<P>_ms`` and ``scan<P>_err`` (Fibonacci set of P planes: time and largest
relative error), ``settled_share`` (nodes settled by the bound without a solve), ``solved_per_point`` (branches
solved per node).
usage: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python timing_loadcases.py <FS|Findley|SWT> [planes=100,1000,...] [N ...]
       -> results/timing_<crit>_N.csv
Run on an idle machine."""
import sys, json, time
import numpy as np
from exact_cp._base import _prepare
from common import MAT, load, history, ranges, res
from cp_exact import criterion, range_args
from scans import scan_fib

crit = sys.argv[1]; NPT = 60; REP = 5
COUNTS = [int(a) for a in sys.argv[2:] if not a.startswith('planes=')] or [2, 4, 9, 18, 36, 72, 144, 360]
PLANES = [int(p) for a in sys.argv[2:] if a.startswith('planes=') for p in a[7:].split(',')] or [100, 1000, 10000, 100000]
tags = ['FA', 'FB'] if crit == 'Findley' else ['A1', 'A3', 'B1', 'B3']
base = []
for tag in tags:
    s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo'])
    mat = dict(MAT, kF=s['kF']) if crit == 'Findley' else dict(MAT, kFS=s['k'])
    reg = np.loadtxt(res(f'region_{tag}.csv'), delimiter=',', skiprows=1)
    idx = np.flatnonzero(np.isin(D['elem'], reg[:NPT, 0].astype(int)))
    base.append((mat, {'sig': D['sig'][idx], 'eps': D['eps'][idx]}, s['coef']))
npts = sum(len(b[1]['sig']) for b in base)


def exact(mat, de, ds, sig, **flags):
    c = criterion(crit, mat)
    for k, v in flags.items(): setattr(c, k, v)
    first, second = range_args(c, de, ds)
    return np.asarray(c.critical_planes(sig, first, second).damage)


def run(fun, sets):
    best = np.inf
    for _ in range(REP):
        t0 = time.perf_counter(); out = [fun(*s) for s in sets]; best = min(best, time.perf_counter() - t0)
    return np.concatenate(out), 1e3*best/npts


with open(res(f'timing_{crit}_N.csv'), 'w') as fh:
    fh.write('N,exact_ms,exact_nostop_ms,' + ''.join(f'scan{p}_ms,scan{p}_err,' for p in PLANES) + 'settled_share,solved_per_point\n')
    for N in COUNTS:
        sets = []
        for mat, fields, coef in base:
            q, psi, sig, eps = history(fields, coef, N); a, b, de, ds = ranges(sig, eps); sets.append((mat, de, ds, sig))
        f, t = run(exact, sets)
        f_ns, t_ns = run(lambda *s: exact(*s, stop_at_bound=False), sets)
        assert np.abs(f_ns - f).max() <= 1e-12*np.abs(f).max()
        scans = []
        for p in PLANES:
            f_sc, t_sc = run(lambda mat, de, ds, sig: scan_fib(crit, de, ds, sig, mat, nplanes=p)[0], sets)
            scans += [t_sc, np.clip(1 - f_sc/f, 0, None).max()]
        done = solved = 0
        for mat, de, ds, sig in sets:
            c = criterion(crit, mat); first, second = range_args(c, de, ds)
            left, settled, _ = c._screen(_prepare(sig, first, second, dominate=False))
            done += int(settled.sum()); solved += int(left.active.sum())
        row = (N, t, t_ns, *scans, done/npts, solved/npts)
        fh.write('%d,%.5g,%.5g,' % row[:3] + '%.5g,%.3g,'*len(PLANES) % tuple(scans) + '%.4g,%.4g\n' % row[-2:]); fh.flush()
        print([float('%.4g' % v) for v in row], flush=True)
