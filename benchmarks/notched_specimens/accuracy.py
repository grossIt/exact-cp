"""Accuracy of the exact search against plane scanning (regeneration plan, step 4).
usage: python accuracy.py (after the cases and agg_all.py)
  -> results/accuracy_cases.csv       at the critical node of each case: the exact maximum against regular grids of
                                      the hemisphere (step 2 to 0.125 deg) and against the reference of the cases
                                      (0.5 deg grid + Nelder-Mead from 8 starts, exact_cp.reference.grid_maximum)
     results/accuracy_population.csv  over the all-criteria study: exact/scan - 1 at the 10 nodes of every history,
                                      scan = 2 deg grid with four zooms (scans.scan_many)

gap = 1 - f_grid/f_exact (> 0: the grid falls short); angle = angle between the two planes (deg)."""
import json
import numpy as np
from exact_cp.reference import grid_maximum, hemisphere_grid
from common import MAT, CRITERIA, GEOS, load, history, ranges, res
from cp_exact import exact, criterion, range_args

STEPS = [2.0, 1.0, 0.5, 0.25, 0.125]
ang = lambda u, v: float(np.degrees(np.arccos(min(1.0, abs(float(u @ v))))))

rows = ['case,criterion,f_exact,' + ','.join(f'gap_{s:g}deg,angle_{s:g}deg' for s in STEPS) + ',gap_ref,angle_ref']
for tag in ['A1', 'A3', 'B1', 'B3', 'FA', 'FB']:
    s = json.load(open(res(f'summary_{tag}.json')))
    name = 'Findley' if tag.startswith('F') else 'FS'
    mat = dict(MAT, kFS=s['k']) if name == 'FS' else dict(MAT, kF=s['kF'])
    D = load(s['geo']); i = int(np.flatnonzero(D['elem'] == s['elem_crit'])[0])
    _, _, sig, eps = history(D, np.array(s['coef']))
    _, _, de, ds = ranges(sig, eps)
    one = slice(i, i+1); crit = criterion(name, mat); first, second = range_args(crit, de[one], ds[one])
    r = exact(name, de[one], ds[one], sig[one], mat); fx, nx = float(r['objective'][0]), r['normal'][0]
    row = [tag, name, '%.12g' % fx]
    for st in STEPS:
        g = hemisphere_grid(st); v = crit.objective(g, sig[i], first[0], None if second is None else second[0])
        j = int(np.argmax(v)); row += ['%.3e' % (1 - v[j]/fx), '%.3f' % ang(g[j], nx)]
    fref, _, nref = grid_maximum(crit, sig[i], first[0], None if second is None else second[0])
    row += ['%.3e' % (1 - fref/fx), '%.2e' % ang(nref, nx)]
    rows.append(','.join(row)); print(rows[-1], flush=True)
open(res('accuracy_cases.csv'), 'w').write('\n'.join(rows) + '\n')

# population: per history the study keeps the range [min, max] of exact/scan - 1 over its 10 nodes
rows = ['criterion,specimen,n_hist,n_noted_hist,max_p50,max_p90,max_max,min_min,n_hist_scan_above_1e-12']
for c in CRITERIA:
    for S in GEOS:
        R = json.load(open(res(f'study_all_specimen{S}.json')))
        d = np.array([r[c]['exact_vs_scan'] for r in R if r[c]['f_ref'] > 0])
        noted = sum(r[c]['n_noted'] > 0 for r in R)
        rows.append(','.join([c, S, str(len(d)), str(noted), '%.2e' % np.median(d[:, 1]), '%.2e' % np.percentile(d[:, 1], 90),
                              '%.2e' % d[:, 1].max(), '%.2e' % d[:, 0].min(), str(int((d[:, 0] < -1e-12).sum()))]))
open(res('accuracy_population.csv'), 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
