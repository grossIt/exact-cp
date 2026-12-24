"""Tables and figure data of the comparison between plain plane scans and SeAn-CP (after grid_population.py).
usage: python scan_post.py  -> results/gridpop_specimen{A,B}.npz (merged chunks), methods_allcriteria.csv, methods_exceed_{FS,Findley}.csv,
       methods_summary.json, methods_region_<case>.csv, methods_cases.csv,
       methods_cases_table.csv (the table of the paper)
Methods: s10, s5, s2, s1 (Fibonacci scans of that mean spacing in deg), sean. Deficits in %, clipped at 0."""
import glob, json, os
import numpy as np
from common import CRITERIA, GEOS, res
from life import life_factor

M = ['s10', 's5', 's2', 's1', 'sean']; KEYS = ('h', 'ereg', 'eloc', 'angle', 'fcrit', 'point_err', 'point_angle')
P = {}
for S, geo in GEOS.items():
    merged = res(f'gridpop_specimen{S}.npz'); parts = sorted(glob.glob(res(f'gridpop_{geo}_*.npz')), key=lambda f: int(f.split('_')[-2]))
    if parts:
        z = [np.load(f) for f in parts]
        np.savez_compressed(merged, steps=z[0]['steps'], nplanes=z[0]['nplanes'], criteria=z[0]['criteria'], **{k: np.concatenate([d[k] for d in z]) for k in KEYS})
    P[S] = np.load(merged); assert (P[S]['h'] == np.arange(256)).all()
E = np.clip(np.concatenate([P[S]['ereg'] for S in 'AB']), 0, None)                      # (512, criteria, methods)
L = np.concatenate([P[S]['eloc'] for S in 'AB']); A = np.concatenate([P[S]['angle'] for S in 'AB'])

rows = ['idx,key,' + ','.join(f'{m}_{q}' for m in M for q in ('p50', 'p90', 'max', 'n1'))]
for c, n in enumerate(CRITERIA):
    e = 100*E[:, c]; v = [x for m in range(5) for x in (*np.percentile(e[:, m], (50, 90, 100)), 100*(e[:, m] > 1).mean())]
    rows.append(f'{c+1},{n},' + ','.join('%.4g' % x for x in v))
open(res('methods_allcriteria.csv'), 'w').write('\n'.join(rows) + '\n')

out = {}
for k, n in enumerate(('FS', 'Findley')):
    c = CRITERIA.index(n); f = life_factor(E[:, c]); x = np.logspace(-3, 1.5, 181)
    for tag, D in (('damage', 100*E[:, c]), ('life', 100*(np.minimum(f, 1e9) - 1))):    # both in %
        X = x if tag == 'damage' else np.logspace(-2, 3, 201)
        Y = np.array([[100*(D[:, m] > t).mean() for m in range(5)] for t in X]); Y[Y <= 0] = np.nan
        np.savetxt(res(f'methods_exceed_{tag}_{n}.csv'), np.c_[X, Y], delimiter=',', header='x,' + ','.join(M), comments='', fmt='%.5g')
    out[n] = {m: dict(deficit_p50_p90_max=[float('%.4g' % v) for v in np.percentile(100*E[:, c, i], (50, 90, 100))],
                      deficit_above_1pct=float(100*(E[:, c, i] > 0.01).mean()),
                      life_factor_p50_p90_p99_max=[float('%.4g' % v) for v in np.percentile(np.minimum(f[:, i], 1e9), (50, 90, 99, 100))],
                      life_above_10pct=float(100*(f[:, i] > 1.1).mean()), life_above_2=float(100*(f[:, i] > 2).mean()),
                      plane_above_20deg=float(100*(A[:, k, i] > 20).mean()),
                      deficit_max_where_plane_above_20deg=float('%.3g' % (100*L[A[:, k, i] > 20, k, i].max()))) for i, m in enumerate(M)}
cases = ['case,ereg10,eloc10,ereg_sean,eloc_sean,angle10,angle_sean']
for t in ('A1', 'A3', 'B1', 'B3', 'FA', 'FB'):
    z = np.load(res(f'gridregion_{t}.npz')); s = 1.0 if t[0] == 'F' else 1e3; e = 100*(1 - z['f']/z['exact']); j = int(z['exact'].argmax())
    np.savetxt(res(f'methods_region_{t}.csv'), np.c_[z['elem'], z['exact']*s, (z['f']*s).T], delimiter=',', header='elem,exact,' + ','.join(M), comments='', fmt='%.10g')
    g = 100*(1 - z['f'].max(1)/z['exact'].max()); cases.append(f'{t},%.2f,%.2f,%.2f,%.2f,%.1f,%.1f' % (g[0], e[0, j], g[4], e[4, j], z['angle'][0, j], z['angle'][4, j]))
    out[t] = dict(ereg=[float('%.3g' % v) for v in g], eloc_max=[float('%.3g' % v) for v in e.max(1)], eloc_median=[float('%.3g' % v) for v in np.median(e, 1)])
open(res('methods_cases.csv'), 'w').write('\n'.join(cases) + '\n')
json.dump(out, open(res('methods_summary.json'), 'w'), indent=1)

# the SeAn-CP columns are those of the tables already in the paper
old = np.genfromtxt(res('allcriteria.csv'), delimiter=',', names=True, dtype=None, encoding='utf-8')
assert np.allclose(np.maximum(old['A_max'], old['B_max']), 100*E[:, :, 4].max(0), atol=6e-4)
tab = {r.split(',')[0]: r.split(',') for r in open(res('cases_summary.csv')).read().split()[1:]}
for r in cases[1:]:
    t, _, _, a, b, _, c = r.split(','); assert abs(float(a) - float(tab[t][7])) < 0.011 and abs(float(b) - float(tab[t][8])) < 0.011 and abs(float(c) - float(tab[t][9])) < 0.11, (r, tab[t])
# the table of the paper: cases_summary.csv plus the 10 deg scan
table = ['case,criterion,coef,fexact,fsean,ereg10,eloc10,angle10,ereg,eloc,angle']
for r in cases[1:]:
    t, a, b, _, _, c, _ = r.split(','); q = tab[t]; table.append(','.join([t, q[1], q[2], q[4], q[6], a, b, c, *q[7:10]]))
open(res('methods_cases_table.csv'), 'w').write('\n'.join(table) + '\n'); print('\n'.join(table))
print('\n'.join(rows)); print('\n'.join(cases)); print(json.dumps(out, indent=0)[:6000])
