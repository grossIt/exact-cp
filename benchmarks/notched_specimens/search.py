"""Screen harmonic load histories for large SeAn-CP deficits (FS).
usage: python search.py <geo> <k list, e.g. 1,3> <n histories>   -> results/screening_specimen<A|B>.json"""
import sys, time, json
import numpy as np
from scipy.stats import qmc
from common import MAT, load, unit_norms, coef_from_unit, scaled_history, ranges, fs_upper_bound, res, SPEC
from cp_exact import exact
from seancp_table1 import seancp_many

geo = sys.argv[1]; KS = [float(v) for v in sys.argv[2].split(',')]; nh = int(sys.argv[3]); M = 25
D = load(geo); cnorm = unit_norms(D['sig'])
X = qmc.Sobol(9, scramble=True, seed=7).random(nh)
rows = []; t0 = time.time()
for h in range(nh):
    coef, q, psi, sig, eps = scaled_history(D, coef_from_unit(X[h], cnorm))
    a, b, de, ds = ranges(sig, eps)
    for k in KS:
        mat = dict(MAT, kFS=k)
        ub = fs_upper_bound(de, sig, k); sel = np.argsort(ub)[::-1][:M]
        fe = exact('FS', de[sel], ds[sel], sig[sel], mat)['damage']
        fsn, per, nsn, same = seancp_many('FS', de[sel], ds[sel], sig[sel], eps[sel], mat)
        eloc = 1 - fsn/fe; j = fe.argmax()
        rows.append(dict(h=h, k=k, coef=coef.tolist(), f_exact=fe.max(), f_sean=fsn.max(),
                         e_reg=1-fsn.max()/fe.max(), e_loc_at_crit=eloc[j], e_loc_max=eloc.max(),
                         ub_cut=ub[sel[-1]]/fe.max(), seancp_same_pair=bool(same.all())))
    if h % 50 == 0:
        print(h, '%.1fs' % (time.time()-t0), 'best e_reg so far %.3f' % max(r['e_reg'] for r in rows), flush=True)
json.dump(rows, open(res(f'screening_specimen{SPEC[geo]}.json'), 'w'))
for x in sorted(rows, key=lambda r: -r['e_reg'])[:12]:
    print(x['h'], x['k'], '%.4f %.4f  ereg %.3f eloc %.3f ub_cut %.2f' % (x['f_exact']*1e3, x['f_sean']*1e3, x['e_reg'],
                                                                       x['e_loc_at_crit'], x['ub_cut']))
