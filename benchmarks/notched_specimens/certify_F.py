"""Complete the regional certification of a Findley case: exact search wherever the bound exceeds the exact maximum,
SeAn-CP wherever the bound exceeds the SeAn-CP maximum.
usage: python certify_F.py <tag>   -> updates results/summary_<tag>.json and results/region_<tag>.csv"""
import sys, json
import numpy as np
from common import MAT, load, history, ranges, findley_upper_bound, res
from cp_exact import exact
from seancp_table1 import seancp_many

tag = sys.argv[1]; s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo']); mat = dict(MAT, kF=s['kF'])
q, psi, sig, eps = history(D, s['coef']); a, b, de, ds = ranges(sig, eps)
ub = findley_upper_bound(ds, sig, mat['kF']); order = np.argsort(ub)[::-1]; done = s['n_processed']
n_ex = int((ub >= s['f_exact_reg']).sum()); print('nodes with bound >= exact max:', n_ex, ' processed:', done)
if n_ex > done:                                   # finish the exact search on the remaining admissible nodes
    sel = order[done:n_ex]; fe = exact('Findley', de[sel], ds[sel], sig[sel], mat)['damage']
    print('extra exact max', fe.max(), 'vs', s['f_exact_reg'])
    if fe.max() > s['f_exact_reg']: raise SystemExit('critical node changed: rerun analyze_case_g with a larger cap')
    fsx = seancp_many('Findley', de[sel], ds[sel], sig[sel], eps[sel], mat)[0]
    with open(res(f'region_{tag}.csv'), 'a') as fh:
        for i, e in enumerate(sel):
            fh.write('%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n' % (D['elem'][e], *D['xyz'][e], fe[i], fsx[i], 100*(1-fsx[i]/fe[i])))
    if fsx.max() > s['f_sean_reg']: s['f_sean_reg'], s['elem_crit_sean'] = float(fsx.max()), int(D['elem'][sel[fsx.argmax()]])
    done = n_ex; s['n_processed'] = int(n_ex)
FS = s['f_sean_reg']; ies = None
rest = order[done:]; rest = rest[ub[rest] >= FS]
for c0 in range(0, len(rest), 2000):
    sel = rest[c0:c0+2000]; f = seancp_many('Findley', de[sel], ds[sel], sig[sel], eps[sel], mat)[0]
    if f.max() > FS: FS, ies = float(f.max()), int(D['elem'][sel[f.argmax()]])
s['certified'] = bool(n_ex <= done); s['n_sean_checked'] = int(done + len(rest))
if ies is not None: s['f_sean_reg'], s['elem_crit_sean'] = FS, ies
s['e_reg'] = 1 - s['f_sean_reg']/s['f_exact_reg']
json.dump(s, open(res(f'summary_{tag}.json'), 'w'), indent=1)
print(tag, 'certified', s['certified'], 'e_reg', s['e_reg'], 'sean checked', s['n_sean_checked'])
