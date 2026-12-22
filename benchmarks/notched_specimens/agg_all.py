"""Aggregate the all-criteria study.
usage: python agg_all.py   -> results/study_all_specimen{A,B}.json (merged records), results/allcriteria.csv,
                              results/allcriteria_exact_vs_scan.json"""
import json, glob
import numpy as np
from common import CRITERIA, GEOS, res

TYPE = dict(FS='A', SWT='A', LiuI='A', LiuII='A', CS='A', Findley='B', KBM='B', MSWT='B', GSE='B')
R = {}
for S, geo in GEOS.items():
    rows = sum((json.load(open(f)) for f in sorted(glob.glob(res(f'study_{geo}_*.json')))), [])
    R[S] = sorted({r['h']: r for r in rows}.values(), key=lambda r: r['h'])
    for r in R[S]:                                        # chunks written before the zero-damage rule of study_all
        for c in CRITERIA:
            if r[c]['f_ref'] <= 0: r[c]['e_reg'] = r[c]['e_loc'] = 0.0
    json.dump(R[S], open(res(f'study_all_specimen{S}.json'), 'w'))
out = ['idx,key,type,ref,A_p50,A_p90,A_max,A_n1,B_p50,B_p90,B_max,B_n1']; agree = {}
for i, c in enumerate(CRITERIA):
    noted = sum(r[c]['n_noted'] for S in R for r in R[S])
    row = [str(i+1), c, TYPE[c], 'exact' if noted == 0 else 'exact*']   # *: max(exact, scan) at noted nodes
    for S in GEOS:
        e = np.clip(100*np.array([r[c]['e_reg'] for r in R[S]]), 0, None)
        row += ['%.3f' % np.median(e), '%.3f' % np.percentile(e, 90), '%.3f' % e.max(), '%.1f' % (100*np.mean(e > 1))]
        d = np.array([r[c]['exact_vs_scan'] for r in R[S]])
        agree[f'{c}_{S}'] = dict(min=float(d[:, 0].min()), max=float(d[:, 1].max()),
                                 n_noted=int(sum(r[c]['n_noted'] for r in R[S])),
                                 n_scan_above=int(sum(r[c]['n_scan_above'] for r in R[S])))
    out.append(','.join(row))
open(res('allcriteria.csv'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out)); print({S: len(R[S]) for S in R})
for k, v in agree.items(): print(k, v)
json.dump(agree, open(res('allcriteria_exact_vs_scan.json'), 'w'), indent=1)
for S in GEOS:                                             # leading Findley histories (type B show case)
    top = sorted(R[S], key=lambda r: -r['Findley']['e_reg'])[:4]
    print(S, [(r['h'], round(100*r['Findley']['e_reg'], 2), round(r['Findley']['f_ref'], 1)) for r in top])
