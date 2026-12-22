"""Uncertainty quantification of the SeAn-CP deficit over the population of load histories.
The nine load parameters are treated as uniformly distributed random inputs (Sobol sample, 256 per specimen).
Output: exceedance probability P(deficit > x) with a 95 % bootstrap confidence band
  results/exceed_<crit>.csv        columns x, A, B            (x in %, probabilities in %)
  results/exceed_<crit>_band<S>.csv  closed polygon (x, p) of the 95 % band of specimen S
  results/exceed_summary.csv       P(deficit > 1 %) and P(deficit > 5 %) with 95 % intervals, all criteria
usage: python uq_exceed.py (after agg_all.py)"""
import numpy as np, json
from common import CRITERIA, res
rng = np.random.default_rng(0); NB = 4000; FLOOR = 100/512
R = {S: json.load(open(res(f'study_all_specimen{S}.json'))) for S in 'AB'}
x = np.logspace(np.log10(0.05), np.log10(25), 60)
def curve(e):
    p = 100*(e[None, :] > x[:, None]).mean(1)
    bs = e[rng.integers(0, len(e), (NB, len(e)))]
    pb = 100*(bs[:, None, :] > x[None, :, None]).mean(2)
    return p, np.percentile(pb, 2.5, 0), np.percentile(pb, 97.5, 0)
rows = ['criterion,A_p1,A_p1_lo,A_p1_hi,A_p5,A_p5_lo,A_p5_hi,B_p1,B_p1_lo,B_p1_hi,B_p5,B_p5_lo,B_p5_hi']
for c in CRITERIA:
    row = [c]; cols = [x]
    for S in 'AB':
        e = np.clip(100*np.array([r[c]['e_reg'] for r in R[S]]), 0, None)
        for thr in (1.0, 5.0):
            bs = e[rng.integers(0, len(e), (NB, len(e)))]; pb = 100*(bs > thr).mean(1)
            row += ['%.1f' % (100*(e > thr).mean()), '%.1f' % np.percentile(pb, 2.5), '%.1f' % np.percentile(pb, 97.5)]
        if c in ('FS', 'Findley'):
            p, lo, hi = curve(e); cols.append(np.maximum(p, FLOOR))
            poly = np.r_[np.c_[x, np.maximum(lo, FLOOR)], np.c_[x[::-1], np.maximum(hi[::-1], FLOOR)]]
            np.savetxt(res(f'exceed_{c}_band{S}.csv'), poly, delimiter=',', header='x,p', comments='', fmt='%.5g')
    rows.append(','.join(row))
    if c in ('FS', 'Findley'):
        np.savetxt(res(f'exceed_{c}.csv'), np.c_[tuple(cols)], delimiter=',', header='x,A,B', comments='', fmt='%.5g')
open(res('exceed_summary.csv'), 'w').write('\n'.join(rows)+'\n'); print('\n'.join(rows))
