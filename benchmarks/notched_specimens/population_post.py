"""Convergence of the population statistics with the number of histories (2 x NB histories per specimen).
usage: python population_post.py   -> results/popconv_<S>_<C>.csv (n, p1, lo, hi), results/population_convergence.csv"""
import numpy as np
from common import GEOS, res

rng = np.random.default_rng(1); NBOOT = 2000; popc = {}
for S, geo in GEOS.items():
    Y = np.load(res(f'population_{geo}.npz'))['Y']; ok = ~np.isnan(Y[:, :, 0]).any(0); n = int(ok.sum()); Y = Y[:, :n]
    print(geo, 'complete rows:', n)
    for ic, c in enumerate(('FS', 'F')):
        e = 100*np.r_[Y[0, :, ic], Y[1, :, ic]][rng.permutation(2*n)]; rows = []
        for m in (32, 64, 128, 256, 512, 1024, 2048):
            if m <= 2*n:
                bb = e[:m][rng.integers(0, m, (NBOOT, m))]
                p1 = 100*(bb > 1).mean(1); p90 = np.percentile(bb, 90, 1)
                rows.append((m, 100*(e[:m] > 1).mean(), np.percentile(p1, 2.5), np.percentile(p1, 97.5)))
                popc[(S, c, m)] = rows[-1][1:] + (np.percentile(e[:m], 90), np.percentile(p90, 2.5), np.percentile(p90, 97.5))
        np.savetxt(res(f'popconv_{S}_{c}.csv'), np.array(rows), delimiter=',', header='n,p1,lo,hi', comments='', fmt='%.5g')
        print(S, c, 'mean deficit %.3f %%, P(e > 1 %%) = %.1f %%, max %.2f %%' % (e.mean(), (e > 1).mean()*100, e.max()))
with open(res('population_convergence.csv'), 'w') as fh:
    fh.write('specimen,criterion,n,p1,p1lo,p1hi,p90,p90lo,p90hi\n')
    for (s, c, m), v in popc.items(): fh.write(f'{s},{c},{m},' + ','.join('%.3f' % x for x in v) + '\n')
print(open(res('population_convergence.csv')).read())
