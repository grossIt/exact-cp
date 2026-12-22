"""SeAn-CP deficit against k_F (Findley) for the histories of cases FA and FB.
Regional maxima over the NTOP nodes with the largest bound (not certified over the full region).
usage: python ksweep_findley.py   -> results/ksweep_findley.csv"""
import json
import numpy as np
from exact_cp.reference import grid_maximum
from common import MAT, load, history, ranges, findley_upper_bound, res
from cp_exact import exact, criterion
from seancp_table1 import seancp_many

NTOP = 150; ks = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]          # exact_cp needs k_F > 0
out = {}; dev = np.zeros(len(ks))
for tag in ('FA', 'FB'):
    s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo'])
    q, psi, sig, eps = history(D, s['coef']); a, b, de, ds = ranges(sig, eps); e = []
    for ik, k in enumerate(ks):
        mat = dict(MAT, kF=k)
        sel = np.argsort(findley_upper_bound(ds, sig, k))[::-1][:NTOP]
        fe = exact('Findley', de[sel], ds[sel], sig[sel], mat)['damage']
        fs = seancp_many('Findley', de[sel], ds[sel], sig[sel], eps[sel], mat)[0]
        j = sel[fe.argmax()]; fref = grid_maximum(criterion('Findley', mat), sig[j], ds[j])[0]
        dev[ik] = max(dev[ik], 100*abs(fe.max()/fref - 1)); e.append(100*(1 - fs.max()/fe.max()))
    out[tag] = e; print(tag, np.round(e, 2), flush=True)
np.savetxt(res('ksweep_findley.csv'), np.c_[ks, out['FA'], out['FB'], dev], delimiter=',',
           header='k,FA,FB,exact_max', comments='', fmt='%.6g')
print('max |exact/reference - 1| (%)', dev.max())
