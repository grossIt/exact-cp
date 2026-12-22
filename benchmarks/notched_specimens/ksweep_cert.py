"""Certified regional SeAn-CP deficit against k_FS for the selected FS histories.
usage: python ksweep_cert.py [tags, default A1,A3,B1,B3]   -> results/ksweep.csv, results/ksweep_raw.json"""
import sys, json
import numpy as np
from exact_cp.reference import grid_maximum
from common import MAT, load, history, ranges, fs_upper_bound, res
from cp_exact import exact, criterion
from seancp_table1 import seancp_many

ks = np.arange(0.0, 4.01, 0.5)                      # k = 0: FS is the shear range, maximal on the strain-range circle
tags = sys.argv[1].split(',') if len(sys.argv) > 1 else ['A1', 'A3', 'B1', 'B3']
raw = {'k': ks.tolist()}; exact_dev = np.zeros(len(ks))
for tag in tags:
    s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo'])
    q, psi, sig, eps = history(D, s['coef']); a, b, de, ds = ranges(sig, eps)
    e, certs = [], []
    for ik, k in enumerate(ks):
        mat = dict(MAT, kFS=k)
        ub = fs_upper_bound(de, sig, k); order = np.argsort(ub)[::-1]
        FE, FS, done = -np.inf, -np.inf, 0
        while True:
            sel = order[done:done+200]
            fe = exact('FS', de[sel], ds[sel], sig[sel], mat)['damage']
            fs = seancp_many('FS', de[sel], ds[sel], sig[sel], eps[sel], mat)[0]
            if fe.max() > FE: FE, ie = fe.max(), sel[fe.argmax()]
            FS = max(FS, fs.max()); done += len(sel)
            if done >= len(ub) or ub[order[done]] < FS: cert = True; break
            if done >= 2400: cert = False; break
        fref = grid_maximum(criterion('FS', mat), sig[ie], de[ie])[0]
        exact_dev[ik] = max(exact_dev[ik], 100*abs(FE/fref - 1))
        e.append(100*(1 - FS/FE)); certs.append(cert)
    raw[tag] = e; raw[tag+'_cert'] = certs; print(tag, ' '.join('%.2f' % x for x in e), certs, flush=True)
raw['exact_max'] = exact_dev.tolist()
json.dump(raw, open(res('ksweep_raw.json'), 'w'), indent=1)
np.savetxt(res('ksweep.csv'), np.c_[ks, np.array([raw[t] for t in tags]).T, exact_dev], delimiter=',',
           header='k,' + ','.join(tags) + ',exact_max', comments='', fmt='%.6g')
print('max |exact/reference - 1| (%):', exact_dev.max())
