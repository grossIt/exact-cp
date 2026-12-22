"""Stationary planes of the active branch at the exact critical plane of each case (markers of the maps).
usage: python post_cands.py [tags, default A1,A3,B1,B3,FA,FB]   -> results/cands_<tag>.csv, active branch in summary_<tag>.json
FS values are multiplied by 10^3, Findley values are in MPa, as in the maps.

The candidates are exact_cp's for the critical node; a candidate is kept when the tangential gradient of the branch
function of the active load case vanishes there (relative 1e-6), and once per plane."""
import sys, json
import numpy as np
from common import MAT, load, history, ranges, to_angles, res
from cp_exact import exact
from evaluate import evaluate

tags = sys.argv[1].split(',') if len(sys.argv) > 1 else ['A1', 'A3', 'B1', 'B3', 'FA', 'FB']
for tag in tags:
    s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo']); name = s.get('criterion', 'FS')
    mat = dict(MAT, kFS=s['k']) if name == 'FS' else dict(MAT, kF=s['kF']); scale = 1e3 if name == 'FS' else 1.0
    ie = int(np.flatnonzero(D['elem'] == s['elem_crit'])[0])
    _, _, sig, eps = history({'sig': D['sig'][ie:ie+1], 'eps': D['eps'][ie:ie+1]}, s['coef'])
    a, b, de, ds = ranges(sig, eps)
    r = exact(name, de, ds, sig, mat, return_candidates=True)
    nx, C = r['normal'][0], r['candidates'][0]
    i = int(np.einsum('i,nij,j->n', nx, sig[0], nx).argmax())                  # active load case (branch)
    g = lambda n: evaluate(name, n[None], de, ds, sig[:, i:i+1], mat)[0]      # branch function of load case i
    good = []
    for c in C/np.linalg.norm(C, axis=1, keepdims=True):
        t1 = np.cross(c, [1, 0, 0] if abs(c[0]) < 0.9 else [0, 1, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(c, t1)
        hh = 1e-6; gc = g(c[None])[0]
        if gc <= 0: continue
        P = np.array([c+hh*t1, c-hh*t1, c+hh*t2, c-hh*t2]); P /= np.linalg.norm(P, axis=1, keepdims=True)
        v = g(P); gr = np.hypot(v[0]-v[1], v[2]-v[3])/(2*hh)
        if gr < 1e-6*gc: good.append(c)
    U = []
    for c in good:
        if all(abs(abs(c @ u)-1) > 1e-6 for u in U): U.append(c)
    U = np.array(U); f = evaluate(name, U[None], de, ds, sig, mat)[0]
    t, p = to_angles(U)
    np.savetxt(res(f'cands_{tag}.csv'), np.c_[p, t, f*scale], delimiter=',', header='phi,theta,f', comments='', fmt='%.5g')
    s['active_branch'] = i; s['n_cands_active_branch'] = int(len(U))
    json.dump(s, open(res(f'summary_{tag}.json'), 'w'), indent=1)
    print(tag, 'active branch', i, 'distinct stationary planes', len(U), 'f*', r['damage'][0]*scale)
