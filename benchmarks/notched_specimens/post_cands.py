"""Stationary planes of the active branch at the exact critical plane of each case (markers of the maps).
usage: python post_cands.py [tags, default A1,A3,B1,B3,FA,FB]   -> results/cands_<tag>.csv, active branch in summary_<tag>.json
FS values are multiplied by 10^3, Findley values are in MPa, as in the maps.

The candidates are exact_cp's for the critical node; a candidate is kept when the tangential gradient of the branch
function of the active load case vanishes there (relative 1e-6), and once per plane. A candidate that is nearly
stationary (relative gradient below 1e-3) first gets a few Newton steps on the branch function: at a sharp saddle
(case FA has one with a curvature of 445 times the value per rad^2) a candidate 1e-7 rad away sits at the threshold,
and the count of planes then depended on the machine (four on one, five on another)."""
import sys, json
import numpy as np
from common import MAT, load, history, ranges, to_angles, res
from cp_exact import exact
from evaluate import evaluate

tags = sys.argv[1].split(',') if len(sys.argv) > 1 else ['A1', 'A3', 'B1', 'B3', 'FA', 'FB']


def tangent(c):
    t1 = np.cross(c, [1, 0, 0] if abs(c[0]) < 0.9 else [0, 1, 0]); t1 /= np.linalg.norm(t1)
    return t1, np.cross(c, t1)


def slope(g, c, hh=1e-6):
    """Value of g at the normal c and the norm of its tangential gradient (central differences)."""
    t1, t2 = tangent(c); P = np.array([c+hh*t1, c-hh*t1, c+hh*t2, c-hh*t2]); P /= np.linalg.norm(P, axis=1, keepdims=True)
    v = g(P); return g(c[None])[0], np.hypot(v[0]-v[1], v[2]-v[3])/(2*hh)


def newton(g, c, steps=3, h=2e-5, reach=1e-3):
    """Newton steps towards a stationary plane of g, finite differences on the tangent plane; the start is returned
    when the iteration leaves its neighbourhood (``reach``, rad)."""
    c0 = c
    for _ in range(steps):
        t1, t2 = tangent(c); pts = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        P = np.array([c + h*(u*t1 + w*t2) for u, w in pts]); P /= np.linalg.norm(P, axis=1, keepdims=True); v = g(P)
        gr = np.array([v[1]-v[2], v[3]-v[4]])/(2*h); m = (v[5]-v[6]-v[7]+v[8])/4
        H = np.array([[v[1]-2*v[0]+v[2], m], [m, v[3]-2*v[0]+v[4]]])/h**2
        if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12*np.abs(H).max()**2: return c0
        d = -np.linalg.solve(H, gr); c = c + d[0]*t1 + d[1]*t2; c = c/np.linalg.norm(c)
        if abs(c @ c0) < np.cos(reach): return c0
    return c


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
        gc, gr = slope(g, c)
        if gc <= 0: continue
        if 1e-6*gc <= gr < 1e-3*gc:
            c = newton(g, c); gc, gr = slope(g, c)
        if gc > 0 and gr < 1e-6*gc: good.append(c)
    U = []
    for c in good:
        if all(abs(abs(c @ u)-1) > 1e-6 for u in U): U.append(c)
    U = np.array(U); f = evaluate(name, U[None], de, ds, sig, mat)[0]
    t, p = to_angles(U)
    np.savetxt(res(f'cands_{tag}.csv'), np.c_[p, t, f*scale], delimiter=',', header='phi,theta,f', comments='', fmt='%.5g')
    s['active_branch'] = i; s['n_cands_active_branch'] = int(len(U))
    json.dump(s, open(res(f'summary_{tag}.json'), 'w'), indent=1)
    print(tag, 'active branch', i, 'distinct stationary planes', len(U), 'f*', r['damage'][0]*scale)
