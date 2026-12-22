"""Acceptance of the exact search of the study and of the batched criteria of the baselines.

For every criterion it compares, point by point:
  pkg   the exact search (cp_exact.exact: exact_cp as returned),
  ref   exact_cp.reference.grid_maximum (0.5 deg grid + Nelder-Mead from the 8 best grid points),
  conv  baselines/evaluate.py on the package's normal against the package's objective (one definition of each
        criterion for every method of the study).

usage (from this folder):
  python test_cp_exact.py random [n_per_class] [criteria] [workers]   -> acceptance_random.csv
  python test_cp_exact.py fe <A1|B1|...> [n_nodes] [criteria] [workers] -> acceptance_fe_<tag>.csv
criteria: comma-separated subset of common.CRITERIA (default: all).
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import (MAT, CRITERIA, harmonic_cases, superpose, longest_chord, von_mises, E_MOD, NU, load, res)
from evaluate import evaluate
import cp_exact
from exact_cp.reference import grid_maximum

CLASSES = ['generic', 'proportional', 'coaxial', 'tension_torsion', 'uniaxial', 'equibiaxial', 'torsion']


def hooke(s):
    tr = np.trace(s, axis1=-2, axis2=-1)[..., None, None]
    return ((1 + NU)*s - NU*tr*np.eye(3))/E_MOD


def rand_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q*np.sign(np.diag(r))


def sym(rng):
    a = rng.normal(size=(3, 3)); return (a + a.T)/2


def history(cls, rng, N=36):
    """Load-case stresses (N,3,3) of one point, peak von Mises 400 MPa."""
    t = 2*np.pi*np.arange(N)/N; s, c = np.sin(t)[:, None, None], np.cos(t)[:, None, None]
    R = rand_rot(rng); e1, e2 = R[:, 0], R[:, 1]
    if cls == 'generic':
        S = sym(rng) + sym(rng)*s + sym(rng)*c
    elif cls == 'proportional':
        S = sym(rng)*(rng.uniform(-1, 1) + s)
    elif cls == 'coaxial':
        D = rng.normal(size=(3, 3)); S = np.einsum('ij,njk,lk->nil', R, np.eye(3)*(D[0] + D[1]*s + D[2]*c), R)
    elif cls == 'tension_torsion':
        a, b, m = rng.uniform(0.3, 1, 3)
        S = (m + a*s)*np.outer(e1, e1) + b*c*(np.outer(e1, e2) + np.outer(e2, e1))
    elif cls == 'uniaxial':
        S = (rng.uniform(-1, 1) + s)*np.outer(e1, e1)
    elif cls == 'equibiaxial':
        S = (rng.uniform(-1, 1) + s)*(np.eye(3) - np.outer(R[:, 2], R[:, 2]))
    elif cls == 'torsion':
        S = (rng.uniform(-0.5, 0.5) + s)*(np.outer(e1, e2) + np.outer(e2, e1))
    return S*400/von_mises(S).max()


def ranges(sig):
    """Range pair as in the drivers: longest Frobenius chord of the strains, stress range on the same pair."""
    eps = hooke(sig)
    a, b, de = longest_chord(eps)
    ar = np.arange(len(sig)); return de, sig[ar, a] - sig[ar, b]


def _ref_one(args):
    name, sig, first, second = args
    return grid_maximum(cp_exact.criterion(name), sig, first, second)[0]


def compare(name, de, ds, sig, workers):
    t0 = time.time(); r = cp_exact.exact(name, de, ds, sig, workers=workers); t_pkg = time.time() - t0
    crit = cp_exact.criterion(name); first, second = cp_exact.range_args(crit, de, ds)
    jobs = [(name, sig[p], first[p], None if second is None else second[p]) for p in range(len(de))]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex: ref = np.array(list(ex.map(_ref_one, jobs, chunksize=8)))
    else:
        ref = np.array([_ref_one(j) for j in jobs])
    conv = np.array([evaluate(name, r['normal'][p][None, None], de[p:p+1], ds[p:p+1], sig[p:p+1], MAT)[0, 0]
                     for p in range(len(de))])
    return r, ref, conv, t_pkg


def rel(a, b):
    return (a - b)/np.maximum(np.abs(b), 1e-300)


def report(rows, out):
    keys = list(rows[0]); open(out, 'w').write(','.join(keys) + '\n' + '\n'.join(
        ','.join(str(r[k]) for k in keys) for r in rows) + '\n')
    print(f'\nwritten {out} ({len(rows)} rows)')
    names = list(dict.fromkeys(r['criterion'] for r in rows))
    print(f"{'criterion':9} {'pts':>4} {'pkg<ref by >1e-9':>16} {'max pkg-ref':>12} "
          f"{'min pkg-ref':>12} {'conv max|rel|':>13} {'notes':>5} {'s/pt':>7}")
    for nm in names:
        R = [r for r in rows if r['criterion'] == nm]
        pr = np.array([r['pkg_vs_ref'] for r in R])
        cv = np.array([r['conv'] for r in R]); nt = sum(r['notes'] != '' for r in R)
        tp = np.mean([r['t_pkg'] for r in R])
        f = lambda x: 'n/a' if np.all(np.isnan(x)) else f'{np.nanmax(np.abs(x)):.1e}'
        print(f"{nm:9} {len(R):4d} {int((pr < -1e-9).sum()):16d} {np.max(pr):12.1e} {np.min(pr):12.1e} "
              f"{f(cv):>13} {nt:5d} {tp:7.3f}")


def main():
    part = sys.argv[1]
    if part == 'random':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 36
        crits = sys.argv[3].split(',') if len(sys.argv) > 3 else CRITERIA
        workers = int(sys.argv[4]) if len(sys.argv) > 4 else 1
        rng = np.random.default_rng(2026)
        cls = np.repeat(CLASSES, n); sig = np.array([history(c, rng) for c in cls])
        tags = [f'{c}_{i % n}' for i, c in enumerate(cls)]; out = 'acceptance_random.csv'
    else:
        tag = sys.argv[2]; nn = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
        crits = sys.argv[4].split(',') if len(sys.argv) > 4 else CRITERIA
        workers = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        s = json.load(open(res(f'summary_{tag}.json'))); D = load(s['geo'])
        q, _ = harmonic_cases(np.array(s['coef']), 36)
        vm = von_mises(superpose(D['sig'], q)).max(1); sel = np.argsort(vm)[::-1][:nn]   # most stressed nodes
        sig = superpose(D['sig'][sel], q); cls = np.full(len(sel), tag); tags = D['elem'][sel].astype(str)
        out = f'acceptance_fe_{tag}.csv'
    de, ds = ranges(sig)
    rows = []
    for nm in crits:
        r, ref, conv, t = compare(nm, de, ds, sig, workers)
        for p in range(len(de)):
            rows.append(dict(criterion=nm, cls=cls[p], point=tags[p], pkg=repr(float(r['objective'][p])),
                             damage=repr(float(r['damage'][p])), ref=repr(float(ref[p])),
                             pkg_vs_ref=rel(r['objective'][p], ref[p]),
                             conv=rel(conv[p], r['objective'][p]), notes='|'.join(r['notes'][p]).replace(',', ';'),
                             t_pkg=t/len(de)))
        print(nm, f'done, {t/len(de):.3f} s/pt', flush=True)
    report(rows, out)


if __name__ == '__main__':
    main()
