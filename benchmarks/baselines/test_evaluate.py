"""evaluate.py against exact_cp's own definition of each criterion, on random points and planes.
usage: python test_evaluate.py   (or pytest from this folder)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_cp as ecp
from evaluate import CRITERIA, evaluate

MAT = dict(Sy=1002.0, f1=500.0, t1=350.0, kFS=1.3, kF=0.3, a_mswt=0.4, k_gse=0.8)
PKG = dict(FS=ecp.FatemiSocie(MAT['kFS'], MAT['Sy']), SWT=ecp.SmithWatsonTopper(), LiuI=ecp.LiuVSE('I'),
           LiuII=ecp.LiuVSE('II'), CS=ecp.CarpinteriSpagnoli(MAT['f1'], MAT['t1']), Findley=ecp.Findley(MAT['kF']),
           KBM=ecp.ModifiedKBM(MAT['Sy']), MSWT=ecp.ModifiedSWT(MAT['a_mswt']),
           GSE=ecp.GeneralizedStrainEnergy(MAT['k_gse']))


def test_same_definition(P=40, M=200, N=12, seed=3):
    rng = np.random.default_rng(seed)
    sym = lambda a: (a + np.swapaxes(a, -1, -2))/2
    sig = 300*sym(rng.normal(size=(P, N, 3, 3)))
    de, ds = 1e-3*sym(rng.normal(size=(P, 3, 3))), 300*sym(rng.normal(size=(P, 3, 3)))
    n = rng.normal(size=(P, M, 3)); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    worst = {}
    for name in CRITERIA:
        crit = PKG[name]; pick = {'strain': de, 'stress': ds}
        first, second = pick[crit.range_kind], (None if crit.second_range_kind is None else pick[crit.second_range_kind])
        ref = np.array([crit.objective(n[p], sig[p], first[p], None if second is None else second[p]) for p in range(P)])
        got = evaluate(name, n, de, ds, sig, MAT)
        worst[name] = float(np.abs(got - ref).max()/np.abs(ref).max())
        assert worst[name] < 1e-12, (name, worst[name])
    return worst


if __name__ == '__main__':
    for k, v in test_same_definition().items(): print(f'{k:8s} max |evaluate - package| / max|package| = {v:.1e}')
