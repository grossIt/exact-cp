"""Exact search of the study: the drivers' arrays mapped to exact_cp.

Per material point the drivers hold the strain range ``de`` (tensor shear strains), the stress range ``ds`` (same pair
of load cases) and the load cases ``sig``; the constants are in ``common.MAT``. Each result is taken as the package
returns it: no seeding with coarse planes, no local polish.
"""
import numpy as np
import exact_cp as ecp
from common import MAT, CRITERIA


def criterion(name, mat=MAT):
    if name == 'FS':      return ecp.FatemiSocie(mat['kFS'], mat['Sy'])
    if name == 'SWT':     return ecp.SmithWatsonTopper()
    if name == 'LiuI':    return ecp.LiuVSE('I')
    if name == 'LiuII':   return ecp.LiuVSE('II')
    if name == 'CS':      return ecp.CarpinteriSpagnoli(mat['f1'], mat['t1'])
    if name == 'Findley': return ecp.Findley(mat['kF'])
    if name == 'KBM':     return ecp.ModifiedKBM(mat['Sy'])
    if name == 'MSWT':    return ecp.ModifiedSWT(mat['a_mswt'])
    if name == 'GSE':     return ecp.GeneralizedStrainEnergy(mat['k_gse'])
    raise ValueError(f'{name}: not one of {CRITERIA}')


def range_args(crit, de, ds):
    pick = {'strain': de, 'stress': ds}
    return pick[crit.range_kind], (None if crit.second_range_kind is None else pick[crit.second_range_kind])


def exact(name, de, ds, sig, mat=MAT, workers=1, return_candidates=False):
    """Critical planes of ``name`` at B points: de, ds (B, 3, 3), sig (B, N, 3, 3).

    Returns a dict: ``objective`` (the plane-selecting quantity: the damage, or Liu's work term), ``damage``,
    ``normal`` (B, 3), ``load_case`` (B,), ``notes`` (tuple per point; the package's flags on hypothesis (iv)), and
    with ``return_candidates`` the candidate planes and their damage per point."""
    crit = criterion(name, mat)
    de, ds, sig = (np.asarray(x, float) for x in (de, ds, sig))
    first, second = range_args(crit, de, ds)
    r = crit.critical_planes(sig, first, second, workers=workers, return_candidates=return_candidates)
    obj = np.array([crit.objective(r.normals[p][None], sig[p], first[p], None if second is None else second[p])[0]
                    for p in range(len(first))])
    out = dict(objective=obj, damage=np.asarray(r.damage), normal=np.asarray(r.normals),
               load_case=np.asarray(r.load_case), notes=r.notes)
    if return_candidates:
        out['candidates'], out['candidate_damage'] = r.candidates, r.candidate_damage
    return out


def flagged(notes):
    """(B,) True where the package reports sigma_nn,max < 0 on the returned plane (outside hypothesis (iv))."""
    return np.array([any('critical plane: outside the hypothesis' in s for s in nt) for nt in notes])
