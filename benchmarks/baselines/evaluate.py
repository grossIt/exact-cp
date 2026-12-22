"""Damage parameters of the Table 1 criteria on batches of planes, for the methods compared with exact_cp.

The plane scans and SeAn-CP need the damage parameter of many points on many planes at once; exact_cp's
``Criterion.damage`` / ``objective`` take one point at a time. ``evaluate`` is the same parameter written for batches
(points x planes); ``test_evaluate.py`` checks it against the package for every criterion, so that all methods are
compared on one definition of each criterion.

Strains are tensor strains (eps_xy = gamma_xy / 2). ``de`` is the strain range, ``ds`` the stress range on the same
pair of load cases, ``sig`` the load cases. For Liu's two modes the value is the work term that selects the plane,
as in exact_cp's ``objective``.
"""
import numpy as np

CRITERIA = ['FS', 'SWT', 'LiuI', 'LiuII', 'CS', 'Findley', 'KBM', 'MSWT', 'GSE']


def plane_quantities(n, de, ds, sig, need_tau=False):
    """n (B, M, 3) unit normals; de, ds (B, 3, 3); sig (B, N, 3, 3)."""
    den = np.einsum('bmi,bij,bmj->bm', n, de, n)
    en = np.einsum('bij,bmj->bmi', de, n)
    dent = np.sqrt(np.clip(np.sum(en*en, -1) - den**2, 0, None))        # Delta gamma / 2
    dsn = np.einsum('bmi,bij,bmj->bm', n, ds, n)
    sn = np.einsum('bij,bmj->bmi', ds, n)
    dtau = np.sqrt(np.clip(np.sum(sn*sn, -1) - dsn**2, 0, None))
    wII = np.sum(sn*en, -1) - dsn*den                                   # shear work Dtau . Dgamma / 2
    t = np.einsum('bnij,bmj->bmni', sig, n)
    snn = np.einsum('bmni,bmi->bmn', t, n)
    q = dict(den=den, dent=dent, dsn=dsn, dtau=dtau, wII=wII, snmax=snn.max(2))
    if need_tau:
        q['taumax'] = np.sqrt(np.clip(np.sum(t*t, -1) - snn**2, 0, None)).max(2)
    return q


def evaluate(name, n, de, ds, sig, mat):
    """Damage parameter of criterion ``name`` on unit normals n (B, M, 3) -> (B, M)."""
    q = plane_quantities(n, de, ds, sig, need_tau=(name == 'GSE'))
    if name == 'FS':      return q['dent']*(1 + mat['kFS']*q['snmax']/mat['Sy'])
    if name == 'SWT':     return q['snmax']*np.abs(q['den'])/2
    if name == 'LiuI':    return q['dsn']*q['den']
    if name == 'LiuII':   return q['wII']
    if name == 'CS':      return np.sqrt((q['snmax']/mat['f1'])**2 + (q['dtau']/(2*mat['t1']))**2)
    if name == 'Findley': return q['dtau']/2 + mat['kF']*q['snmax']
    if name == 'KBM':     return q['dent'] + (1 + q['snmax']/mat['Sy'])*np.abs(q['den'])/2
    if name == 'MSWT':    # Zhu et al. (2018), Eq. 13: 2a <sigma_nn,max> |Delta eps_nn| + (1 - a) Delta gamma Delta tau / 2
        return 2*mat['a_mswt']*np.maximum(q['snmax'], 0)*np.abs(q['den']) + (1 - mat['a_mswt'])*q['dent']*q['dtau']
    if name == 'GSE':     return q['taumax']*q['dent'] + mat['k_gse']*q['snmax']*np.abs(q['den'])/2
    raise ValueError(name)


def sph(theta, phi):
    return np.stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)], -1)
