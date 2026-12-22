"""Shared inputs of the notched-specimen study: paths, material, load histories, range pair.

Run the drivers from this folder (``uv run --group benchmarks python <driver>.py ...``): they read ``inputs/`` and
write ``results/``. The methods compared live in ``../baselines`` (scans, SeAn-CP) and in the package (exact search,
through ``cp_exact.py``).
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, 'inputs')
RESULTS = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(HERE, '..', 'baselines'))

from evaluate import CRITERIA, sph                      # noqa: E402  (after the path set-up)

# 42CrMo4+QT, heat T46157 (FABER benchmark batch), MPa. Source: Nesladek et al., IJF 189 (2024) 108575.
#   Sy      yield strength, Table 2 (producer data)
#   f1, t1  fully reversed axial and torsional fatigue strengths of plain specimens at N = 1e6 cycles, Eq. (1) with the
#           parameters printed in Table 3, s = A (C (N + B)/(N + C))^beta:
#             FAB007 (tension)  A 1087040.8, B 56520, C 97524,   beta -0.665  -> 536
#             FAB017 (torsion)  A 572.4,     B 1,     C 2.13e14, beta -0.032  -> 368
#           The unrounded parameters (FABEST database, Zenodo 10.5281/zenodo.23603840) give 538 and 369; the printed
#           ones are used so that a reader can recompute the values. Do not use the SN_FL cells of that workbook: they
#           are Basquin lines at 1e6 cycles, an extrapolation for most series.
# kFS, kF, a_mswt, k_gse: typical values, not calibrated on fatigue data
MAT = dict(Sy=1002.0, f1=536.0, t1=368.0, kFS=1.0, kF=0.30, a_mswt=0.5, k_gse=1.0)
E_MOD, NU = 210e3, 0.30
N_CASES, VM_PEAK = 36, 400.0
GEOS = {'A': 'ell20', 'B': 'v40'}
SPEC = {g: s for s, g in GEOS.items()}           # 'ell20' -> 'A': result files are named by specimen


def inp(name):
    return os.path.join(INPUTS, name)


def res(name):
    return os.path.join(RESULTS, name)


def load(geo):
    """Unit-load fields of specimen ``geo`` ('ell20' or 'v40'): sig, eps (n, 3, 3, 3), elem (node ids), xyz."""
    return np.load(inp(geo + '.npz'), allow_pickle=False)


def harmonic_cases(coef, n_cases=72):
    """Channel amplitudes q(psi) = qm + qs sin(psi) + qc cos(psi), q in {p, F, T}.
    coef: (3, 3), rows p [MPa], F [kN], T [N m]; columns mean, sin, cos. Returns multipliers (n_cases, 3) and psi."""
    psi = 2*np.pi*np.arange(n_cases)/n_cases
    q = coef[:, 0][None, :] + coef[:, 1][None, :]*np.sin(psi)[:, None] + coef[:, 2][None, :]*np.cos(psi)[:, None]
    return q, psi


def superpose(base, q):
    """base (nE, 3, 3, 3) unit fields, q (N, 3) multipliers -> (nE, N, 3, 3)."""
    return np.einsum('ebij,nb->enij', base, q)


def coef_from_unit(x, cnorm):
    """Harmonic coefficients of a point x in [0, 1]^9 of the Sobol design (p has mean >= amplitude, so p >= 0)."""
    pm = x[0]; pa = x[1]*pm; php = 2*np.pi*x[2]
    Fm, Fa, Fph = 2*x[3]-1, x[4], 2*np.pi*x[5]
    Tm, Ta, Tph = 2*x[6]-1, x[7], 2*np.pi*x[8]
    return np.array([[pm, pa*np.cos(php), pa*np.sin(php)],
                     [Fm, Fa*np.cos(Fph), Fa*np.sin(Fph)],
                     [Tm, Ta*np.cos(Tph), Ta*np.sin(Tph)]])/cnorm[:, None]


def unit_norms(sig_u):
    """Peak von Mises of each unit load: the coefficients are scaled by it."""
    return np.array([von_mises(sig_u[:, b]).max() for b in range(3)])


def scaled_history(D, coef, n_cases=N_CASES):
    """Load cases of every node for ``coef``, rescaled to a peak von Mises of VM_PEAK. Returns coef, q, psi, sig, eps."""
    q, psi = harmonic_cases(coef, n_cases)
    sig = superpose(D['sig'], q); lam = VM_PEAK/von_mises(sig).max()
    coef, q, sig = coef*lam, q*lam, sig*lam
    return coef, q, psi, sig, superpose(D['eps'], q)


def history(D, coef, n_cases=N_CASES):
    """Load cases of every node for coefficients already scaled (as stored in the summaries)."""
    q, psi = harmonic_cases(np.asarray(coef), n_cases)
    return q, psi, superpose(D['sig'], q), superpose(D['eps'], q)


def longest_chord(eps):
    """Range pair: the two load cases with the largest Frobenius norm of the strain difference.
    eps (nE, N, 3, 3) -> a, b (nE,) and the strain range (nE, 3, 3)."""
    nE, N = eps.shape[:2]
    v = eps.reshape(nE, N, 9)
    g = np.einsum('enk,emk->enm', v, v); dn = np.einsum('enn->en', g)
    a, b = np.divmod((dn[:, :, None] + dn[:, None, :] - 2*g).reshape(nE, -1).argmax(1), N)
    return a, b, eps[np.arange(nE), a] - eps[np.arange(nE), b]


def ranges(sig, eps):
    """a, b, strain range and stress range on the same pair."""
    a, b, de = longest_chord(eps)
    ar = np.arange(len(de))
    return a, b, de, sig[ar, a] - sig[ar, b]


def von_mises(s):
    sd = s - np.trace(s, axis1=-2, axis2=-1)[..., None, None]*np.eye(3)/3
    return np.sqrt(1.5*np.sum(sd*sd, axis=(-2, -1)))


def fs_upper_bound(de, sig, k, Sy=MAT['Sy']):
    """max_n FS <= (d1 - d3)/2 (1 + k max_i sigma_1^(i) / Sy): orders the nodes for the regional search."""
    w = np.linalg.eigvalsh(de)
    return 0.5*(w[:, 2] - w[:, 0])*np.maximum(1 + k*np.linalg.eigvalsh(sig)[..., 2].max(1)/Sy, 0)


def findley_upper_bound(ds, sig, k):
    """Upper bound of max_n Findley: (s1 - s3)/2 of the stress range (twice the tight (s1 - s3)/4, kept as in the
    draft) plus k max_i sigma_1^(i)."""
    w = np.linalg.eigvalsh(ds)
    return 0.5*(w[:, 2] - w[:, 0]) + k*np.linalg.eigvalsh(sig)[..., 2].max(1)


def to_angles(n):
    """(theta, phi) in degrees, with n folded to the upper hemisphere (n and -n are the same plane)."""
    n = n*np.sign(n[:, 2:3] + 1e-300)
    return np.degrees(np.arccos(np.clip(n[:, 2], -1, 1))), np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 360
