"""Polynomial models and pruning routines for exact critical-plane stationarity."""
from __future__ import annotations

import numpy as np

from . import _engine as E

__all__ = [
    "_diag_parts",
    "_dominated",
    "_full_parts",
    "_model_cs",
    "_model_findley",
    "_model_fs",
    "_model_liu_shear",
    "_model_mkbm",
    "_model_product",
    "_model_product_a",
    "_model_swt",
]


# Shapes: d (B, 1, 3) principal values, S and T (B, 3, 3), n (B, M, 3). Products are bilinear (no conjugation).
def _diag_parts(d: np.ndarray, n: np.ndarray):
    """nu = n.n, D n, q = n.D n, r = nu n.D^2 n - q^2 and grad r x n, for diagonal D (vector d)."""
    nu = E.dot(n, n)
    Dn, D2n = n * d, n * d * d
    q = E.dot(n, Dn)
    r = nu * E.dot(n, D2n) - q * q
    return nu, Dn, q, r, 2 * E.cross(nu[..., None] * D2n - 2 * q[..., None] * Dn, n)


def _full_parts(T: np.ndarray, n: np.ndarray, nu: np.ndarray):
    """T n, q, r and grad r x n for a full symmetric T (n.T^2 n = |T n|^2 bilinearly, since T is symmetric)."""
    Tn = E.matvec(T, n)
    q = E.dot(n, Tn)
    r = nu * E.dot(Tn, Tn) - q * q
    return Tn, q, r, 2 * E.cross(nu[..., None] * E.matvec(T, Tn) - 2 * q[..., None] * Tn, n)


def _model_fs(d: np.ndarray, KS: np.ndarray, n: np.ndarray) -> np.ndarray:
    """FS branch, Eq. (P): (nu + n.KS n)[nu D^2 n - 2 q D n] x n + 2 r (KS n x n), with KS = kappa S."""
    nu = E.dot(n, n)
    Dn, D2n = n * d, n * d * d
    q, m = E.dot(n, Dn), E.dot(n, D2n)
    u = E.cross(nu[..., None] * D2n - 2 * q[..., None] * Dn, n)
    Sn = E.matvec(KS, n)
    v = E.cross(Sn, n)
    r = nu * m - q * q
    return (nu + E.dot(n, Sn))[..., None] * u + 2 * r[..., None] * v


def _model_swt(d: np.ndarray, S: np.ndarray, n: np.ndarray) -> np.ndarray:
    """SWT branch (and Liu mode I with S = Delta sigma): grad(q_D q_S) x n / 2 = (q_S D n + q_D S n) x n."""
    Dn, Sn = n * d, E.matvec(S, n)
    return E.cross(E.dot(n, Sn)[..., None] * Dn + E.dot(n, Dn)[..., None] * Sn, n)


def _model_findley(d: np.ndarray, KS: np.ndarray, n: np.ndarray):
    """Findley-type branch, Eqs. (ab_def)-(TN) homogenized: a = [nu D^2 n - 2 q D n] x n, v = 4 KS n, r = Delta tau^2."""
    nu = E.dot(n, n)
    Dn, D2n = n * d, n * d * d
    q, m = E.dot(n, Dn), E.dot(n, D2n)
    a = E.cross(nu[..., None] * D2n - 2 * q[..., None] * Dn, n)
    return a, 4 * E.matvec(KS, n), nu * m - q * q


def _model_cs(d: np.ndarray, S: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Carpinteri-Spagnoli squared, radical-free: grad(q_S^2 + r_D) x n, with S = S / f_-1 and d = d / (2 t_-1)."""
    nu, Dn, q, r, gr = _diag_parts(d, n)
    Sn = E.matvec(S, n)
    return 4 * E.dot(n, Sn)[..., None] * E.cross(Sn, n) + gr


def _model_liu_shear(d: np.ndarray, W: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Liu, mode II: grad of the shear work nu n.A n - q_W q_D (A the symmetric part of W D), crossed with n, halved."""
    nu = E.dot(n, n)
    Dn, Wn = n * d, E.matvec(W, n)
    An = (E.matvec(W, Dn) + d * Wn) / 2
    return E.cross(nu[..., None] * An - E.dot(n, Dn)[..., None] * Wn - E.dot(n, Wn)[..., None] * Dn, n)


def _model_mkbm(d: np.ndarray, KS: np.ndarray, n: np.ndarray):
    """Modified KBM, rho nu + s (nu + n.KS n) q_D / 2 with KS = S / sigma_y: a = nu grad r x n, v = 2 (nu D n + q KS n +
    n.KS n D n). a . v carries one more factor nu (removed with nu_div = 1)."""
    nu, Dn, q, r, gr = _diag_parts(d, n)
    KSn = E.matvec(KS, n)
    v = 2 * (nu[..., None] * Dn + q[..., None] * KSn + E.dot(n, KSn)[..., None] * Dn)
    return nu[..., None] * gr, v, r


def _model_product(d: np.ndarray, S: np.ndarray, n: np.ndarray, T: np.ndarray):
    """Product radical rho^2 = r_D r_T (modified SWT with T = Delta sigma, generalized strain energy with T = sigma_j)
    plus a normal-work term with S: a = grad(r_D r_T) x n, v = q_D S n + (n.S n) D n, r = r_D r_T."""
    nu, Dn, qD, rD, grD = _diag_parts(d, n)
    Tn, qT, rT, grT = _full_parts(T, n, nu)
    Sn = E.matvec(S, n)
    a = rT[..., None] * grD + rD[..., None] * grT
    return a, qD[..., None] * Sn + E.dot(n, Sn)[..., None] * Dn, rD * rT


def _model_product_a(d: np.ndarray, S: np.ndarray, n: np.ndarray, T: np.ndarray) -> np.ndarray:
    """The product radical alone (zero-stress branch of the modified SWT bracket): grad(r_D r_T) x n."""
    nu, Dn, qD, rD, grD = _diag_parts(d, n)
    Tn, qT, rT, grT = _full_parts(T, n, nu)
    return rT[..., None] * grD + rD[..., None] * grT


def _dominated(S: np.ndarray, counts: np.ndarray, among: np.ndarray | None = None) -> np.ndarray:
    """Mask (P, Nmax) of the load cases that are kept, out of all of them or of those in the mask ``among``.

    Case i is dropped when a kept case j has S_j - S_i positive semidefinite: sigma_nn of i then never exceeds that of j
    on any plane, so the branch of i can be the active one only where it ties with j. This is exact for every
    criterion that uses the load cases only through sigma_nn,max. Cases are visited by decreasing trace (a dominating
    tensor has the larger trace); among exact copies the first is kept.
    """
    P, Nmax = S.shape[:2]
    valid = np.arange(Nmax)[None, :] < counts[:, None]
    if among is not None:
        valid = valid & among
    keep = np.zeros((P, Nmax), dtype=bool)
    tr = np.where(valid, np.trace(S, axis1=-2, axis2=-1), -np.inf)
    order = np.argsort(-tr, axis=1, kind="stable")
    tol = 1e-12 * np.maximum(np.abs(S).max(axis=(1, 2, 3)), 1e-300)
    rows = np.arange(P)
    diag = np.einsum("pnkk->pnk", S)
    for r in range(int(valid.sum(axis=1).max(initial=0))):  # the cases that are left out come last in the order
        i = order[:, r]
        # the smallest eigenvalue of S_j - S_i is at most its smallest diagonal entry: the eigenvalues are computed
        # only for the kept cases j that pass on the diagonal
        p, j = np.nonzero(keep & ((diag - diag[rows, i][:, None]).min(axis=2) >= -tol[:, None]))
        covered = np.zeros(P, dtype=bool)
        if p.size:
            lam = np.linalg.eigvalsh(S[p, j] - S[p, i[p]])[:, 0]
            covered[p[lam >= -tol[p]]] = True
        keep[rows, i] = valid[rows, i] & ~covered
    return keep
