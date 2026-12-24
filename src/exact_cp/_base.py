"""Base class, tensor helpers, and chunk preparation for critical-plane searches."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence
import numpy as np

from . import _engine as E
from ._models import _dominated
from .results import CriticalPlane, CriticalPlanes

__all__ = [
    "BOUND_TOL",
    "BRANCH_BYTES",
    "CHUNK",
    "CURV_TOL",
    "KEEP_BAND",
    "POLISH_TAIL",
    "REFINE_BAND",
    "REFINE_MAX",
    "Criterion",
    "EVAL_BYTES",
    "REFINE_TOP",
    "_Chunk",
    "_DEGENERATE",
    "_as_tensor",
    "_as_tensors",
    "_canonical",
    "_check_symmetric",
    "_cone_points",
    "_deviator_scale",
    "_dot3",
    "_pairs",
    "_prepare",
    "_shear",
    "_sigma_max",
    "_solve_job",
    "_tangential",
    "_unit",
]

_DEGENERATE = 1e-13  # relative size below which the deviator of a range tensor is taken as zero
CHUNK = 64  # material points solved together (bounds the memory of the vectorized evaluation)
REFINE_TOP = 4  # best candidates of each point refined on the objective, whatever their value
REFINE_MAX = 16  # at most this many, the further ones only within REFINE_BAND of the best
REFINE_BAND = 1e-3  # relative to the largest modulus of the objective among the candidates of the point
KEEP_BAND = 0.1  # candidates further than this below the best of their point (same scale) are dropped unrefined,
POLISH_TAIL = 1e-12  # unless the resultant tail of their branch is above this (the second solve starts at 1e-9)
CURV_TOL = 1e-3  # a best candidate with less curvature than this (relative) is searched around without derivatives
BRANCH_BYTES = 256e6  # memory of the Sylvester matrices of the branches solved in one vectorized call
EVAL_BYTES = 128e6  # memory of the candidates evaluated against the load cases in one vectorized call

# Seed planes in the principal frame of the range tensor: the three axes and the six bisectors of pairs of axes.
_s = np.sqrt(0.5)
_SEEDS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [_s, _s, 0], [_s, -_s, 0], [_s, 0, _s], [_s, 0, -_s],
                   [0, _s, _s], [0, _s, -_s]], dtype=float)
_SKIP_MARGIN = 1e-12  # a branch is skipped only when its bound is below the seed value by this relative margin
_NO_SIGN = 1e-14  # an off-diagonal stress below this, relative to the largest entry, counts as zero in the sign test
BOUND_TOL = 1e-13  # a point is settled without a solve when no bound exceeds an attained value by more than this


# ---------------------------------------------------------------- input handling and plane quantities
def _check_symmetric(M: np.ndarray, name: str) -> None:
    """Raise ValueError unless the tensors in M are finite and symmetric to 1e-10 of their largest entry."""
    if not np.isfinite(M).all():
        raise ValueError(f"{name} contains non-finite values")
    scale = max(float(np.abs(M).max()), 1e-300) if M.size else 1.0
    if M.size and float(np.abs(M - np.swapaxes(M, -1, -2)).max()) > 1e-10 * scale:
        raise ValueError(f"{name} must be symmetric")


def _as_tensors(stresses: Any) -> np.ndarray:
    """Load cases of one point as a checked, exactly symmetric array (N, 3, 3); a single 3x3 tensor counts as N = 1."""
    S = np.asarray(stresses, dtype=float)
    if S.ndim == 2:
        S = S[None]
    if S.ndim != 3 or S.shape[1:] != (3, 3) or S.shape[0] == 0:
        raise ValueError("stresses must have shape (N, 3, 3) with N >= 1")
    _check_symmetric(S, "stresses")
    return (S + np.swapaxes(S, 1, 2)) / 2


def _as_tensor(M: Any, name: str) -> np.ndarray:
    """One checked, exactly symmetric 3x3 tensor; ``name`` appears in the error messages."""
    M_arr = np.asarray(M, dtype=float)
    if M_arr.shape != (3, 3):
        raise ValueError(f"{name} must be a 3x3 array")
    _check_symmetric(M_arr, name)
    return (M_arr + M_arr.T) / 2


def _symmetric_sets(M: np.ndarray, name: str) -> np.ndarray:
    """Tensors of many points (P, ..., 3, 3), checked as ``_check_symmetric`` does point by point, exactly symmetric."""
    if not np.isfinite(M).all():
        raise ValueError(f"{name} contains non-finite values")
    rest = tuple(range(1, M.ndim))
    scale = np.maximum(np.abs(M).max(axis=rest, initial=0.0), 1e-300)
    if (np.abs(M - np.swapaxes(M, -1, -2)).max(axis=rest, initial=0.0) > 1e-10 * scale).any():
        raise ValueError(f"{name} must be symmetric")
    return (M + np.swapaxes(M, -1, -2)) / 2


def _unit(normals: Any) -> np.ndarray:
    """Rows of ``normals`` scaled to unit length, always as an array (C, 3)."""
    n = np.atleast_2d(np.asarray(normals, dtype=float))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _dot3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Scalar product over a last axis of three (a reduction over so short an axis is slow)."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _tangential(n: np.ndarray, Mn: np.ndarray) -> np.ndarray:
    """Tangential part of M n (given as Mn, shape (..., 3)); its length is accurate even where it vanishes."""
    return Mn - _dot3(Mn, n)[..., None] * n


def _shear(n: np.ndarray, Mn: np.ndarray) -> np.ndarray:
    """Length of the tangential part of M n: the shear component on the planes n."""
    t = _tangential(n, Mn)
    return np.sqrt(_dot3(t, t))


def _canonical(n: np.ndarray) -> np.ndarray:
    """Flip each row so that its last component above 1e-15 in modulus is positive."""
    n = np.atleast_2d(n)
    big = np.abs(n) > 1e-15
    last = np.where(big.any(axis=1), 2 - np.argmax(big[:, ::-1], axis=1), 0)
    sign = np.where(n[np.arange(len(n)), last] < 0, -1.0, 1.0)
    return n * sign[:, None]


def _deviator_scale(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deviatoric principal values and their largest modulus (zero when the tensor is spherical to rounding)."""
    d = w - w.mean(axis=-1, keepdims=True)
    scale = np.abs(d).max(axis=-1)
    return d, np.where(scale > _DEGENERATE * np.maximum(np.abs(w).max(axis=-1), 1e-300), scale, 0.0)


# ---------------------------------------------------------------- bound of a branch through u_k = n_k^2
# Seeds of the ascent below: the bisectors of the pairs of axes and of all three.
_OCTANT = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
_OCTANT /= np.linalg.norm(_OCTANT, axis=1, keepdims=True)
# Signs of n_0 n_1, n_0 n_2 and n_1 n_2 on the four planes (+-n_0, +-n_1, +-n_2) that share one u.
_PAIR_SIGNS = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]], dtype=float)
_NODE_SIGNS = np.array([[1, 1, 1], [1, -1, 1], [1, 1, -1], [-1, 1, 1]], dtype=float)  # the planes, in that order


def _relaxed(par, n, normal=False):
    """h = ct r + cs s + cts r s on the planes n >= 0, with its parts.

    s = sum sd_k u_k + 2 sum c_ab sqrt(u_a u_b), u_k = n_k^2: the normal component of the tensor with diagonal ``sd``
    and off-diagonal entries ``c`` >= 0. r is the shear of the diagonal tensor d, r^2 = sum d_k^2 u_k - q^2 with
    q = sum d_k u_k, or with ``normal`` its normal component q; then h is cts q s where both factors are positive and
    zero elsewhere. ``par`` holds the rows of d, of sd and of c (pairs 01, 02, 12), then ct, cs and cts: twelve arrays
    (Q,); ``n`` three arrays (Q,). Arrays of one dimension throughout: reductions over an axis of three are slow.
    Returns h, r, s, q, m = sum d_k^2 u_k and the off-diagonal part of that tensor times n.
    """
    d0, d1, d2, s0, s1, s2, c01, c02, c12, ct, cs, cts = par
    n0, n1, n2 = n
    u0, u1, u2 = n0 * n0, n1 * n1, n2 * n2
    q = d0 * u0 + d1 * u1 + d2 * u2
    C = (c01 * n1 + c02 * n2, c01 * n0 + c12 * n2, c02 * n0 + c12 * n1)
    s = s0 * u0 + s1 * u1 + s2 * u2 + n0 * C[0] + n1 * C[1] + n2 * C[2]
    if normal:
        return np.where((s > 0) & (q > 0), cts * q * s, 0.0), q, s, q, None, C
    m = d0 * d0 * u0 + d1 * d1 * u1 + d2 * d2 * u2
    tau = np.sqrt(np.maximum(m - q * q, 0.0))
    return ct * tau + cs * s + cts * tau * s, tau, s, q, m, C


def _octant_bound(d: np.ndarray, sd: np.ndarray, c: np.ndarray, coef: np.ndarray, log: bool, normal: bool = False,
                  steps: int = 40):
    """Upper bound of h (see ``_relaxed``) over all planes n >= 0, for Q problems (d, sd, c and the coefficients
    ``coef`` = (ct, cs, cts) of shape (Q, 3), all of order one), and the plane where each bound was computed.

    In u, the shear r is concave (the square root of a concave quadratic) and so is s (geometric means), so h is
    concave when cts = 0 and log-concave where ct + cts s > 0 when cs = 0 (h <= 0 elsewhere): ``log`` says which.
    With ``normal`` r is linear in u and h = cts r s is log-concave on the convex set where both factors are positive.
    A tangent of a concave function bounds it: with g the gradient of h (of log h) in u at any point u0 of the
    simplex, h(u) <= h(u0) + max_k g_k - g . u0 (the exponential of that for log h). The bound holds wherever u0 is;
    it is tight at the maximizer, which a safeguarded Newton ascent on the sphere finds (any local maximum on n >= 0
    is the global one). Returns inf where the bound is not available (h <= 0 in the log-concave case, an infinite
    slope). With ``normal`` the bound is at most cts times the largest r and the largest s of the octant.
    """
    Q = len(d)
    full = [np.ascontiguousarray(x) for x in (*d.T, *sd.T, *c.T, *coef.T)]
    ct, cs, cts = full[9:]
    h = np.full(Q, -np.inf)
    n = np.zeros((3, Q))
    with np.errstate(all="ignore"):
        for seed in _OCTANT:
            trial = [np.full(Q, x) for x in seed]
            ht = _relaxed(full, trial, normal)[0]
            better = np.isfinite(ht) & (ht > h)
            h[better] = ht[better]
            n[:, better] = seed[:, None]
        if normal:
            # the side r > 0 can be a small cap around the axis of the largest d_k, and s > 0 a small one around the
            # largest principal direction of its tensor (non-negative, the off-diagonal entries being so), which no
            # bisector reaches: one more seed in each, the first with the other two components small enough for r > 0
            dd, rows = np.stack(full[:3]), np.arange(Q)
            k = np.argmax(dd, axis=0)
            dk = np.maximum(dd[k, rows], 0.0)
            t = np.sqrt(0.5 * dk / np.maximum(np.abs(dd).sum(axis=0) - dk, np.maximum(dk, 1e-300)))
            axis = np.tile(t, (3, 1))
            axis[k, rows] = 1.0
            axis /= np.sqrt((axis * axis).sum(axis=0))
            T = np.empty((Q, 3, 3))
            T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = full[3:6]
            T[:, 0, 1] = T[:, 1, 0] = full[6]
            T[:, 0, 2] = T[:, 2, 0] = full[7]
            T[:, 1, 2] = T[:, 2, 1] = full[8]
            ok = np.isfinite(T).all(axis=(1, 2))
            first, cap = np.zeros((3, Q)), np.full(Q, np.inf)
            lam, vec = np.linalg.eigh(T[ok])
            first[:, ok] = np.abs(vec[:, :, -1]).T
            cap[ok] = cts[ok] * np.maximum(lam[:, -1], 0.0) * dk[ok]  # s and r are at most these: zero if a set is empty
            # and, where neither has both factors positive, the points between them (both sets are convex in u)
            between = [np.sqrt((1 - x) * first * first + x * axis * axis) for x in np.arange(1, 8) / 8]
            for trial in (axis, first, *between):
                if trial is between[0] and (h > 0).all():
                    break
                ht = _relaxed(full, list(trial), normal)[0]
                better = np.isfinite(ht) & (ht > h)
                h[better] = ht[better]
                n[:, better] = trial[:, better]
        live = np.flatnonzero(h > 0) if normal else np.arange(Q)  # problems still moving; the others keep their plane
        for _ in range(steps):
            if live.size == 0:
                break
            par = [x[live] for x in full]
            d0, d1, d2, s0, s1, s2, c01, c02, c12, ct, cs, cts = par
            n0, n1, n2 = m3 = n[:, live]
            hl, r, s, q, m, C = _relaxed(par, m3, normal)
            # tangent basis: e1 = n x a with a the axis of the smallest component, e2 = n x e1
            k = np.argmin(np.abs(m3), axis=0)
            a0, a1, a2 = (k == 0).astype(float), (k == 1).astype(float), (k == 2).astype(float)
            e = [n1 * a2 - n2 * a1, n2 * a0 - n0 * a2, n0 * a1 - n1 * a0]
            norm = np.sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2])
            e = [x / norm for x in e]
            f = [n1 * e[2] - n2 * e[1], n2 * e[0] - n0 * e[2], n0 * e[1] - n1 * e[0]]
            St = lambda x: (s0 * x[0] + c01 * x[1] + c02 * x[2], c01 * x[0] + s1 * x[1] + c12 * x[2],
                            c02 * x[0] + c12 * x[1] + s2 * x[2])
            dot = lambda x, y: x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
            Se, Sf = St(e), St(f)
            ae, af = d0 * n0 * e[0] + d1 * n1 * e[1] + d2 * n2 * e[2], d0 * n0 * f[0] + d1 * n1 * f[1] + d2 * n2 * f[2]
            if normal:  # r = q, a quadratic form: gradient 2 a_t, second derivative 2 sum d_k t_k t'_k
                gre, grf = 2 * ae, 2 * af
                rr = lambda x, y, ax, ay, gx, gy: 2 * (d0 * x[0] * y[0] + d1 * x[1] * y[1] + d2 * x[2] * y[2])
            else:
                # With A = tau^2 as a quartic form and t a tangent vector (n . t = 0):
                # grad A . t = 2 (sum d_k^2 n_k t_k - 2 q a_t), a_t = sum d_k n_k t_k, and
                # t^T Hess A t' = 2 sum w_k t_k t'_k - 8 a_t a_t', w_k = m + d_k^2 - 2 q d_k; grad A . n = 4 A.
                r = np.maximum(r, 1e-300)
                w = (m + d0 * d0 - 2 * q * d0, m + d1 * d1 - 2 * q * d1, m + d2 * d2 - 2 * q * d2)
                gAe = 2 * (d0 * d0 * n0 * e[0] + d1 * d1 * n1 * e[1] + d2 * d2 * n2 * e[2] - 2 * q * ae)
                gAf = 2 * (d0 * d0 * n0 * f[0] + d1 * d1 * n1 * f[1] + d2 * d2 * n2 * f[2] - 2 * q * af)
                gre, grf = gAe / (2 * r), gAf / (2 * r)  # gradient of tau
                tA = lambda x, y: 2 * (w[0] * x[0] * y[0] + w[1] * x[1] * y[1] + w[2] * x[2] * y[2])
                rr = lambda x, y, ax, ay, gx, gy: (tA(x, y) - 8 * ax * ay) / (2 * r) - gx * gy / r
            gse, gsf = 2 * (n0 * Se[0] + n1 * Se[1] + n2 * Se[2]), 2 * (n0 * Sf[0] + n1 * Sf[1] + n2 * Sf[2])
            hr, hs = ct + cts * s, cs + cts * r
            g1, g2 = hr * gre + hs * gse, hr * grf + hs * gsf
            ng = 2 * hr * r + 2 * hs * s  # n . grad h: the Riemannian Hessian is the projected one minus this
            H11 = hr * rr(e, e, ae, ae, gre, gre) + 2 * hs * dot(e, Se) + 2 * cts * gre * gse - ng
            H22 = hr * rr(f, f, af, af, grf, grf) + 2 * hs * dot(f, Sf) + 2 * cts * grf * gsf - ng
            H12 = hr * rr(e, f, ae, af, gre, grf) + 2 * hs * dot(e, Sf) + cts * (gre * gsf + grf * gse)
            det = H11 * H22 - H12 * H12
            newton = (H11 < 0) & (det > 0)
            size = np.maximum(np.abs(H11) + np.abs(H22), 1e-300)
            p1 = np.where(newton, -(H22 * g1 - H12 * g2) / det, g1 / size)
            p2 = np.where(newton, -(H11 * g2 - H12 * g1) / det, g2 / size)
            p1, p2 = np.where(np.isfinite(p1), p1, 0.0), np.where(np.isfinite(p2), p2, 0.0)
            # h is even in each n_k, so a plane with n_k = 0 has no gradient across it and can be a saddle (stresses
            # with no shear on that axis): where the curvature is positive, a step along that direction leaves it
            lam = (H11 + H22) / 2 + np.sqrt(((H11 - H22) / 2) ** 2 + H12 * H12)
            v1, v2 = np.where(H12 != 0, H12, H11 >= H22), np.where(H12 != 0, lam - H11, H11 < H22)
            vn = np.hypot(v1, v2)
            away = ~newton & (lam > 0) & (vn > 0) & np.isfinite(vn)
            turn = np.where(g1 * v1 + g2 * v2 < 0, -0.2, 0.2) / np.where(away, vn, 1.0)
            p1, p2 = np.where(away, p1 + turn * v1, p1), np.where(away, p2 + turn * v2, p2)
            length = np.hypot(p1, p2)
            cut = np.where(length > 0.3, 0.3 / np.maximum(length, 1e-300), 1.0)
            p1, p2 = p1 * cut, p2 * cut
            moved = np.zeros(live.size, dtype=bool)
            for _half in range(6):
                # h is even in each n_k: the trial plane is folded into n >= 0
                t = [np.abs(n0 + p1 * e[0] + p2 * f[0]), np.abs(n1 + p1 * e[1] + p2 * f[1]),
                     np.abs(n2 + p1 * e[2] + p2 * f[2])]
                norm = np.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2])
                t = [x / norm for x in t]
                ht = _relaxed(par, t, normal)[0]
                ok = (ht >= hl - 1e-15 * np.abs(hl)) & ~moved & np.isfinite(ht)
                if ok.any():
                    n[:, live[ok]] = np.array([x[ok] for x in t])
                    h[live[ok]] = np.maximum(ht[ok], hl[ok])
                    moved |= ok
                if moved.all():
                    break
                p1, p2 = p1 / 2, p2 / 2
            live = live[moved & (length > 1e-11)]
        d0, d1, d2, s0, s1, s2, c01, c02, c12, ct, cs, cts = full
        h, r, s, q, m, C = _relaxed(full, n, normal)
        hr, hs = ct + cts * s, cs + cts * r
        if normal:
            ru = (d0, d1, d2)
        else:
            r = np.maximum(r, 1e-300)
            ru = [(dk * dk - 2 * q * dk) / (2 * r) for dk in (d0, d1, d2)]
        # gradient in u; where n_k = 0 the slope of sqrt(u_a u_k) is infinite unless its coefficient vanishes
        gu = [hr * rk + hs * (sk + np.where(Ck > 0, Ck / nk, 0.0)) for rk, sk, Ck, nk in zip(ru, (s0, s1, s2), C, n)]
        # max_k g_k - g . u0 >= 0; at the maximizer it vanishes and comes out as rounding of either sign
        slack = np.maximum(np.maximum(gu[0], gu[1]), gu[2]) \
            - sum(np.where(nk > 0, gk * nk * nk, 0.0) for gk, nk in zip(gu, n))
        big = np.maximum(np.maximum(np.abs(gu[0]), np.abs(gu[1])), np.abs(gu[2]))
        slack = np.maximum(slack, 0.0) + 8 * np.finfo(float).eps * big
        bound = np.where(h > 0, h * np.exp(slack / h), np.inf) if log else h + slack
        # at a vertex sqrt(u_a u_b) of the two vanishing components has no finite slope along u_a = u_b
        corner = ((n[0] == 0) & (n[1] == 0) & (c01 > 0)) | ((n[0] == 0) & (n[2] == 0) & (c02 > 0)) \
            | ((n[1] == 0) & (n[2] == 0) & (c12 > 0))
    bound = np.where(np.isfinite(bound) & np.isfinite(slack) & ~corner, bound, np.inf)
    if normal:
        bound = np.minimum(bound, cap)
    return bound, np.ascontiguousarray(n.T)


# ---------------------------------------------------------------- a chunk of points, prepared once
@dataclass
class _Chunk:
    """Points of one batch: padded load cases S (P, Nmax, 3, 3) with their counts, the range tensor M (P, 3, 3) whose
    principal frame (w, R) the branches use, an optional second range tensor M2 (P, 3, 3), and the mask of the load
    cases that can give the maximum normal stress on some plane (``active``)."""

    S: np.ndarray
    counts: np.ndarray
    M: np.ndarray
    w: np.ndarray
    R: np.ndarray
    M2: np.ndarray | None
    active: np.ndarray

    def frame(self, A: np.ndarray) -> np.ndarray:
        """R^T A R for tensors A of shape (P, 3, 3) or (P, N, 3, 3)."""
        if A.ndim == 3:
            return np.einsum("pji,pjl,plm->pim", self.R, A, self.R)
        return np.einsum("pji,pkjl,plm->pkim", self.R, A, self.R)

    def frame_of(self, p: np.ndarray, i: np.ndarray) -> np.ndarray:
        """The load cases i of the points p in the principal frame of the range tensor of their point, (B, 3, 3)."""
        return np.einsum("bji,bjl,blm->bim", self.R[p], self.S[p, i], self.R[p])

    def take(self, idx: np.ndarray) -> "_Chunk":
        """The points ``idx`` as a chunk of their own."""
        return _Chunk(self.S[idx], self.counts[idx], self.M[idx], self.w[idx], self.R[idx],
                      None if self.M2 is None else self.M2[idx], self.active[idx])

    @property
    def S_frame(self) -> np.ndarray:
        """The load cases in the principal frame of the range tensor, shape (P, Nmax, 3, 3)."""
        return self.frame(self.S)


def _prepare(stress_sets: Sequence[Any], ranges: Sequence[Any] | np.ndarray, ranges2: Sequence[Any] | np.ndarray | None = None,
             dominate: bool = True) -> _Chunk:
    """Check the inputs of a batch of points, pad the load cases to one length and find the principal frames.

    Without ``dominate`` every load case of the history starts as active: a criterion with a branch bound removes the
    dominated ones after the bound, among the few that are left (``Criterion._pruned``)."""
    if isinstance(stress_sets, np.ndarray) and stress_sets.ndim == 4 and stress_sets.shape[2:] == (3, 3) \
            and stress_sets.shape[1] > 0:
        S = _symmetric_sets(stress_sets.astype(float), "stresses")  # one array for all points: checked at once
        counts = np.full(len(S), S.shape[1])
    else:
        sets = [_as_tensors(s) for s in stress_sets]
        counts = np.array([len(s) for s in sets])
        S = np.empty((len(sets), int(counts.max()), 3, 3))
        for p, s in enumerate(sets):
            S[p, :len(s)] = s
            S[p, len(s):] = s[0]  # padding repeats a load case: the maxima over load cases do not change
    M = _symmetric_sets(np.asarray(ranges, dtype=float).reshape(-1, 3, 3), "range tensor")
    M2 = None if ranges2 is None else _symmetric_sets(np.asarray(ranges2, dtype=float).reshape(-1, 3, 3),
                                                      "second range tensor")
    w, R = np.linalg.eigh(M)
    w, R = w[:, ::-1], R[:, :, ::-1]  # descending principal values, eigenvectors in the columns
    active = _dominated(S, counts) if dominate else np.arange(S.shape[1])[None, :] < counts[:, None]
    return _Chunk(S, counts, M, w, R, M2, active)


def _pairs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(point, load case) index pairs where ``mask`` holds."""
    return np.nonzero(mask)


def _solve_job(job: tuple[Criterion, list[np.ndarray], np.ndarray, np.ndarray | None, bool]):
    """Solve one chunk; a module-level function, so that worker processes can receive it."""
    criterion, stress_sets, ranges, ranges2, return_candidates = job
    bounded = criterion.prune_branches and criterion._branch_form() is not None
    return criterion._solve_chunk(_prepare(stress_sets, ranges, ranges2, dominate=not bounded), return_candidates)


def _distinct_top(normals: np.ndarray, best: np.ndarray, starts: np.ndarray, ends: np.ndarray, sel: np.ndarray,
                  scale: np.ndarray, scan: int = 64, same: float = 1e-10) -> np.ndarray:
    """Indices of the best distinct planes of each point: the first REFINE_TOP, then up to REFINE_MAX as long as their
    objective ``sel`` is within REFINE_BAND times ``scale`` (one value per point) of the best. ``best`` lists the
    candidates by point, largest objective first; two candidates are the same plane when |n1 . n2| > 1 - ``same``.
    Only the first ``scan`` candidates of a point are examined.

    With generic data the few best planes are well apart in value. Nearly degenerate data (a nearly volumetric
    range) leave many candidates within rounding of each other around a cluster of unresolved roots, with several
    local maxima among them: more starts are then worth their cost.
    """
    out = []
    for p, (s, e) in enumerate(zip(starts, ends)):
        block = best[s:min(e, s + scan)]
        twin = (np.abs(normals[block] @ normals[block].T) >= 1 - same).tolist()
        value, floor = sel[block].tolist(), sel[block[0]] - REFINE_BAND * scale[p]
        kept: list[int] = []
        for i in range(len(block)):
            if len(kept) >= REFINE_TOP and not value[i] >= floor:
                break
            row = twin[i]
            if not any(row[j] for j in kept):
                kept.append(i)
                if len(kept) == REFINE_MAX:
                    break
        out.extend(block[kept])
    return np.array(out, dtype=int)


# Offsets (in units of the step) of the finite-difference gradient and Hessian in a tangent plane.
_FD_STENCIL = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)], dtype=float)


def _stencil(n: np.ndarray, e1: np.ndarray, e2: np.ndarray, off: np.ndarray, h: float) -> np.ndarray:
    """Unit normals (C, U, 3): the planes n (C, 3) moved by h (u e1 + v e2) for each of the U offsets (u, v)."""
    pts = n[:, None, :] + h * (off[None, :, :1] * e1[:, None, :] + off[None, :, 1:] * e2[:, None, :])
    return pts / np.linalg.norm(pts, axis=2, keepdims=True)


def _sigma_max(n: np.ndarray, Sn: np.ndarray) -> np.ndarray:
    """Maximum normal stress over the load cases, from the traction vectors Sn of every load case."""
    return _dot3(Sn, n[..., None, :]).max(axis=-1)


def _cone_points(chunk: _Chunk) -> tuple[np.ndarray, np.ndarray]:
    """Both planes of the cone n^T M n = 0 of the range tensor M in each coordinate plane of its principal frame, in
    the input frame. The two differ in sign of one component, so they are different planes. For SWT and MKBM the
    parameter on the cone is even in each component and one sign would do; for the modified SWT and GSE it is not, and
    both zeros of Delta eps_nn end the arcs of a coordinate-circle equation that vanishes identically."""
    w, owners, normals = chunk.w, [np.empty(0, int)], [np.zeros((0, 3))]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        p = np.flatnonzero(w[:, i] * w[:, j] < 0)
        if p.size == 0:
            continue
        for sign in (1.0, -1.0):
            v = np.zeros((p.size, 3))
            v[:, i], v[:, j] = np.sqrt(np.abs(w[p, j])), sign * np.sqrt(np.abs(w[p, i]))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            owners.append(p)
            normals.append(np.einsum("pij,pj->pi", chunk.R[p], v))
    return np.concatenate(owners), np.vstack(normals)


# ---------------------------------------------------------------- criterion base class
class Criterion:
    """Base class of the criteria: a damage parameter with its material constants.

    Use one of the subclasses (`FatemiSocie`, `Findley`, ...). `critical_plane` and `critical_planes` run the exact
    search; `damage` evaluates the parameter on any planes.

    Attributes
    ----------
    name : str
        Name of the criterion, as it appears in the results.
    range_name : str
        Name of the range tensor of the criterion. The branches use its principal frame.
    range_kind : str
        Its kind, "strain" or "stress".
    second_range_name : str or None
        Name of the second range tensor, for the criteria that use one.
    second_range_kind : str or None
        Its kind, "strain" or "stress".
    uses_stresses : bool
        False for a criterion built on ranges only (Liu).
    chunk_size : int
        Default number of points solved together in one vectorized call.
    sigma_floor : float or None
        Bound b of a hypothesis ``sigma_nn,max >= b`` that the method needs on the critical plane; None when it needs
        none.
    cone_candidates : bool
        Adds the planes of the cone ``Delta eps_nn = 0`` in the principal coordinate planes, for the criteria with a
        term ``|Delta eps_nn|``.
    prune_branches : bool
        Skip the load cases that an upper bound rules out. The maximum does not change.
    stop_at_bound : bool
        Where the damage parameter on a known plane equals the largest of those upper bounds (to 1e-13), return that
        plane without solving the polynomials. Needs ``prune_branches``.
    monotone : bool
        The parameter does not decrease when a load case is added to the history.

    Notes
    -----
    Subclasses define ``name``, the input names, ``_evaluate`` and ``_branches``.
    """

    name: str = "criterion"
    range_name: str = "range tensor"
    range_kind: str = "strain"
    second_range_name: str | None = None
    second_range_kind: str | None = None
    uses_stresses: bool = True
    chunk_size: int = CHUNK  # default number of points solved together
    sigma_floor: float | None = None
    cone_candidates: bool = False
    prune_branches: bool = True  # skip the branches that an upper bound rules out (see ``_branch_bounds``)
    stop_at_bound: bool = True  # no solve at a point where a plane attains the largest bound (see ``_screen``)
    # The objective does not decrease when a load case is added to the ones it takes its maxima over. Its value with
    # the load cases of one branch alone then lies between that branch and the objective, which is enough to rank
    # the candidates (see ``_branch_value``). False where the parameter can decrease as sigma_nn,max grows
    # (Carpinteri-Spagnoli: its square, on a compressive plane).
    monotone: bool = True

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage from S_i n of every load case (C, N, 3), M n (C, 3) and M2 n (C, 3) or None."""
        raise NotImplementedError

    def _select(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Quantity whose maximum defines the critical plane; the damage parameter itself unless redefined (Liu)."""
        return self._evaluate(n, Sn, Mn, M2n)

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """[(owner point (B,), Branches), ...] for the branches of the chunk."""
        raise NotImplementedError

    def _branch_form(self) -> tuple[str, float, float, float] | None:
        """(kind, ct, cs, cts) when the branch of a load case is ct r + cs sigma + cts r sigma, with sigma the normal
        stress of the load case and r a quantity of the range tensor: its shear range (kind "shear", with cts = 0
        or cs = 0), or the modulus of its normal component (kind "normal", with ct = cs = 0). All coefficients
        non-negative. None otherwise. Such a branch has the bound of ``_octant_bound``."""
        return None

    def _crude_bounds(self, chunk: _Chunk) -> np.ndarray:
        """(P, N) upper bound of every branch in closed form, for the points where the tight one is not available."""
        raise NotImplementedError

    def _branch_bounds(self, chunk: _Chunk, above: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(P, N) upper bound of the maximum over all planes of the branch of each load case, (P,) a value that
        the objective attains on some plane and (P, 3) that plane (-inf and NaN where there is none); None for a
        criterion without a bound. ``above`` (P,): a value known to be attained at each point; a load case whose
        closed-form bound is below it keeps that bound.

        A branch whose bound lies below the objective at some plane cannot hold the maximum, so its stationary planes
        are not needed. In the principal frame of the range tensor, with u_k = n_k^2, the shear range is concave in u
        and n . S n <= sum S_kk u_k + 2 sum |S_ab| sqrt(u_a u_b), concave too, with equality on the planes whose signs
        make every S_ab n_a n_b non-negative. Such planes exist when S_01 S_02 S_12 >= 0; otherwise one of the three
        products is non-positive on every plane, and the bound is the largest of the three with one pair left out.
        The normal component of the range tensor is linear in u: its modulus gives two problems, one on each side of
        its cone, each capped by the closed-form bound of that side. ``_octant_bound`` bounds each of these. The plane
        where a bound is computed, with the four sign choices, gives the attained value.
        """
        form = self._branch_form()
        if form is None:
            return None
        normal = form[0] == "normal"
        P = len(chunk.counts)
        bound, floor, plane = self._crude_bounds(chunk), np.full(P, -np.inf), np.full((P, 3), np.nan)
        if normal:
            d, scale = chunk.w, np.abs(chunk.w).max(axis=1)
        else:
            d, scale = _deviator_scale(chunk.w)
        need = chunk.active & (scale > 0)[:, None]
        if above is not None:
            need &= ~(bound < (above - _SKIP_MARGIN * np.abs(above))[:, None])
        p, i = np.nonzero(need)
        if p.size == 0:
            return bound, floor, plane
        # every problem in units of its own tensors, and of the largest term of the branch: no product overflows
        Sf = chunk.frame_of(p, i)
        unit = np.abs(Sf).max(axis=(1, 2))
        unit = np.where(unit > 0, unit, 1.0)
        Sf, dn = Sf / unit[:, None, None], d[p] / scale[p, None]
        coef = np.stack([form[1] * scale[p], form[2] * unit, form[3] * scale[p] * unit], axis=1)
        size = np.abs(coef).max(axis=1)
        size = np.where((size > 0) & np.isfinite(size), size, 1.0)
        coef = coef / size[:, None]
        off = np.stack([Sf[:, 0, 1], Sf[:, 0, 2], Sf[:, 1, 2]], axis=1)
        # one problem for a branch with consistent signs, three (one pair left out) otherwise. An entry at rounding
        # level (plane stress in that frame) has no sign and would give sqrt(u_a u_b) an infinite slope on the
        # plane it does not act on: it goes to the diagonal, since 2 sqrt(u_a u_b) <= 1
        small = np.abs(off) <= _NO_SIGN
        mixed = np.flatnonzero(np.where(small, 0.0, np.sign(off)).prod(axis=1) < 0)
        b = np.r_[np.setdiff1d(np.arange(p.size), mixed), np.repeat(mixed, 3)]
        c = np.where(small, 0.0, np.abs(off))[b]
        c[len(b) - 3 * mixed.size + np.arange(3 * mixed.size), np.tile(np.arange(3), mixed.size)] = 0.0
        dn = dn[b]
        if normal:  # both sides of the cone
            b, c, dn = np.r_[b, b], np.r_[c, c], np.r_[dn, -dn]
        diag = np.einsum("bkk->bk", Sf)
        sd = (diag + np.where(small, np.abs(off), 0.0).sum(axis=1, keepdims=True))[b]
        up, n = _octant_bound(dn, sd, c, coef[b], form[3] != 0, normal)
        if normal:  # sigma <= its largest principal value and r <= the largest d_k of that side
            top = np.maximum(np.linalg.eigvalsh(Sf)[:, -1], 0.0)
            up = np.minimum(up, coef[b, 2] * top[b] * np.maximum(dn.max(axis=1), 0.0))
        tight = np.full(p.size, -np.inf)
        np.maximum.at(tight, b, up)
        with np.errstate(all="ignore"):
            tight = tight * size
            bound[p, i] = np.minimum(bound[p, i], np.where(np.isfinite(tight), tight, np.inf))
            # the branch itself on the four planes that share the u of each problem
            u = n * n
            q = _dot3(dn, u)
            r = np.abs(q) if normal else np.sqrt(np.maximum(_dot3(dn ** 2, u) - q * q, 0.0))
            nn = np.stack([n[:, 0] * n[:, 1], n[:, 0] * n[:, 2], n[:, 1] * n[:, 2]], axis=1)
            sig = _dot3(diag[b], u)[:, None] + 2 * (off[b] * nn) @ _PAIR_SIGNS.T
            ct, cs, cts = (coef[b, k, None] for k in range(3))
            val = (ct * r[:, None] + cs * sig + cts * r[:, None] * sig) * size[b, None]
        val = np.where(np.isfinite(val), val, -np.inf)
        k = np.argmax(val, axis=1)
        val, own = val[np.arange(len(b)), k], p[b]
        order = np.lexsort((val, own))  # by point, the largest value last
        last = order[np.r_[own[order][1:] != own[order][:-1], True]]
        floor[own[last]] = val[last]
        plane[own[last]] = np.einsum("bij,bj->bi", chunk.R[own[last]], n[last] * _NODE_SIGNS[k[last]])
        return bound, floor, plane

    def _pruned(self, chunk: _Chunk) -> _Chunk:
        """The chunk with the load cases whose branch cannot hold the maximum removed from ``active`` (see
        ``_screen``); every point keeps a branch."""
        return self._screen(chunk, stop=False)[0]

    def _screen(self, chunk: _Chunk, stop: bool = True) -> tuple[_Chunk, np.ndarray, np.ndarray]:
        """The chunk with the load cases whose branch cannot hold the maximum removed from ``active``, the points
        that need no solve (P,) and one plane for each point (P, 3), NaN where there is none.

        A branch goes when its bound is below a value that the objective attains: at nine planes fixed by the range
        tensor (its principal axes and their bisectors) or at the planes of ``_branch_bounds``. The load case with the
        largest bound stays. With ``stop``, a point where no bound exceeds the attained value by more than BOUND_TOL
        is settled: the objective is the largest of the branches, so the plane that attains the value is a critical
        plane to that tolerance. Such a point loses all its branches and its plane becomes a candidate. That happens
        whenever the branch that holds the maximum has consistent signs (see ``_branch_bounds``).
        """
        P = len(chunk.counts)
        if not self.prune_branches or self._branch_form() is None:
            return chunk, np.zeros(P, dtype=bool), np.full((P, 3), np.nan)
        planes = np.einsum("pij,sj->psi", chunk.R, _SEEDS)
        value = self._objective_at(chunk, np.arange(P), planes)
        k = np.argmax(value, axis=1)
        seed = value[np.arange(P), k]
        bound, _, plane = self._branch_bounds(chunk, seed)
        # the value on that plane, from the objective itself: where it cancels to rounding, the scaled arithmetic
        # of the bound can differ from it
        have = np.flatnonzero(np.isfinite(plane).all(axis=1))
        floor = np.full(P, -np.inf)
        floor[have] = self._objective_at(chunk, have, plane[have])
        plane = np.where((seed >= floor)[:, None], planes[np.arange(P), k], plane)
        seed = np.maximum(seed, floor)
        bound = np.where(np.isfinite(bound), bound, np.inf)
        top = np.where(chunk.active, bound, -np.inf).max(axis=1)
        done = np.isfinite(seed) & (top <= seed + BOUND_TOL * np.abs(seed)) if stop and self.stop_at_bound \
            else np.zeros(P, dtype=bool)
        skip = bound < (seed - _SKIP_MARGIN * np.abs(seed))[:, None]
        skip[np.arange(P), np.argmax(np.where(chunk.active, bound, -np.inf), axis=1)] = False
        # among the load cases left, the dominated ones go (copies of one load case have the same bound)
        active = _dominated(chunk.S, chunk.counts, among=chunk.active & ~skip & ~done[:, None])
        return replace(chunk, active=active), done, plane

    def _extra_candidates(self, chunk: _Chunk, points: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Planes appended to every search: the principal directions of the range tensors and of every stress tensor,
        for all points or for ``points`` only.

        Returns the owner points, the normals and, as a column, the load case of each plane (-1 for none): a principal
        direction of a stress tensor is ranked with that load case alone.
        """
        if points is not None:
            owners, normals, cases = self._extra_candidates(chunk.take(points))
            return points[owners], normals, cases
        P, Nmax = chunk.S.shape[:2]
        owners = [np.repeat(np.arange(P), 3), np.repeat(np.arange(P), 3 * Nmax)]
        normals = [np.swapaxes(chunk.R, 1, 2).reshape(-1, 3),
                   np.swapaxes(np.linalg.eigh(chunk.S)[1], 2, 3).reshape(-1, 3)]
        cases = [np.full(3 * P, -1), np.tile(np.repeat(np.arange(Nmax), 3), P)]
        if chunk.M2 is not None:
            owners.append(np.repeat(np.arange(P), 3))
            normals.append(np.swapaxes(np.linalg.eigh(chunk.M2)[1], 1, 2).reshape(-1, 3))
        if self.cone_candidates:
            o2, n2 = _cone_points(chunk)
            owners.append(o2)
            normals.append(n2)
        owners = np.concatenate(owners)
        cases = np.r_[np.concatenate(cases), np.full(len(owners) - 3 * P * (1 + Nmax), -1)]
        return owners, np.vstack(normals), cases[:, None]

    def _certified(self, chunk: _Chunk) -> np.ndarray:
        """(P,) True where sigma_nn,max >= sigma_floor holds on every plane by a sufficient test.

        sigma_nn,max(n) >= n^T S n for any convex combination S of the load cases, so lambda_min(S) >= b certifies the
        bound on every plane; S is taken as the mean load case and as each single load case. Reversed loading passes
        through the mean (zero) although no single load case passes.
        """
        P, Nmax = chunk.S.shape[:2]
        if self.sigma_floor is None:
            return np.ones(P, dtype=bool)
        valid = np.arange(Nmax)[None, :] < chunk.counts[:, None]  # padding repeats a load case: keep it out of the mean
        mean = np.einsum("pk,pkij->pij", valid.astype(float), chunk.S) / chunk.counts[:, None, None]
        single = np.where(valid, np.linalg.eigvalsh(chunk.S)[..., 0], -np.inf).max(axis=1)
        low = np.maximum(np.linalg.eigvalsh(mean)[:, 0], single)
        tol = 1e-12 * np.maximum(np.abs(chunk.S).max(axis=(1, 2, 3)), 1e-300)
        return low >= self.sigma_floor - tol

    def _notes(self, damage: float, sigma_max: float, certified: bool) -> tuple[str, ...]:
        """Notes on one result: ``sigma_max`` is sigma_nn,max on the returned plane, ``certified`` the a priori test."""
        b = self.sigma_floor
        if b is None or certified:  # certified: a value below b on the returned plane is rounding
            return ()
        if sigma_max < b:
            return (f"sigma_nn,max < {b:g} on the critical plane: outside the hypothesis of the method",)
        return (f"sigma_nn,max >= {b:g} is not certified on every plane (neither a single load case nor their mean has "
                f"lambda_min >= {b:g}): a maximizer where it fails can be missed",)

    def _inputs(self, stresses: Any, range_tensor: Any, second_range: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Checked inputs of one point: load cases, range tensor and second range tensor (or None)."""
        if self.second_range_name is not None and second_range is None:
            raise ValueError(f"{self.name} needs {self.second_range_name}")
        S = _as_tensors(np.zeros((1, 3, 3)) if not self.uses_stresses else stresses)
        M = _as_tensor(range_tensor, self.range_name)
        M2 = None if self.second_range_name is None else _as_tensor(second_range, self.second_range_name)
        return S, M, M2

    def _on_planes(self, fn: Any, normals: Any, stresses: Any, range_tensor: Any, second_range: Any) -> np.ndarray:
        """``fn`` (``_evaluate`` or ``_select``) on the given planes of one point."""
        n = _unit(normals)
        S, M, M2 = self._inputs(stresses, range_tensor, second_range)
        return fn(n, np.einsum("kij,pj->pki", S, n), n @ M, None if M2 is None else n @ M2)

    def damage(self, normals: Any, stresses: Any, range_tensor: Any, second_range: Any = None) -> np.ndarray:
        """Damage parameter on given planes, for one material point.

        Parameters
        ----------
        normals : array_like
            Normals of the planes, shape (C, 3) or (3,). They are scaled to unit length.
        stresses : array_like
            Stress tensors of the load cases, shape (N, 3, 3).
        range_tensor : array_like
            Range tensor of the criterion, shape (3, 3).
        second_range : array_like, optional
            Second range tensor, for the criteria that use one.

        Returns
        -------
        numpy.ndarray
            Damage parameter on each plane, shape (C,).
        """
        return self._on_planes(self._evaluate, normals, stresses, range_tensor, second_range)

    def objective(self, normals: Any, stresses: Any, range_tensor: Any, second_range: Any = None) -> np.ndarray:
        """Quantity whose maximum defines the critical plane, on given planes.

        It is the damage parameter, except for `LiuVSE`, where it is the work term of the chosen mode.

        Parameters
        ----------
        normals, stresses, range_tensor, second_range
            As in `damage`.

        Returns
        -------
        numpy.ndarray
            Objective on each plane, shape (C,).
        """
        return self._on_planes(self._select, normals, stresses, range_tensor, second_range)

    def _solve_chunk(self, chunk: _Chunk, return_candidates: bool):
        """Critical plane of every point of a chunk.

        Collects the candidates of all branches (none at the points that ``_screen`` settles), ranks them
        (``_branch_value``), evaluates the objective on the best of each point, refines the best few and returns the fields of `CriticalPlanes` as a tuple: damage, normals,
        load case, number of candidates, notes, candidates, their damage, resultant tail and number of branches
        solved again. With ``return_candidates`` every candidate is refined and kept.
        """
        P = len(chunk.counts)
        pruned, done, plane = self._screen(chunk, stop=not return_candidates)
        own, n, cases = self._extra_candidates(chunk, None if not done.any() else np.flatnonzero(~done))
        own, n, cases = np.r_[own, np.arange(P)], np.vstack([n, plane]), np.r_[cases, np.full((P, 1), -1)]
        good = np.isfinite(n).all(axis=1)
        own, n, cases = own[good], _unit(n[good]), cases[good]
        value = self._branch_value(chunk, own, cases, n)
        # ``whole``: the ranking value is the objective itself, which is then not evaluated again
        every = not self.monotone
        parts = [(own, n, value, (cases[:, 0] < 0) | every)]
        evaluated = np.bincount(own, minlength=P)
        # best ranking value of each point so far, and the largest modulus (the scale of the bands)
        top, size = np.full(P, -np.inf), np.zeros(P)

        def record(p: np.ndarray, v: np.ndarray) -> None:
            np.maximum.at(top, p, v)
            np.maximum.at(size, p, np.where(np.isfinite(v), np.abs(v), 0.0))

        record(own, value)
        tail_pt, resolved_pt = np.zeros(P), np.zeros(P, dtype=int)
        for branch_owner, br in self._branches(pruned):
            # a long history has many branches (N per point, N^2 with two maxima over the load cases): they are
            # solved in batches of bounded memory
            step = max(1, int(BRANCH_BYTES // E.branch_bytes(br)))
            cheb = br.route == "chebyshev"
            for s in range(0, len(br), step):
                sub, sub_owner = br.take(slice(s, s + step)), branch_owner[s:s + step]
                bi, nf, tl, rs, chart = E.branch_candidates(sub, refine=False)
                np.maximum.at(tail_pt, sub_owner, tl)
                np.add.at(resolved_pt, sub_owner, rs.astype(int))
                good = np.isfinite(nf).all(axis=1)
                bi, nf, chart = bi[good], nf[good], chart[good]
                p = sub_owner[bi]
                n = _unit(np.einsum("cij,cj->ci", chunk.R[p], nf))  # back to the input frame
                cases = None if sub.cases is None else sub.cases[bi]
                value = self._branch_value(chunk, p, cases, n)
                record(p, value)
                # Gauss-Newton on the stationarity system. Most candidates are roots of one chart polynomial only, far
                # from any stationary plane and far below the best: those stay as they are. Not so where the roots
                # themselves are poor: a resultant that (nearly) vanishes, as with a range tensor of rank one, leaves
                # no root near the critical plane and one of the far candidates reaches it; a root of a high-degree
                # resultant can start 1e-2 rad off. There every candidate is refined before any is dropped.
                if return_candidates or cheb:
                    near = np.arange(len(bi))
                else:
                    near = np.flatnonzero((value >= top[p] - KEEP_BAND * size[p]) | ~(tl[bi] <= POLISH_TAIL))
                nq = E.polish_normals(sub, bi[near], nf[near], chart[near], E.CHEB_NEWTON_STEPS if cheb else E.NEWTON_STEPS)
                good = np.isfinite(nq).all(axis=1)
                pq = p[near][good]
                nq = _unit(np.einsum("cij,cj->ci", chunk.R[pq], nq[good]))
                vq = self._branch_value(chunk, pq, None if cases is None else cases[near][good], nq)
                record(pq, vq)
                evaluated += np.bincount(p, minlength=P) + np.bincount(pq, minlength=P)
                if not return_candidates:  # the others cannot be the best of their point: no need to store them
                    near = value >= top[p] - KEEP_BAND * size[p]
                    p, n, value = p[near], n[near], value[near]
                whole = every or cases is None
                parts += [(p, n, value, np.full(len(p), whole)), (pq, nq, vq, np.full(len(pq), whole))]
        owners, normals, sel, whole = (np.concatenate([part[k] for part in parts]) for k in range(4))
        if not return_candidates:  # the candidates near the best of their point go on to the objective itself
            near = sel >= top[owners] - KEEP_BAND * size[owners]
            owners, normals, sel, whole = owners[near], normals[near], sel[near], whole[near]
        order = np.argsort(owners, kind="stable")
        owners, normals, sel, whole = owners[order], normals[order], sel[order], whole[order]
        sel[~whole] = self._objective_at(chunk, owners[~whole], normals[~whole])

        starts = np.searchsorted(owners, np.arange(P))
        ends = np.searchsorted(owners, np.arange(P), side="right")
        best = np.lexsort((-sel, owners))  # sorted by point, largest value first
        # refine the best few distinct candidates of each point on the objective itself (only improvements are kept):
        # the same plane often comes from several branches and charts, and refining its copies would leave the
        # runner-up planes unrefined
        scale = np.maximum.reduceat(np.where(np.isfinite(sel), np.abs(sel), 0.0), starts)
        top = _distinct_top(normals, best, starts, ends, sel, scale)
        curv = np.full(len(owners), np.nan)
        normals[top], sel[top], curv[top] = self._refine(chunk, owners[top], normals[top], sel[top])
        best = np.lexsort((-sel, owners))
        first = best[np.searchsorted(owners[best], np.arange(P))]
        # where the best candidate is not a smooth maximum (a kink or a nearly flat direction), search around it
        rough = self._not_smooth(chunk, owners[first], normals[first], sel[first], scale, curv[first])
        again = first[rough | np.isnan(curv[first])]
        rough = first[rough]
        if rough.size:
            normals[rough], sel[rough] = self._search(chunk, owners[rough], normals[rough], sel[rough])
        # a second Newton pass on the winners that the search moved, or that were still moving at the last step
        normals[again], sel[again] = self._refine(chunk, owners[again], normals[again], sel[again])[:2]
        normals[first] = self._polish(chunk, owners[first], normals[first], sel[first])
        n_best = _canonical(normals[first])
        damage = self._on_candidates(self._evaluate, chunk, np.arange(P), normals[first])
        sig_best = np.einsum("pi,pkij,pj->pk", n_best, chunk.S, n_best)
        load_case = np.argmax(sig_best, axis=1)
        notes = tuple(self._notes(float(v), float(s), bool(c))
                      for v, s, c in zip(damage, sig_best.max(axis=1), self._certified(chunk)))
        cands = tuple(normals[s:e] for s, e in zip(starts, ends)) if return_candidates else None
        cvals = None
        if return_candidates:  # the refined candidates moved: evaluate them again
            values = self._on_candidates(self._evaluate, chunk, owners, normals)
            cvals = tuple(values[s:e] for s, e in zip(starts, ends))
        count = ends - starts if return_candidates else evaluated
        return damage, n_best, load_case, count, notes, cands, cvals, tail_pt, resolved_pt

    def _on_candidates(self, fn: Any, chunk: _Chunk, owners: np.ndarray, n: np.ndarray) -> np.ndarray:
        """``fn`` (``_select`` or ``_evaluate``) on the planes n of the points ``owners``: n of shape (C, 3), one plane
        for each owner, or (C, U, 3), U planes for each (a stencil around a candidate: its load cases are gathered
        once).

        The load cases of the planes are gathered in blocks of bounded memory: with N load cases and N branches a point
        has about 1e3 N candidates, each evaluated against N stress tensors.
        """
        if n.ndim == 2:
            return self._on_candidates(fn, chunk, owners, n[:, None, :])[:, 0]
        C, U = n.shape[:2]
        block = max(1, int(EVAL_BYTES // (96 * chunk.S.shape[1] * U)))
        out = np.empty((C, U))
        for s in range(0, C, block):
            o, m = owners[s:s + block], n[s:s + block]
            flat = m.reshape(-1, 3)
            Sn = np.einsum("ckij,cuj->cuki", chunk.S[o], m).reshape(len(flat), -1, 3)
            Mn = np.einsum("cij,cuj->cui", chunk.M[o], m).reshape(-1, 3)
            M2n = None if chunk.M2 is None else np.einsum("cij,cuj->cui", chunk.M2[o], m).reshape(-1, 3)
            out[s:s + block] = fn(flat, Sn, Mn, M2n).reshape(len(o), U)
        return out

    def _branch_value(self, chunk: _Chunk, owners: np.ndarray, cases: np.ndarray | None, n: np.ndarray) -> np.ndarray:
        """Value that ranks the planes n of the points ``owners``: the objective with its maxima over the load cases
        taken over ``cases`` (C, k) alone; the objective itself where ``cases`` is negative or missing, and for a
        criterion that is not ``monotone``.

        For a monotone criterion the value lies between the branch of those load cases and the objective. On the
        critical plane, a stationary plane of its active branch, all three agree; on every other plane the value is
        at most the objective, hence at most the maximum. The planes that rank first therefore hold the critical
        plane, at the cost of k load cases for each plane instead of all of them.
        """
        if cases is None or not self.monotone:
            return self._objective_at(chunk, owners, n)
        out = np.empty(len(n))
        full = cases[:, 0] < 0
        if full.any():
            out[full] = self._objective_at(chunk, owners[full], n[full])
        o, m, c = owners[~full], n[~full], cases[~full]
        Sn = np.einsum("ckij,cj->cki", chunk.S[o[:, None], c], m)
        Mn = np.einsum("cij,cj->ci", chunk.M[o], m)
        M2n = None if chunk.M2 is None else np.einsum("cij,cj->ci", chunk.M2[o], m)
        with np.errstate(all="ignore"):
            part = self._select(m, Sn, Mn, M2n)
        out[~full] = np.where(np.isfinite(part), part, -np.inf)
        return out

    def _objective_at(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Objective on the planes n of the points ``owners``, with -inf in place of non-finite values."""
        out = self._on_candidates(self._select, chunk, owners, n)
        return np.where(np.isfinite(out), out, -np.inf)

    def _refine(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray, value: np.ndarray,
                steps: int = 8, h: float = 1e-5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Projected Newton ascent of the objective on the sphere from each candidate, with a finite-difference gradient
        and Hessian in the tangent plane; a step is kept only if it increases the objective. A step below 1e-8 rad
        is not tried: it changes the objective by less than rounding.

        A numerical safeguard: in exact arithmetic the candidates already contain a maximizer, but a root of a
        high-degree resultant in a cluster of close roots can be a few milliradians off.

        Returns the planes, their values and the largest eigenvalue of the Hessian on each final plane (NaN for a
        candidate that was still moving at the last step).
        """
        n, value = n.copy(), value.copy()
        curv = np.full(len(n), np.nan)
        if len(n) == 0:
            return n, value, curv
        axis = np.eye(3)[np.argmin(np.abs(n), axis=1)]
        live = np.arange(len(n))  # a candidate that no step improves would repeat the same step: it is finished
        off = _FD_STENCIL
        for _ in range(steps):
            if live.size == 0:
                break
            m, v, o = n[live], value[live], owners[live]
            e1 = np.cross(m, axis[live])
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(m, e1)
            f = self._objective_at(chunk, o, _stencil(m, e1, e2, off, h)).T
            with np.errstate(all="ignore"):
                g = np.c_[(f[0] - f[1]) / (2 * h), (f[2] - f[3]) / (2 * h)]
                H11 = (f[0] - 2 * v + f[1]) / h**2
                H22 = (f[2] - 2 * v + f[3]) / h**2
                H12 = (f[4] - f[5] - f[6] + f[7]) / (4 * h**2)
                det = H11 * H22 - H12 * H12
                newton = (H11 < 0) & (det > 0)
                s = np.where(newton[:, None], -np.c_[H22 * g[:, 0] - H12 * g[:, 1], H11 * g[:, 1] - H12 * g[:, 0]]
                             / det[:, None], g)
                s = np.where(np.isfinite(s), s, 0.0)
                norm = np.linalg.norm(s, axis=1, keepdims=True)
                s = np.where(norm > 1e-2, s * (1e-2 / np.maximum(norm, 1e-300)), s)
                bend = (H11 + H22) / 2 + np.sqrt(((H11 - H22) / 2) ** 2 + H12 * H12)
            improved = np.zeros(len(m), dtype=bool)
            still = norm[:, 0] < 1e-8
            for _half in range(4):
                todo = np.flatnonzero(~improved & ~still)
                if todo.size == 0:
                    break
                trial = _unit(m[todo] + s[todo, :1] * e1[todo] + s[todo, 1:] * e2[todo])
                ft = self._objective_at(chunk, o[todo], trial)
                ok = ft > v[todo]
                m[todo[ok]], v[todo[ok]] = trial[ok], ft[ok]
                improved[todo[ok]] = True
                s = s / 2
            n[live], value[live] = m, v
            curv[live[~improved]] = bend[~improved]  # the Hessian of the plane where the candidate stays
            live = live[improved]
        return n, value, curv

    def _polish(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray, value: np.ndarray) -> np.ndarray:
        """Final correction of the winning planes. The refinement above works on values and resolves a smooth maximum to
        about sqrt(eps); that suffices when the damage is the objective (its error is then of second order). A criterion
        whose damage differs from the objective (Liu) overrides this with a Newton step on the analytic gradient."""
        return n

    def _not_smooth(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray, value: np.ndarray, scale: np.ndarray,
                    curv: np.ndarray | None = None, h: float = 1e-5) -> np.ndarray:
        """True where the plane n is not a smooth maximum of the objective: the finite-difference Hessian in the
        tangent plane has an eigenvalue above -CURV_TOL times ``scale``, the largest modulus of the objective among
        the candidates of the point. That happens at a kink (an eigenvector of a tensor under a square root, a tie
        between load cases) and along a nearly flat direction (nearly degenerate data); the threshold lies above the
        rounding of the differences, about 1e-5 of the scale. ``curv`` holds the largest eigenvalue where
        ``_refine`` left it (NaN elsewhere: computed here).
        """
        top = np.full(len(n), np.nan) if curv is None else curv.copy()
        new = np.flatnonzero(np.isnan(top))
        if new.size:
            m = n[new]
            e1 = np.cross(m, np.eye(3)[np.argmin(np.abs(m), axis=1)])
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(m, e1)
            f = self._objective_at(chunk, owners[new], _stencil(m, e1, e2, _FD_STENCIL, h)).T
            with np.errstate(all="ignore"):
                H11 = (f[0] - 2 * value[new] + f[1]) / h**2
                H22 = (f[2] - 2 * value[new] + f[3]) / h**2
                H12 = (f[4] - f[5] - f[6] + f[7]) / (4 * h**2)
                top[new] = (H11 + H22) / 2 + np.sqrt(((H11 - H22) / 2) ** 2 + H12 * H12)
        return (scale > 0) & ~(top < -CURV_TOL * scale)

    def _search(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray, value: np.ndarray,
                radius: float = 2e-2, rounds: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """Derivative-free ascent of the objective from each plane: the best of a 5 x 5 stencil of the tangent plane
        replaces the centre if it is larger; the stencil halves unless the best point lies on its edge.

        The Newton ascent of ``_refine`` cannot leave a kink. With a weak square-root term the maximizer sits a few
        milliradians from an eigenvector of a tensor under the root, where that term has a conical point and the
        resultant a multiple root; the roots of that cluster are not resolved, and the eigenvector itself, a local
        minimum of the cone, is the best candidate.
        """
        n, value = n.copy(), value.copy()
        u = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        U, V = (x.ravel() for x in np.meshgrid(u, u, indexing="ij"))
        keep = (U != 0) | (V != 0)
        U, V = U[keep], V[keep]
        edge = (np.abs(U) == 1) | (np.abs(V) == 1)
        rad = np.full(len(n), radius)
        rows = np.arange(len(n))
        for _ in range(rounds):
            e1 = np.cross(n, np.eye(3)[np.argmin(np.abs(n), axis=1)])
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(n, e1)
            pts = n[:, None, :] + rad[:, None, None] * (U[None, :, None] * e1[:, None, :] + V[None, :, None] * e2[:, None, :])
            pts /= np.linalg.norm(pts, axis=2, keepdims=True)
            f = self._objective_at(chunk, owners, pts)
            k = np.argmax(f, axis=1)
            better = f[rows, k] > value
            n[better], value[better] = pts[rows, k][better], f[rows, k][better]
            rad = np.where(better & edge[k], rad, rad / 2)
        return n, value

    def critical_planes(self, stresses: Any, range_tensors: Any, second_ranges: Any = None, workers: int = 1,
                        return_candidates: bool = False, chunk_size: int | None = None) -> CriticalPlanes:
        """Critical plane of every point of a set, each with its own load cases and range tensor(s).

        Parameters
        ----------
        stresses : array_like or sequence of array_like
            Load cases of each point: an array (P, N, 3, 3), or a sequence of P arrays (N_p, 3, 3) when the number of
            load cases differs between points. Ignored by the criteria built on ranges only.
        range_tensors : array_like
            Range tensor of each point, shape (P, 3, 3).
        second_ranges : array_like, optional
            Second range tensor of each point, shape (P, 3, 3), for the criteria that use one.
        workers : int, default 1
            Number of processes. With more than one, the calling script needs the ``if __name__ == "__main__":`` guard
            on Windows and macOS.
        return_candidates : bool, default False
            Keep every candidate plane and its damage in the result.
        chunk_size : int, optional
            Number of points solved together in one vectorized call (default: 64, or 4 for the high-degree criteria).

        Returns
        -------
        CriticalPlanes
            Arrays indexed by point.

        Raises
        ------
        ValueError
            If the shapes do not match, or if a tensor is not symmetric or not finite.
        """
        chunk_size = chunk_size or self.chunk_size
        ranges = np.asarray(range_tensors, dtype=float)
        if ranges.ndim != 3 or ranges.shape[1:] != (3, 3):
            raise ValueError("range_tensors must have shape (P, 3, 3)")
        P = len(ranges)
        second = None
        if self.second_range_name is not None:
            if second_ranges is None:
                raise ValueError(f"{self.name} needs {self.second_range_name} for every point")
            second = np.asarray(second_ranges, dtype=float)
            if second.shape != ranges.shape:
                raise ValueError("second_ranges must have the shape of range_tensors")
        if not self.uses_stresses:
            stresses = [np.zeros((1, 3, 3))] * P
        if len(stresses) != P:
            raise ValueError(f"{len(stresses)} sets of load cases for {P} range tensors")
        if any(np.ndim(stresses[p]) != 3 for p in range(P)):
            # one point's load cases (N, 3, 3) next to N range tensors would otherwise pass as N points of one case each
            raise ValueError("for a set of points, give the load cases of each point as an array (N_p, 3, 3), e.g. "
                             "stresses of shape (P, N, 3, 3) (N = 1 included); for one point, pass a 3x3 range tensor")
        bounds = [(s, min(s + chunk_size, P)) for s in range(0, P, chunk_size)]
        whole = isinstance(stresses, np.ndarray) and stresses.ndim == 4  # the same load cases count at every point
        jobs = [(self, stresses[s:e] if whole else [stresses[p] for p in range(s, e)], ranges[s:e],
                 None if second is None else second[s:e], return_candidates) for s, e in bounds]
        if workers > 1 and len(jobs) > 1:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(_solve_job, jobs))
        else:
            parts = [_solve_job(job) for job in jobs]
        cat = lambda k: np.concatenate([part[k] for part in parts])
        tup = lambda k: None if parts[0][k] is None else tuple(x for part in parts for x in part[k])
        return CriticalPlanes(self.name, cat(0), cat(1).reshape(-1, 3), cat(2).astype(int), cat(3).astype(int),
                              tuple(x for part in parts for x in part[4]), tup(5), tup(6), cat(7), cat(8).astype(int))

    def critical_plane(self, stresses: Any, range_tensor: Any, second_range: Any = None,
                       return_candidates: bool = False, workers: int = 1, chunk_size: int | None = None) -> CriticalPlane:
        """Critical plane of one material point.

        Parameters
        ----------
        stresses : array_like
            Stress tensors of the load cases, shape (N, 3, 3). Ignored by the criteria built on ranges only.
        range_tensor : array_like
            Range tensor of the criterion, shape (3, 3).
        second_range : array_like, optional
            Second range tensor, for the criteria that use one.
        return_candidates : bool, default False
            Keep every candidate plane and its damage in the result.
        workers, chunk_size : int, optional
            Accepted for symmetry with `critical_planes`; no effect on a single point.

        Returns
        -------
        CriticalPlane
            The critical plane, with the damage parameter there.

        Raises
        ------
        ValueError
            If a tensor is missing, has the wrong shape, is not symmetric or is not finite.
        """
        S, M, M2 = self._inputs(stresses, range_tensor, second_range)
        return self.critical_planes([S], M[None], None if M2 is None else M2[None],
                                    return_candidates=return_candidates)[0]
