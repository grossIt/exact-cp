"""Independent oracle for the maximum of a criterion's objective over all planes.

Dense quasi-uniform hemisphere grid plus structured directions, then a derivative-free pattern-search zoom from the
best distinct grid maxima (works on kinks, where Newton or Nelder-Mead stall). One-sided use only: any plane with an
objective above the package's result proves a miss, whatever the oracle's own accuracy.

The objective is re-implemented here from Table 1 of the paper, independently of the package's `_evaluate`.
"""
from __future__ import annotations

import itertools
import numpy as np


# ------------------------------------------------------------------ independent damage parameters (Table 1)
def _nn(n, T):  # n^T T n for planes (P,3), tensor (3,3) -> (P,)
    return np.einsum("pi,ij,pj->p", n, T, n)


def _shear_vec(n, T):  # tangential part of T n
    Tn = n @ T
    return Tn - np.sum(Tn * n, axis=1, keepdims=True) * n


def _shear(n, T):
    return np.linalg.norm(_shear_vec(n, T), axis=1)


def _smax(n, S):
    return np.max(np.stack([_nn(n, s) for s in S], axis=0), axis=0)


def objective(kind: str, par: dict, n, S, M, M2):
    """Objective (the quantity maximized) of each criterion; M is the primary range, M2 the second one."""
    n = np.atleast_2d(n)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    if kind == "FS":
        return _shear(n, M) * (1 + par["k"] / par["sy"] * _smax(n, S))
    if kind == "SWT":
        return _smax(n, S) * np.abs(_nn(n, M)) / 2
    if kind == "Findley":
        return _shear(n, M) / 2 + par["k"] * _smax(n, S)
    if kind == "CS":
        return np.sqrt((_smax(n, S) / par["f"]) ** 2 + (_shear(n, M) / (2 * par["t"])) ** 2)
    if kind == "LiuI":
        return _nn(n, M) * _nn(n, M2)
    if kind == "LiuII":
        return np.sum(_shear_vec(n, M) * _shear_vec(n, M2), axis=1)
    if kind == "MKBM":
        return _shear(n, M) + (1 + _smax(n, S) / par["sy"]) * np.abs(_nn(n, M)) / 2
    if kind == "MSWT":
        a = par["a"]
        return 2 * a * np.maximum(_smax(n, S), 0.0) * np.abs(_nn(n, M)) + (1 - a) * _shear(n, M) * _shear(n, M2)
    if kind == "GSE":
        tau = np.max(np.stack([_shear(n, s) for s in S], axis=0), axis=0)
        return tau * _shear(n, M) + par["k"] * _smax(n, S) * np.abs(_nn(n, M)) / 2
    raise KeyError(kind)


def _norm(T):
    T = np.asarray(T, dtype=float).reshape(-1, 3, 3)
    return float(np.abs(np.linalg.eigvalsh(T)).max())


def natural_scale(kind: str, par: dict, n, S, M, M2):
    """Size of the terms of the objective built from the norms of the input tensors: the scale against which the
    rounding of an evaluation is measured. The objective itself can cancel to zero (spherical range tensor, FS with
    1 + kappa sigma = 0, compressive SWT), and then its computed values are rounding of this size times 1e-16."""
    s, m = _norm(S), _norm(M)
    m2 = _norm(M2) if M2 is not None else 0.0
    if kind == "FS":
        return m * (1 + par["k"] / par["sy"] * s)
    if kind == "SWT":
        return s * m / 2
    if kind == "Findley":
        return m / 2 + par["k"] * s
    if kind == "CS":
        return float(np.hypot(s / par["f"], m / (2 * par["t"])))
    if kind in ("LiuI", "LiuII"):
        return m * m2
    if kind == "MKBM":
        return m * (1.5 + s / par["sy"])
    if kind == "MSWT":
        return 2 * par["a"] * s * m + (1 - par["a"]) * m * m2
    if kind == "GSE":
        return s * m * (1 + par["k"] / 2)
    raise KeyError(kind)


# ------------------------------------------------------------------ grid
def fibonacci_hemisphere(npts: int) -> np.ndarray:
    i = np.arange(npts) + 0.5
    z = i / npts
    phi = np.pi * (1 + 5 ** 0.5) * i
    s = np.sqrt(1 - z * z)
    return np.c_[s * np.cos(phi), s * np.sin(phi), z]


def structured_dirs() -> np.ndarray:
    out = []
    for v in itertools.product((-1, 0, 1), repeat=3):
        if any(v):
            out.append(v)
    for v in itertools.product((-2, -1, 0, 1, 2), repeat=3):
        if any(v):
            out.append(v)
    out = np.array(out, dtype=float)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


GRID = np.vstack([fibonacci_hemisphere(40000), structured_dirs()])


def _tangent_basis(n):
    a = np.eye(3)[np.argmin(np.abs(n), axis=1)]
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(n, e1)


def maximum(f, extra_dirs=None, starts: int = 24, rounds: int = 60, grid=GRID):
    """(value, normal, |f| scale) of the largest f found; f maps (P,3) unit normals to (P,) values."""
    g = grid if extra_dirs is None or len(extra_dirs) == 0 else np.vstack([grid, extra_dirs / np.linalg.norm(extra_dirs, axis=1, keepdims=True)])
    vals = f(g)
    vals = np.where(np.isfinite(vals), vals, -np.inf)
    scale = float(np.abs(vals[np.isfinite(vals)]).max()) if np.isfinite(vals).any() else 0.0
    order = np.argsort(vals)[::-1]
    chosen = []
    for i in order[:4000]:  # greedy non-maximum suppression at about 3 degrees
        if all(abs(g[i] @ g[j]) < 0.9986 for j in chosen):
            chosen.append(i)
            if len(chosen) == starts:
                break
    n = g[chosen].copy()
    v = vals[chosen].copy()
    rad = np.full(len(n), 0.02)
    m = 3
    u = np.arange(-m, m + 1) / m
    U, V = [a.ravel() for a in np.meshgrid(u, u, indexing="ij")]
    for _ in range(rounds):
        e1, e2 = _tangent_basis(n)
        pts = n[:, None, :] + rad[:, None, None] * (U[None, :, None] * e1[:, None, :] + V[None, :, None] * e2[:, None, :])
        pts /= np.linalg.norm(pts, axis=2, keepdims=True)
        fv = f(pts.reshape(-1, 3)).reshape(len(n), -1)
        fv = np.where(np.isfinite(fv), fv, -np.inf)
        k = np.argmax(fv, axis=1)
        best = fv[np.arange(len(n)), k]
        better = best > v
        n[better] = pts[np.arange(len(n)), k][better]
        v[better] = best[better]
        on_edge = (np.abs(U[k]) == 1) | (np.abs(V[k]) == 1)
        rad = np.where(better & on_edge, rad, rad * 0.5)
    b = int(np.argmax(v))
    return float(v[b]), n[b], scale
