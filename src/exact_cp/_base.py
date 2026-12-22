"""Base class, tensor helpers, and chunk preparation for critical-plane searches."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence
import numpy as np

from . import _engine as E
from ._models import _dominated
from .results import CriticalPlane, CriticalPlanes

__all__ = [
    "BRANCH_BYTES",
    "CHUNK",
    "CURV_TOL",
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
REFINE_TOP = 4  # best candidates of each point refined on the objective
CURV_TOL = 1e-3  # a best candidate with less curvature than this (relative) is searched around without derivatives
BRANCH_BYTES = 256e6  # memory of the Sylvester matrices of the branches solved in one vectorized call
EVAL_BYTES = 128e6  # memory of the candidates evaluated against the load cases in one vectorized call

# Seed planes in the principal frame of the range tensor: the three axes and the six bisectors of pairs of axes.
_s = np.sqrt(0.5)
_SEEDS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [_s, _s, 0], [_s, -_s, 0], [_s, 0, _s], [_s, 0, -_s],
                   [0, _s, _s], [0, _s, -_s]], dtype=float)
_SKIP_MARGIN = 1e-12  # a branch is skipped only when its bound is below the seed value by this relative margin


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


def _unit(normals: Any) -> np.ndarray:
    """Rows of ``normals`` scaled to unit length, always as an array (C, 3)."""
    n = np.atleast_2d(np.asarray(normals, dtype=float))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _tangential(n: np.ndarray, Mn: np.ndarray) -> np.ndarray:
    """Tangential part of M n (given as Mn, shape (..., 3)); its length is accurate even where it vanishes."""
    return Mn - np.sum(Mn * n[..., :], axis=-1, keepdims=True) * n


def _shear(n: np.ndarray, Mn: np.ndarray) -> np.ndarray:
    """Length of the tangential part of M n: the shear component on the planes n."""
    t = _tangential(n, Mn)
    return np.sqrt(np.sum(t * t, axis=-1))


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

    @property
    def S_frame(self) -> np.ndarray:
        """The load cases in the principal frame of the range tensor, shape (P, Nmax, 3, 3)."""
        return self.frame(self.S)


def _prepare(stress_sets: Sequence[Any], ranges: Sequence[Any] | np.ndarray, ranges2: Sequence[Any] | np.ndarray | None = None) -> _Chunk:
    """Check the inputs of a batch of points, pad the load cases to one length and find the principal frames."""
    sets = [_as_tensors(s) for s in stress_sets]
    counts = np.array([len(s) for s in sets])
    S = np.empty((len(sets), int(counts.max()), 3, 3))
    for p, s in enumerate(sets):
        S[p, :len(s)] = s
        S[p, len(s):] = s[0]  # padding repeats a load case: the maxima over load cases do not change
    M = np.array([_as_tensor(m, "range tensor") for m in ranges]).reshape(-1, 3, 3)
    M2 = None if ranges2 is None else np.array([_as_tensor(m, "second range tensor") for m in ranges2]).reshape(-1, 3, 3)
    w, R = np.linalg.eigh(M)
    w, R = w[:, ::-1], R[:, :, ::-1]  # descending principal values, eigenvectors in the columns
    return _Chunk(S, counts, M, w, R, M2, _dominated(S, counts))


def _pairs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(point, load case) index pairs where ``mask`` holds."""
    return np.nonzero(mask)


def _solve_job(job: tuple[Criterion, list[np.ndarray], np.ndarray, np.ndarray | None, bool]):
    """Solve one chunk; a module-level function, so that worker processes can receive it."""
    criterion, stress_sets, ranges, ranges2, return_candidates = job
    return criterion._solve_chunk(_prepare(stress_sets, ranges, ranges2), return_candidates)


def _distinct_top(normals: np.ndarray, best: np.ndarray, starts: np.ndarray, ends: np.ndarray,
                  scan: int = 64, same: float = 1e-10) -> np.ndarray:
    """Indices of the REFINE_TOP best distinct planes of each point. ``best`` lists the candidates by point, largest
    objective first; two candidates are the same plane when |n1 . n2| > 1 - ``same``. Only the first ``scan``
    candidates of a point are examined."""
    out = []
    for s, e in zip(starts, ends):
        kept: list[int] = []
        for i in best[s:min(e, s + scan)]:
            if all(abs(float(normals[i] @ normals[j])) < 1 - same for j in kept):
                kept.append(int(i))
                if len(kept) == REFINE_TOP:
                    break
        out.extend(kept)
    return np.array(out, dtype=int)


def _sigma_max(n: np.ndarray, Sn: np.ndarray) -> np.ndarray:
    """Maximum normal stress over the load cases, from the traction vectors Sn of every load case."""
    return np.sum(Sn * n[..., None, :], axis=-1).max(axis=-1)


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

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage from S_i n of every load case (C, N, 3), M n (C, 3) and M2 n (C, 3) or None."""
        raise NotImplementedError

    def _select(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Quantity whose maximum defines the critical plane; the damage parameter itself unless redefined (Liu)."""
        return self._evaluate(n, Sn, Mn, M2n)

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """[(owner point (B,), Branches), ...] for the branches of the chunk."""
        raise NotImplementedError

    def _branch_bounds(self, chunk: _Chunk) -> np.ndarray | None:
        """(P, N) upper bound of the maximum over all planes of the branch function of each load case, or None.

        A branch whose bound lies below the objective at some plane cannot hold the maximum, so its stationary planes
        are not needed. The maximum value is unchanged; only criteria that define a bound implement this.
        """
        return None

    def _pruned(self, chunk: _Chunk) -> _Chunk:
        """The chunk with the load cases whose branch cannot beat a seed plane removed from ``active``.

        The seed value is the objective at nine planes fixed by the range tensor (its principal axes and their
        bisectors). The load case with the largest bound always stays, so every point keeps a branch.
        """
        bound = self._branch_bounds(chunk) if self.prune_branches else None
        if bound is None:
            return chunk
        P = len(chunk.counts)
        owners = np.repeat(np.arange(P), len(_SEEDS))
        planes = np.einsum("pij,sj->psi", chunk.R, _SEEDS).reshape(-1, 3)
        seed = self._objective_at(chunk, owners, planes).reshape(P, -1).max(axis=1)
        bound = np.where(np.isfinite(bound), bound, np.inf)
        skip = bound < (seed - _SKIP_MARGIN * np.abs(seed))[:, None]
        skip[np.arange(P), np.argmax(bound, axis=1)] = False
        return replace(chunk, active=chunk.active & ~skip)

    def _extra_candidates(self, chunk: _Chunk) -> tuple[np.ndarray, np.ndarray]:
        """Planes appended to every search: the principal directions of the range tensors and of every stress tensor."""
        P, Nmax = chunk.S.shape[:2]
        owners = [np.repeat(np.arange(P), 3), np.repeat(np.arange(P), 3 * Nmax)]
        normals = [np.swapaxes(chunk.R, 1, 2).reshape(-1, 3),
                   np.swapaxes(np.linalg.eigh(chunk.S)[1], 2, 3).reshape(-1, 3)]
        if chunk.M2 is not None:
            owners.append(np.repeat(np.arange(P), 3))
            normals.append(np.swapaxes(np.linalg.eigh(chunk.M2)[1], 1, 2).reshape(-1, 3))
        if self.cone_candidates:
            o2, n2 = _cone_points(chunk)
            owners.append(o2)
            normals.append(n2)
        return np.concatenate(owners), np.vstack(normals)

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

        Collects the candidates of all branches, evaluates the objective on them, refines the best few of each point and
        returns the fields of `CriticalPlanes` as a tuple: damage, normals, load case, number of candidates, notes,
        candidates, their damage, resultant tail and number of branches solved again.
        """
        extra_owners, extra_normals = self._extra_candidates(chunk)
        owner_parts, normal_parts = [extra_owners], [extra_normals]
        P = len(chunk.counts)
        tail_pt, resolved_pt = np.zeros(P), np.zeros(P, dtype=int)
        for branch_owner, br in self._branches(self._pruned(chunk)):
            # a long history has many branches (N per point, N^2 with two maxima over the load cases): they are
            # solved in batches of bounded memory
            step = max(1, int(BRANCH_BYTES // E.branch_bytes(br)))
            for s in range(0, len(br), step):
                bi, nf, tl, rs = E.branch_candidates(br.take(slice(s, s + step)))
                np.maximum.at(tail_pt, branch_owner[s:s + step], tl)
                np.add.at(resolved_pt, branch_owner[s:s + step], rs.astype(int))
                p = branch_owner[s:s + step][bi]
                owner_parts.append(p)
                normal_parts.append(np.einsum("cij,cj->ci", chunk.R[p], nf))  # back to the input frame
        owners, normals = np.concatenate(owner_parts), np.vstack(normal_parts)
        good = np.isfinite(normals).all(axis=1)
        owners, normals = owners[good], _unit(normals[good])

        order = np.argsort(owners, kind="stable")
        owners, normals = owners[order], normals[order]
        sel = self._objective_at(chunk, owners, normals)

        starts = np.searchsorted(owners, np.arange(P))
        ends = np.searchsorted(owners, np.arange(P), side="right")
        best = np.lexsort((-sel, owners))  # sorted by point, largest value first
        # refine the best few distinct candidates of each point on the objective itself (only improvements are kept):
        # the same plane often comes from several branches and charts, and refining its copies would leave the
        # runner-up planes unrefined
        top = _distinct_top(normals, best, starts, ends)
        n_ref, s_ref = self._refine(chunk, owners[top], normals[top], sel[top])
        normals[top], sel[top] = n_ref, s_ref
        best = np.lexsort((-sel, owners))
        first = best[np.searchsorted(owners[best], np.arange(P))]
        # where the best candidate is not a smooth maximum (a kink or a nearly flat direction), search around it
        scale = np.maximum.reduceat(np.where(np.isfinite(sel), np.abs(sel), 0.0), starts)
        rough = first[self._not_smooth(chunk, owners[first], normals[first], sel[first], scale)]
        if rough.size:
            normals[rough], sel[rough] = self._search(chunk, owners[rough], normals[rough], sel[rough])
        # a second Newton pass on the winner alone: the first pass stops for all candidates once none improves
        normals[first], sel[first] = self._refine(chunk, owners[first], normals[first], sel[first])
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
        return damage, n_best, load_case, ends - starts, notes, cands, cvals, tail_pt, resolved_pt

    def _on_candidates(self, fn: Any, chunk: _Chunk, owners: np.ndarray, n: np.ndarray) -> np.ndarray:
        """``fn`` (``_select`` or ``_evaluate``) on the planes n of the points ``owners``.

        The load cases of the planes are gathered in blocks of bounded memory: with N load cases and N branches a point
        has about 1e3 N candidates, each evaluated against N stress tensors.
        """
        block = max(1, int(EVAL_BYTES // (96 * chunk.S.shape[1])))
        out = np.empty(len(n))
        for s in range(0, len(n), block):
            o, m = owners[s:s + block], n[s:s + block]
            Sn = np.einsum("ckij,cj->cki", chunk.S[o], m)
            Mn = np.einsum("cij,cj->ci", chunk.M[o], m)
            M2n = None if chunk.M2 is None else np.einsum("cij,cj->ci", chunk.M2[o], m)
            out[s:s + block] = fn(m, Sn, Mn, M2n)
        return out

    def _objective_at(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Objective on the planes n of the points ``owners``, with -inf in place of non-finite values."""
        out = self._on_candidates(self._select, chunk, owners, n)
        return np.where(np.isfinite(out), out, -np.inf)

    def _refine(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray, value: np.ndarray,
                steps: int = 8, h: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        """Projected Newton ascent of the objective on the sphere from each candidate, with a finite-difference gradient
        and Hessian in the tangent plane; a step is kept only if it increases the objective.

        A numerical safeguard: in exact arithmetic the candidates already contain a maximizer, but a root of a
        high-degree resultant in a cluster of close roots can be a few milliradians off.
        """
        n, value = n.copy(), value.copy()
        if len(n) == 0:
            return n, value
        a = np.eye(3)[np.argmin(np.abs(n), axis=1)]
        for _ in range(steps):
            e1 = np.cross(n, a)
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(n, e1)
            off = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
            f = [self._objective_at(chunk, owners, _unit(n + h * (u * e1 + v * e2))) for u, v in off]
            with np.errstate(all="ignore"):
                g = np.c_[(f[0] - f[1]) / (2 * h), (f[2] - f[3]) / (2 * h)]
                H11 = (f[0] - 2 * value + f[1]) / h**2
                H22 = (f[2] - 2 * value + f[3]) / h**2
                H12 = (f[4] - f[5] - f[6] + f[7]) / (4 * h**2)
                det = H11 * H22 - H12 * H12
                newton = (H11 < 0) & (det > 0)
                s = np.where(newton[:, None], -np.c_[H22 * g[:, 0] - H12 * g[:, 1], H11 * g[:, 1] - H12 * g[:, 0]]
                             / det[:, None], g)
                s = np.where(np.isfinite(s), s, 0.0)
                norm = np.linalg.norm(s, axis=1, keepdims=True)
                s = np.where(norm > 1e-2, s * (1e-2 / np.maximum(norm, 1e-300)), s)
            improved = np.zeros(len(n), dtype=bool)
            for _half in range(4):
                trial = _unit(n + s[:, :1] * e1 + s[:, 1:] * e2)
                ft = self._objective_at(chunk, owners, trial)
                ok = (ft > value) & ~improved
                n[ok], value[ok] = trial[ok], ft[ok]
                improved |= ok
                s = s / 2
            if not improved.any():
                break
        return n, value

    def _polish(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray, value: np.ndarray) -> np.ndarray:
        """Final correction of the winning planes. The refinement above works on values and resolves a smooth maximum to
        about sqrt(eps); that suffices when the damage is the objective (its error is then of second order). A criterion
        whose damage differs from the objective (Liu) overrides this with a Newton step on the analytic gradient."""
        return n

    def _not_smooth(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray, value: np.ndarray, scale: np.ndarray,
                    h: float = 1e-5) -> np.ndarray:
        """True where the plane n is not a smooth maximum of the objective: the finite-difference Hessian in the
        tangent plane has an eigenvalue above -CURV_TOL times ``scale``, the largest modulus of the objective among
        the candidates of the point. That happens at a kink (an eigenvector of a tensor under a square root, a tie
        between load cases) and along a nearly flat direction (nearly degenerate data); the threshold lies above the
        rounding of the differences, about 1e-5 of the scale.
        """
        a = np.eye(3)[np.argmin(np.abs(n), axis=1)]
        e1 = np.cross(n, a)
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(n, e1)
        off = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        f = [self._objective_at(chunk, owners, _unit(n + h * (u * e1 + v * e2))) for u, v in off]
        with np.errstate(all="ignore"):
            H11 = (f[0] - 2 * value + f[1]) / h**2
            H22 = (f[2] - 2 * value + f[3]) / h**2
            H12 = (f[4] - f[5] - f[6] + f[7]) / (4 * h**2)
            top = (H11 + H22) / 2 + np.sqrt(((H11 - H22) / 2) ** 2 + H12 * H12)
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
            f = self._objective_at(chunk, np.repeat(owners, U.size), pts.reshape(-1, 3)).reshape(len(n), U.size)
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
        jobs = [(self, [stresses[p] for p in range(s, e)], ranges[s:e], None if second is None else second[s:e],
                 return_candidates) for s, e in bounds]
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
