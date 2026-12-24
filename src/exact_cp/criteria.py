"""Critical-plane criteria: damage parameter on given planes, and the exact search for its maximum.

Each criterion is a small object holding its material constants. ``damage`` evaluates the damage parameter on any set of
planes; ``critical_plane`` returns the plane where it is largest, found by the exact procedure of the paper (all
stationary planes of every load-case branch, the planes where a shear range vanishes, and the stationary planes of the
coordinate circles of the principal frame), never by a grid. ``critical_planes`` does the same for a set of material
points, solving the branches of many points together in vectorized calls.

Inputs:

* ``stresses``: the stress tensors of the load cases, an array of shape (N, 3, 3) (or a sequence of 3x3 arrays). The
  maximum normal stress over the history is taken over these load cases, which is exact when the stress moves along
  straight segments between them.
* range tensors, prescribed by the user with any rule that does not depend on the plane (two reversal points, a
  maximum-diameter search, ...): ``range_name`` and, for the modified SWT and Liu, ``second_range_name`` say which.
"""
from __future__ import annotations

from typing import Any
import numpy as np

from . import _engine as E
from ._base import (
    Criterion,
    _Chunk,
    _DEGENERATE,
    _deviator_scale,
    _dot3,
    _pairs,
    _shear,
    _sigma_max,
    _tangential,
)
from ._models import (
    _dominated,
    _model_cs,
    _model_findley,
    _model_fs,
    _model_liu_shear,
    _model_mkbm,
    _model_product,
    _model_product_a,
    _model_swt,
)
from .results import CriticalPlane, CriticalPlanes

__all__ = [
    "CarpinteriSpagnoli",
    "CriticalPlane",
    "CriticalPlanes",
    "Criterion",
    "FatemiSocie",
    "Findley",
    "GeneralizedStrainEnergy",
    "LiuVSE",
    "Matake",
    "McDiarmid",
    "ModifiedKBM",
    "ModifiedSWT",
    "SmithWatsonTopper",
    "_dominated",
]


def _given(criterion: str, **constants: Any) -> None:
    """Raise a clear ValueError for a constant left out (the convenience functions default them to None)."""
    missing = [name for name, value in constants.items() if value is None]
    if missing:
        raise ValueError(f"{criterion} needs {', '.join(missing)}")


# ---------------------------------------------------------------- criteria of the double-precision FFT route
class FatemiSocie(Criterion):
    """Fatemi-Socie parameter, ``Delta gamma / 2 * (1 + k * sigma_nn,max / yield_strength)``, on the strain range.

    Parameters
    ----------
    k : float
        Weight of the normal stress, ``k >= 0`` (the parameter must not decrease with ``sigma_nn,max``).
    yield_strength : float
        Yield strength, positive, in the unit of the stresses.

    See Also
    --------
    fatemi_socie : the search in one call.
    """

    name = "Fatemi-Socie"
    range_name, range_kind = "strain_range", "strain"

    def __init__(self, k: float, yield_strength: float) -> None:
        """Check the constants and store them; see the class for their meaning."""
        _given("Fatemi-Socie", k=k, yield_strength=yield_strength)
        if not (k >= 0 and yield_strength > 0):
            raise ValueError("Fatemi-Socie needs k >= 0 and yield_strength > 0 (monotonic in sigma_nn,max)")
        self.k, self.yield_strength = float(k), float(yield_strength)
        self.kappa = self.k / self.yield_strength

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage parameter on the planes n; see `Criterion._evaluate`."""
        return _shear(n, Mn) * (1 + self.kappa * _sigma_max(n, Sn))

    def _branch_form(self) -> tuple[str, float, float, float]:
        """tau (1 + kappa sigma), with tau = Delta gamma / 2."""
        return "shear", 1.0, 0.0, self.kappa

    def _crude_bounds(self, chunk: _Chunk) -> np.ndarray:
        # the shear range is at most half the Tresca distance, and sigma_nn of a load case at most its largest principal value
        """Half the Tresca distance of the strain range, times the factor at the largest principal stress."""
        top = np.linalg.eigvalsh(chunk.S)[..., -1]
        return (chunk.w[:, 0] - chunk.w[:, 2])[:, None] / 2 * np.maximum(1 + self.kappa * top, 0.0)

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """One type A branch per kept load case, resultant degree 29."""
        d, scale = _deviator_scale(chunk.w)  # the shear range depends on the deviator only
        p, i = _pairs(chunk.active & (scale > 0)[:, None])  # no deviator: zero on every plane
        return [(p, E.Branches("A", d[p] / scale[p, None], self.kappa * chunk.frame_of(p, i), _model_fs, 5, 4, 29, 6,
                               cases=i[:, None]))]


class SmithWatsonTopper(Criterion):
    """Smith-Watson-Topper parameter, ``sigma_nn,max * |Delta eps_nn| / 2``, on the strain range.

    It has no constants. When the history is compressive on every plane the supremum, zero, sits on the cone
    ``Delta eps_nn = 0``; it is returned with a note.

    See Also
    --------
    smith_watson_topper : the search in one call.
    """

    name = "Smith-Watson-Topper"
    range_name, range_kind = "strain_range", "strain"
    cone_candidates = True  # with sigma_nn,max < 0 on every plane the supremum, zero, sits on the cone

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage parameter on the planes n; see `Criterion._evaluate`."""
        return _sigma_max(n, Sn) * np.abs(_dot3(Mn, n)) / 2

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """One type A branch per kept load case that is not at zero stress, resultant degree 13 (bound 16)."""
        scale = np.abs(chunk.w).max(axis=1)
        p, i = _pairs(chunk.active & (scale[:, None] > 0))
        Sf = chunk.frame_of(p, i)
        s = np.abs(Sf).max(axis=(1, 2))
        keep = s > 0  # a load case at zero stress gives zero everywhere
        p, i, Sf, s = p[keep], i[keep], Sf[keep], s[keep]
        return [(p, E.Branches("A", chunk.w[p] / scale[p, None], Sf / s[:, None, None], _model_swt, 4, 3, 16, 4,
                               cases=i[:, None]))]

    def _branch_form(self) -> tuple[str, float, float, float]:
        """sigma |Delta eps_nn| / 2."""
        return "normal", 0.0, 0.0, 0.5

    def _crude_bounds(self, chunk: _Chunk) -> np.ndarray:
        """Half the largest principal stress, if positive, times the largest modulus of a principal strain range."""
        top = np.maximum(np.linalg.eigvalsh(chunk.S)[..., -1], 0.0)
        return np.abs(chunk.w).max(axis=1)[:, None] / 2 * top

    def _notes(self, damage: float, sigma_max: float, certified: bool) -> tuple[str, ...]:
        # decided on sigma_nn,max at the returned plane, not on the damage: when the history is compressive on every
        # plane the supremum, zero, sits on the cone, where the damage is zero up to the sign of rounding
        """A note when the maximum normal stress is not positive on the returned plane."""
        return ("non-positive maximum: the history is compressive on every plane",) if sigma_max <= 0 else ()


class Findley(Criterion):
    """Findley parameter, ``Delta tau / 2 + k * sigma_nn,max``, on the stress range.

    Parameters
    ----------
    k : float
        Weight of the normal stress, ``k > 0`` (the parameter must increase with ``sigma_nn,max``).

    See Also
    --------
    findley : the search in one call.
    """

    name = "Findley"
    range_name, range_kind = "stress_range", "stress"

    def __init__(self, k: float) -> None:
        """Check the constants and store them; see the class for their meaning."""
        _given(self.name, k=k)
        if not k > 0:
            raise ValueError("the Findley-type parameter needs k > 0 (monotonic in sigma_nn,max)")
        self.k = float(k)

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage parameter on the planes n; see `Criterion._evaluate`."""
        return _shear(n, Mn) / 2 + self.k * _sigma_max(n, Sn)

    def _branch_form(self) -> tuple[str, float, float, float]:
        """tau / 2 + k sigma, with tau = Delta tau."""
        return "shear", 0.5, self.k, 0.0

    def _crude_bounds(self, chunk: _Chunk) -> np.ndarray:
        """A quarter of the Tresca distance of the stress range, plus k times the largest principal stress."""
        top = np.linalg.eigvalsh(chunk.S)[..., -1]
        return (chunk.w[:, 0] - chunk.w[:, 2])[:, None] / 4 + self.k * top

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        # no deviator: Delta tau = 0 on every plane, the maximum is at a principal direction of a stress tensor
        """One type B branch per kept load case, resultant degree 36."""
        d, scale = _deviator_scale(chunk.w)
        p, i = _pairs(chunk.active & (scale > 0)[:, None])
        KS = self.k * chunk.frame_of(p, i) / np.maximum(scale[p, None, None], 1e-300)
        return [(p, E.Branches("B", d[p] / np.maximum(scale[p, None], 1e-300), KS, _model_findley, 4, 6, 36, 4,
                               cases=i[:, None]))]


class Matake(Findley):
    """Matake parameter in its maximum-damage form: `Findley` with ``k = 2 * t_minus1 / f_minus1 - 1``.

    Parameters
    ----------
    t_minus1 : float
        Fully reversed fatigue limit in torsion.
    f_minus1 : float
        Fully reversed fatigue limit in bending, with ``t_minus1 / f_minus1 > 1/2``.

    Notes
    -----
    Matake (1977) takes the plane of maximum shear stress amplitude, on which k is calibrated. On the plane that
    maximizes the parameter the calibration is not reproduced: at the fully reversed limits the maximum is
    ``(k + sqrt(1 + k**2)) / (1 + k) * t_minus1`` in bending and ``sqrt(1 + k**2) * t_minus1`` in torsion (+3.4% and
    +4.4% at ``t_minus1 / f_minus1 = 0.65``).
    """

    name = "Matake"

    def __init__(self, t_minus1: float, f_minus1: float) -> None:
        """Check the constants and store them; see the class for their meaning."""
        _given("Matake", t_minus1=t_minus1, f_minus1=f_minus1)
        super().__init__(2 * t_minus1 / f_minus1 - 1)


class McDiarmid(Findley):
    """McDiarmid parameter in its maximum-damage form: `Findley` with ``k = t_minus1 / (2 * ultimate_strength)``.

    Parameters
    ----------
    t_minus1 : float
        Fully reversed fatigue limit in torsion.
    ultimate_strength : float
        Ultimate tensile strength, in the unit of the stresses.

    Notes
    -----
    McDiarmid (1991) takes the plane of maximum shear stress amplitude, on which his constants rest. On the plane that
    maximizes the parameter, fully reversed torsion at ``t_minus1`` gives ``sqrt(1 + k**2) * t_minus1``, so the
    calibration is not reproduced.
    """

    name = "McDiarmid"

    def __init__(self, t_minus1: float, ultimate_strength: float) -> None:
        """Check the constants and store them; see the class for their meaning."""
        _given("McDiarmid", t_minus1=t_minus1, ultimate_strength=ultimate_strength)
        super().__init__(t_minus1 / (2 * ultimate_strength))


class CarpinteriSpagnoli(Criterion):
    """Carpinteri-Spagnoli parameter in its maximum-damage form, on the stress range.

    The parameter is ``sqrt((sigma_nn,max / f_minus1)**2 + (Delta tau / (2 * t_minus1))**2)``.

    Parameters
    ----------
    f_minus1 : float
        Fully reversed fatigue limit under normal stress, positive.
    t_minus1 : float
        Fully reversed fatigue limit in torsion, positive.

    Notes
    -----
    The search maximizes the square, a radical-free parameter. The square is monotonic in sigma_nn,max only where that
    is non-negative, which is assumed on the critical plane; a note flags a result where the assumption is not
    certified a priori (where it fails, the maximizer can sit at a tie between load cases and be missed).
    """

    name = "Carpinteri-Spagnoli"
    range_name, range_kind = "stress_range", "stress"
    sigma_floor = 0.0
    monotone = False  # the square of sigma_nn,max grows with a compressive load case

    def __init__(self, f_minus1: float, t_minus1: float) -> None:
        """Check the constants and store them; see the class for their meaning."""
        _given("Carpinteri-Spagnoli", f_minus1=f_minus1, t_minus1=t_minus1)
        if not (f_minus1 > 0 and t_minus1 > 0):
            raise ValueError("Carpinteri-Spagnoli needs f_minus1 > 0 and t_minus1 > 0")
        self.f_minus1, self.t_minus1 = float(f_minus1), float(t_minus1)

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage parameter on the planes n; see `Criterion._evaluate`."""
        return np.sqrt((_sigma_max(n, Sn) / self.f_minus1) ** 2 + (_shear(n, Mn) / (2 * self.t_minus1)) ** 2)

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """One type A branch per kept load case, for the square of the parameter (degree bound 16)."""
        d, _ = _deviator_scale(chunk.w)
        dh = d / (2 * self.t_minus1)
        Sh = chunk.S_frame / self.f_minus1
        c = np.maximum(np.abs(dh).max(axis=1)[:, None], np.abs(Sh).max(axis=(2, 3)))  # (P, N)
        p, i = _pairs(chunk.active & (c > 0))
        cc = c[p, i]
        return [(p, E.Branches("A", dh[p] / cc[:, None], Sh[p, i] / cc[:, None, None], _model_cs, 4, 3, 16, 4))]


class LiuVSE(Criterion):
    """Liu's virtual strain energy, on the stress range and the strain range.

    The parameter is ``Delta sigma_nn * Delta eps_nn + Delta tau . Delta gamma / 2``.

    Parameters
    ----------
    mode : {'I', 'II'}
        ``'I'`` takes the plane where the normal work ``Delta sigma_nn * Delta eps_nn`` is largest, ``'II'`` the one
        where the shear work ``Delta tau . Delta gamma / 2`` is largest.

    Notes
    -----
    The damage is the total work on the selected plane (Liu 1993, Eqs. 8 and 9, Type A), so ``objective``, the selected
    work, differs from ``damage``. The shear-work factor follows Table 1 of the exact-cp paper. No load cases are needed.
    """

    range_name, range_kind = "strain_range", "strain"
    second_range_name, second_range_kind = "stress_range", "stress"
    uses_stresses = False

    def __init__(self, mode: str = "I") -> None:
        """Check the constants and store them; see the class for their meaning."""
        if mode not in ("I", "II"):
            raise ValueError("mode must be 'I' (normal work) or 'II' (shear work)")
        self.mode = mode
        self.name = f"Liu VSE mode {mode}"

    @staticmethod
    def _works(n: np.ndarray, Mn: np.ndarray, M2n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Normal work and shear work of the two range tensors on the planes n."""
        normal = _dot3(Mn, n) * _dot3(M2n, n)
        shear = _dot3(_tangential(n, Mn), _tangential(n, M2n))
        return normal, shear

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage parameter on the planes n; see `Criterion._evaluate`."""
        if M2n is None:
            raise ValueError("Liu VSE requires stress range (M2n)")
        normal, shear = self._works(n, Mn, M2n)
        return normal + shear

    def _select(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """The work term that selects the plane: normal work in mode I, shear work in mode II."""
        if M2n is None:
            raise ValueError("Liu VSE requires stress range (M2n)")
        normal, shear = self._works(n, Mn, M2n)
        return normal if self.mode == "I" else shear

    def _polish(self, chunk: _Chunk, owners: np.ndarray, n: np.ndarray, value: np.ndarray) -> np.ndarray:
        """Riemannian Newton steps on the analytic gradient of the selected work, f = n^T A n + s (n^T E n)(n^T W n)
        with A = 0, s = 1 (mode I) or A = (E W + W E) / 2, s = -1 (mode II). The damage, the total work, is not
        stationary where the selected work is, so its accuracy is that of the plane: these steps take the plane from
        about 1e-9 rad to rounding. A step that moves the plane by more than 1e-6 rad or lowers the objective is undone."""
        if len(n) == 0:
            return n
        # the step does not depend on the units of the two tensors: each is scaled to one (with both at 1e100
        # times ordinary values their products overflowed, and the plane kept its 1e-9 rad)
        Em, Wm = (T / np.maximum(np.abs(T).max(axis=(1, 2)), np.finfo(float).tiny)[:, None, None]
                  for T in (chunk.M[owners], chunk.M2[owners]))
        s = 1.0 if self.mode == "I" else -1.0
        A = np.zeros_like(Em) if self.mode == "I" else (Em @ Wm + Wm @ Em) / 2
        m = n.copy()
        for _ in range(4):
            En, Wn, An = (np.einsum("cij,cj->ci", T, m) for T in (Em, Wm, A))
            qE, qW = np.sum(m * En, axis=1), np.sum(m * Wn, axis=1)
            g = 2 * An + 2 * s * (qW[:, None] * En + qE[:, None] * Wn)
            H = 2 * A + 2 * s * (qW[:, None, None] * Em + qE[:, None, None] * Wm
                                 + 2 * (En[:, :, None] * Wn[:, None, :] + Wn[:, :, None] * En[:, None, :]))
            e1 = np.cross(m, np.eye(3)[np.argmin(np.abs(m), axis=1)])
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(m, e1)
            B = np.stack([e1, e2], axis=1)  # (C, 2, 3) tangent basis
            G2 = np.einsum("cai,ci->ca", B, g)
            H2 = np.einsum("cai,cij,cbj->cab", B, H, B) - np.sum(m * g, axis=1)[:, None, None] * np.eye(2)
            det = H2[:, 0, 0] * H2[:, 1, 1] - H2[:, 0, 1] * H2[:, 1, 0]
            # a (nearly) singular Hessian: a curve of maxima (repeated principal values), where no single plane is
            # the stationary one; the plane stays as found
            size = np.abs(H2).max(axis=(1, 2))
            ok = np.abs(det) > 1e-8 * size * size
            with np.errstate(all="ignore"):
                step = -np.stack([H2[:, 1, 1] * G2[:, 0] - H2[:, 0, 1] * G2[:, 1],
                                  H2[:, 0, 0] * G2[:, 1] - H2[:, 1, 0] * G2[:, 0]], axis=1) / det[:, None]
            step = np.where(ok[:, None] & np.isfinite(step), step, 0.0)
            m = m + np.einsum("ca,cai->ci", step, B)
            m /= np.linalg.norm(m, axis=1, keepdims=True)
        moved = np.linalg.norm(m - n * np.sign(np.sum(m * n, axis=1))[:, None], axis=1)
        new = self._objective_at(chunk, owners, m)
        keep = (moved < 1e-6) & (new >= value - 1e-12 * np.abs(value))
        return np.where(keep[:, None], m, n)

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """One type A branch per point: the selected work term (degree bound 16)."""
        sd = np.abs(chunk.w).max(axis=1)
        if chunk.M2 is None:
            raise ValueError("Liu VSE requires second range tensor M2")
        W = chunk.frame(chunk.M2)
        sw = np.abs(W).max(axis=(1, 2))
        p = np.flatnonzero((sd > 0) & (sw > 0))
        model = _model_swt if self.mode == "I" else _model_liu_shear
        return [(p, E.Branches("A", chunk.w[p] / sd[p, None], W[p] / sw[p, None, None], model, 4, 3, 16, 4,
                               cases=np.zeros((p.size, 1), dtype=int)))]


# ---------------------------------------------------------------- criteria of the Chebyshev route (high degree)
class ModifiedKBM(Criterion):
    """Modified Kandil-Brown-Miller parameter (Li et al. 2011) in its maximum-damage form, on the strain range.

    The parameter is ``Delta gamma / 2 + (1 + sigma_nn,max / yield_strength) * |Delta eps_nn| / 2``.

    Parameters
    ----------
    yield_strength : float
        Yield strength, positive, in the unit of the stresses.

    Notes
    -----
    No hypothesis on ``sigma_nn,max``. Where the factor of ``|Delta eps_nn|`` is negative, the maximizer can sit on the
    cone ``Delta eps_nn = 0``, where the parameter reduces to ``Delta gamma / 2``; its stationary points along the cone lie in the
    principal coordinate planes (with repeated principal values, those points carry its constant value), and they are
    among the candidates. Li et al. take the plane of maximum shear strain range; this is the maximum-damage form.
    Resultant degree 80: real roots by the Chebyshev route of the engine.
    """

    name = "Modified Kandil-Brown-Miller"
    chunk_size = 4
    range_name, range_kind = "strain_range", "strain"
    cone_candidates = True

    def __init__(self, yield_strength: float) -> None:
        """Check the constants and store them; see the class for their meaning."""
        _given("Modified Kandil-Brown-Miller", yield_strength=yield_strength)
        if not yield_strength > 0:
            raise ValueError("yield_strength must be positive")
        self.yield_strength = float(yield_strength)

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage parameter on the planes n; see `Criterion._evaluate`."""
        return _shear(n, Mn) + (1 + _sigma_max(n, Sn) / self.yield_strength) * np.abs(_dot3(Mn, n)) / 2

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """One type B branch per kept load case, resultant degree 80."""
        scale = np.abs(chunk.w).max(axis=1)
        p, i = _pairs(chunk.active & (scale > 0)[:, None])
        KS = chunk.S_frame[p, i] / self.yield_strength
        return [(p, E.Branches("B", chunk.w[p] / scale[p, None], KS, _model_mkbm, 6, 10, 80, 6, nu_div=1,
                               route="chebyshev", cases=i[:, None]))]


class ModifiedSWT(Criterion):
    """Modified Smith-Watson-Topper parameter (Zhu et al. 2018, Equation 13), on the strain range and the stress range.

    The parameter is ``2 * a * <sigma_nn,max> * |Delta eps_nn| + (1 - a) * Delta gamma * Delta tau / 2``.

    Parameters
    ----------
    a : float
        Weight of the normal term, ``0 <= a <= 1``.

    Notes
    -----
    The Macaulay bracket adds a branch of zero stress. Resultant degree 172 (58 for the zero-stress branch): real roots
    by the Chebyshev route of the engine.
    """

    name = "Modified SWT"
    chunk_size = 4
    range_name, range_kind = "strain_range", "strain"
    cone_candidates = True
    second_range_name, second_range_kind = "stress_range", "stress"

    def __init__(self, a: float) -> None:
        """Check the constants and store them; see the class for their meaning."""
        _given("Modified SWT", a=a)
        if not 0 <= a <= 1:
            raise ValueError("the modified SWT constant a must lie in [0, 1]")
        self.a = float(a)

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage parameter on the planes n; see `Criterion._evaluate`."""
        if M2n is None:
            raise ValueError("Modified SWT requires stress range (M2n)")
        normal = 2 * self.a * np.maximum(_sigma_max(n, Sn), 0.0) * np.abs(_dot3(Mn, n))
        return normal + (1 - self.a) * _shear(n, Mn) * _shear(n, M2n)

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """One type B branch per kept load case, plus the zero-stress branch of the bracket.

        Resultant degrees 172 and 58. Without a shear term, the branches are those of the SWT.
        """
        sd = np.abs(chunk.w).max(axis=1)
        if chunk.M2 is None:
            raise ValueError("Modified SWT requires second range tensor M2")
        W = chunk.frame(chunk.M2)
        wd, sw = _deviator_scale(np.linalg.eigvalsh(chunk.M2))
        Sf = chunk.S_frame
        positive = np.linalg.eigvalsh(chunk.S)[..., -1] > 0  # a load case with sigma_nn <= 0 everywhere is dominated by 0
        out = []
        ok = (sd > 0) & (sw > 0)
        # no shear term (a = 1, or a stress range without a deviator: Delta tau = 0 on every plane): the SWT form
        swt = (sd > 0) if self.a == 1 else (sd > 0) & (sw == 0)
        if self.a > 0 and swt.any():
            ss = np.abs(Sf).max(axis=(2, 3))
            p, i = _pairs(chunk.active & positive & swt[:, None])
            out.append((p, E.Branches("A", chunk.w[p] / sd[p, None], Sf[p, i] / ss[p, i, None, None], _model_swt,
                                      4, 3, 16, 4, cases=i[:, None])))
        if self.a == 1:
            return out
        Wh = (W - np.trace(W, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)) / np.maximum(sw, 1e-300)[:, None, None]
        p0 = np.flatnonzero(ok)  # the zero-stress branch of the bracket (ranked with the first load case: any will do)
        out.append((p0, E.Branches("A", chunk.w[p0] / sd[p0, None], np.zeros((p0.size, 3, 3)), _model_product_a,
                                   7, 6, 58, 8, T=Wh[p0], route="chebyshev", cases=np.zeros((p0.size, 1), dtype=int))))
        if self.a > 0:
            p, i = _pairs(chunk.active & positive & ok[:, None])
            Sh = (8 * self.a / (1 - self.a)) * Sf[p, i] / sw[p, None, None]
            out.append((p, E.Branches("B", chunk.w[p] / sd[p, None], Sh, _model_product, 10, 14, 172, 8, T=Wh[p],
                                      route="chebyshev", cases=i[:, None])))
        return out


class GeneralizedStrainEnergy(Criterion):
    """Generalized strain energy parameter (Yu, Zhu et al.), on the strain range.

    The parameter is ``tau_max * Delta gamma / 2 + k * sigma_nn,max * |Delta eps_nn| / 2``.

    Parameters
    ----------
    k : float
        Weight of the normal term, ``k >= 0``.

    Notes
    -----
    tau_max is the largest shear stress over the load cases, so every pair (i, j) of load cases is a branch. With
    k > 0, sigma_nn,max >= 0 is assumed on the critical plane; a note flags a result where it is not certified a priori.
    Resultant degree 172 (140 when i = j): real roots by the Chebyshev route of the engine.
    """

    name = "Generalized strain energy"
    chunk_size = 4
    range_name, range_kind = "strain_range", "strain"
    cone_candidates = True

    def __init__(self, k: float) -> None:
        """Check the constants and store them; see the class for their meaning."""
        _given("Generalized strain energy", k=k)
        if not k >= 0:
            raise ValueError("the generalized strain energy constant k must be non-negative")
        self.k = float(k)
        self.sigma_floor = 0.0 if self.k > 0 else None

    def _evaluate(self, n: np.ndarray, Sn: np.ndarray, Mn: np.ndarray, M2n: np.ndarray | None) -> np.ndarray:
        """Damage parameter on the planes n; see `Criterion._evaluate`."""
        tau_max = _shear(n[..., None, :], Sn).max(axis=-1)
        return tau_max * _shear(n, Mn) + self.k * _sigma_max(n, Sn) * np.abs(_dot3(Mn, n)) / 2

    def _branches(self, chunk: _Chunk) -> list[tuple[np.ndarray, E.Branches]]:
        """One type B branch per pair (i, j) of load cases, i for the normal stress and j for the shear stress.

        Resultant degree 172, or 140 for i = j; simpler models where a term vanishes.
        """
        sd = np.abs(chunk.w).max(axis=1)
        Sf = chunk.S_frame  # (P, N, 3, 3)
        dev = Sf - np.trace(Sf, axis1=-2, axis2=-1)[..., None, None] / 3 * np.eye(3)
        _, tau_scale = _deviator_scale(np.linalg.eigvalsh(chunk.S))  # (P, N)
        valid = np.arange(chunk.S.shape[1])[None, :] < chunk.counts[:, None]
        shear_j = valid & (tau_scale > 0) & (sd > 0)[:, None]
        out = []
        if self.k > 0:
            # all load cases hydrostatic: tau_max = 0, the parameter is k sigma_nn,max |Delta eps_nn| / 2 (SWT form)
            none = ~shear_j.any(axis=1) & (sd > 0)
            ss = np.abs(Sf).max(axis=(2, 3))
            p, i = _pairs(chunk.active & none[:, None] & (ss > 0))
            if p.size:
                out.append((p, E.Branches("A", chunk.w[p] / sd[p, None], Sf[p, i] / ss[p, i, None, None], _model_swt,
                                          4, 3, 16, 4, cases=i[:, None])))
        if self.k == 0:  # no normal term: tau_j Delta gamma / 2 alone, one radical-only branch per load case j
            p, j = _pairs(shear_j)
            Th = dev[p, j] / tau_scale[p, j, None, None]
            out.append((p, E.Branches("A", chunk.w[p] / sd[p, None], np.zeros((p.size, 3, 3)), _model_product_a,
                                      7, 6, 58, 8, T=Th, route="chebyshev", cases=j[:, None])))
            return out
        # a load case at zero stress has no normal term: tau_j Delta gamma / 2 alone (radical only, type A)
        zero = np.abs(Sf).max(axis=(2, 3)) <= _DEGENERATE * np.maximum(np.abs(Sf).max(axis=(1, 2, 3)), 1e-300)[:, None]
        p, i, j = np.nonzero((chunk.active & zero)[:, :, None] & shear_j[:, None, :])
        if p.size:
            Th = dev[p, j] / tau_scale[p, j, None, None]
            out.append((p, E.Branches("A", chunk.w[p] / sd[p, None], np.zeros((p.size, 3, 3)), _model_product_a,
                                      7, 6, 58, 8, T=Th, route="chebyshev", cases=np.stack([i, j], axis=1))))
        N = chunk.S.shape[1]
        I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
        pair = (chunk.active & ~zero)[:, :, None] & shear_j[:, None, :]
        for same in (False, True):
            # i = j: the normal-stress tensor is the radical tensor up to a spherical part, and a . v gains a factor nu
            p, i, j = np.nonzero(pair & ((I == J) if same else (I != J))[None])
            if p.size == 0:
                continue
            Th = dev[p, j] / tau_scale[p, j, None, None]
            Sh = 2 * self.k * Sf[p, i] / tau_scale[p, j, None, None]
            m1, m2, delta, div = (8, 14, 140, 1) if same else (10, 14, 172, 0)
            out.append((p, E.Branches("B", chunk.w[p] / sd[p, None], Sh, _model_product, m1, m2, delta, 8, T=Th,
                                      nu_div=div, route="chebyshev", cases=np.stack([i, j], axis=1))))
        return out
