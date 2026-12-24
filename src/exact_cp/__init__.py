"""exact_cp: exact critical-plane search for multiaxial fatigue criteria.

Quick use::

    import exact_cp as ecp
    result = ecp.fatemi_socie(stresses, strain_range, k=0.4, yield_strength=300.0)
    result.damage, result.normal, result.angles

    # from the load history, with a range rule (e.g. multifat.fe.ranges.LongestChord)
    result = ecp.fatemi_socie(stresses, strains=strains, range_rule=rule, k=0.4, yield_strength=300.0)

    # a set of material points (e.g. FE nodes), each with its own load cases and range tensor
    field = ecp.fatemi_socie(stresses_per_point, strain_ranges, k=0.4, yield_strength=300.0)
    field.damage, field.normals, field.most_critical

The search finds every stationary plane of the damage parameter by solving two polynomial equations through a
Sylvester resultant, so the maximum is not limited by a grid. The method and its
hypotheses are described at <https://github.com/grossIt/exact-cp>.
"""
from __future__ import annotations

from typing import Any, Callable
import numpy as np

from .criteria import (
    CarpinteriSpagnoli,
    Criterion,
    FatemiSocie,
    Findley,
    GeneralizedStrainEnergy,
    LiuVSE,
    Matake,
    McDiarmid,
    ModifiedKBM,
    ModifiedSWT,
    SmithWatsonTopper,
)
from .results import CriticalPlane, CriticalPlanes
from .tensors import from_voigt, range_between

__version__ = "1.0.0"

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
    "carpinteri_spagnoli",
    "fatemi_socie",
    "findley",
    "from_voigt",
    "generalized_strain_energy",
    "liu",
    "matake",
    "mcdiarmid",
    "modified_kbm",
    "modified_swt",
    "range_between",
    "search",
    "smith_watson_topper",
]


def _is_set(stresses: Any) -> bool:
    """True when ``stresses`` holds one array of load cases per point, False for the 3x3 load cases of one point."""
    return bool(np.ndim(stresses[0]) == 3)


def _ranges_from_rule(
    criterion: Criterion,
    stresses: Any,
    strains: Any,
    rule: Callable[..., Any],
) -> tuple[np.ndarray, np.ndarray | None]:
    """Range tensors derived from the load history by a range rule.

    ``rule`` is a callable (stress history, strain history or None) that returns an object with ``S_range`` and
    ``E_range``, such as the strategies of ``multifat.fe.ranges``. Returns the first and second range tensors that
    ``criterion`` asks for (the second is None for most criteria), stacked over the points for a set.
    """
    if stresses is None:
        raise ValueError("a range rule needs the stress history of the load cases")

    def one(S: Any, E: Any) -> list[np.ndarray | None]:
        """[first range, second range or None] of one point."""
        res = rule(np.asarray(S, dtype=float), None if E is None else np.asarray(E, dtype=float))
        out: list[np.ndarray | None] = []
        for kind in (criterion.range_kind, criterion.second_range_kind):
            if kind is None:
                out.append(None)
                continue
            R = res.E_range if kind == "strain" else res.S_range
            if R is None:
                raise ValueError(f"{criterion.name} needs a {kind} range: pass the {kind} history")
            out.append(np.asarray(R, dtype=float))
        return out

    if _is_set(stresses):
        E_sets = [None] * len(stresses) if strains is None else strains
        pairs = [one(S, E) for S, E in zip(stresses, E_sets)]
        first = np.array([p[0] for p in pairs])
        second = None if pairs[0][1] is None else np.array([p[1] for p in pairs])
        return first, second
    res_one = one(stresses, strains)
    return res_one[0], res_one[1]


def search(
    criterion: Criterion,
    stresses: Any,
    range_tensor: Any = None,
    second_range: Any = None,
    *,
    strains: Any = None,
    range_rule: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane(s) of a criterion, for one material point or for a set of points.

    The convenience functions (`fatemi_socie`, `findley`, ...) build their criterion and call this function. The shape
    of the range tensor decides between one point, (3, 3), and a set of points, (P, 3, 3).

    Parameters
    ----------
    criterion : Criterion
        The damage parameter with its material constants, for example ``FatemiSocie(k=0.4, yield_strength=300.0)``.
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    range_tensor : array_like, optional
        Range tensor of the criterion, strain or stress according to ``criterion.range_kind``: shape (3, 3) or (P, 3,
        3).
    second_range : array_like, optional
        Second range tensor, for the criteria that use one (`ModifiedSWT`, `LiuVSE`), with the shape of the first.
    strains : array_like, optional
        Strain history of the load cases, with the shape of ``stresses``. Read only by ``range_rule``.
    range_rule : callable, optional
        Used when ``range_tensor`` is left out. It is called for each point as ``rule(stresses, strains)`` and returns
        an object with the attributes ``S_range`` and ``E_range``, the stress and strain range tensors (3, 3).
    **kwargs
        Options of the search: ``workers`` (number of processes, sets of points only), ``chunk_size`` (points solved
        together in one vectorized call) and ``return_candidates`` (keep every candidate plane in the result).

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If no range is given, or if a tensor has the wrong shape, is not symmetric or is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> strain_range = ecp.from_voigt([2e-3, -5e-4, -7e-4, 0, 4e-4, 1.1e-3])
    >>> result = ecp.search(ecp.FatemiSocie(k=0.4, yield_strength=300.0), stresses, strain_range)
    >>> print(f"{result.damage:.6f}")
    0.002042

    A range rule is any callable that returns the two range tensors. Here the range between the first two load cases:

    >>> from types import SimpleNamespace
    >>> def first_two(S, E):
    ...     return SimpleNamespace(S_range=S[0] - S[1], E_range=None if E is None else E[0] - E[1])
    >>> result = ecp.search(ecp.Findley(k=0.3), stresses, range_rule=first_two)
    >>> print(f"{result.damage:.3f}")
    164.771
    """
    if range_tensor is None:
        if range_rule is None:
            raise ValueError(f"{criterion.name} needs its range tensor(s) or a range_rule")
        range_tensor, second_range = _ranges_from_rule(criterion, stresses, strains, range_rule)
    if np.ndim(range_tensor) == 3:
        return criterion.critical_planes(stresses, range_tensor, second_range, **kwargs)
    return criterion.critical_plane(stresses, range_tensor, second_range, **kwargs)


def fatemi_socie(
    stresses: Any,
    strain_range: Any = None,
    k: float | None = None,
    yield_strength: float | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the Fatemi-Socie parameter.

    The parameter is ``Delta gamma / 2 * (1 + k * sigma_nn,max / yield_strength)``: the shear strain range on the plane,
    weighted by the maximum normal stress over the load cases.

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    strain_range : array_like, optional
        Range of the strain tensor (tensor shear strains, half the engineering ones): shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    k : float
        Weight of the normal stress, ``k >= 0``. Required.
    yield_strength : float
        Yield strength, in the unit of ``stresses``. Required.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If a constant is missing or out of range, or if a tensor is not valid.

    See Also
    --------
    FatemiSocie : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> strain_range = ecp.from_voigt([2e-3, -5e-4, -7e-4, 0, 4e-4, 1.1e-3])
    >>> result = ecp.fatemi_socie(stresses, strain_range, k=0.4, yield_strength=300.0)
    >>> print(f"{result.damage:.6f}")
    0.002042
    >>> result.load_case
    0

    Many points at once, one range tensor each:

    >>> field = ecp.fatemi_socie(np.stack([stresses, 2 * stresses]), np.stack([strain_range, strain_range]),
    ...                          k=0.4, yield_strength=300.0)
    >>> field.damage.shape, field.most_critical
    ((2,), 1)
    """
    return search(FatemiSocie(k, yield_strength), stresses, strain_range, **kwargs)


def smith_watson_topper(
    stresses: Any,
    strain_range: Any = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the Smith-Watson-Topper parameter.

    The parameter is ``sigma_nn,max * |Delta eps_nn| / 2``: the maximum normal stress times the normal strain amplitude.
    A history that is compressive on every plane has the supremum 0, returned with a note.

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    strain_range : array_like, optional
        Range of the strain tensor (tensor shear strains, half the engineering ones): shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If a tensor is not valid.

    See Also
    --------
    SmithWatsonTopper : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> strain_range = ecp.from_voigt([2e-3, -5e-4, -7e-4, 0, 4e-4, 1.1e-3])
    >>> result = ecp.smith_watson_topper(stresses, strain_range)
    >>> print(f"{result.damage:.6f}")
    0.292149
    """
    return search(SmithWatsonTopper(), stresses, strain_range, **kwargs)


def findley(
    stresses: Any,
    stress_range: Any = None,
    k: float | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the Findley parameter.

    The parameter is ``Delta tau / 2 + k * sigma_nn,max``: the shear stress amplitude plus the weighted maximum normal
    stress. Some authors write it with the full shear range, ``Delta tau + k' * sigma_nn,max``; then ``k = k' / 2`` and
    the result is half theirs.

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    stress_range : array_like, optional
        Range of the stress tensor, in the unit of ``stresses``: shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    k : float
        Weight of the normal stress, ``k > 0``. Required.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If ``k`` is missing or not positive, or if a tensor is not valid.

    See Also
    --------
    Findley : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> stress_range = ecp.range_between(stresses[0], stresses[1])
    >>> result = ecp.findley(stresses, stress_range, k=0.3)
    >>> print(f"{result.damage:.3f}")
    164.771
    """
    return search(Findley(k), stresses, stress_range, **kwargs)


def matake(
    stresses: Any,
    stress_range: Any = None,
    t_minus1: float | None = None,
    f_minus1: float | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the Matake parameter, in its maximum-damage form.

    The parameter is ``Delta tau / 2 + k * sigma_nn,max`` with ``k = 2 * t_minus1 / f_minus1 - 1``. Matake (1977)
    evaluates it on the plane of maximum shear stress amplitude; here it is maximized over all planes, so the
    calibration at the fatigue limits is not reproduced (see `Matake`).

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    stress_range : array_like, optional
        Range of the stress tensor, in the unit of ``stresses``: shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    t_minus1 : float
        Fully reversed fatigue limit in torsion. Required.
    f_minus1 : float
        Fully reversed fatigue limit in bending, with ``t_minus1 / f_minus1 > 1/2``. Required.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If a constant is missing, if ``t_minus1 / f_minus1 <= 1/2``, or if a tensor is not valid.

    See Also
    --------
    Matake : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> stress_range = ecp.range_between(stresses[0], stresses[1])
    >>> result = ecp.matake(stresses, stress_range, t_minus1=260.0, f_minus1=420.0)
    >>> print(f"{result.damage:.3f}")
    155.356
    """
    return search(Matake(t_minus1, f_minus1), stresses, stress_range, **kwargs)


def mcdiarmid(
    stresses: Any,
    stress_range: Any = None,
    t_minus1: float | None = None,
    ultimate_strength: float | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the McDiarmid parameter, in its maximum-damage form.

    The parameter is ``Delta tau / 2 + k * sigma_nn,max`` with ``k = t_minus1 / (2 * ultimate_strength)``. McDiarmid
    (1991) evaluates it on the plane of maximum shear stress amplitude; here it is maximized over all planes, so the
    calibration in torsion is not reproduced (see `McDiarmid`).

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    stress_range : array_like, optional
        Range of the stress tensor, in the unit of ``stresses``: shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    t_minus1 : float
        Fully reversed fatigue limit in torsion. Required.
    ultimate_strength : float
        Ultimate tensile strength, in the unit of ``stresses``. Required.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If a constant is missing, if ``k`` is not positive, or if a tensor is not valid.

    See Also
    --------
    McDiarmid : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> stress_range = ecp.range_between(stresses[0], stresses[1])
    >>> result = ecp.mcdiarmid(stresses, stress_range, t_minus1=260.0, ultimate_strength=900.0)
    >>> print(f"{result.damage:.3f}")
    141.868
    """
    return search(McDiarmid(t_minus1, ultimate_strength), stresses, stress_range, **kwargs)


def carpinteri_spagnoli(
    stresses: Any,
    stress_range: Any = None,
    f_minus1: float | None = None,
    t_minus1: float | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the Carpinteri-Spagnoli parameter, in its maximum-damage form.

    The parameter is ``sqrt((sigma_nn,max / f_minus1)**2 + (Delta tau / (2 * t_minus1))**2)``, dimensionless. The method
    needs ``sigma_nn,max >= 0`` on the critical plane; ``result.notes`` says when that is not certified in advance.

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    stress_range : array_like, optional
        Range of the stress tensor, in the unit of ``stresses``: shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    f_minus1 : float
        Fully reversed fatigue limit under normal stress. Required.
    t_minus1 : float
        Fully reversed fatigue limit in torsion. Required.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If a constant is missing or not positive, or if a tensor is not valid.

    See Also
    --------
    CarpinteriSpagnoli : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> stress_range = ecp.range_between(stresses[0], stresses[1])
    >>> result = ecp.carpinteri_spagnoli(stresses, stress_range, f_minus1=536.0, t_minus1=368.0)
    >>> print(f"{result.damage:.4f}")
    0.4504
    """
    return search(CarpinteriSpagnoli(f_minus1, t_minus1), stresses, stress_range, **kwargs)


def liu(
    stress_range: Any = None,
    strain_range: Any = None,
    mode: str = "I",
    *,
    stresses: Any = None,
    strains: Any = None,
    range_rule: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of Liu's virtual strain energy, mode I or mode II.

    Mode I takes the plane where the normal work ``Delta sigma_nn * Delta eps_nn`` is largest, mode II the one where the
    shear work is largest. The damage is the sum of the two works on that plane. The ranges come first here, unlike in
    the other functions, because no load cases are needed.

    Parameters
    ----------
    stress_range : array_like, optional
        Range of the stress tensor: shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    strain_range : array_like, optional
        Range of the strain tensor (tensor shear strains, half the engineering ones): shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    mode : {'I', 'II'}
        Work term that selects the plane: normal work (``'I'``) or shear work (``'II'``).
    stresses, strains : array_like, optional
        Stress and strain histories, read only by ``range_rule``: this criterion uses no load cases.
    range_rule : callable, optional
        Derives the two ranges from the histories, as in `search`.
    **kwargs
        Options of the search: ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If a range is missing, if ``mode`` is not ``'I'`` or ``'II'``, or if a tensor is not valid.

    See Also
    --------
    LiuVSE : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> stress_range = ecp.range_between(stresses[0], stresses[1])
    >>> strain_range = ecp.from_voigt([2e-3, -5e-4, -7e-4, 0, 4e-4, 1.1e-3])
    >>> result = ecp.liu(stress_range, strain_range, mode="I")
    >>> print(f"{result.damage:.6f}")
    1.062057
    """
    crit = LiuVSE(mode)
    if strain_range is None:
        if range_rule is None:
            raise ValueError("liu needs stress_range and strain_range, or a range_rule with the histories")
        strain_range, stress_range = _ranges_from_rule(crit, stresses, strains, range_rule)
    if np.ndim(strain_range) == 3:
        return crit.critical_planes(None, strain_range, stress_range, **kwargs)
    return crit.critical_plane(None, strain_range, stress_range, **kwargs)


def modified_kbm(
    stresses: Any,
    strain_range: Any = None,
    yield_strength: float | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the modified Kandil-Brown-Miller parameter, in its maximum-damage form.

    The parameter is ``Delta gamma / 2 + (1 + sigma_nn,max / yield_strength) * |Delta eps_nn| / 2`` (Li et al. 2011).
    Its original evaluates it on the plane of maximum shear strain range.

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    strain_range : array_like, optional
        Range of the strain tensor (tensor shear strains, half the engineering ones): shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    yield_strength : float
        Yield strength, in the unit of ``stresses``. Required.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If ``yield_strength`` is missing or not positive, or if a tensor is not valid.

    See Also
    --------
    ModifiedKBM : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> strain_range = ecp.from_voigt([2e-3, -5e-4, -7e-4, 0, 4e-4, 1.1e-3])
    >>> result = ecp.modified_kbm(stresses, strain_range, yield_strength=300.0)
    >>> print(f"{result.damage:.6f}")
    0.002882
    """
    return search(ModifiedKBM(yield_strength), stresses, strain_range, **kwargs)


def modified_swt(
    stresses: Any,
    strain_range: Any = None,
    stress_range: Any = None,
    a: float | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the modified Smith-Watson-Topper parameter.

    The parameter is ``2 * a * <sigma_nn,max> * |Delta eps_nn| + (1 - a) * Delta gamma * Delta tau / 2`` (Zhu et al.
    2018), with ``<.>`` the positive part. It needs both the strain range and the stress range.

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    strain_range : array_like, optional
        Range of the strain tensor (tensor shear strains, half the engineering ones): shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    stress_range : array_like, optional
        Range of the stress tensor, in the unit of ``stresses``: shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    a : float
        Weight of the normal term, ``0 <= a <= 1``. Required.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If ``a`` is missing or out of range, or if a tensor is missing or not valid.

    See Also
    --------
    ModifiedSWT : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> strain_range = ecp.from_voigt([2e-3, -5e-4, -7e-4, 0, 4e-4, 1.1e-3])
    >>> stress_range = ecp.range_between(stresses[0], stresses[1])
    >>> result = ecp.modified_swt(stresses, strain_range, stress_range, a=0.5)
    >>> print(f"{result.damage:.6f}")
    0.585055
    """
    return search(ModifiedSWT(a), stresses, strain_range, stress_range, **kwargs)


def generalized_strain_energy(
    stresses: Any,
    strain_range: Any = None,
    k: float | None = None,
    **kwargs: Any,
) -> CriticalPlane | CriticalPlanes:
    """Critical plane of the generalized strain energy parameter.

    The parameter is ``tau_max * Delta gamma / 2 + k * sigma_nn,max * |Delta eps_nn| / 2``, with ``tau_max`` the largest
    shear stress on the plane over the load cases. The cost grows with the square of the number of load cases. With ``k
    > 0`` the method needs ``sigma_nn,max >= 0`` on the critical plane; ``result.notes`` says when that is not certified
    in advance.

    Parameters
    ----------
    stresses : array_like
        Stress tensors of the load cases: shape (N, 3, 3) for one point, (P, N, 3, 3) for P points, or a sequence of P
        arrays (N_p, 3, 3) when the points have different numbers of load cases. The maximum normal stress is taken
        over these load cases.
    strain_range : array_like, optional
        Range of the strain tensor (tensor shear strains, half the engineering ones): shape (3, 3) for one point,
        (P, 3, 3) for P points. Leave it out only when a ``range_rule`` derives it from the history.
    k : float
        Weight of the normal term, ``k >= 0``. Required.
    **kwargs
        Options of `search`: ``strains`` and ``range_rule``, ``workers``, ``chunk_size``, ``return_candidates``.

    Returns
    -------
    CriticalPlane or CriticalPlanes
        One point for a (3, 3) range tensor, a set of points for a (P, 3, 3) one.

    Raises
    ------
    ValueError
        If ``k`` is missing or negative, or if a tensor is not valid.

    See Also
    --------
    GeneralizedStrainEnergy : the same criterion as a class, which also evaluates the parameter on given planes.

    Examples
    --------
    >>> import numpy as np
    >>> import exact_cp as ecp
    >>> stresses = ecp.from_voigt([[200, 50, 0, 0, 30, 80], [-150, 20, 0, 0, -40, -90]])
    >>> strain_range = ecp.from_voigt([2e-3, -5e-4, -7e-4, 0, 4e-4, 1.1e-3])
    >>> result = ecp.generalized_strain_energy(stresses, strain_range, k=1.0)
    >>> print(f"{result.damage:.6f}")
    0.316666
    """
    return search(GeneralizedStrainEnergy(k), stresses, strain_range, **kwargs)
