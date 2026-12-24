"""Result data structures for critical-plane searches."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

__all__ = ["CriticalPlane", "CriticalPlanes"]


@dataclass(frozen=True)
class CriticalPlane:
    """Critical plane of one material point.

    Attributes
    ----------
    criterion : str
        Name of the criterion.
    damage : float
        Damage parameter on the critical plane.
    normal : numpy.ndarray
        Unit normal of the critical plane, shape (3,), in the frame of the input tensors. ``n`` and ``-n`` are the same
        plane; the sign is chosen so that the last non-zero component is positive.
    load_case : int
        Index of the load case that gives the maximum normal stress on the critical plane.
    n_candidates : int
        Number of candidate planes examined; with ``return_candidates=True``, the number of those kept.
    notes : tuple of str
        Empty, unless a hypothesis of the method fails on the returned plane or is not certified on every plane before
        the search (see ``Criterion.sigma_floor``).
    candidates : numpy.ndarray or None
        Normals of all candidates, shape (C, 3). Filled only with ``return_candidates=True``.
    candidate_damage : numpy.ndarray or None
        Damage of all candidates, shape (C,). Filled only with ``return_candidates=True``.
    resultant_tail : float
        Diagnostic: the largest relative size, over the branches and charts, of the resultant coefficients beyond the
        degree bound. They vanish in exact arithmetic: rounding level for generic data, inf where a resultant vanishes
        identically. Zero at a point that an upper bound settles, where no polynomial is solved (see
        ``Criterion.stop_at_bound``).
    resolved : int
        Diagnostic: number of branches whose tail exceeded the threshold and that were solved again with slightly
        perturbed data. All candidates are evaluated on the original data, so the result stays exact.
    """

    criterion: str
    damage: float
    normal: np.ndarray
    load_case: int
    n_candidates: int
    notes: tuple[str, ...] = ()
    candidates: np.ndarray | None = field(default=None, repr=False)
    candidate_damage: np.ndarray | None = field(default=None, repr=False)
    resultant_tail: float = 0.0
    resolved: int = 0

    @property
    def angles(self) -> tuple[float, float]:
        """Angles (theta, phi) of the normal in degrees, the polar angle from z and the azimuth from x."""
        n = self.normal
        return float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0)))), float(np.degrees(np.arctan2(n[1], n[0])))

    def __repr__(self) -> str:
        """Damage, normal, angles, load case and any notes on one line."""
        th, ph = self.angles
        extra = f", notes={list(self.notes)}" if self.notes else ""
        return (f"CriticalPlane({self.criterion}: damage={self.damage:.10g}, normal={np.array2string(self.normal, precision=6)}, "
                f"theta={th:.4f} deg, phi={ph:.4f} deg, load_case={self.load_case}, candidates={self.n_candidates}{extra})")


@dataclass(frozen=True)
class CriticalPlanes:
    """Critical planes of a set of P material points, such as the nodes of a finite element model.

    ``len(field)`` is the number of points and ``field[p]`` the full `CriticalPlane` of point p.

    Attributes
    ----------
    criterion : str
        Name of the criterion.
    damage : numpy.ndarray
        Damage parameter on the critical plane of each point, shape (P,).
    normals : numpy.ndarray
        Unit normals of the critical planes, shape (P, 3), in the frame of the input tensors.
    load_case : numpy.ndarray
        Load case that gives the maximum normal stress on each critical plane, shape (P,).
    n_candidates : numpy.ndarray
        Number of candidate planes of each point, shape (P,).
    notes : tuple of tuple of str
        Notes of each point, as in `CriticalPlane`.
    candidates : tuple of numpy.ndarray or None
        Candidates of each point. Filled only with ``return_candidates=True``.
    candidate_damage : tuple of numpy.ndarray or None
        Damage of the candidates of each point. Filled only with ``return_candidates=True``.
    resultant_tail : numpy.ndarray
        Diagnostic of each point, shape (P,), as in `CriticalPlane`.
    resolved : numpy.ndarray
        Diagnostic of each point, shape (P,), as in `CriticalPlane`.
    """

    criterion: str
    damage: np.ndarray
    normals: np.ndarray
    load_case: np.ndarray
    n_candidates: np.ndarray
    notes: tuple[tuple[str, ...], ...]
    candidates: tuple[np.ndarray | None, ...] | None = field(default=None, repr=False)
    candidate_damage: tuple[np.ndarray | None, ...] | None = field(default=None, repr=False)
    resultant_tail: np.ndarray | None = field(default=None, repr=False)
    resolved: np.ndarray | None = field(default=None, repr=False)

    @property
    def angles(self) -> np.ndarray:
        """(theta, phi) of every normal in degrees, shape (P, 2), as in `CriticalPlane.angles`."""
        n = self.normals
        return np.c_[np.degrees(np.arccos(np.clip(n[:, 2], -1.0, 1.0))), np.degrees(np.arctan2(n[:, 1], n[:, 0]))]

    @property
    def most_critical(self) -> int:
        """Index of the point with the largest damage."""
        return int(np.argmax(self.damage))

    def __len__(self) -> int:
        """Number of points."""
        return len(self.damage)

    def __getitem__(self, p: int) -> CriticalPlane:
        """The full `CriticalPlane` of point ``p``."""
        return CriticalPlane(self.criterion, float(self.damage[p]), self.normals[p].copy(), int(self.load_case[p]),
                             int(self.n_candidates[p]), self.notes[p],
                             None if self.candidates is None else self.candidates[p],
                             None if self.candidate_damage is None else self.candidate_damage[p],
                             0.0 if self.resultant_tail is None else float(self.resultant_tail[p]),
                             0 if self.resolved is None else int(self.resolved[p]))

    def __repr__(self) -> str:
        """Number of points and the most critical one, on one line."""
        p = self.most_critical
        return (f"CriticalPlanes({self.criterion}: {len(self)} points, most critical point {p} with "
                f"damage={self.damage[p]:.10g}, normal={np.array2string(self.normals[p], precision=6)})")
