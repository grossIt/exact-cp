"""Brute-force reference: a dense grid on the hemisphere, optionally polished by Nelder-Mead (needs SciPy).

Only for checking results; the search in ``critical_plane`` does not use it.
"""
from __future__ import annotations

from typing import Any
import numpy as np

__all__ = ["grid_maximum", "hemisphere_grid"]


def hemisphere_grid(step_deg: float = 0.5) -> np.ndarray:
    """Unit normals of a grid of constant step in the polar angle and in the azimuth, over the half sphere z >= 0.

    Parameters
    ----------
    step_deg : float, default 0.5
        Step of both angles, in degrees.

    Returns
    -------
    numpy.ndarray
        Normals, shape (G, 3): 130320 planes for the default step.
    """
    th = np.radians(np.arange(0.0, 90.0 + step_deg, step_deg))
    ph = np.radians(np.arange(0.0, 360.0, step_deg))
    T, P = np.meshgrid(th, ph, indexing="ij")
    return np.c_[(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(), np.cos(T).ravel()]


def grid_maximum(criterion: Any, stresses: Any, range_tensor: Any, second_range: Any = None,
                 step_deg: float = 0.5, polish: bool = True,
                 starts: int = 8) -> tuple[float, float, np.ndarray]:
    """Largest value of a criterion on a grid of planes, optionally polished by Nelder-Mead.

    A check on the exact search, much slower and only as good as its grid. Polishing needs SciPy (the ``reference``
    extra).

    Parameters
    ----------
    criterion : Criterion
        The damage parameter with its material constants.
    stresses : array_like
        Stress tensors of the load cases of one point, shape (N, 3, 3).
    range_tensor : array_like
        Range tensor of the criterion, shape (3, 3).
    second_range : array_like, optional
        Second range tensor, for the criteria that use one.
    step_deg : float, default 0.5
        Step of the grid, in degrees.
    polish : bool, default True
        Run Nelder-Mead from the best planes of the grid.
    starts : int, default 8
        Number of starting planes: every 25th plane of the grid in decreasing order of the objective.

    Returns
    -------
    objective : float
        Largest value found of the quantity that selects the plane. It is the damage parameter, except for Liu's modes,
        where it is one of the two work terms.
    damage : float
        Damage parameter on that plane.
    normal : numpy.ndarray
        Unit normal of that plane, shape (3,).
    """
    grid = hemisphere_grid(step_deg)
    values = criterion.objective(grid, stresses, range_tensor, second_range)
    best = int(np.argmax(values))
    best_value, best_n = float(values[best]), grid[best]
    if polish:
        from scipy.optimize import minimize

        f = lambda p: -float(criterion.objective(p[None], stresses, range_tensor, second_range)[0])
        for i in np.argsort(values)[::-1][: 25 * starts : 25]:
            res = minimize(f, grid[i], method="Nelder-Mead", options=dict(xatol=1e-11, fatol=1e-14, maxiter=4000))
            if -res.fun > best_value:
                best_value, best_n = -res.fun, res.x / np.linalg.norm(res.x)
    damage = float(criterion.damage(best_n[None], stresses, range_tensor, second_range)[0])
    return best_value, damage, best_n
