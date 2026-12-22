"""Small helpers to build the input tensors."""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np

__all__ = ["from_voigt", "range_between"]


def from_voigt(v: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
               engineering_shear: bool = False) -> np.ndarray:
    """Symmetric 3x3 tensors from Voigt components in the order xx, yy, zz, yz, xz, xy.

    Check the order of your solver: some write the shear components as xy, yz, xz.

    Parameters
    ----------
    v : array_like
        Components, shape (..., 6).
    engineering_shear : bool, default False
        True when the last three components are engineering shear strains (gamma = 2 eps), as in most finite element
        output: they are halved.

    Returns
    -------
    numpy.ndarray
        Tensors, shape (..., 3, 3).

    Raises
    ------
    ValueError
        If the last axis does not have 6 components.

    Examples
    --------
    >>> import exact_cp as ecp
    >>> ecp.from_voigt([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    array([[1., 6., 5.],
           [6., 2., 4.],
           [5., 4., 3.]])
    """
    v_arr = np.asarray(v, dtype=float)
    if v_arr.shape[-1] != 6:
        raise ValueError("Voigt input needs 6 components: xx, yy, zz, yz, xz, xy")
    f = 0.5 if engineering_shear else 1.0
    xx, yy, zz, yz, xz, xy = np.moveaxis(v_arr, -1, 0)
    return np.stack([np.stack([xx, f * xy, f * xz], -1),
                     np.stack([f * xy, yy, f * yz], -1),
                     np.stack([f * xz, f * yz, zz], -1)], -2)


def range_between(a: Any, b: Any) -> np.ndarray:
    """Range tensor between two load cases, ``a - b``.

    The sign does not matter to the criteria that use one range. For those that use two (Liu, modified SWT), take both
    ranges between the same two load cases, in the same order.

    Parameters
    ----------
    a, b : array_like
        Stress or strain tensors of the two load cases, or stacks of them with the same shape.

    Returns
    -------
    numpy.ndarray
        The difference, with the shape of the inputs.
    """
    return np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
