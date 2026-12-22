"""Catalogue of structured edge cases: exact special tensors, canonical fatigue histories, and their cross products."""
from __future__ import annotations

import numpy as np

Z = np.zeros((3, 3))
I = np.eye(3)


def diag(*v):
    return np.diag(np.array(v, dtype=float))


def off(i, j, v=1.0):
    m = np.zeros((3, 3))
    m[i, j] = m[j, i] = v
    return m


def tt(s, t):  # tension along x plus torsion in xy
    return np.array([[s, t, 0.0], [t, 0.0, 0.0], [0.0, 0.0, 0.0]])


SHAPES = {
    "zero": Z,
    "hydro": I,
    "uniax_x": diag(1, 0, 0),
    "uniax_z": diag(0, 0, 1),
    "equibiax_xy": diag(1, 1, 0),
    "equibiax_yz": diag(0, 1, 1),
    "shear_diag_xy": diag(1, -1, 0),
    "shear_diag_xz": diag(1, 0, -1),
    "torsion_xy": off(0, 1),
    "torsion_yz": off(1, 2),
    "tens_tors_1_1": tt(1, 1),
    "tens_tors_1_sqrt3": tt(1, 1 / np.sqrt(3)),
    "tens_tors_half_1": tt(0.5, 1),
    "biax_1_half": diag(1, 0.5, 0),
    "biax_1_mhalf": diag(1, -0.5, 0),
    "triax_distinct": diag(1, 0.5, 0.2),
    "triax_rep_low": diag(1, 0.5, 0.5),
    "triax_rep_high": diag(1, 1, 0.5),
    "dev_uniax": diag(2, -1, -1),
    "dev_equibiax": diag(1, 1, -2),
    "plane_generic": np.array([[1.0, 0.3, 0.0], [0.3, -0.5, 0.0], [0.0, 0.0, 0.0]]),
    "full_generic": np.array([[0.7, 0.3, -0.4], [0.3, -0.2, 0.5], [-0.4, 0.5, 0.1]]),
}

RANGE_SHAPES = {
    "zero": Z,
    "spherical": I,
    "rank1_x": diag(1, 0, 0),
    "uniax_nu03": diag(1, -0.3, -0.3),
    "uniax_nu05": diag(1, -0.5, -0.5),
    "equibiax_plane": diag(1, 1, 0),
    "equibiax_nu03": diag(1, 1, -6 / 7),
    "equibiax_dev": diag(0.5, 0.5, -1),
    "shear_diag_xy": diag(1, -1, 0),
    "shear_diag_xz": diag(1, 0, -1),
    "torsion_xy": off(0, 1),
    "tens_tors": np.array([[1.0, 0.75, 0.0], [0.75, -0.3, 0.0], [0.0, 0.0, -0.3]]),
    "distinct_pos": diag(1, 0.5, 0.2),
    "distinct_mixed": diag(1, 0.2, -0.6),
    "middle_zero": diag(1, 0, -0.4),
    "near_spherical": I + 1e-3 * diag(1, 0.2, -0.6),
    "full_generic": np.array([[0.9, 0.35, -0.26], [0.35, 0.64, 0.29], [-0.26, 0.29, -0.36]]),
}


def histories():
    """name -> list of stress tensors (dimensionless)."""
    out = {}
    for name, X in SHAPES.items():
        if name == "zero":
            out["zero"] = [Z]
            continue
        out[f"{name}|single"] = [X]
        out[f"{name}|single_neg"] = [-X]
        out[f"{name}|reversed"] = [X, -X]
        out[f"{name}|pulsating"] = [X, Z]
        out[f"{name}|puls_compr"] = [-X, Z]
        out[f"{name}|R0.5"] = [X, 0.5 * X]
        out[f"{name}|rev+hydro"] = [X + 0.5 * I, -X + 0.5 * I]
        out[f"{name}|rev-hydro"] = [X - 2.0 * I, -X - 2.0 * I]
    S = SHAPES
    pairs = [("uniax_x", "torsion_xy"), ("uniax_x", "uniax_z"), ("torsion_xy", "torsion_yz"), ("uniax_x", "equibiax_xy"),
             ("uniax_x", "hydro"), ("equibiax_xy", "hydro"), ("shear_diag_xy", "torsion_xy"), ("uniax_x", "equibiax_yz"),
             ("torsion_xy", "hydro"), ("uniax_x", "full_generic"), ("tens_tors_1_1", "torsion_yz")]
    for a, b in pairs:
        out[f"pair:{a}+{b}"] = [S[a], S[b]]
        out[f"pair:{a}-{b}"] = [S[a], -S[b]]
    th = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    out["oop90_tens_tors_8"] = [tt(np.cos(t), 0.6 * np.sin(t)) for t in th]
    out["oop90_tens_tors_8+mean"] = [tt(np.cos(t) + 0.5, 0.6 * np.sin(t)) for t in th]
    out["rotating_uniax_8"] = [np.outer(v, v) for v in (np.array([np.cos(t / 2), np.sin(t / 2), 0.0]) for t in th)]
    out["biax_circle_8"] = [diag(np.cos(t), np.sin(t), 0) for t in th]
    out["box_tens_tors"] = [tt(1, 0.6), tt(-1, 0.6), tt(-1, -0.6), tt(1, -0.6)]
    out["cross_tens_tors"] = [tt(1, 0), tt(-1, 0), tt(0, 0.6), tt(0, -0.6), Z]
    out["duplicates"] = [S["full_generic"]] * 3 + [S["uniax_x"]] * 2
    out["hydro_steps"] = [S["full_generic"] + c * I for c in (-1.0, 0.0, 1.0)]
    out["tie_on_circle"] = [S["full_generic"], S["full_generic"] + diag(1, 0, 0)]
    return out


def rotations():
    c = np.sqrt(0.5)
    rng = np.random.default_rng(20261114)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    return {
        "aligned": I,
        "perm": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "rot45z": np.array([[c, -c, 0.0], [c, c, 0.0], [0.0, 0.0, 1.0]]),
        "generic": Q,
    }


def rot(Q, T):
    return Q @ T @ Q.T
