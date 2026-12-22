"""Plane-wise longest chord against one prescribed range pair (paper, Sec. 2.2 and Remark 1).

The plane-wise rule takes, on each plane, the largest shear range over all pairs of load cases. Since the damage
parameter is non-decreasing in that range where it is positive, its maximum over planes equals the largest exact search
over the pairs taken one at a time (the maximizations over pairs and over planes commute), so both maxima below are
exact; no grid is involved. The single pair is the one of maximum Tresca distance (largest minus smallest principal
value of the range tensor: strain for FS, stress for Findley).

Run: uv run python benchmarks/planewise_chord.py
"""
from __future__ import annotations

import numpy as np

import exact_cp as ecp

SEED = 20261112
N_LOAD_CASES = 16
N_HISTORIES = 300
NU = 0.3


def sym(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    return (a + a.T) / 2


def strain(stress: np.ndarray) -> np.ndarray:
    """Isotropic linear elasticity with E = 1 (the ratios do not depend on E)."""
    return (1 + NU) * stress - NU * np.trace(stress, axis1=-2, axis2=-1)[..., None, None] * np.eye(3)


def history_3d(rng: np.random.Generator) -> np.ndarray:
    """Two harmonics with random symmetric amplitudes, scaled to a largest component of 1."""
    t = np.linspace(0, 2 * np.pi, N_LOAD_CASES, endpoint=False)
    S = sum((np.sin(m * t)[:, None, None] * sym(rng) + np.cos(m * t)[:, None, None] * sym(rng)) / m for m in (1, 2))
    return S / np.abs(S).max()


def history_surface(rng: np.random.Generator) -> np.ndarray:
    """Free surface: sigma_xx, sigma_yy and tau_xy, sinusoidal with random amplitudes and phases."""
    t = np.linspace(0, 2 * np.pi, N_LOAD_CASES, endpoint=False)
    a, b, c = rng.uniform(0.2, 1, 3)
    ph = rng.uniform(0, 2 * np.pi, 2)
    S = np.zeros((N_LOAD_CASES, 3, 3))
    S[:, 0, 0] = a * np.sin(t)
    S[:, 1, 1] = b * rng.uniform(0, 1) * np.sin(t + ph[0])
    S[:, 0, 1] = S[:, 1, 0] = c * np.sin(t + ph[1])
    return S / np.abs(S).max()


BATCH = 16


def upper_bounds(crit: ecp.Criterion, tresca: np.ndarray, s_max: float) -> np.ndarray:
    """Upper bound of each pair's maximum: the shear range is at most half the Tresca distance and sigma_nn,max at
    most the largest principal stress over the load cases."""
    if isinstance(crit, ecp.FatemiSocie):
        return tresca / 2 * max(1 + crit.kappa * s_max, 0.0)
    if isinstance(crit, ecp.Findley):
        return tresca / 4 + crit.k * s_max
    raise TypeError(crit.name)


def compare(crit: ecp.Criterion, S: np.ndarray, E: np.ndarray) -> tuple[float, float]:
    """(plane-wise maximum / single-pair maximum, angle in degrees between their critical planes).

    Pairs are solved exactly in decreasing order of Tresca distance, batch by batch, until no remaining pair's upper
    bound can exceed the best value found: the result is the same as solving every pair.
    """
    i, j = np.triu_indices(len(S), 1)
    T = (E if crit.range_kind == "strain" else S)
    ranges = T[i] - T[j]
    w = np.linalg.eigvalsh(ranges)
    tresca = w[:, -1] - w[:, 0]
    order = np.argsort(-tresca, kind="stable")
    bound = upper_bounds(crit, tresca, float(np.linalg.eigvalsh(S)[:, -1].max()))
    single = crit.critical_plane(S, ranges[order[0]])
    best, best_n = single.damage, single.normal
    pos = 1
    while pos < len(order):
        batch = order[pos:pos + BATCH]
        batch = batch[bound[batch] > best * (1 + 1e-12)]
        if batch.size == 0:
            if bound[order[pos]] <= best * (1 + 1e-12):
                break  # bounds decrease with the Tresca distance: no later pair can win
            pos += BATCH
            continue
        res = crit.critical_planes([S] * batch.size, ranges[batch])
        k = int(np.argmax(res.damage))
        if res.damage[k] > best:
            best, best_n = float(res.damage[k]), res.normals[k]
        pos += BATCH
    ratio = best / single.damage
    if ratio <= 1 + 1e-9:  # the single pair already attains the plane-wise maximum, on its own plane
        return 1.0, 0.0
    cos = min(1.0, abs(float(best_n @ single.normal)))
    return ratio, float(np.degrees(np.arccos(cos)))


def main() -> None:
    cases = [
        ("FS, k_FS = 1 (kappa sigma of order 1)", lambda: ecp.FatemiSocie(1.0, 1.0), history_3d, "3D"),
        ("FS, k_FS = 1 (kappa sigma of order 1)", lambda: ecp.FatemiSocie(1.0, 1.0), history_surface, "free surface"),
        ("FS, k_FS = 0.3", lambda: ecp.FatemiSocie(0.3, 1.0), history_3d, "3D"),
        ("FS, k_FS = 0.3", lambda: ecp.FatemiSocie(0.3, 1.0), history_surface, "free surface"),
        ("Findley, k_F = 0.3", lambda: ecp.Findley(0.3), history_3d, "3D"),
        ("Findley, k_F = 0.3", lambda: ecp.Findley(0.3), history_surface, "free surface"),
    ]
    print(f"{N_HISTORIES} histories of {N_LOAD_CASES} load cases per row, seed {SEED}")
    print(f"{'criterion':40s} {'history':13s} {'median':>7s} {'90%':>7s} {'max':>7s} {'>1%':>6s} {'>5 deg':>7s}")
    for k, (name, make, gen, label) in enumerate(cases):
        rng = np.random.default_rng(SEED + k)
        crit = make()
        out = np.array([compare(crit, S, strain(S)) for S in (gen(rng) for _ in range(N_HISTORIES))])
        r, ang = out[:, 0], out[:, 1]
        print(f"{name:40s} {label:13s} {np.median(r):7.3f} {np.percentile(r, 90):7.3f} {r.max():7.3f} "
              f"{100 * (r > 1.01).mean():5.0f}% {100 * (ang > 5).mean():6.0f}%", flush=True)


if __name__ == "__main__":
    main()
