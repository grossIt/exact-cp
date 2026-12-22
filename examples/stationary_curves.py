"""The image of the README: the two stationarity curves of a Fatemi-Socie search and every plane where they meet.

A point of the sphere is the unit normal of a plane. A normal and its opposite are the same plane, so the half of the
sphere in view shows every plane once. The surface is shaded by the damage parameter, dark to light. The two curves are
the zeros of the two stationarity polynomials, written in the principal frame of the strain range. Dots mark the
stationary planes, squares the principal directions of the strain range (where the shear range vanishes and the curves
also meet), the star the critical plane. The curves can also cross on the great circle normal to the third principal
direction without a stationary plane there; the package treats that circle separately, and those crossings have no mark.

The curves come from the internals of the package (``exact_cp._engine``), the planes from the public search.

Usage, from the root of the repository (needs Matplotlib)::

    uv run --group benchmarks python examples/stationary_curves.py
"""
from pathlib import Path

import matplotlib
import numpy as np

import exact_cp as ecp
from exact_cp._base import _prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / ".github" / "assets" / "stationary_curves.png"

# The example of the README: two load cases (MPa) and the strain range between them (tensor shear strains)
STRESSES = ecp.from_voigt([[-10, -140, -180, 40, 250, 250], [-220, -450, -360, -20, 260, 210]])
STRAIN_RANGE = ecp.from_voigt([-2.8e-3, 3.8e-3, -1.4e-3, -6.0e-3, 5.6e-3, 0.4e-3])
CRITERION = ecp.FatemiSocie(k=1.0, yield_strength=300.0)

SURFACE = LinearSegmentedColormap.from_list("ember", ["#1f0710", "#5a1029", "#a32a35", "#de6242", "#f7b27a", "#fff3e2"])
CURVES, STAR, INK = ("#38c6ff", "#7dffb0"), "#ffd23f", "#191919"


def stationary_planes(candidates, branch, R):
    """The distinct candidates where the stationarity vector vanishes: (stationary planes, principal directions)."""
    distinct = []
    for v in candidates[np.abs(branch.vector((candidates @ R)[None])[0]).max(axis=1) < 1e-10]:
        if all(abs(v @ w) < 1 - 1e-9 for w in distinct):
            distinct.append(v)
    distinct = np.array(distinct)
    principal = np.abs(distinct @ R).max(axis=1) > 1 - 1e-9
    return distinct[~principal], distinct[principal]


def camera(star, axis, weight=0.42, roll=35.0):
    """Rows (right, up, toward the viewer) of a view between the critical plane and a principal direction."""
    axis = axis * np.sign(axis @ star)
    z = (1 - weight) * star + weight * axis
    z /= np.linalg.norm(z)
    up = star - (star @ z) * z
    up /= np.linalg.norm(up)
    right, c, s = np.cross(up, z), np.cos(np.radians(roll)), np.sin(np.radians(roll))
    return np.array([c * right + s * up, c * up - s * right, z])


def main(size=1200):
    """Search, draw the sphere and save the image."""
    result = CRITERION.critical_plane(STRESSES, STRAIN_RANGE, return_candidates=True)
    chunk = _prepare([STRESSES], [STRAIN_RANGE])
    (_, branch), = CRITERION._branches(chunk)
    assert len(branch) == 1  # the first load case dominates the second: one branch, so two curves tell it all
    R = chunk.R[0]
    planes, principal = stationary_planes(result.candidates, branch, R)
    view = camera(result.normal, R[:, 2])

    u = np.linspace(-1, 1, size)
    X, Y = np.meshgrid(u, u)
    rho = np.hypot(X, Y)
    Z = np.sqrt(np.clip(1 - rho**2, 0, None))
    n = np.stack([X, Y, Z], axis=-1).reshape(-1, 3) @ view
    n /= np.linalg.norm(n, axis=1, keepdims=True)  # beyond the rim: the rim itself, so that the curves clip cleanly
    damage = CRITERION.damage(n, STRESSES, STRAIN_RANGE).reshape(size, size)
    polynomials = branch.vector((n @ R)[None])[0]

    light = np.clip(np.stack([X, Y, Z], axis=-1) @ (np.array([-0.45, 0.55, 0.70]) / np.hypot(np.hypot(0.45, 0.55), 0.70)), 0, 1)
    shade = (1 - light) ** 1.2
    low, high = damage[rho < 1].min(), damage[rho < 1].max()
    rgb = SURFACE((damage - low) / (high - low) * (1 - 0.55 * shade))[..., :3]
    rgb = rgb * (1 - 0.25 * shade[..., None]) + 0.30 * (1 - rgb) * light[..., None] ** 40
    alpha = np.clip((1 - rho) * size / 2, 0, 1)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.dstack([rgb, alpha]), extent=[-1, 1, -1, 1], origin="lower", interpolation="bilinear")
    rim = plt.Circle((0, 0), 0.998, transform=ax.transData)
    for k, color in enumerate(CURVES):
        curve = ax.contour(X, Y, polynomials[:, k].reshape(size, size), levels=[0], colors=[color], linewidths=3, zorder=3)
        curve.set_clip_path(rim)
    for normals, marker, area, color, edge in ((principal, "s", 80, INK, "white"), (planes, "o", 130, "white", INK),
                                               (result.normal[None], "*", 900, STAR, INK)):
        p = normals @ view.T
        p = p * np.where(p[:, 2:] < 0, -1, 1)
        ax.scatter(p[:, 0], p[:, 1], s=area, marker=marker, c=color, edgecolors=edge, linewidths=1.8, zorder=5)
    ax.set(xlim=(-1.04, 1.04), ylim=(-1.04, 1.04), aspect="equal")
    ax.axis("off")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140, transparent=True)
    print(result, f"{len(planes)} stationary planes", OUT, sep="\n")


if __name__ == "__main__":
    main()
