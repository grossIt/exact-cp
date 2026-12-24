"""The image of the README: the two stationarity curves of a Fatemi-Socie search and every plane where they meet.

A point of the sphere is the unit normal of a plane. A normal and its opposite are the same plane, so the half of the
sphere in view shows every plane once. The surface is shaded by the damage parameter, dark to light. The two curves are
the zeros of the two stationarity polynomials, written in the principal frame of the strain range. White dots mark the
stationary planes, squares the principal directions of the strain range (where the shear range vanishes and the curves
also meet), the star the critical plane. The curves can also cross on the great circle normal to the third principal
direction without a stationary plane there; the package treats that circle separately, and those crossings have no mark.

Curves and marks are painted on the surface, as in the figures of the paper: a curve has a constant width on the sphere,
so it thins out towards the rim, and a mark is a shape in the tangent plane of its normal, so it flattens there.

The curves come from the internals of the package (``exact_cp._engine``), the planes from the public search.

Usage, from the root of the repository (needs Matplotlib and SciPy)::

    uv run --group benchmarks python examples/stationary_curves.py
"""
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial import cKDTree

import exact_cp as ecp
from exact_cp._base import _prepare

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / ".github" / "assets" / "stationary_curves.png"

# The example of the README: two load cases (MPa) and the strain range between them (tensor shear strains)
STRESSES = ecp.from_voigt([[-10, -140, -180, 40, 250, 250], [-220, -450, -360, -20, 260, 210]])
STRAIN_RANGE = ecp.from_voigt([-2.8e-3, 3.8e-3, -1.4e-3, -6.0e-3, 5.6e-3, 0.4e-3])
CRITERION = ecp.FatemiSocie(k=1.0, yield_strength=300.0)

SURFACE = LinearSegmentedColormap.from_list("ember", ["#1f0710", "#5a1029", "#a32a35", "#de6242", "#f7b27a", "#fff3e2"])
INK, CYAN, MINT, VIOLET, WHITE, STAR = (np.array(to_rgb(c)) for c in ("#191919", "#38c6ff", "#7dffb0", "#c77dff", "#ffffff", "#ffd740"))
SIZE = 1200  # pixels of the image
SPAN = 1.02  # half side of the image, in radii of the sphere
CORE, EDGE = 0.0135, 0.0235  # half widths of a curve: its colour, and the colour plus the dark edge (rad)
DIMMING = 0.16  # darkening at the rim
# shape, fill, half size and dark edge (rad) of the marks
MARKS = {"principal": ("square", VIOLET, 0.036, 0.013), "stationary": ("circle", WHITE, 0.041, 0.013),
         "critical": ("star", STAR, 0.105, 0.011)}


def unit(v):
    """The vectors of the last axis, normalized."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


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


def zero_curves(functions, m=700, h=0.0012):
    """Dense points of {f = 0}, up to sign, for each f of ``functions(normals)``: contours on three faces of a cube."""
    u = np.linspace(-1.01, 1.01, m)
    A, B = np.meshgrid(u, u)
    out = None
    fig, ax = plt.subplots()
    for c in range(3):
        values = functions(unit(np.roll(np.stack([A, B, np.ones_like(A)], -1), c, axis=-1).reshape(-1, 3)))
        out = out or [[] for _ in values]
        for k, v in enumerate(values):
            for q in ax.contour(A, B, v.reshape(m, m), levels=[0]).allsegs[0]:
                P = unit(np.roll(np.c_[q, np.ones(len(q))], c, axis=-1))
                for a, b in zip(P[:-1], P[1:]):  # no gap longer than h between two points of a curve
                    steps = max(1, int(np.ceil(np.linalg.norm(b - a) / h)))
                    out[k].append(unit(a + (b - a) * np.arange(steps)[:, None] / steps))
    plt.close(fig)
    return [np.concatenate(o) for o in out]


def paint(image, normals, soft, points, colour):
    """Paint a curve (dense points on the sphere) and its antipode, with a dark edge."""
    d = cKDTree(np.vstack([points, -points])).query(normals, distance_upper_bound=1.5 * EDGE)[0]
    d = np.where(np.isfinite(d), d, 9.0)
    for width, c in ((EDGE, INK), (CORE, colour)):
        a = np.clip((width - d) / soft + 0.5, 0, 1)[:, None]
        image = image * (1 - a) + c * a
    return image


def _polygon(x, y, radii, n, start=90.0):
    """Signed distance (negative inside) to the polygon with n corners at ``radii`` (repeated) from the origin."""
    angle = np.radians(start + 360 * np.arange(n) / n)
    corners = np.resize(radii, n)[:, None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    d2, inside = np.full(x.shape, np.inf), np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(corners, np.roll(corners, -1, axis=0)):
        ex, ey = bx - ax, by - ay
        t = np.clip(((x - ax) * ex + (y - ay) * ey) / (ex * ex + ey * ey), 0, 1)
        d2 = np.minimum(d2, (x - ax - t * ex) ** 2 + (y - ay - t * ey) ** 2)
        inside ^= ((ay > y) != (by > y)) & (x < (y - ay) * ex / np.where(ey == 0, 1e-30, ey) + ax)
    return np.where(inside, -1, 1) * np.sqrt(d2)


SHAPES = {  # signed distance at (x, y) from the centre of a mark of size 1
    "circle": lambda x, y: np.hypot(x, y) - 1,
    "square": lambda x, y: _polygon(x, y, [np.sqrt(2)], 4, 45.0),
    "star": lambda x, y: _polygon(x, y, [1.0, 0.4], 10),
}


def mark(image, normals, soft, view, pole, planes, kind):
    """Paint the mark of ``kind`` at each normal and at its antipode, its axis of symmetry along the meridian
    through the normal, towards ``pole``; at the pole itself, upright in the view."""
    shape, colour, size, edge = MARKS[kind]
    image = image.copy()
    for p in np.vstack([planes, -planes]):
        if p @ view[2] < -0.3:
            continue
        cosine = normals @ p
        near = np.flatnonzero(cosine > np.cos(1.6 * size + 3 * edge))
        q = normals[near]
        up = pole - (pole @ p) * p
        if np.linalg.norm(up) < 1e-6:
            up = view[1] - (view[1] @ p) * p
        up /= np.linalg.norm(up)
        right = np.cross(up, p)
        angle = np.arccos(np.clip(cosine[near], -1, 1))
        k = angle / np.maximum(np.sin(angle), 1e-9)  # tangent plane, true lengths
        d = SHAPES[shape](k * (q @ right) / size, k * (q @ up) / size) * size
        for width, c in ((edge, INK), (0.0, colour)):
            a = np.clip((width - d) / soft[near] + 0.5, 0, 1)[:, None]
            image[near] = image[near] * (1 - a) + c * a
    return image


def main():
    """Search, draw the sphere and save the image."""
    result = CRITERION.critical_plane(STRESSES, STRAIN_RANGE, return_candidates=True)
    chunk = _prepare([STRESSES], [STRAIN_RANGE])
    (_, branch), = CRITERION._branches(chunk)
    assert len(branch) == 1  # the first load case dominates the second: one branch, so two curves tell it all
    R = chunk.R[0]
    planes, principal = stationary_planes(result.candidates, branch, R)
    view = camera(result.normal, R[:, 2])
    pole = R[:, np.argmax(np.abs(view[1] @ R))]  # the principal direction closest to the vertical of the picture
    pole = pole * np.sign(pole @ view[1])

    u = (np.arange(SIZE) + 0.5) / SIZE * 2 * SPAN - SPAN
    X, Y = np.meshgrid(u, u)
    rho = np.hypot(X, Y)
    Z = np.sqrt(np.clip(1 - rho**2, 0, None))
    normals = unit(np.stack([X, Y, Z], axis=-1).reshape(-1, 3) @ view)  # beyond the rim: the rim itself
    soft = (2 * SPAN / SIZE / np.maximum(Z, 0.12)).ravel()  # one pixel, as an angle on the surface

    damage = np.concatenate([CRITERION.damage(n, STRESSES, STRAIN_RANGE) for n in np.array_split(normals, 20)])
    low = damage.min()  # dark at the smallest value, light at the largest (the parameter is negative on some planes)
    shade = np.clip((damage - low) / (result.damage - low), 0, 1)
    image = SURFACE(shade)[:, :3] * (1 - DIMMING * (1 - Z.ravel()) ** 2)[:, None]
    first, second = zero_curves(lambda n: tuple(branch.vector((n @ R)[None])[0][:, :2].T))
    image = paint(paint(image, normals, soft, second, MINT), normals, soft, first, CYAN)
    for kind, at in (("principal", principal), ("stationary", planes), ("critical", result.normal[None])):
        image = mark(image, normals, soft, view, pole, at, kind)

    alpha = np.clip((1 - rho) * SIZE / (2 * SPAN) + 0.5, 0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(OUT, np.dstack([np.clip(image.reshape(SIZE, SIZE, 3), 0, 1), alpha]), origin="lower")
    print(result, f"{len(planes)} stationary planes", OUT, sep="\n")


if __name__ == "__main__":
    main()
