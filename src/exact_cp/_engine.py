"""Numerical core: stationarity polynomials in a chart, FFT resultant, roots, refinement, circle candidates.

Everything works on a *batch of branches*. A branch is the damage parameter of one material point with every maximum
over the load cases replaced by the value of one load case (Sections 2.2 and 2.5 of the paper). All branches of all
points of a batch share the criterion, hence the polynomial degrees, so every step is one vectorized numpy call: the
Sylvester determinants, the inverse FFTs, the companion-matrix eigenvalues (batched LAPACK) and the Gauss-Newton steps.

Conventions. Vectors ``n`` are arrays of shape (B, M, 3), possibly complex, one row of M points per branch; every
product is bilinear (no complex conjugation), so the same code evaluates polynomials at real and complex points. A
branch lives in the principal frame of its range tensor, where that tensor is diagonal.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

IMAG_TOL = 0.05  # a root z counts as real when |Im z| < IMAG_TOL (1 + |z|); a spurious root costs one evaluation
TAIL_TOL = 1e-9  # relative size of the resultant coefficients beyond the degree bound that triggers a second solve
LEAD_TOL = 1e-13  # a leading coefficient below this fraction of the largest one is dropped: the degree is lowered
PERTURB = 3e-5  # size of the perturbation of the stress tensor in that second solve
NEWTON_STEPS = 3
CHEB_HALF_WIDTH = 1.1  # Chebyshev route: real roots x in [-1.1, 1.1]; the margin covers planes on a chart boundary
CHEB_EXTRA = 16  # Chebyshev route: samples beyond delta + 1, whose coefficients must vanish to rounding
CHEB_TAIL_TOL = 1e-6  # Chebyshev route: larger tails mark a (nearly) vanishing resultant; generic data stay below 1e-9
CHEB_NEWTON_STEPS = 10  # the roots of a high-degree resultant can start 1e-2 away; Gauss-Newton needs a few more steps
# Axes of the principal frame used as (x, y, z) in each chart; every plane has |x|, |y| <= 1 in one of them.
CHARTS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
# Fixed symmetric direction with no structure, so that the perturbation breaks every symmetry of the data.
PERTURB_DIRECTION = np.array([[0.61, -0.83, 0.29], [-0.83, -0.47, 0.97], [0.29, 0.97, 0.73]])


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Scalar product over the last axis, without complex conjugation (a reduction over an axis of three is slow)."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product over the last axis, without the overhead of np.cross on small arrays."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.result_type(a, b))
    out[..., 0] = a1 * b2 - a2 * b1
    out[..., 1] = a2 * b0 - a0 * b2
    out[..., 2] = a0 * b1 - a1 * b0
    return out


def matvec(M: np.ndarray, n: np.ndarray) -> np.ndarray:
    """M n for symmetric M of shape (B, 3, 3) and n of shape (B, ..., 3)."""
    return np.einsum("bij,b...j->b...i", M, n)


def is_real(z: np.ndarray) -> np.ndarray:
    """True where a root is finite and close enough to the real axis to be tried as a real one (see IMAG_TOL)."""
    return np.isfinite(z) & (np.abs(z.imag) < IMAG_TOL * (1.0 + np.abs(z)))


@dataclass(frozen=True)
class Branches:
    """Stationarity polynomials of a batch of branches, each in the principal frame of its range tensor.

    kind "A": ``model(d, S, n)`` returns P(n), homogeneous of degree ``hdeg``, with P . n = 0 (Eq. P of the paper); the
    chart polynomials are P_1 and P_2.
    kind "B": ``model`` returns (a, v, r) with b = v x n, so that stationarity reads a = -rho b with rho^2 = r; the chart
    polynomials are a . v and |a|^2 - r |b|^2 (Eq. TN with the factor n . n of T dropped).

    ``d`` (B, 3): principal values of the (scaled) range tensor; ``S`` (B, 3, 3): the (scaled) symmetric matrix of the
    load case; ``T`` (B, 3, 3), optional: a second (scaled) tensor beneath the radical, passed to the model as its last
    argument. ``m1``, ``m2``: degrees in y of the chart polynomials; ``delta``: bound on the degree of their resultant.
    ``nu_div``: power of n . n that divides a . v exactly beyond the factor of T already dropped (removed at the
    samples, which avoid the cone n . n = 0). ``route``: "fft" (roots of unity, all roots) or "chebyshev" (real roots
    in [-CHEB_HALF_WIDTH, CHEB_HALF_WIDTH], stable for the large degrees of MKBM, modified SWT and generalized strain
    energy; the three charts make |x|, |y| <= 1 enough). ``cases`` (B, k), optional: the load cases of its point that
    each branch stands for; the engine only carries them along.
    """

    kind: str
    d: np.ndarray
    S: np.ndarray
    model: object
    m1: int
    m2: int
    delta: int
    hdeg: int
    T: np.ndarray | None = None
    nu_div: int = 0
    route: str = "fft"
    cases: np.ndarray | None = None

    def __len__(self) -> int:
        """Number of branches."""
        return len(self.d)

    def take(self, idx) -> "Branches":
        """The branches selected by an index, a slice or an index array."""
        return replace(self, d=self.d[idx], S=self.S[idx], T=None if self.T is None else self.T[idx],
                       cases=None if self.cases is None else self.cases[idx])

    def in_chart(self, perm) -> "Branches":
        """The same branches with the principal axes permuted, so that the last one is the z axis of the chart."""
        p = list(perm)
        T = None if self.T is None else self.T[:, p][:, :, p]
        return replace(self, d=self.d[:, p], S=self.S[:, p][:, :, p], T=T)

    def perturbed(self, eps: float) -> "Branches":
        """The branches with their tensors moved by ``eps`` along a fixed direction without symmetries."""
        T = None if self.T is None else self.T + eps * PERTURB_DIRECTION[::-1, ::-1]
        return replace(self, S=self.S + eps * PERTURB_DIRECTION, T=T)

    def vector(self, n):
        """The model at the points n: P for kind "A", (a, v, r) for kind "B"."""
        if self.T is None:
            return self.model(self.d[:, None, :], self.S, n)
        return self.model(self.d[:, None, :], self.S, n, self.T)

    def chart_polys(self, X, Y):
        """(p1, p2) at the points (X, Y, 1); X and Y of shape (B, M)."""
        n = np.stack([X, Y, np.ones_like(X)], axis=-1)
        if self.kind == "A":
            P = self.vector(n)
            return P[..., 0], P[..., 1]
        a, v, r = self.vector(n)
        b = cross(v, n)
        p1 = dot(a, v)
        if self.nu_div:
            p1 = p1 / dot(n, n) ** self.nu_div
        return p1, dot(a, a) - r * dot(b, b)

    def circle_polys(self, t):
        """Polynomials in t whose real roots hold the stationary points on the circle n = (1, t, 0); t of shape (B, M)."""
        n = np.stack([np.ones_like(t), t, np.zeros_like(t)], axis=-1)
        if self.kind == "A":
            return [self.vector(n)[..., 2]]
        a, v, r = self.vector(n)
        b = cross(v, n)
        # the squared equation, and the roots of a_z and b_z for the cases where it vanishes identically
        return [a[..., 2] ** 2 - r * b[..., 2] ** 2, a[..., 2], b[..., 2]]


# ---------------------------------------------------------------- batched univariate helpers
def unit_nodes(size: int) -> np.ndarray:
    """The ``size`` complex roots of unity, counterclockwise from 1."""
    return np.exp(2j * np.pi * np.arange(size) / size)


def batch_roots(coeffs: np.ndarray) -> np.ndarray:
    """Roots of many polynomials given by ascending coefficients (R, deg + 1): an array (R, deg), padded with NaN.

    Leading coefficients below LEAD_TOL of the largest coefficient of their row are dropped, which lowers the degree
    of that row. On the unit disc the polynomial changes by rounding only, so the roots there stay; the roots that go
    lie outside it, and those planes belong to another chart or to the eigenvectors. A polynomial with every root in
    the unit disc keeps its leading coefficient: the others are at most a binomial coefficient times it, below
    1 / LEAD_TOL up to degree 46 (the largest degree here is 36). Standing in for a vanishing leading coefficient
    with a tiny number instead ruins the companion matrix: clustered roots moved by 5e-3. Rows are grouped by degree,
    one batched eigenvalue call per group. An identically vanishing polynomial gives NaN.
    """
    c = np.asarray(coeffs)
    c = c.astype(np.result_type(c.dtype, np.float64), copy=False)
    R, n1 = c.shape
    roots = np.full((R, max(n1 - 1, 0)), np.nan, dtype=complex)
    if n1 < 2 or R == 0:
        return roots
    with np.errstate(all="ignore"):
        mod = np.abs(c)
        scale = mod.max(axis=1)
        big = mod > LEAD_TOL * scale[:, None]
    ok = np.isfinite(scale) & (scale > 0)
    deg = np.where(ok, n1 - 1 - np.argmax(big[:, ::-1], axis=1), 0)
    for n in np.unique(deg):
        if n < 1:
            continue
        rows = np.flatnonzero(deg == n)
        cr = c[rows, :n + 1]
        A = np.zeros((rows.size, n, n), dtype=c.dtype)  # real coefficients: real companion, much cheaper eigenvalues
        A[:, 0, :] = -cr[:, n - 1::-1] / cr[:, n:n + 1]
        if n > 1:
            A[:, np.arange(1, n), np.arange(n - 1)] = 1.0
        roots[rows, :n] = np.linalg.eigvals(A)
    return roots


def real_pairs(roots: np.ndarray):
    """(row index, real root) of every root that passes the (deliberately loose) test for being real."""
    rows, cols = np.nonzero(is_real(roots))
    return rows, roots[rows, cols].real


def unit_scale(c: np.ndarray) -> np.ndarray:
    """Coefficients (B, M, m + 1) of one chart polynomial divided by their largest modulus, branch by branch.

    The roots do not change. A Sylvester determinant multiplies m1 + m2 entries, so when one term of the parameter
    dwarfs the other (a normal term 1e9 times the shear term) it overflowed, and the branch lost its candidates.
    """
    with np.errstate(all="ignore"):
        s = np.abs(c).max(axis=(1, 2), keepdims=True)
    return c / np.where(np.isfinite(s) & (s > 0), s, 1.0)


def branch_bytes(br: Branches) -> int:
    """About the peak memory of one branch in a chart solve: three times its Sylvester matrices (measured 2.7 to 3.2)."""
    size = (br.m1 + br.m2) ** 2
    if br.route == "chebyshev":
        return 3 * (br.delta + 1 + CHEB_EXTRA) * size * 8
    K = 1 << int(np.floor(np.log2(br.delta + 1)) + 1)
    return 3 * (K // 2 + 1) * size * 16


def coefficients_in_y(br: Branches, x: np.ndarray):
    """Coefficients (ascending in y) of p1(x, .) and p2(x, .); x of shape (B, M); results (B, M, m + 1)."""
    # Both polynomials are sampled at the same nodes, as many as the larger degree needs: the coefficients of the
    # other one beyond its degree come out as rounding and are left out.
    size = max(br.m1, br.m2) + 1
    # With a division by n . n the nodes are rotated off the points y = +-i where it could vanish
    theta = 0.37 * 2 * np.pi / size if br.nu_div else 0.0
    y = unit_nodes(size) * np.exp(1j * theta)
    X = np.repeat(x, size, axis=1)
    Y = np.broadcast_to(np.tile(y, x.shape[1]), X.shape)
    out = []
    for vals, m in zip(br.chart_polys(X, Y), (br.m1, br.m2)):
        c = np.fft.fft(vals.reshape(len(br), x.shape[1], size), axis=-1)[..., :m + 1] / size
        if theta:
            c = c * np.exp(-1j * theta * np.arange(m + 1))
        out.append(c)
    return out


# ---------------------------------------------------------------- chart solve
def fft_chart_points(br: Branches):
    """(branch index, x, y) candidates of p1 = p2 = 0 in the chart, the relative tail of each resultant, and the
    branches to solve again with perturbed data (tail above TAIL_TOL).

    The resultant is sampled at K roots of unity (K the smallest power of two above delta + 1) and its coefficients
    recovered by an inverse FFT. Every real y of either p1(x_r, .) or p2(x_r, .) is kept: requiring the two lists to agree
    would lose planes, since a double root moves by the square root of the rounding error on x_r.
    """
    B, m1, m2 = len(br), br.m1, br.m2
    K = 1 << int(np.floor(np.log2(br.delta + 1)) + 1)
    # The polynomials have real coefficients, so R(conj x) = conj R(x): only nodes k = 0..K/2 need determinants.
    H = K // 2 + 1
    xk = np.broadcast_to(np.exp(-2j * np.pi * np.arange(H) / K), (B, H))
    a, b = (unit_scale(c) for c in coefficients_in_y(br, xk))
    M = np.zeros((B, H, m1 + m2, m1 + m2), dtype=complex)
    for i in range(m2):
        M[:, :, i, i:i + m1 + 1] = a[..., ::-1]
    for i in range(m1):
        M[:, :, m2 + i, i:i + m2 + 1] = b[..., ::-1]
    with np.errstate(all="ignore"):
        half = np.linalg.det(M)
        coeffs = np.fft.irfft(half, n=K, axis=1)  # same as ifft of the full Hermitian-symmetric sequence
    finite = np.isfinite(coeffs).all(axis=1)
    coeffs = np.where(finite[:, None], coeffs, 0.0)
    peak = np.abs(coeffs).max(axis=1)
    with np.errstate(all="ignore"):
        tail = np.where(peak > 0, np.abs(coeffs[:, br.delta + 1:]).max(axis=1) / peak, np.inf)

    redo = tail > TAIL_TOL
    rows, xr = real_pairs(batch_roots(coeffs[:, :br.delta + 1]))
    if rows.size == 0:
        return np.empty(0, int), np.empty(0), np.empty(0), tail, redo
    sub = br.take(rows)
    ar, bcoef = coefficients_in_y(sub, xr[:, None].astype(complex))
    idx, xs, ys = [], [], []
    for c in (ar[:, 0, :].real, bcoef[:, 0, :].real):
        r_rows, yr = real_pairs(batch_roots(c))
        idx.append(rows[r_rows])
        xs.append(xr[r_rows])
        ys.append(yr)
    return np.concatenate(idx), np.concatenate(xs), np.concatenate(ys), tail, redo


def colleague_roots(coeffs: np.ndarray) -> np.ndarray:
    """Roots of many Chebyshev series (R, n + 1), each trimmed of its negligible highest coefficients.

    The colleague matrix of a Chebyshev series has the roots as eigenvalues; for roots in [-1, 1] this is stable even at
    high degree, unlike the companion matrix of the monomial coefficients. Rows are grouped by their trimmed degree so
    that each group goes to one batched eigenvalue call. Returns (R, n) with NaN padding.
    """
    R, n1 = coeffs.shape
    out = np.full((R, max(n1 - 1, 0)), np.nan, dtype=complex)
    scale = np.abs(coeffs).max(axis=1, keepdims=True)
    big = np.abs(coeffs) > 1e-13 * np.maximum(scale, 1e-300)
    deg = np.where(big.any(axis=1), n1 - 1 - np.argmax(big[:, ::-1], axis=1), 0)
    for n in np.unique(deg):
        rows = np.flatnonzero(deg == n)
        if n < 1:
            continue
        c = coeffs[rows, :n + 1]
        A = np.zeros((rows.size, n, n))
        if n == 1:
            out[rows, 0] = -c[:, 0] / c[:, 1]
            continue
        A[:, 0, 1] = 1.0
        i = np.arange(1, n - 1)
        A[:, i, i - 1] = 0.5
        A[:, i, i + 1] = 0.5
        A[:, n - 1, n - 2] = 0.5
        A[:, n - 1, :] -= c[:, :n] / (2.0 * c[:, n:n + 1])
        ok = np.isfinite(A).all(axis=(1, 2))
        if ok.any():
            out[rows[ok], :n] = np.linalg.eigvals(A[ok])
    return out


def cheb_chart_points(br: Branches):
    """(branch index, x, y) candidates with x in [-CHEB_HALF_WIDTH, CHEB_HALF_WIDTH], the relative tail of each
    resultant, and the branches to solve again with perturbed data (tail above CHEB_TAIL_TOL).

    The resultant, of degree at most delta, is sampled at delta + 1 + CHEB_EXTRA Chebyshev points of the interval (real
    x, so real Sylvester determinants); its Chebyshev coefficients follow from a cosine transform and the real roots in
    the interval from the colleague matrix of the first delta + 1. The coefficients beyond delta must vanish to
    rounding; the returned tail (their size relative to the largest) marks a resultant that vanishes identically, or
    nearly so, when it exceeds CHEB_TAIL_TOL.
    """
    B, m1, m2 = len(br), br.m1, br.m2
    Nc = br.delta + 1 + CHEB_EXTRA
    theta = np.pi * (np.arange(Nc) + 0.5) / Nc
    xs = CHEB_HALF_WIDTH * np.cos(theta)
    a, b = (unit_scale(c.real) for c in coefficients_in_y(br, np.broadcast_to(xs.astype(complex), (B, Nc))))
    M = np.zeros((B, Nc, m1 + m2, m1 + m2))
    for i in range(m2):
        M[:, :, i, i:i + m1 + 1] = a[..., ::-1]
    for i in range(m1):
        M[:, :, m2 + i, i:i + m2 + 1] = b[..., ::-1]
    with np.errstate(all="ignore"):
        vals = np.linalg.det(M)
    vals = np.where(np.isfinite(vals), vals, 0.0)
    C = np.cos(np.outer(np.arange(Nc), theta))  # C[j, k] = T_j(t_k)
    cheb = vals @ C.T * (2.0 / Nc)
    cheb[:, 0] /= 2.0
    peak = np.abs(cheb).max(axis=1)
    with np.errstate(all="ignore"):
        tail = np.where(peak > 0, np.abs(cheb[:, br.delta + 1:]).max(axis=1) / peak, np.inf)
    redo = tail > CHEB_TAIL_TOL
    roots = colleague_roots(cheb[:, :br.delta + 1])
    ok = is_real(roots) & (np.abs(roots.real) <= 1.0 + 1e-9)
    rows, cols = np.nonzero(ok)
    xr = CHEB_HALF_WIDTH * roots[rows, cols].real
    if rows.size == 0:
        return np.empty(0, int), np.empty(0), np.empty(0), tail, redo
    sub = br.take(rows)
    ar, bcoef = coefficients_in_y(sub, xr[:, None].astype(complex))
    idx, xo, yo = [], [], []
    for c in (ar[:, 0, :].real, bcoef[:, 0, :].real):
        r_rows, yr = real_pairs(batch_roots(c))
        # every plane has |x|, |y| <= 1 in one of the three charts, so a root outside the window belongs to another
        keep = np.abs(yr) <= CHEB_HALF_WIDTH
        idx.append(rows[r_rows[keep]])
        xo.append(xr[r_rows[keep]])
        yo.append(yr[keep])
    return np.concatenate(idx), np.concatenate(xo), np.concatenate(yo), tail, redo


def polish(br: Branches, idx: np.ndarray, xs: np.ndarray, ys: np.ndarray, steps: int = NEWTON_STEPS):
    """Gauss-Newton on (p1, p2) from each point; the points that stay finite, as (branch index, x, y)."""
    x, y = gauss_newton(br, idx, xs, ys, steps)
    keep = np.isfinite(x) & np.isfinite(y)
    return idx[keep], x[keep], y[keep]


def polish_normals(br: Branches, idx: np.ndarray, n: np.ndarray, chart: np.ndarray,
                   steps: int = NEWTON_STEPS) -> np.ndarray:
    """Gauss-Newton from the planes n (C, 3) of the branches ``idx``, each in the chart that found it (``chart``,
    an index of CHARTS; negative for a plane of a coordinate circle, which is left out). Unit normals (C, 3) in the
    principal frame, NaN where the iteration fails or was not run."""
    out = np.full(n.shape, np.nan)
    for k, perm in enumerate(CHARTS):
        rows = np.flatnonzero(chart == k)
        if rows.size == 0:
            continue
        m = n[rows][:, list(perm)]
        x, y = gauss_newton(br.in_chart(perm), idx[rows], m[:, 0] / m[:, 2], m[:, 1] / m[:, 2], steps)
        pts = np.stack([x, y, np.ones_like(x)], axis=1)
        out[rows[:, None], list(perm)] = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    return out


def gauss_newton(br: Branches, idx: np.ndarray, xs: np.ndarray, ys: np.ndarray, steps: int = NEWTON_STEPS):
    """Gauss-Newton on (p1, p2) from each point (x, y) of the branches ``idx``: the final x and y.

    The 2x2 step is the Levenberg-Marquardt one, (J^T J + lambda I)^-1 J^T f with lambda = 1e-20 |J|^2, in closed form:
    the Newton step where J is regular, close to the minimum-norm step where J is singular (on a curve of roots).
    """
    sub = br.take(idx)
    x, y = xs.astype(float)[:, None].copy(), ys.astype(float)[:, None].copy()
    h = 1e-30  # complex step: exact first derivatives of a polynomial
    with np.errstate(all="ignore"):
        for _ in range(steps):
            p1x, p2x = sub.chart_polys(x + 1j * h, y + 0j)
            p1y, p2y = sub.chart_polys(x + 0j, y + 1j * h)
            f1, f2 = p1x.real[:, 0], p2x.real[:, 0]  # the real part of a complex-step evaluation is the value
            a, b = p1x.imag[:, 0] / h, p1y.imag[:, 0] / h  # J = [[a, b], [c, d]]
            c, d = p2x.imag[:, 0] / h, p2y.imag[:, 0] / h
            g11, g12, g22 = a * a + c * c, a * b + c * d, b * b + d * d
            lam = 1e-20 * (g11 + g22)
            g11, g22 = g11 + lam, g22 + lam
            r1, r2 = a * f1 + c * f2, b * f1 + d * f2  # J^T f
            det = g11 * g22 - g12 * g12
            dx, dy = (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det
            ok = np.isfinite(dx) & np.isfinite(dy)
            x[ok, 0] -= dx[ok]
            y[ok, 0] -= dy[ok]
    return x[:, 0], y[:, 0]


def circle_points(br: Branches):
    """(branch index, t) of the stationary candidates on the circle n_z = 0 of the chart, as n = (1, t, 0)."""
    size = 2 * br.hdeg + 1  # above the degree of every circle polynomial, so the samples do not alias
    t = np.broadcast_to(unit_nodes(size), (len(br), size))
    idx, ts = [], []
    for values in br.circle_polys(t):
        coeffs = np.fft.fft(values, axis=-1) / size
        scale = np.abs(coeffs).max(axis=1, keepdims=True)
        coeffs = np.where(np.abs(coeffs) < 1e-13 * np.maximum(scale, 1e-300), 0.0, coeffs).real
        r, tr = real_pairs(batch_roots(coeffs))
        idx.append(r)
        ts.append(tr)
    return np.concatenate(idx), np.concatenate(ts)


def branch_candidates(br: Branches, refine: bool = True):
    """(branch index, unit normal in the principal frame) of every candidate of every branch, with two diagnostics per
    branch: the largest relative tail of its resultants over the charts (inf for a resultant that vanishes
    identically) and whether a chart had to be solved again with perturbed data. Last, the chart of each candidate
    (an index of CHARTS, -1 for a plane of a coordinate circle).

    With ``refine`` every chart point comes twice, as found and after Gauss-Newton in its chart; without, as found
    (the caller then refines the ones it keeps with ``polish_normals``)."""
    owners, normals, charts = [], [], []
    tails, resolved = np.zeros(len(br)), np.zeros(len(br), dtype=bool)
    solve = cheb_chart_points if br.route == "chebyshev" else fft_chart_points
    for k, perm in enumerate(CHARTS):
        chart = br.in_chart(perm)
        idx, xs, ys, tail, again = solve(chart)
        tails = np.maximum(tails, np.where(np.isnan(tail), np.inf, tail))
        resolved |= again
        redo = np.flatnonzero(again)
        if redo.size:
            i2, x2, y2, _, _ = solve(chart.take(redo).perturbed(PERTURB))
            idx, xs, ys = np.r_[idx, redo[i2]], np.r_[xs, x2], np.r_[ys, y2]
        if idx.size and refine:
            iq, xq, yq = polish(chart, idx, xs, ys, CHEB_NEWTON_STEPS if br.route == "chebyshev" else NEWTON_STEPS)
            idx, xs, ys = np.r_[idx, iq], np.r_[xs, xq], np.r_[ys, yq]
        ic, tc = circle_points(chart)
        pts = np.r_[np.c_[xs, ys, np.ones_like(xs)], np.c_[np.ones_like(tc), tc, np.zeros_like(tc)]]
        own = np.r_[idx, ic]
        good = np.isfinite(pts).all(axis=1) & (np.abs(pts).max(axis=1) < 1e100)
        pts, own = pts[good], own[good]
        frame = np.zeros_like(pts)
        frame[:, list(perm)] = pts
        owners.append(own)
        normals.append(frame)
        charts.append(np.r_[np.full(idx.size, k), np.full(ic.size, -1)][good])
    n = np.vstack(normals)
    return (np.concatenate(owners), n / np.linalg.norm(n, axis=1, keepdims=True), tails, resolved,
            np.concatenate(charts))
