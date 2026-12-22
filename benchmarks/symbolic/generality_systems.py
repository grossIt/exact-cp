"""Polynomial stationarity systems for critical-plane criteria.

Companion to ``docs/generality-notes.md``. Given a criterion written as a homogeneous damage function
``D_h(n)`` of a vector ``n = (X, Y, Z)`` (equal to the damage parameter on the unit sphere), this module
builds the two bivariate polynomials in the chart ``(x, y) = (X/Z, Y/Z)`` whose common real roots contain
every critical plane with ``Z != 0``:

* class A (no radical, or a single radical as a factor): the first two components of
  ``grad D_h x n`` (the construction of the paper's Theory section);
* class B (``D_h = Phi + rho * Psi`` with ``rho**2 = R`` polynomial): the parallelism and norm conditions
  obtained by eliminating ``rho``.

Everything is exact (``sympy`` rationals). Dependencies: numpy, scipy, sympy.
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.optimize import linear_sum_assignment

X, Y, Z = sp.symbols("X Y Z", real=True)
x, y = sp.symbols("x y", real=True)
rho = sp.Symbol("rho", positive=True)
NV = sp.Matrix([X, Y, Z])
NN = X**2 + Y**2 + Z**2

GRID_STEP = 0.5               # degrees, dense sphere grid used as ground truth
IMAG_TOL = 0.05               # a root is taken as real if |Im z| < IMAG_TOL (1 + |z|); a spurious one costs one evaluation

KAPPA = sp.Rational(2, 15)   # k_FS / sigma_y with sigma_y = 3 (stresses in units of 100 MPa)
K_FIN = sp.Rational(1, 4)
A_MSWT = sp.Rational(1, 2)
A_CS, B_CS = sp.Rational(1, 1), sp.Rational(1, 2)


# ---------------------------------------------------------------- symbolic building blocks
def q(M):
    """Quadratic form n^T M n (degree 2 in n)."""
    return sp.expand((NV.T * M * NV)[0])


def rr(M):
    """nn (n^T M^2 n) - (n^T M n)^2: squared shear range of tensor M times nn^2 (degree 4)."""
    return sp.expand(NN * q(M * M) - q(M) ** 2)


def grad(f):
    return sp.Matrix([sp.diff(f, v) for v in (X, Y, Z)])


def _chart(e):
    return sp.expand(e.subs(Z, 1).subs({X: x, Y: y}))


def strip_nn(e):
    """Divide out the factor x^2 + y^2 + 1 (the isotropic cone nn = 0, no real points)."""
    P = sp.Poly(e, x, y)
    if P.is_zero:  # e.g. p1 == 0 under axisymmetric data
        return sp.Integer(0)
    cone = sp.Poly(1 + x**2 + y**2, x, y)
    while True:
        quotient, remainder = sp.div(P, cone)
        if remainder.is_zero:
            P = quotient
        else:
            return P.as_expr()


def system(D_h, R=None):
    """Return ([E1, E2], label): bivariate polynomials whose common roots are the critical planes."""
    if R is None:
        P = grad(D_h).cross(NV)
        return [strip_nn(_chart(P[0])), strip_nn(_chart(P[1]))], "A"
    if sp.expand(R) == 0:
        # Hydrostatic loading: rho == 0 identically on the entire sphere
        A0 = D_h.subs(rho, 0)
        if A0 == 0:
            return [sp.Integer(0), sp.Integer(0)], "Hydrostatic (zero)"
        P = grad(A0).cross(NV)
        return [strip_nn(_chart(P[0])), strip_nn(_chart(P[1]))], "A (hydrostatic Pi)"
    A0 = D_h.subs(rho, 0)
    A1 = sp.diff(D_h, rho)
    even = 2 * R * grad(A1) + A1 * grad(R)
    odd = 2 * grad(A0)
    if A0 == 0:                      # D = rho * Psi: the radical is cleared by multiplication
        P = even.cross(NV)
        return [strip_nn(_chart(P[0])), strip_nn(_chart(P[1]))], "A (rho * Psi)"
    a, b = even.cross(NV), odd.cross(NV)
    if all(sp.expand(c) == 0 for c in b):  # A0 is constant on the sphere (e.g. S = s I): type A up to an offset
        return [strip_nn(_chart(a[0])), strip_nn(_chart(a[1]))], "A (constant Pi)"
    T = sp.expand(NV.dot(a.cross(b)))                 # the two vectors are parallel
    N = sp.expand(a.dot(a) - R * b.dot(b))            # their lengths match (rho^2 = R)
    if T == 0 and N == 0:  # one of Pi +- rho Psi is constant on the sphere: type A up to an offset
        return [strip_nn(_chart(a[0])), strip_nn(_chart(a[1]))], "A (Pi proportional to rho Psi)"
    return [strip_nn(_chart(T)), strip_nn(_chart(N))], "B"


t_sub = sp.Symbol("t", real=True)


def circle_candidates(D_h, R=None, plane: str = "Z") -> list[np.ndarray]:
    """Exact 1D stationary candidates along a coordinate great circle (plane == 'Z', 'X', or 'Y').

    Solves in-plane stationarity d(g)/d(phi) = 0 via univariate polynomial roots in t = tan(phi).
    If the shear range vanishes identically on the circle (R == 0, degenerate circle of eigenvectors):
    - for type A (A0 == 0), the parameter vanishes identically (g == 0);
    - for type B (A0 != 0), g == A0 = Pi(n) is smooth and in-plane stationarity d(Pi)/d(phi) = 0
      reduces to the roots of b_k(n) = 0.
    """
    if plane == "Z":
        subs_t = {X: 1, Y: t_sub, Z: 0}
        dir_inf = np.array([0.0, 1.0, 0.0])
        idx = 2
    elif plane == "X":
        subs_t = {X: 0, Y: 1, Z: t_sub}
        dir_inf = np.array([0.0, 0.0, 1.0])
        idx = 0
    elif plane == "Y":
        subs_t = {X: 1, Y: 0, Z: t_sub}
        dir_inf = np.array([0.0, 0.0, 1.0])
        idx = 1
    else:
        raise ValueError(f"Unknown plane: {plane}")

    cands = [dir_inf]
    if R is None:
        P = grad(D_h).cross(NV)
        eq = sp.expand(P[idx].subs(subs_t))
    else:
        A0 = D_h.subs(rho, 0)
        A1 = sp.diff(D_h, rho)
        even = 2 * R * grad(A1) + A1 * grad(R)
        odd = 2 * grad(A0)
        if A0 == 0:
            P = even.cross(NV)
            eq = sp.expand(P[idx].subs(subs_t))
        else:
            R_sub = sp.expand(R.subs(subs_t))
            b = odd.cross(NV)
            bz = sp.expand(b[idx].subs(subs_t))
            if R_sub == 0:
                eq = bz
            else:
                a = even.cross(NV)
                az = sp.expand(a[idx].subs(subs_t))
                eq = sp.expand(az**2 - R_sub * bz**2)
                if eq == 0:
                    # a_k = +rho b_k or a_k = -rho b_k on each arc. On an arc with the sign of stationarity g is
                    # constant; on an arc with the other sign, dg/dphi is proportional to a_k, so its roots
                    # hold the stationary points that the squared equation can no longer show.
                    eq = az

    if eq == 0:
        return cands

    poly = sp.Poly(eq, t_sub)
    roots = np.roots([float(c) for c in poly.all_coeffs()])
    for r in roots:
        if abs(r.imag) < IMAG_TOL * (1 + abs(r)):
            tr = float(r.real)
            if plane == "Z":
                v = np.array([1.0, tr, 0.0])
            elif plane == "X":
                v = np.array([0.0, 1.0, tr])
            elif plane == "Y":
                v = np.array([1.0, 0.0, tr])
            cands.append(v / np.linalg.norm(v))
    return cands


def great_circle_candidates(D_h, u: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
    """Stationary points of the polynomial part of D_h on the great circle spanned by orthonormal u, v.

    Used on a circle of eigenvectors of a second tensor beneath the radical, where rho vanishes and the branch
    function reduces to its polynomial part. The circle has any orientation in the principal frame of D.
    """
    A0 = D_h.subs(rho, 0) if D_h.has(rho) else D_h
    cands = [v.copy()]
    if sp.expand(A0) == 0:
        return cands
    us, vs = sp.Matrix(u.tolist()), sp.Matrix(v.tolist())
    point = us + t_sub * vs
    subs_t = {X: point[0], Y: point[1], Z: point[2]}
    eq = sp.expand(grad(A0).subs(subs_t).dot(vs - t_sub * us))
    coeffs = [float(c) for c in sp.Poly(eq, t_sub).all_coeffs()] if eq != 0 else []
    coeffs = np.trim_zeros(np.where(np.abs(coeffs) < 1e-12 * np.max(np.abs(coeffs), initial=0.0), 0.0, coeffs), "f")
    for r in np.roots(coeffs) if len(coeffs) > 1 else []:
        if abs(r.imag) < IMAG_TOL * (1 + abs(r)):
            w = u + float(r.real) * v
            cands.append(w / np.linalg.norm(w))
    return cands


def second_tensor_candidates(D_h, M) -> list[np.ndarray]:
    """Eigenvectors of a second tensor beneath the radical, and the circle of a repeated eigenvalue."""
    w, V = np.linalg.eigh(to_np(M))
    cands = [V[:, j] for j in range(3)]
    tol = 1e-9 * max(np.abs(w).max(), 1.0)
    if abs(w[0] - w[1]) < tol and abs(w[1] - w[2]) >= tol:
        cands.extend(great_circle_candidates(D_h, V[:, 0], V[:, 1]))
    elif abs(w[1] - w[2]) < tol and abs(w[0] - w[1]) >= tol:
        cands.extend(great_circle_candidates(D_h, V[:, 1], V[:, 2]))
    return cands


def boundary_and_degenerate_candidates(D_h, R=None, D_mat=None, second_tensors=()) -> list[np.ndarray]:
    """Pool principal directions, equator planes, degenerate circles and the eigenvectors of second tensors."""
    cands = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    # Equator Z = 0 (boundary of chart)
    cands.extend(circle_candidates(D_h, R, plane="Z"))

    # If any eigenvalues coincide, add the 1D circle of eigenvectors in that coordinate plane
    if D_mat is not None:
        d1, d2, d3 = float(D_mat[0, 0]), float(D_mat[1, 1]), float(D_mat[2, 2])
        tol = 1e-6
        if abs(d2 - d3) < tol:
            cands.extend(circle_candidates(D_h, R, plane="X"))
        if abs(d1 - d3) < tol:
            cands.extend(circle_candidates(D_h, R, plane="Y"))
    for M in second_tensors:
        cands.extend(second_tensor_candidates(D_h, M))
    if D_mat is not None:
        cands.extend(cone_candidates(D_mat))
    return cands


def cone_candidates(D_mat) -> list[np.ndarray]:
    """Both planes of the cone n^T D n = 0 in each principal coordinate plane where it is real (principal values of
    opposite sign), as in the paper and the package. Criteria with a term |Delta eps_nn| have a kink there, and with a
    factor of |Delta eps_nn| that is negative (compressive SWT, MKBM with sigma_nn,max < -sigma_y) the maximum sits on
    the cone. Harmless for the other criteria: the true damage parameter is evaluated on every candidate."""
    d = [float(D_mat[i, i]) for i in range(3)]
    out = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if d[i] * d[j] < 0:
            for sign in (1.0, -1.0):
                v = np.zeros(3)
                v[i], v[j] = np.sqrt(abs(d[j])), sign * np.sqrt(abs(d[i]))
                out.append(v / np.linalg.norm(v))
    return out


def transition_polys(D_h, R, D_mat, stress_tensors=()) -> list:
    """Chart polynomials whose zeros bound the arcs of a common factor h: the cone n^T D n = 0, the components of
    b, where the sign in a = -+ rho b can change, and the normal stress of a squared parameter (Carpinteri-Spagnoli)."""
    out = [_chart(q(D_mat))] + [_chart(q(M)) for M in stress_tensors]
    if R is not None and sp.expand(R) != 0:
        A0 = D_h.subs(rho, 0)
        if A0 != 0:
            b = (2 * grad(A0)).cross(NV)
            out += [_chart(c) for c in b if sp.expand(c) != 0]
    return out


def degree_bound(E1, E2):
    """(deg_y E1, deg_y E2, entry-degree bound on deg_x Res_y(E1, E2))."""
    P1, P2 = sp.Poly(E1, y), sp.Poly(E2, y)
    n1, n2 = P1.degree(), P2.degree()

    def profile(P, n):
        out = {}
        for j in range(n + 1):
            cj = P.coeff_monomial(y**j)
            out[j] = sp.Poly(cj, x).degree() if cj != 0 else None
        return out

    a, b = profile(P1, n1), profile(P2, n2)
    N = n1 + n2
    NEG = -10**6
    M = np.full((N, N), NEG, dtype=float)
    for i in range(n2):
        for k in range(n1 + 1):
            if a[n1 - k] is not None:
                M[i, i + k] = a[n1 - k]
    for i in range(n1):
        for k in range(n2 + 1):
            if b[n2 - k] is not None:
                M[n2 + i, i + k] = b[n2 - k]
    r, c = linear_sum_assignment(-M)
    return n1, n2, int(M[r, c].sum())


# ---------------------------------------------------------------- instances and numeric truth
def rand_sym(rng, scale=0.5):
    a = rng.integers(-9, 10, size=(3, 3)).astype(float)
    return sp.nsimplify(sp.Matrix(((a + a.T) / 2 * scale).tolist()), rational=True)


def instance(seed):
    """Range tensor D (principal frame), two stress states S, a second range tensor W."""
    rng = np.random.default_rng(seed)
    return sp.diag(5, 2, -4), [rand_sym(rng), rand_sym(rng)], rand_sym(rng)


def to_np(M):
    return np.array(M.tolist(), dtype=float)


def sphere_grid(step=0.5):
    th = np.radians(np.arange(0, 90 + step, step))
    ps = np.radians(np.arange(0, 360, step))
    T, P = np.meshgrid(th, ps, indexing="ij")
    return np.c_[(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(), np.cos(T).ravel()]


def forms(n, D, S, W):
    """Numeric primitives on unit normals ``n`` (rows)."""
    qf = lambda M: np.einsum("ij,jk,ik->i", n, M, n)

    def s(M):
        # Length of the tangential part of (M n): accurate even where the shear range vanishes
        mn = n @ M
        tang = mn - np.einsum("ij,ij->i", mn, n)[:, None] * n
        return np.sqrt(np.einsum("ij,ij->i", tang, tang))

    F = {"en": qf(D), "s_D": s(D), "sig": [qf(M) for M in S], "s_S": [s(M) for M in S]}
    F["s_W"], F["Wn"], F["WD"] = s(W), qf(W), qf((W @ D + D @ W) / 2)
    return F


# ---------------------------------------------------------------- criteria
# Each criterion returns a list of branches (label, D_h, R, numeric function of forms F). The damage
# parameter is the maximum over branches (positive parts, signs and maxima over load cases).
def _branches_fs(D, S, W):
    qs = [q(M) for M in S]
    out = []
    for i in (0, 1, None):
        qi = 0 if i is None else qs[i]
        out.append((f"FS i={i}", rho * (NN + KAPPA * qi), rr(D),
                    lambda F, i=i: F["s_D"] * (1 + float(KAPPA) * (0.0 if i is None else F["sig"][i]))))
    return out


def _branches_swt(D, S, W):
    qe, qs = q(D), [q(M) for M in S]
    return [(f"SWT i={i} sign={sg}", sg * qe * qs[i], None,
             lambda F, i=i, sg=sg: sg * F["en"] * F["sig"][i]) for i in (0, 1) for sg in (1, -1)]


def _branches_fin(D, S, W):
    qs = [q(M) for M in S]
    return [(f"FIN i={i}", rho / 2 + K_FIN * qs[i], rr(D),
             lambda F, i=i: F["s_D"] / 2 + float(K_FIN) * F["sig"][i]) for i in (0, 1)]


def _branches_mkbm(D, S, W):
    qe, qs = q(D), [q(M) for M in S]
    out = []
    for i in (0, 1, None):
        for sg in (1, -1):
            qi = 0 if i is None else qs[i]
            out.append((f"MKBM i={i} sign={sg}", rho * NN + sg * (NN + qi / 3) * qe / 2, rr(D),
                        lambda F, i=i, sg=sg: F["s_D"] + sg * (1 + (0.0 if i is None else F["sig"][i]) / 3) * F["en"] / 2))
    return out


def _branches_mswt(D, S, W):
    qe, qs = q(D), [q(M) for M in S]
    out = []
    for i in (0, 1, None):
        for sg in (1, -1):
            qi = 0 if i is None else qs[i]
            out.append((f"MSWT i={i} sign={sg}", 2 * A_MSWT * sg * qe * qi + (1 - A_MSWT) * rho, sp.expand(rr(D) * rr(W)),
                        lambda F, i=i, sg=sg: 2 * float(A_MSWT) * sg * F["en"] * (0.0 if i is None else F["sig"][i])
                        + float(1 - A_MSWT) * F["s_D"] * F["s_W"], (W,)))
    return out


def _branches_vse(D, S, W):
    qe, qw = q(D), q(W)
    wd = q((W * D + D * W) / 2)
    return [(f"VSE signs=({s1},{s2})", s1 * qw * qe + s2 * (wd * NN - qw * qe), None,
             lambda F, s1=s1, s2=s2: s1 * F["Wn"] * F["en"] + s2 * (F["WD"] - F["Wn"] * F["en"]))
            for s1 in (1, -1) for s2 in (1, -1)]


def _branches_carspa(D, S, W):
    """Single-tensor form: sigma_max and tau_a taken from the same state (tests lemma L4)."""
    qs = [q(M) for M in S]
    return [(f"CARSPA i={i}", A_CS * qs[i] ** 2 + B_CS * rr(S[i]), None,
             lambda F, i=i: float(A_CS) * F["sig"][i] ** 2 + float(B_CS) * F["s_S"][i] ** 2) for i in (0, 1)]


def _branches_cs(D, S, W):
    """Form of Table 1: normal stress of a load case, shear range of the range tensor W (f^2, no radical)."""
    qs = [q(M) for M in S]
    return [(f"CS i={i}", A_CS * qs[i] ** 2 + B_CS * rr(W), None,
             lambda F, i=i: float(A_CS) * F["sig"][i] ** 2 + float(B_CS) * F["s_W"] ** 2, (), (S[i],)) for i in (0, 1)]


def _branches_mgse(D, S, W):
    qe, qs = q(D), [q(M) for M in S]
    out = []
    for i in (0, 1):
        for j in (0, 1, None):
            for sg in (1, -1):
                qj = 0 if j is None else qs[j]
                out.append((f"MGSE i={i} j={j} sign={sg}", rho + sg * qj * qe / 2, sp.expand(rr(S[i]) * rr(D)),
                            lambda F, i=i, j=j, sg=sg: F["s_S"][i] * F["s_D"]
                            + sg * (0.0 if j is None else F["sig"][j]) * F["en"] / 2, (S[i],)))
    return out


def _pos(v):
    return np.maximum(v, 0.0)


# The damage parameter of Table 1, on forms F. The maximum over the branches above is not always this function: a
# branch with s * n^T D n < 0 and a negative normal stress overshoots it, and the zero-stress branches (i = None) belong
# to the bracket of the modified SWT only; elsewhere they merely add candidates. Compare true maxima through this.
TRUE_DAMAGE = {
    "FS": lambda F: F["s_D"] * (1 + float(KAPPA) * np.max(F["sig"], axis=0)),
    "SWT": lambda F: np.max(F["sig"], axis=0) * np.abs(F["en"]),
    "FIN": lambda F: F["s_D"] / 2 + float(K_FIN) * np.max(F["sig"], axis=0),
    "MKBM": lambda F: F["s_D"] + (1 + np.max(F["sig"], axis=0) / 3) * np.abs(F["en"]) / 2,
    "MSWT": lambda F: 2 * float(A_MSWT) * _pos(np.max(F["sig"], axis=0)) * np.abs(F["en"])
    + float(1 - A_MSWT) * F["s_D"] * F["s_W"],
    "MGSE": lambda F: np.max(F["s_S"], axis=0) * F["s_D"] + np.max(F["sig"], axis=0) * np.abs(F["en"]) / 2,
    "CS": lambda F: float(A_CS) * np.max(F["sig"], axis=0) ** 2 + float(B_CS) * F["s_W"] ** 2,
}

CRITERIA = {
    "FS": ("A", _branches_fs),
    "SWT": ("A", _branches_swt),
    "VSE": ("A", _branches_vse),
    "CARSPA": ("A", _branches_carspa),
    "CS": ("A", _branches_cs),
    "FIN": ("B", _branches_fin),
    "MKBM": ("B", _branches_mkbm),
    "MSWT": ("B", _branches_mswt),
    "MGSE": ("B", _branches_mgse),
}
