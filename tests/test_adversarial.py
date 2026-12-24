"""Edge cases from the adversarial campaigns (2026-11-15, 2026-12-23): structured special tensors, extreme ratios, long
histories.

Each test pins a failure of an earlier version against a closed form, an exact identity or a rigorous one-sided bound,
so no reference solver is needed.
"""
import tracemalloc
import warnings

import numpy as np
import pytest

import exact_cp as ecp
from exact_cp import _base, _engine

TORSION = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
G1 = np.array([[0.7, 0.3, -0.4], [0.3, -0.2, 0.5], [-0.4, 0.5, 0.1]])
G2 = np.array([[-0.3, 0.6, 0.2], [0.6, 0.5, -0.1], [0.2, -0.1, 0.4]])
GD = np.array([[0.9, 0.35, -0.26], [0.35, 0.64, 0.29], [-0.26, 0.29, -0.36]])
GW = np.array([[1.0, -0.2, 0.3], [-0.2, 0.1, 0.45], [0.3, 0.45, -0.7]])


def rotation(seed):
    return np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]


def sample_planes(n=20000):
    i = np.arange(n) + 0.5
    z, phi = i / n, np.pi * (1 + 5 ** 0.5) * i
    s = np.sqrt(1 - z * z)
    return np.c_[s * np.cos(phi), s * np.sin(phi), z]


# ---------------------------------------------------------------- root finder
@pytest.mark.parametrize("split", [1e-2, 7.2e-4, 1e-5])
@pytest.mark.parametrize("padding", [0, 1, 2, 5])
def test_roots_survive_vanishing_leading_coefficients(split, padding):
    """16 t^2 [(t^2 - 1)^2 - s^2 t^2] has the real roots sqrt(1 + s^2/4) +- s/2 next to t = 1. Padding the coefficient
    list with zeros (a formal degree above the true one, as on a coordinate circle, where the polynomial vanishes at
    both eigenvectors) must not blur them: a tiny stand-in for the leading coefficient moved them by 5e-3."""
    P = np.polynomial.polynomial
    q = P.polysub(P.polymul([-1, 0, 1], [-1, 0, 1]), [0, 0, split * split])
    coeffs = np.r_[16 * P.polymul([0, 0, 1], q), np.zeros(padding)][None]
    roots = _engine.batch_roots(coeffs)[0]
    roots = roots[np.isfinite(roots)]
    for exact in (np.sqrt(1 + split * split / 4) + split / 2, np.sqrt(1 + split * split / 4) - split / 2):
        assert np.abs(roots - exact).min() < 1e-9 + 1e-4 * split


def test_roots_of_degenerate_polynomials():
    """Identically vanishing rows and constants give no root; a vanishing leading coefficient lowers the degree."""
    coeffs = np.array([[0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [-2.0, 1.0, 0.0, 0.0], [2.0, -3.0, 1.0, 0.0]])
    roots = _engine.batch_roots(coeffs)
    assert roots.shape == (4, 3)
    assert not np.isfinite(roots[0]).any() and not np.isfinite(roots[1]).any()
    assert np.sort(roots[2][np.isfinite(roots[2])].real) == pytest.approx([2.0])
    assert np.sort(roots[3][np.isfinite(roots[3])].real) == pytest.approx([1.0, 2.0])


# ---------------------------------------------------------------- weak coupling next to a tie between load cases
@pytest.mark.parametrize("k", [1e-5, 6e-5, 1.1e-4, 3.6e-4, 6.4e-4, 2e-3, 0.3])
@pytest.mark.parametrize("seed", [None, 3, 4])
def test_findley_reversed_torsion_closed_form(k, seed):
    """Fully reversed torsion of amplitude tau: tau (|cos 2t| + k |sin 2t|) peaks at tan 2t = k with value
    tau sqrt(1 + k^2). For small k the two stationary planes of the squared equation sit k apart, on either side of
    the plane where the two load cases tie; they were merged and the result was the value at the tie, tau."""
    Q = np.eye(3) if seed is None else rotation(seed)
    S = [100.0 * Q @ TORSION @ Q.T, -100.0 * Q @ TORSION @ Q.T]
    r = ecp.Findley(k).critical_plane(S, S[0] - S[1])
    assert r.damage == pytest.approx(100.0 * np.sqrt(1 + k * k), rel=1e-12)


# ---------------------------------------------------------------- modified SWT without a shear stress range
@pytest.mark.parametrize("a", [0.2, 0.5, 0.9])
@pytest.mark.parametrize("deviator", [0.0, 1e-14, 1e-11, 1e-8, 1e-5])
def test_modified_swt_hydrostatic_stress_range(a, deviator):
    """Delta sigma = c I (+ a small deviator): Delta tau vanishes and the parameter is 2a <sigma_nn,max> |Delta eps_nn|,
    four a times the SWT parameter. The search had no branch for it (5% low) and overflowed next to it."""
    Q = rotation(5)
    S = [200.0 * Q @ G1 @ Q.T, 200.0 * Q @ G2 @ Q.T]
    D = 1e-3 * np.diag([1.0, 0.3, -0.5])
    W = 100.0 * (np.eye(3) + deviator * GW)
    swt = ecp.SmithWatsonTopper().critical_plane(S, D).damage
    w, d = np.linalg.eigvalsh(W), np.linalg.eigvalsh(D)
    shear_bound = (1 - a) * (d[-1] - d[0]) / 2 * (w[-1] - w[0]) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = ecp.ModifiedSWT(a).critical_plane(S, D, W)
    assert 4 * a * swt * (1 - 1e-12) <= r.damage <= (4 * a * swt + shear_bound) * (1 + 1e-12)


@pytest.mark.parametrize("case", ["stress x 1e9", "stress x 1e12", "a = 1 - 1e-9", "a = 1 - 1e-12", "range / 1e12"])
def test_modified_swt_dominant_normal_term(case):
    """The shear term is non-negative, so the maximum is at least four a times the SWT maximum, and at most that plus
    the largest shear term. With the normal term 1e9 times the shear term the Sylvester determinants overflowed and
    the result fell 2.8% below the bound."""
    S = [200.0 * (G1 + 0.05 * G2), 200.0 * (G1 - 0.05 * G2)]
    D, W, a = 1e-4 * (1.3 * G2 - 0.3 * np.trace(G2) * np.eye(3)), 20.0 * G2, 0.5
    if case.startswith("stress"):
        S = [s * float(case.split("x")[1]) for s in S]
    elif case.startswith("a ="):
        a = 1.0 - float(case.split("-", 1)[1])
    else:
        W = W / 1e12
    swt = ecp.SmithWatsonTopper().critical_plane(S, D).damage
    w, d = np.linalg.eigvalsh(W), np.linalg.eigvalsh(D)
    shear_bound = (1 - a) * (d[-1] - d[0]) / 2 * (w[-1] - w[0]) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = ecp.ModifiedSWT(a).critical_plane(S, D, W)
    assert 4 * a * swt * (1 - 1e-12) <= r.damage <= (4 * a * swt + shear_bound) * (1 + 1e-12)


# ---------------------------------------------------------------- absurd ratios: no overflow, no silent loss
@pytest.mark.parametrize("name", ["FS", "Findley", "MKBM", "GSE"])
def test_dominant_stress_is_homogeneous(name):
    """Once the stress term dwarfs the rest, the maximum is proportional to the stress scale. Scales of 1e20 and of
    1e100 times a moderate stress must agree; at 1e100 the determinants overflowed (FS 27% low, MKBM 8% low)."""
    crit = {"FS": ecp.FatemiSocie(0.4, 300.0), "Findley": ecp.Findley(0.3), "MKBM": ecp.ModifiedKBM(300.0),
            "GSE": ecp.GeneralizedStrainEnergy(1.0)}[name]
    M = 20.0 * G2 if crit.range_kind == "stress" else 1e-4 * (1.3 * G2 - 0.3 * np.trace(G2) * np.eye(3))
    S = np.array([200.0 * (G1 + 0.05 * G2), 200.0 * (G1 - 0.05 * G2)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lo = crit.critical_plane(1e20 * S, M).damage
        hi = crit.critical_plane(1e100 * S, M).damage
    assert hi / 1e80 == pytest.approx(lo, rel=1e-9)


@pytest.mark.parametrize("mode", ["I", "II"])
@pytest.mark.parametrize("unit", [1e100, 1e150])
def test_liu_in_absurd_units(mode, unit):
    """Both ranges in units 1e100 or 1e150 times ordinary ones: the damage scales with their product. The Newton
    step on the plane overflowed and left the damage 4e-8 low (campaign of 2026-12-23)."""
    crit = ecp.LiuVSE(mode)
    D, W = 1e-3 * GD, 200.0 * GW
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = crit.critical_plane(None, D, W).damage
        big = crit.critical_plane(None, unit * D, unit * W).damage
    assert big / unit / unit == pytest.approx(ref, rel=1e-12)


# ---------------------------------------------------------------- long histories
def test_long_history_memory_is_bounded():
    """200 load cases with rotating principal axes (no branch can be pruned): the candidates of all branches were
    evaluated against all load cases in one array, 2.5 GB here and 60 GB at 1000 load cases."""
    th = np.linspace(0, np.pi, 200, endpoint=False)
    S = np.array([200.0 * np.outer(v, v) for v in np.c_[np.cos(th), np.sin(th), np.zeros_like(th)]])
    W = S[0] - S[100]
    crit = ecp.Findley(0.3)
    tracemalloc.start()
    r = crit.critical_plane(S, W)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 600e6
    assert r.damage >= crit.damage(sample_planes(), S, W).max()


@pytest.mark.parametrize("name", ["FS", "MKBM"])
def test_branch_batches_do_not_change_the_result(name, monkeypatch):
    """Branches are solved in batches of bounded memory; one branch per batch must give the same planes."""
    crit = {"FS": ecp.FatemiSocie(0.4, 300.0), "MKBM": ecp.ModifiedKBM(300.0)}[name]
    rng = np.random.default_rng(21)
    sym = lambda s: (lambda a: (a + a.T) / 2 * s)(rng.normal(size=(3, 3)))
    stresses = [np.array([sym(150.0) for _ in range(1 + p % 4)]) for p in range(6)]
    ranges = np.array([sym(1e-3) for _ in range(6)])
    ref = crit.critical_planes(stresses, ranges)
    monkeypatch.setattr(_base, "BRANCH_BYTES", 1)
    monkeypatch.setattr(_base, "EVAL_BYTES", 1)
    one = crit.critical_planes(stresses, ranges)
    assert np.allclose(one.damage, ref.damage, rtol=1e-13, atol=0)
    assert np.allclose(one.normals, ref.normals, atol=1e-10)


# ---------------------------------------------------------------- nearly volumetric strain range
@pytest.mark.parametrize("eps", [1e-4, 3e-4, 1e-3, 3e-3])
@pytest.mark.parametrize("name", ["Modified SWT", "GSE"])
def test_nearly_volumetric_strain_range(name, eps):
    """Delta eps = I + eps D': the shear term is a weak cone around the eigenvectors and the maximizer sits a fraction
    of a milliradian away, inside a cluster of unresolved roots. The best candidate was the eigenvector (up to 1e-6
    low); a derivative-free search around a non-smooth best candidate and a second Newton pass recover it."""
    Q = rotation(5)
    D = 1e-3 * Q @ (np.eye(3) + eps * np.diag([1.0, 0.2, -0.6])) @ Q.T
    if name == "GSE":
        crit, S, W = ecp.GeneralizedStrainEnergy(1.0), [-200.0 * Q @ G1 @ Q.T], None
    else:
        X = np.diag([1.0, 0.5, 0.5])
        crit, S, W = ecp.ModifiedSWT(0.5), [200.0 * Q @ X @ Q.T, 100.0 * Q @ X @ Q.T], 200.0 * Q @ GD @ Q.T
    r = crit.critical_plane(S, D, W)
    planes = sample_planes(40000)
    vals = crit.objective(planes, S, D, W)
    # polish the best sample by a fine local scan: any plane above the result proves a miss
    n0 = planes[np.argmax(vals)]
    a = np.eye(3)[np.argmin(np.abs(n0))]
    e1 = np.cross(n0, a); e1 /= np.linalg.norm(e1); e2 = np.cross(n0, e1)
    best, rad = vals.max(), 2e-2
    for _ in range(40):
        u = np.linspace(-1, 1, 9)
        pts = np.array([n0 + rad * (p * e1 + q * e2) for p in u for q in u])
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        f = crit.objective(pts, S, D, W)
        if f.max() > best:
            best, n0 = f.max(), pts[np.argmax(f)]
            e1 = np.cross(n0, a); e1 /= np.linalg.norm(e1); e2 = np.cross(n0, e1)
        else:
            rad /= 2
    assert best - r.damage <= 1e-12 * abs(best)


# ---------------------------------------------------------------- strain range of rank one
def test_rank_one_strain_range():
    """Delta eps = e e^T, SWT, a box of tension and torsion in another frame: the resultants vanish identically and
    the second solve can leave no root near the critical plane. Gauss-Newton then reaches it from a candidate far
    away (40 degrees, a third of the maximum in the case of the campaign), so every candidate of such a branch is
    refined, however low it ranks. Refining only the ones near the best missed about one frame in a hundred (seed 110
    here, 0.8% low; 1.8e-3 in the campaign)."""
    tt = lambda s, t: np.array([[s, t, 0.0], [t, 0.0, 0.0], [0.0, 0.0, 0.0]])
    planes = sample_planes(40000)
    crit = ecp.SmithWatsonTopper()
    crit.stop_at_bound = False  # the branch bound settles these points without a polynomial
    for seed in range(100, 120):
        Q = rotation(seed)
        Q2 = Q @ Q
        S = [200.0 * Q @ X @ Q.T for X in (tt(1, 0.6), tt(-1, 0.6), tt(-1, -0.6), tt(1, -0.6))]
        D = 1e-3 * Q2 @ np.diag([1.0, 0.0, 0.0]) @ Q2.T
        r = crit.critical_plane(S, D)
        assert r.resolved > 0
        best = crit.objective(planes, S, D).max()
        assert best - r.damage <= 1e-9 * abs(best), seed
        assert abs(ecp.smith_watson_topper(S, D).damage - r.damage) <= 1e-12 * abs(best), seed
