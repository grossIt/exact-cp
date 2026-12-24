"""The branch bound (FS, SWT and the Findley family) skips branches without changing the maximum, a point where the
bound is attained needs no solve, and the ranking of the candidates on the load cases of their own branch keeps the
critical plane."""
import numpy as np
import pytest

import exact_cp as ecp
from exact_cp._base import _prepare


def sym(rng, s):
    a = rng.normal(size=(3, 3))
    return (a + a.T) / 2 * s


def make(name):
    if name == "FS":
        return ecp.FatemiSocie(0.4, 300.0), "D"
    if name == "FS strong":
        return ecp.FatemiSocie(3.0, 300.0), "D"
    if name == "SWT":
        return ecp.SmithWatsonTopper(), "D"
    return {"Findley": ecp.Findley(0.3), "Matake": ecp.Matake(0.65, 1.0), "McDiarmid": ecp.McDiarmid(200.0, 700.0)}[name], "W"


def unpruned(crit, **flags):
    twin = type(crit).__new__(type(crit))
    twin.__dict__.update(crit.__dict__)
    twin.__dict__.update(flags or {"prune_branches": False})
    return twin


def histories(rng, N, kind):
    if kind == "random":
        return np.array([sym(rng, 150) for _ in range(N)])
    if kind == "compressive":
        return np.array([sym(rng, 60) - 200 * np.eye(3) for _ in range(N)])
    if kind == "proportional":
        base = sym(rng, 150)
        return np.array([c * base for c in np.linspace(-1, 1, N)])
    if kind == "repeated":
        base = [sym(rng, 150) for _ in range(2)]
        return np.array([base[i % 2] for i in range(N)])
    raise ValueError(kind)


@pytest.mark.parametrize("name", ["FS", "FS strong", "SWT", "Findley", "Matake", "McDiarmid"])
@pytest.mark.parametrize("kind", ["random", "compressive", "proportional", "repeated"])
def test_same_maximum(name, kind):
    """Neither the pruning nor the stop at the bound changes the maximum, nor the plane where it is smooth."""
    rng = np.random.default_rng(11)
    crit, rk = make(name)
    plain, solved = unpruned(crit), unpruned(crit, stop_at_bound=False)
    for N in (3, 12):
        S = np.array([histories(rng, N, kind) for _ in range(6)])
        R = np.array([sym(rng, 1e-3 if rk == "D" else 100) for _ in range(6)])
        a, b, c = crit.critical_planes(S, R), plain.critical_planes(S, R), solved.critical_planes(S, R)
        scale = np.abs(b.damage).max()
        np.testing.assert_allclose(a.damage, b.damage, rtol=1e-11, atol=1e-13 * scale)
        np.testing.assert_allclose(c.damage, b.damage, rtol=1e-11, atol=1e-13 * scale)
        if kind == "random":  # a unique smooth maximizer
            assert np.linalg.norm(np.cross(a.normals, b.normals), axis=1).max() < 1e-6


@pytest.mark.parametrize("name", ["FS", "SWT", "Findley"])
def test_stop_at_the_bound(name):
    """A point whose largest bound is attained on a plane gets that plane and no solve (about half the random points:
    the ones where the off-diagonal stresses of the load case that holds the maximum have consistent signs)."""
    rng = np.random.default_rng(21)
    crit, rk = make(name)
    S = np.array([histories(rng, 5, "random") for _ in range(40)])
    R = np.array([sym(rng, 1e-3 if rk == "D" else 100) for _ in range(40)])
    chunk = _prepare(S, R, dominate=False)
    left, done, plane = crit._screen(chunk)
    assert 8 < done.sum() < 32 and not left.active[done].any() and left.active[~done].any(axis=1).all()
    value = np.array([crit.objective(plane[p], S[p], R[p])[0] for p in range(40)])
    full = unpruned(crit).critical_planes(S, R)
    assert np.all(np.abs(value - full.damage)[done] <= 1e-12 * np.abs(full.damage[done]))
    r = crit.critical_planes(S, R)
    np.testing.assert_allclose(r.damage, full.damage, rtol=1e-12)
    assert np.all(r.resultant_tail[done] == 0) and np.all(r.resultant_tail[~done] > 0)


@pytest.mark.parametrize("name", ["FS", "Findley"])
def test_skips_branches_on_long_histories(name):
    rng = np.random.default_rng(5)
    crit, rk = make(name)
    S = [histories(rng, 24, "random") for _ in range(8)]
    R = np.array([sym(rng, 1e-3 if rk == "D" else 100) for _ in range(8)])
    chunk = _prepare(S, R)
    kept = crit._pruned(chunk).active
    assert kept.sum() < chunk.active.sum()
    assert kept.any(axis=1).all()  # every point keeps a branch


@pytest.mark.parametrize("name", ["FS", "SWT", "Findley"])
def test_plane_stress_in_the_range_frame_is_settled(name):
    """Stresses with one principal direction of the range tensor as a principal direction of their own (a free
    surface): two off-diagonal entries are rounding in that frame, of either sign, and count as zero in the sign test.
    Every such point is settled by the bound."""
    rng = np.random.default_rng(31)
    crit, rk = make(name)
    S, R = [], []
    for _ in range(30):
        Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        flat = lambda: Q @ np.array([[rng.normal(), rng.normal(), 0.0], [0.0, rng.normal(), 0.0], [0.0, 0.0, 0.0]]) @ Q.T
        S.append([150 * (x + x.T) for x in (flat() for _ in range(4))])
        R.append((1e-3 if rk == "D" else 100) * Q @ np.diag(rng.normal(size=3)) @ Q.T)
    S, R = np.array(S), np.array(R)
    assert crit._screen(_prepare(S, R, dominate=False))[1].all()
    np.testing.assert_allclose(crit.critical_planes(S, R).damage, unpruned(crit).critical_planes(S, R).damage, rtol=1e-12)


@pytest.mark.parametrize("name", ["FS", "FS strong", "SWT", "Findley"])
@pytest.mark.parametrize("kind", ["random", "compressive", "proportional"])
def test_bound_is_above_each_branch_and_tight(name, kind):
    """The bound of a load case is above the exact maximum of its branch (the search with that load case alone); it
    equals it to rounding when the off-diagonal stresses have consistent signs in the principal frame of the range
    tensor. The attained value is below the maximum of the point."""
    rng = np.random.default_rng(3)
    crit, rk = make(name)
    S = np.array([histories(rng, 5, kind) for _ in range(6)])
    R = np.array([sym(rng, 1e-3 if rk == "D" else 100) for _ in range(6)])
    chunk = _prepare(S, R)
    bound, floor, plane = crit._branch_bounds(chunk)
    total = crit.critical_planes(S, R).damage
    assert np.all(floor <= total + 1e-12 * np.abs(total))
    Sf = chunk.S_frame
    consistent = Sf[..., 0, 1] * Sf[..., 0, 2] * Sf[..., 1, 2] >= 0
    exact = np.array([[crit.critical_plane(S[p, i][None], R[p]).damage for i in range(S.shape[1])] for p in range(len(S))])
    scale = np.abs(exact).max(axis=1, keepdims=True)
    on = chunk.active
    assert np.all((bound >= exact - 1e-11 * scale)[on])
    if name == "SWT":  # the bound of a branch that is negative on every plane is zero
        exact = np.maximum(exact, 0.0)
    if (name, kind) == ("SWT", "compressive"):
        # a side of the cone with no tensile plane keeps its closed-form bound, above the maximum of the other side
        assert np.all((bound <= crit._crude_bounds(chunk))[on])
        return
    assert np.all((bound <= exact + 1e-9 * scale)[on & consistent])
    assert (on & consistent).sum() > 3 and (on & ~consistent).sum() > 0 or kind == "proportional"


@pytest.mark.parametrize("name", ["FS", "SWT", "Findley"])
def test_one_branch_left_on_long_histories(name):
    """With a tight bound only the load cases that reach the maximum to rounding are solved."""
    rng = np.random.default_rng(8)
    crit, rk = make(name)
    S = [histories(rng, 24, "random") for _ in range(8)]
    R = np.array([sym(rng, 1e-3 if rk == "D" else 100) for _ in range(8)])
    for dominate in (True, False):
        kept = crit._pruned(_prepare(S, R, dominate=dominate)).active.sum(axis=1)
        assert kept.min() >= 1 and kept.max() <= 2 and kept.mean() < 1.5


def test_copies_of_a_load_case_leave_one_branch():
    """Copies have the same bound; the domination test after the bound keeps the first."""
    rng = np.random.default_rng(4)
    base = histories(rng, 3, "random")
    S = [np.concatenate([base, base, base])]
    R = np.array([sym(rng, 1e-3)])
    crit = ecp.FatemiSocie(0.4, 300.0)
    kept = crit._pruned(_prepare(S, R, dominate=False)).active
    assert kept.sum() == 1 and kept[0, :3].any()
    assert np.isclose(crit.critical_planes(S, R).damage[0], crit.critical_plane(base, R[0]).damage, rtol=1e-12)


def all_criteria():
    return [(ecp.FatemiSocie(0.4, 300.0), False), (ecp.SmithWatsonTopper(), False), (ecp.Findley(0.3), False),
            (ecp.CarpinteriSpagnoli(250.0, 160.0), False), (ecp.ModifiedKBM(300.0), False), (ecp.ModifiedSWT(0.5), True),
            (ecp.GeneralizedStrainEnergy(1.0), False)]


@pytest.mark.parametrize("crit,second", all_criteria(), ids=lambda x: getattr(x, "name", ""))
def test_ranking_value_is_below_the_objective(crit, second):
    """For a monotone criterion the objective with a subset of the load cases never exceeds the objective, which is
    what lets the candidates be ranked with the load cases of their own branch. Carpinteri-Spagnoli is not monotone
    (a compressive load case raises the square of sigma_nn,max) and is ranked with the objective itself."""
    rng = np.random.default_rng(6)
    S = np.array([histories(rng, 6, "compressive" if p % 2 else "random") for p in range(4)])
    R = np.array([sym(rng, 1e-3 if crit.range_kind == "strain" else 100) for _ in range(4)])
    W = np.array([sym(rng, 100) for _ in range(4)]) if second else None
    chunk = _prepare(S, R, W)
    n = rng.normal(size=(400, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    owners = rng.integers(0, 4, size=400)
    full = crit._objective_at(chunk, owners, n)
    for k in (1, 2):
        part = crit._branch_value(chunk, owners, rng.integers(0, 6, size=(400, k)), n)
        if crit.monotone:
            assert np.all(part <= full + 1e-12 * np.abs(full).max())
        else:
            assert np.array_equal(part, full)
    if not crit.monotone:  # the subset value would exceed the objective here
        twin = type(crit).__new__(type(crit))
        twin.__dict__.update(crit.__dict__)
        twin.monotone = True
        assert np.any(twin._branch_value(chunk, owners, rng.integers(0, 6, size=(400, 1)), n) > full * (1 + 1e-9))


def test_other_criteria_are_not_pruned():
    rng = np.random.default_rng(2)
    S = [histories(rng, 6, "random")]
    R = np.array([sym(rng, 1e-3)])
    chunk = _prepare(S, R)
    crit = ecp.CarpinteriSpagnoli(250.0, 160.0)
    assert crit._pruned(chunk) is chunk
