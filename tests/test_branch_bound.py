"""The branch bound (FS and the Findley family) skips branches without changing the maximum."""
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
    return {"Findley": ecp.Findley(0.3), "Matake": ecp.Matake(0.65, 1.0), "McDiarmid": ecp.McDiarmid(200.0, 700.0)}[name], "W"


def unpruned(crit):
    twin = type(crit).__new__(type(crit))
    twin.__dict__.update(crit.__dict__)
    twin.prune_branches = False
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


@pytest.mark.parametrize("name", ["FS", "FS strong", "Findley", "Matake", "McDiarmid"])
@pytest.mark.parametrize("kind", ["random", "compressive", "proportional", "repeated"])
def test_same_maximum(name, kind):
    rng = np.random.default_rng(11)
    crit, rk = make(name)
    plain = unpruned(crit)
    for N in (3, 12):
        S = np.array([histories(rng, N, kind) for _ in range(6)])
        R = np.array([sym(rng, 1e-3 if rk == "D" else 100) for _ in range(6)])
        a, b = crit.critical_planes(S, R), plain.critical_planes(S, R)
        np.testing.assert_allclose(a.damage, b.damage, rtol=1e-11)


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


def test_other_criteria_are_not_pruned():
    rng = np.random.default_rng(2)
    S = [histories(rng, 6, "random")]
    R = np.array([sym(rng, 1e-3)])
    chunk = _prepare(S, R)
    crit = ecp.SmithWatsonTopper()
    assert crit._pruned(chunk) is chunk
