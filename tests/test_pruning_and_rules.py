"""Load cases dominated in the Loewner order are dropped without changing any result; range rules from a history."""
from dataclasses import dataclass

import numpy as np
import pytest

import exact_cp as ecp
from exact_cp.criteria import _dominated


def sym(rng, s):
    a = rng.normal(size=(3, 3))
    return (a + a.T) / 2 * s


def psd(rng, s):
    a = rng.normal(size=(3, 3))
    return a @ a.T * s


def test_dominated_mask():
    rng = np.random.default_rng(20)
    A = sym(rng, 100)
    S = np.array([[A, A - psd(rng, 10), A + psd(rng, 10), A, sym(rng, 100)]])  # case 1 below 0, 0 below 2, 3 = 0
    keep = _dominated(S, np.array([5]))[0]
    assert keep.tolist() == [False, False, True, False, True]


@pytest.mark.parametrize("crit", [ecp.FatemiSocie(0.4, 300.0), ecp.SmithWatsonTopper(), ecp.Findley(0.3),
                                  ecp.CarpinteriSpagnoli(250.0, 160.0)], ids=lambda c: c.name)
def test_dominated_cases_change_nothing(crit):
    rng = np.random.default_rng(21)
    for _ in range(4):
        S = [sym(rng, 150) + 100 * np.eye(3), sym(rng, 150) + 100 * np.eye(3)]
        R = sym(rng, 1e-3) if crit.range_kind == "strain" else sym(rng, 150)
        extra = [S[0] - psd(rng, 20), S[1] - psd(rng, 5), S[0].copy()]  # dominated or duplicated load cases
        base = crit.critical_plane(S, R)
        more = crit.critical_plane(S + extra, R)
        assert more.damage == pytest.approx(base.damage, rel=1e-12)
        assert more.load_case in (0, 1)


@dataclass
class _Result:
    S_range: np.ndarray
    E_range: np.ndarray | None


def _first_last(S_hist, E_hist):
    """A range rule in the form of multifat.fe.ranges: (stress history, strain history) -> ranges."""
    return _Result(S_hist[-1] - S_hist[0], None if E_hist is None else E_hist[-1] - E_hist[0])


def test_range_rule_one_point_and_set():
    rng = np.random.default_rng(22)
    S = np.array([sym(rng, 150) for _ in range(3)])
    E = np.array([sym(rng, 1e-3) for _ in range(3)])
    direct = ecp.fatemi_socie(S, E[-1] - E[0], k=0.4, yield_strength=300)
    ruled = ecp.fatemi_socie(S, strains=E, range_rule=_first_last, k=0.4, yield_strength=300)
    assert ruled.damage == direct.damage
    field = ecp.fatemi_socie([S, S[:2]], strains=[E, E[:2]], range_rule=_first_last, k=0.4, yield_strength=300)
    assert field.damage[0] == pytest.approx(direct.damage, rel=1e-13)
    assert len(field) == 2
    liu = ecp.liu(stresses=S, strains=E, range_rule=_first_last, mode="II")
    assert liu.damage == ecp.liu(S[-1] - S[0], E[-1] - E[0], mode="II").damage
    with pytest.raises(ValueError):
        ecp.fatemi_socie(S, range_rule=_first_last, k=0.4, yield_strength=300)  # no strain history
    with pytest.raises(ValueError):
        ecp.findley(S, k=0.3)  # neither a range nor a rule


def test_rule_from_multifat_if_installed():
    ranges = pytest.importorskip("multifat.fe.ranges")
    rng = np.random.default_rng(23)
    S = np.array([sym(rng, 150) for _ in range(4)])
    rule = ranges.LongestChord(metric="deviatoric_norm", on="stress")
    res = rule(S, None)
    assert ecp.findley(S, range_rule=rule, k=0.3).damage == ecp.findley(S, res.S_range, k=0.3).damage
