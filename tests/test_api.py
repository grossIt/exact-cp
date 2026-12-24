import numpy as np
import pytest

import exact_cp as ecp


def sym(rng, s=1.0):
    a = rng.normal(size=(3, 3))
    return (a + a.T) / 2 * s


def rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def test_result_fields():
    rng = np.random.default_rng(1)
    r = ecp.fatemi_socie([sym(rng, 100), sym(rng, 100)], sym(rng, 1e-3), k=0.4, yield_strength=300)
    assert abs(np.linalg.norm(r.normal) - 1) < 1e-14
    assert r.load_case in (0, 1)
    th, ph = r.angles
    assert 0 <= th <= 180 and -180 <= ph <= 180
    assert "Fatemi-Socie" in repr(r)


@pytest.mark.parametrize("crit,scale_r,scale_s", [
    (ecp.FatemiSocie(0.4, 300.0), 1e-3, 150.0),
    (ecp.SmithWatsonTopper(), 1e-3, 150.0),
    (ecp.Findley(0.3), 100.0, 100.0),
])
def test_frame_invariance(crit, scale_r, scale_s):
    """Rotating every input tensor rotates the critical plane and leaves the damage unchanged."""
    rng = np.random.default_rng(2)
    S, D = [sym(rng, scale_s), sym(rng, scale_s)], sym(rng, scale_r)
    Q = rotation(rng)
    r0 = crit.critical_plane(S, D)
    r1 = crit.critical_plane([Q @ M @ Q.T for M in S], Q @ D @ Q.T)
    assert abs(r1.damage - r0.damage) <= 1e-12 * abs(r0.damage)
    assert abs(crit.damage(Q @ r0.normal, [Q @ M @ Q.T for M in S], Q @ D @ Q.T)[0] - r1.damage) <= 1e-12 * abs(r0.damage)


def test_candidates_returned():
    rng = np.random.default_rng(3)
    S, D = [sym(rng, 100)], sym(rng, 100)
    r = ecp.findley(S, D, k=0.25, return_candidates=True)
    assert r.candidates.shape == (r.n_candidates, 3)
    assert r.damage == pytest.approx(r.candidate_damage.max())


def test_single_load_case_and_2d_input():
    rng = np.random.default_rng(4)
    S, D = sym(rng, 100), sym(rng, 1e-3)
    assert ecp.smith_watson_topper(S, D).damage == ecp.smith_watson_topper([S], D).damage


def test_input_validation():
    rng = np.random.default_rng(5)
    D = sym(rng)
    with pytest.raises(ValueError):
        ecp.findley([D], D + np.triu(np.ones((3, 3)), 1), k=0.2)
    with pytest.raises(ValueError):
        ecp.findley(np.zeros((0, 3, 3)), D, k=0.2)
    with pytest.raises(ValueError):
        ecp.Findley(-0.1)
    with pytest.raises(ValueError):
        ecp.Matake(t_minus1=0.4, f_minus1=1.0)  # 2 t/f - 1 < 0: not monotonic
    with pytest.raises(ValueError):
        ecp.FatemiSocie(k=0.4, yield_strength=0.0)


def test_voigt_and_range():
    e = ecp.from_voigt([1, 2, 3, 0.4, 0.6, 0.8], engineering_shear=True)
    assert e[0, 1] == 0.4 and e[1, 2] == 0.2 and e[0, 2] == 0.3
    s = ecp.from_voigt([[1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0]])
    assert s.shape == (2, 3, 3) and s[0, 1, 2] == 4
    assert np.allclose(ecp.range_between(s[0], s[1]), s[0])


def test_matake_mcdiarmid_are_findley():
    rng = np.random.default_rng(6)
    S, D = [sym(rng, 100), sym(rng, 100)], sym(rng, 100)
    k = 2 * 0.6 / 1.0 - 1
    assert ecp.matake(S, D, 0.6, 1.0).damage == pytest.approx(ecp.findley(S, D, k).damage, rel=1e-14)
    assert ecp.mcdiarmid(S, D, 0.5, 2.0).damage == pytest.approx(ecp.findley(S, D, 0.125).damage, rel=1e-14)


def test_no_range_gives_zero_or_normal_stress():
    rng = np.random.default_rng(7)
    S = [sym(rng, 100)]
    assert ecp.fatemi_socie(S, np.eye(3) * 1e-3, 0.4, 300).damage == pytest.approx(0, abs=1e-15)
    r = ecp.findley(S, 5.0 * np.eye(3), 0.3)  # Delta tau = 0: the maximum normal stress decides
    assert r.damage == pytest.approx(0.3 * np.linalg.eigvalsh(S[0]).max(), rel=1e-13)


def test_swt_compressive_history():
    """sigma_nn,max < 0 on every plane: the supremum is zero, on the cone n^T D n = 0, and the result says so."""
    D = np.diag([1e-3, 2e-4, -8e-4])
    r = ecp.smith_watson_topper([-100 * np.eye(3)], D)
    assert r.damage == pytest.approx(0, abs=1e-15)
    assert r.notes


# ---------------------------------------------------------------- input mistakes give clear errors (review 2026-12-15)
def test_workers_accepted_for_one_point():
    rng = np.random.default_rng(2)
    S, M = np.array([sym(rng) for _ in range(4)]), sym(rng)
    one = ecp.fatemi_socie(S, M, k=0.5, yield_strength=2.0, workers=2, chunk_size=8)
    assert one.damage == ecp.fatemi_socie(S, M, k=0.5, yield_strength=2.0).damage


@pytest.mark.parametrize("call,missing", [
    (lambda S, M: ecp.fatemi_socie(S, M), "k, yield_strength"),
    (lambda S, M: ecp.findley(S, M), "k"),
    (lambda S, M: ecp.carpinteri_spagnoli(S, M), "f_minus1, t_minus1"),
    (lambda S, M: ecp.modified_kbm(S, M), "yield_strength"),
    (lambda S, M: ecp.modified_swt(S, M, M), "a"),
    (lambda S, M: ecp.generalized_strain_energy(S, M), "k"),
])
def test_missing_constant_is_named(call, missing):
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError, match=missing):
        call(np.array([sym(rng) for _ in range(3)]), sym(rng))


def test_one_point_with_a_stack_of_ranges_is_refused():
    # one point's load cases (N, 3, 3) next to N range tensors used to pass as N points with one load case each
    rng = np.random.default_rng(4)
    S, Ms = np.array([sym(rng) for _ in range(5)]), np.array([sym(rng) for _ in range(5)])
    with pytest.raises(ValueError, match="for a set of points"):
        ecp.fatemi_socie(S, Ms, k=0.5, yield_strength=2.0)
    field = ecp.fatemi_socie(S[:, None], Ms, k=0.5, yield_strength=2.0)  # one load case per point, said so
    assert len(field) == 5


def test_diagnostics():
    rng = np.random.default_rng(5)
    S, M = np.array([sym(rng) for _ in range(5)]), sym(rng)
    r = ecp.fatemi_socie(S, M, k=1.0, yield_strength=2.0)
    assert r.resultant_tail < 1e-10 and r.resolved == 0  # generic data: tail at rounding, no second solve
    solved = ecp.FatemiSocie(1.0, 2.0)
    solved.stop_at_bound = False
    z = solved.critical_plane(np.zeros((2, 3, 3)), M)  # S = 0: the resultant vanishes
    assert z.resolved >= 1
    # by default that point is settled by the branch bound, without a polynomial: no diagnostics
    z = ecp.fatemi_socie(np.zeros((2, 3, 3)), M, k=1.0, yield_strength=2.0)
    assert z.resolved == 0 and z.resultant_tail == 0
    field = ecp.findley(np.stack([S, S]), np.stack([M, M]), k=0.3)
    assert field.resultant_tail.shape == (2,) and field[1].resolved == field.resolved[1]


@pytest.mark.parametrize("mode", ["I", "II"])
def test_liu_plane_is_stationary_to_rounding(mode):
    # Liu's damage (the total work) is not stationary where the selected work is, so its accuracy is that of the
    # plane: the analytic tangential gradient of the selected work must vanish to rounding (it was about 1e-9)
    rng = np.random.default_rng(7)
    c = ecp.LiuVSE(mode)
    for _ in range(25):
        E, W = sym(rng), sym(rng)
        n = c.critical_plane(None, E, W).normal
        En, Wn = E @ n, W @ n
        if mode == "I":
            g = 2 * (n @ Wn) * En + 2 * (n @ En) * Wn
        else:
            g = (E @ W + W @ E) @ n - 2 * (n @ Wn) * En - 2 * (n @ En) * Wn
        scale = np.abs(np.linalg.eigvalsh(E)).max() * np.abs(np.linalg.eigvalsh(W)).max()
        assert np.linalg.norm(g - (g @ n) * n) < 1e-13 * scale
