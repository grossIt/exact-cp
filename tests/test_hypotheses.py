"""Hypotheses on sigma_nn,max: a priori certificate in the notes, and the cone candidates that make MKBM need none."""
import numpy as np
import pytest

import exact_cp as ecp

TORSION = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def cone_normals(M):
    """Both planes of the cone n^T M n = 0 in each principal coordinate plane of M where it is real."""
    w, R = np.linalg.eigh(M)
    out = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if w[i] * w[j] < 0:
            for s in (1.0, -1.0):
                v = np.zeros(3)
                v[i], v[j] = np.sqrt(abs(w[j])), s * np.sqrt(abs(w[i]))
                out.append(R @ (v / np.linalg.norm(v)))
    return out


def test_cs_uncertified_history_is_flagged():
    """The returned plane has sigma_nn,max > 0, but the true maximizer has sigma_nn,max < 0 (a tie between load cases,
    where the method guarantees nothing): the result is 6% low, and only an a priori check can say so."""
    S = np.array([[[-0.16867, 0.097396, 0.246365], [0.097396, 0.407815, 0.46504], [0.246365, 0.46504, -1.127452]],
                  [[0.558258, 0.385102, 0.365009], [0.385102, 0.213287, -0.787348], [0.365009, -0.787348, -0.576279]]])
    M = np.array([[0.941916, 0.347571, -0.259369], [0.347571, 0.64489, 0.289867], [-0.259369, 0.289867, -0.357404]])
    crit = ecp.CarpinteriSpagnoli(1.0, 0.6)
    r = crit.critical_plane(S, M)
    n_true = np.array([-0.329445, 0.188081, 0.925252])
    assert any("not certified" in note for note in r.notes)
    gap = crit.damage(n_true, S, M)[0] - r.damage
    assert gap <= 1e-9 * abs(r.damage) or r.notes  # a low result must carry a note


def test_certified_history_ignores_rounding_on_the_returned_plane():
    """With the bound certified on every plane, sigma_nn,max a hair below it on the returned plane is rounding."""
    assert ecp.CarpinteriSpagnoli(1.0, 1.0)._notes(1.0, -1e-17, True) == ()
    assert ecp.CarpinteriSpagnoli(1.0, 1.0)._notes(1.0, -1e-3, False)


@pytest.mark.parametrize("crit", [ecp.CarpinteriSpagnoli(250.0, 160.0), ecp.GeneralizedStrainEnergy(1.0)],
                         ids=lambda c: c.name)
@pytest.mark.parametrize("history", ["reversed torsion", "reversed axial", "pulsating axial"])
def test_certified_histories_carry_no_note(crit, history):
    """sigma_nn,max >= 0 on every plane follows from the mean load case (reversed torsion: no single load case shows it)."""
    S = {"reversed torsion": [100 * TORSION, -100 * TORSION],
         "reversed axial": [np.diag([100.0, 0, 0]), np.diag([-100.0, 0, 0])],
         "pulsating axial": [np.diag([100.0, 0, 0]), np.zeros((3, 3))]}[history]
    R = S[0] - S[1]
    if crit.range_kind == "strain":
        R = R * 1e-5
    assert crit.critical_plane(S, R).notes == ()


def test_certificate_ignores_padded_load_cases():
    """Points with fewer load cases are padded by repeating their first one; the mean must not count the padding."""
    crit = ecp.GeneralizedStrainEnergy(1.0)
    stresses = [np.array([100 * TORSION, -100 * TORSION]),
                np.array([np.diag([100.0, 50, 10]), np.diag([20.0, 10, 5]), np.diag([60.0, 30, 30])])]
    ranges = np.array([200e-5 * TORSION, np.diag([8e-4, 4e-4, 0.5e-4])])
    res = crit.critical_planes(stresses, ranges, chunk_size=2)  # one chunk: point 0 is padded to three load cases
    assert res.notes[0] == () and res.notes[1] == ()


def test_mkbm_compressive_needs_no_hypothesis():
    """sigma_nn,max = -10 sigma_y on every plane: the factor of |Delta eps_nn| is negative and the maximizer sits on the
    kink of the cone Delta eps_nn = 0, where the parameter is Delta gamma / 2 = sqrt(n^T D^2 n); its maximum on the
    cone, sqrt(6e-7) at n = (sqrt(3/8), 0, sqrt(5/8)), is a cone point and no stationary plane of a branch."""
    D = np.diag([1e-3, 2e-4, -6e-4])
    r = ecp.ModifiedKBM(300.0).critical_plane([-3000.0 * np.eye(3)], D)
    assert r.damage == pytest.approx(np.sqrt(6e-7), rel=1e-12)
    assert abs(r.normal[0]) == pytest.approx(np.sqrt(0.375), abs=1e-9) and abs(r.normal[1]) < 1e-9
    assert r.notes == ()


@pytest.mark.parametrize("name", ["GSE", "Modified SWT", "MKBM", "SWT"])
def test_cone_points_are_candidates(name):
    """Zeros of Delta eps_nn on the coordinate circles end the arcs of an identically vanishing circle equation."""
    rng = np.random.default_rng(31)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    D = Q @ np.diag([1e-3, 2e-4, -6e-4]) @ Q.T
    S = [Q @ np.diag([120.0, 30.0, -20.0]) @ Q.T]
    W = Q @ np.diag([150.0, 20.0, -80.0]) @ Q.T
    crit = {"GSE": ecp.GeneralizedStrainEnergy(1.0), "Modified SWT": ecp.ModifiedSWT(0.5),
            "MKBM": ecp.ModifiedKBM(300.0), "SWT": ecp.SmithWatsonTopper()}[name]
    r = crit.critical_plane(S, D, W if crit.second_range_name else None, return_candidates=True)
    for n in cone_normals(D):
        assert np.abs(r.candidates @ n).max() > 1 - 1e-12, n


def test_swt_note_follows_the_sign_of_sigma_max():
    # compressive on every plane: the supremum, 0, sits on the cone, and the damage there is +-rounding; the note must
    # not depend on that sign
    rng = np.random.default_rng(6)
    c = ecp.SmithWatsonTopper()
    for t in range(40):
        a = rng.normal(size=(3, 3))
        M = (a + a.T) / 2
        b = rng.normal(size=(4, 3, 3))
        compressive = t % 2 == 0
        S = (b + np.swapaxes(b, 1, 2)) / 4 + (-5 * np.eye(3) if compressive else 0)
        r = c.critical_plane(S, M)
        assert bool(r.notes) == bool(np.linalg.eigvalsh(S)[:, -1].max() < 0)
