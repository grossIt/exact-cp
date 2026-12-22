"""Sets of material points: each point solved as on its own, ragged load cases, parallel workers."""
import numpy as np
import pytest

import exact_cp as ecp


def sym(rng, s):
    a = rng.normal(size=(3, 3))
    return (a + a.T) / 2 * s


def test_points_match_single_searches():
    rng = np.random.default_rng(10)
    P = 5
    stresses = [np.array([sym(rng, 150) for _ in range(1 + p % 3)]) for p in range(P)]  # ragged: 1 to 3 load cases
    ranges = np.array([sym(rng, 1e-3) for _ in range(P)])
    field = ecp.fatemi_socie(stresses, ranges, k=0.4, yield_strength=300)
    assert isinstance(field, ecp.CriticalPlanes) and len(field) == P
    for p in range(P):
        single = ecp.fatemi_socie(stresses[p], ranges[p], k=0.4, yield_strength=300)
        assert field.damage[p] == pytest.approx(single.damage, rel=1e-13)
        assert np.allclose(field.normals[p], single.normal, atol=1e-10)
    assert field.most_critical == int(np.argmax(field.damage))
    assert field.normals.shape == (P, 3) and field.angles.shape == (P, 2)


def test_points_regular_array():
    rng = np.random.default_rng(11)
    stresses = np.array([[sym(rng, 100), sym(rng, 100)] for _ in range(3)])  # (P, N, 3, 3)
    ranges = np.array([sym(rng, 100) for _ in range(3)])
    field = ecp.findley(stresses, ranges, k=0.3)
    assert field.damage.shape == (3,)
    assert field[1].damage == ecp.findley(stresses[1], ranges[1], k=0.3).damage


def test_points_parallel_equals_serial():
    rng = np.random.default_rng(12)
    stresses = np.array([[sym(rng, 100)] for _ in range(4)])
    ranges = np.array([sym(rng, 1e-3) for _ in range(4)])
    crit = ecp.SmithWatsonTopper()
    serial = crit.critical_planes(stresses, ranges, chunk_size=1)
    parallel = crit.critical_planes(stresses, ranges, workers=2, chunk_size=1)
    assert np.array_equal(serial.damage, parallel.damage)
    batched = crit.critical_planes(stresses, ranges)  # all points in one vectorized chunk
    assert np.allclose(batched.damage, serial.damage, rtol=1e-13, atol=0)


def test_points_shape_errors():
    rng = np.random.default_rng(13)
    with pytest.raises(ValueError):
        ecp.FatemiSocie(0.4, 300).critical_planes([np.eye(3)[None]] * 2, np.array([sym(rng, 1e-3)] * 3))
    with pytest.raises(ValueError):
        ecp.FatemiSocie(0.4, 300).critical_planes([np.eye(3)[None]], sym(rng, 1e-3))
