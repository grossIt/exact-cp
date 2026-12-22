"""The degrees declared for each branch are those of the actual polynomials (checked symbolically with SymPy).

The resultant needs the exact degrees in y (formal degrees that are too high for both polynomials make it vanish
identically) and an upper bound on its degree in x (a bound that is too low aliases the FFT samples and leaves the
Chebyshev interpolant short). For the low-degree models the resultant itself is computed; for the high-degree ones the
entry-degree bound of the Sylvester matrix (an assignment problem) is checked against the declared bound.
"""
import numpy as np
import pytest

sp = pytest.importorskip("sympy")
scipy_opt = pytest.importorskip("scipy.optimize")

from exact_cp import _engine as E
from exact_cp import criteria as C

x, y = sp.symbols("x y")
NU = 1 + x**2 + y**2
D_GEN = [sp.Rational(1), sp.Rational(3, 10), sp.Rational(-7, 10)]
S_GEN = sp.Matrix([[3, 1, -2], [1, 4, 5], [-2, 5, -1]]) / 7
W_GEN = sp.Matrix([[5, 2, 1], [2, -3, 2], [1, 2, 1]]) / 6

# name, kind, model, m1, m2, delta, S, T, nu_div, compute the resultant
MODELS = [
    ("FS", "A", C._model_fs, 5, 4, 29, sp.Rational(2, 15) * S_GEN, None, 0, True),
    ("SWT", "A", C._model_swt, 4, 3, 16, S_GEN, None, 0, True),
    ("Findley", "B", C._model_findley, 4, 6, 36, sp.Rational(1, 4) * S_GEN, None, 0, True),
    ("Carpinteri-Spagnoli", "A", C._model_cs, 4, 3, 16, S_GEN, None, 0, True),
    ("Liu II", "A", C._model_liu_shear, 4, 3, 16, W_GEN, None, 0, True),
    ("MKBM", "B", C._model_mkbm, 6, 10, 80, S_GEN, None, 1, False),
    ("MSWT, GSE i != j", "B", C._model_product, 10, 14, 172, S_GEN, W_GEN, 0, False),
    ("GSE i == j", "B", C._model_product, 8, 14, 140, 3 * S_GEN + 2 * sp.eye(3), S_GEN, 1, False),
    ("radical only", "A", C._model_product_a, 7, 6, 58, sp.zeros(3, 3), W_GEN, 0, False),
]


def _chart_polys(kind, model, d, S, T=None, nu_div=0):
    # shapes as in the engine: n (B, M, 3), d (B, 1, 3), S and T (B, 3, 3), with B = M = 1
    n = np.array([[[x, y, sp.Integer(1)]]], dtype=object)
    args = [np.array([[d]], dtype=object), np.array([S.tolist()], dtype=object), n]
    if T is not None:
        args.append(np.array([T.tolist()], dtype=object))
    out = model(*args)
    if kind == "A":
        P = out[0, 0]
        return sp.expand(P[0]), sp.expand(P[1])
    a, v, r = (t[0, 0] for t in out)
    b = np.cross(v, n[0, 0])
    p1 = sp.expand(np.sum(a * v))
    if nu_div:
        q, rem = sp.div(sp.Poly(p1, x, y), sp.Poly(NU**nu_div, x, y))
        assert rem.is_zero, "a . v is not divisible by the declared power of n . n"
        p1 = q.as_expr()
    return p1, sp.expand(np.sum(a * a) - r * np.sum(b * b))


def _entry_bound(p1, p2):
    P1, P2 = sp.Poly(p1, y), sp.Poly(p2, y)
    n1, n2 = P1.degree(), P2.degree()
    deg = lambda P, j: sp.Poly(P.coeff_monomial(y**j), x).degree() if P.coeff_monomial(y**j) != 0 else None
    M = np.full((n1 + n2, n1 + n2), -1e6)
    for i in range(n2):
        for k in range(n1 + 1):
            if (e := deg(P1, n1 - k)) is not None:
                M[i, i + k] = e
    for i in range(n1):
        for k in range(n2 + 1):
            if (e := deg(P2, n2 - k)) is not None:
                M[n2 + i, i + k] = e
    r, c = scipy_opt.linear_sum_assignment(-M)
    return int(M[r, c].sum())


@pytest.mark.parametrize("name,kind,model,m1,m2,delta,S,T,nu_div,full", MODELS, ids=[m[0] for m in MODELS])
@pytest.mark.parametrize("perm", E.CHARTS, ids=["z=e3", "z=e1", "z=e2"])
def test_declared_degrees(name, kind, model, m1, m2, delta, S, T, nu_div, full, perm):
    d = [D_GEN[i] for i in perm]
    ix = list(perm)
    p1, p2 = _chart_polys(kind, model, d, S.extract(ix, ix), None if T is None else T.extract(ix, ix), nu_div)
    assert sp.degree(p1, y) == m1
    assert sp.degree(p2, y) == m2
    if full:
        res = sp.Poly(sp.resultant(p1, p2, y), x)
        assert not res.is_zero
        assert res.degree() <= delta
    else:
        assert _entry_bound(p1, p2) <= delta


def test_branch_matches_numeric_model():
    """The Branches object evaluates the same polynomials as the symbolic expansion, nu division included."""
    for name, kind, model, m1, m2, delta, S, T, nu_div, full in (MODELS[0], MODELS[5], MODELS[7]):
        p1, p2 = _chart_polys(kind, model, D_GEN, S, T, nu_div)
        br = E.Branches(kind, np.array([D_GEN], float), np.array([S.tolist()], float), model, m1, m2, delta, 6,
                        T=None if T is None else np.array([T.tolist()], float), nu_div=nu_div)
        X, Y = np.array([[0.3 + 0.2j]]), np.array([[-1.1 + 0.4j]])
        q1, q2 = br.chart_polys(X, Y)
        for p, q in ((p1, q1), (p2, q2)):
            exact = complex(p.subs({x: X[0, 0], y: Y[0, 0]}))
            assert abs(exact - q[0, 0]) <= 1e-12 * max(1.0, abs(exact)), name
