"""Checks of the package quoted in the Theory and the appendices of the paper, with their seeds.

usage: python benchmarks/paper_checks.py [degenerate] [compressive] [fft] [spread]     (default: all four)

First run as temporary scripts on 2026-11-09 and 2026-11-12; kept here unchanged, random streams included, so that
the numbers of the paper can be produced again.

- ``degenerate`` (Appendix on the numerical implementation): Fatemi-Socie and Findley on six degenerate classes
  (uniaxial, equibiaxial, torsion, a load case of zero stress, a hydrostatic one, 1 + kappa S22 = 0), each with
  relative noise 0 and 1e-14 to 1e-4, 20 cases per cell: 2 x 6 x 7 x 20 = 1680 cases against a 1 deg grid polished by
  Nelder-Mead. Run twice: the package as it is, and with the branch bound off, so that the resultant is solved for
  every branch (the bound settles most of these points before any polynomial is solved).
- ``compressive`` (Sec. on the class of criteria, Appendix on the non-smooth terms): compressive load cases. Modified
  KBM, 300 cases (no hypothesis on sigma_nn,max: the cone planes are candidates); generalized strain energy, 60;
  Carpinteri-Spagnoli, 200, whose misses are outside its hypothesis; then the Carpinteri-Spagnoli counterexample
  in detail (the plane returned has sigma_nn,max > 0, the maximizer has not).
- ``fft`` (Sec. on the numerical evaluation): the coefficients of the resultant from the double-precision FFT against
  60 digits (mpmath), 8 Fatemi-Socie, 8 Findley and 4 modified KBM branches; then the modified KBM search on the
  monomial FFT route against the Chebyshev route of the package, 120 cases.
- ``spread`` (same section): the decades spanned by the genuine coefficients of the resultant, those that do not
  change between 40 and 80 digits, and how many lie below 1e-13 of the largest.

Needs SciPy and mpmath (development dependencies). About ten minutes on one thread. The output of the last run is
in ``outputs/paper_checks.txt``, next to those of ``planewise_chord.py`` and ``baselines/published_example.py``.
"""
import sys
import time
import warnings
from dataclasses import replace

import numpy as np

import exact_cp as ecp
from exact_cp import _engine as E
from exact_cp._models import _model_findley, _model_fs, _model_mkbm
from exact_cp.criteria import CarpinteriSpagnoli, FatemiSocie, Findley, GeneralizedStrainEnergy, ModifiedKBM
from exact_cp.reference import hemisphere_grid

warnings.filterwarnings("ignore")
GRID = hemisphere_grid(1.0)


def reference(c, S, M, M2=None, starts=10):
    """Largest objective on a 1 deg grid, polished by Nelder-Mead from ``starts`` grid maxima 4 deg apart."""
    from scipy.optimize import minimize
    v = c.objective(GRID, S, M, M2)
    order = np.argsort(v)[::-1]
    best, bn = float(v[order[0]]), GRID[order[0]]
    f = lambda p: -float(c.objective(p[None], S, M, M2)[0])
    picked = []
    for i in order:
        if all(abs(GRID[i] @ q) < np.cos(np.radians(4)) for q in picked):
            picked.append(GRID[i])
        if len(picked) == starts:
            break
    for p in picked:
        r = minimize(f, p, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13, maxiter=1500))
        if -r.fun > best:
            best, bn = -r.fun, r.x / np.linalg.norm(r.x)
    return best, bn


def sym(rng):
    """A random symmetric tensor."""
    A = rng.normal(size=(3, 3))
    return (A + A.T) / 2


def section(t):
    print("\n" + "=" * 8, t, flush=True)


# ---------------------------------------------------------------- degenerate data with noise (1680 cases)
def noise_study(bound=True):
    """Degenerate classes plus relative symmetric noise; ``bound`` False solves the resultant for every branch."""
    section("Near-degenerate data: exact class + relative symmetric noise (FS k=1, sy=1; Findley k=0.3); "
            + ("package as it is" if bound else "branch bound off: every branch solved"))
    rng = np.random.default_rng(11)
    T = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0.]])
    classes = {
        "uniaxial": lambda r: (np.diag([1.0, -0.3, -0.3]), [np.diag([1.2, 0, 0]), np.diag([-0.2, 0, 0])]),
        "equibiaxial": lambda r: (np.diag([1.0, 1.0, -2.0]), [np.diag([1.0, 1.0, 0]), np.zeros((3, 3))]),
        "torsion": lambda r: (T, [T, -T]),
        "zero stress LC": lambda r: (np.diag([5.0, 2.0, -4.0]), [np.zeros((3, 3))]),
        "hydrostatic LC": lambda r: (np.diag([5.0, 2.0, -4.0]), [2 * np.eye(3)]),
        "1+kS22=0": lambda r: (np.diag([3.0, 1.0, -2.0]), [np.array([[0.4, 0.2, 0.1], [0.2, -1.0, 0.3], [0.1, 0.3, 0.7]])]),
    }
    crit = {"FS": FatemiSocie(1.0, 1.0), "Findley": Findley(0.3)}
    total, misses, overall = 0, 0, 0.0
    for cname, c in crit.items():
        c.prune_branches = bound
        print(f"\n{cname}: class, noise -> misses/20 (rel gap>1e-5), worst rel gap")
        for name, make in classes.items():
            row = []
            for eps in (0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
                miss, worst = 0, 0.0
                for _ in range(20):
                    M, Sl = make(rng)
                    scale = max(np.abs(M).max(), 1)
                    M = M + eps * scale * sym(rng)
                    S = np.array([s + eps * max(np.abs(s).max(), 1) * sym(rng) for s in Sl])
                    r = c.critical_plane(S, M)
                    ref, _ = reference(c, S, M, starts=6)
                    gap = (ref - r.damage) / max(abs(ref), 1e-12)
                    worst = max(worst, gap)
                    miss += gap > 1e-5
                row.append(f"{miss:2d}|{worst:7.1e}")
                total, misses, overall = total + 20, misses + miss, max(overall, worst)
            print(f"  {name:16s}", "  ".join(row), flush=True)
    print("  columns: noise = 0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4")
    print(f"  {total} cases, {misses} misses, worst relative gap {overall:.1e}", flush=True)


# ---------------------------------------------------------------- compressive load cases
def masked_hypothesis():
    """Compressive load cases: results below the reference by more than 1e-4, with and without a note."""
    section("Compressive load cases, MKBM / GSE / CS: results below the reference, with a note and without")
    rng = np.random.default_rng(21)

    def trial(name, c, make, n):
        miss_flag, miss_noflag, worst_noflag, worst, ex = 0, 0, 0.0, 0.0, None
        t0 = time.time()
        for _ in range(n):
            S, M = make()
            r = c.critical_plane(S, M)
            ref, nref = reference(c, S, M, starts=6)
            gap = (ref - r.damage) / max(abs(ref), 1e-12)
            worst = max(worst, gap)
            if gap > 1e-4:
                if r.notes:
                    miss_flag += 1
                else:
                    miss_noflag += 1
                    if gap > worst_noflag:
                        worst_noflag, ex = gap, (S.copy(), M.copy(), r.damage, ref, r.normal.copy(), nref.copy())
        print(f"  {name:28s} n={n}: wrong & flagged {miss_flag}, wrong & NOT flagged {miss_noflag}, worst unflagged "
              f"{worst_noflag:.3e}, worst gap {worst:.1e}  ({time.time()-t0:.0f}s)", flush=True)
        return ex

    def comp(scale, shift):
        def f():
            M = sym(rng)
            S = np.array([scale * sym(rng) - shift * np.eye(3) for _ in range(2)])
            return S, M
        return f

    exs = {}
    exs["mkbm"] = trial("MKBM sy=1 mean -1, spread .5", ModifiedKBM(1.0), comp(0.5, 1.0), 150)
    exs["mkbm2"] = trial("MKBM sy=1 mean -1.2, spread 1", ModifiedKBM(1.0), comp(1.0, 1.2), 150)
    exs["gse"] = trial("GSE k=1 mean -0.3, spread .5", GeneralizedStrainEnergy(1.0), comp(0.5, 0.3), 60)
    exs["cs"] = trial("CS mean -0.3, spread .5", CarpinteriSpagnoli(1.0, 0.6), comp(0.5, 0.3), 200)
    for k, ex in exs.items():
        if ex is not None:
            S, M, val, ref, n, nr = ex
            np.set_printoptions(precision=6, suppress=True, linewidth=140)
            print(f"\n  worst unflagged {k}: exact_cp {val:.8f} vs ref {ref:.8f}\n  exact_cp normal {n}, ref normal {nr}\n"
                  f"  S=\n{S}\n  M=\n{M}", flush=True)


def cs_counterexample():
    """The Carpinteri-Spagnoli case of the paper (found by ``masked_hypothesis`` on 2026-11-09, six decimals)."""
    section("Carpinteri-Spagnoli counterexample (f_-1 = 1, t_-1 = 0.6, two load cases)")
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    S = np.array([[[-0.16867, 0.097396, 0.246365], [0.097396, 0.407815, 0.46504], [0.246365, 0.46504, -1.127452]],
                  [[0.558258, 0.385102, 0.365009], [0.385102, 0.213287, -0.787348], [0.365009, -0.787348, -0.576279]]])
    M = np.array([[0.941916, 0.347571, -0.259369], [0.347571, 0.64489, 0.289867], [-0.259369, 0.289867, -0.357404]])
    c = CarpinteriSpagnoli(1.0, 0.6)
    r = c.critical_plane(S, M, return_candidates=True)
    print("returned:", r.damage, r.normal, "notes:", r.notes)
    print("  sigma_nn per LC on returned plane:", np.array([r.normal @ s @ r.normal for s in S]))
    G = hemisphere_grid(0.25)
    v = c.objective(G, S, M)
    k = int(np.argmax(v)); nk = G[k]
    print("dense 0.25 deg grid max:", v[k], nk, " gap vs returned:", (v[k] - r.damage) / v[k])
    sg = np.array([nk @ s @ nk for s in S])
    print("  sigma_nn per LC on true plane:", sg, " -> tie between load cases, sigma_max =", sg.max())
    ref, nref = reference(c, S, M, starts=6)
    print("grid + Nelder-Mead:", ref, " ratio to the returned value:", ref / r.damage)
    print("lambda_min(mean S) =", np.linalg.eigvalsh(S.mean(axis=0))[0], " (the certificate of sigma_max >= 0 fails)")


# ---------------------------------------------------------------- resultant coefficients in double precision
def fft_tools(seed=35):
    """The random stream and the two evaluations of the resultant coefficients: double precision as in the FFT route,
    and mpmath at the working precision."""
    import mpmath as mp
    rng = np.random.default_rng(seed)

    def rsym(s=1.0):
        a = rng.normal(size=(3, 3))
        return (a + a.T) / 2 * s

    def coeffs_double(br):
        K = 1 << int(np.floor(np.log2(br.delta + 1)) + 1)
        H = K // 2 + 1
        xk = np.broadcast_to(np.exp(-2j * np.pi * np.arange(H) / K), (len(br), H))
        a, b = E.coefficients_in_y(br, xk)
        m1, m2 = br.m1, br.m2
        M = np.zeros((len(br), H, m1 + m2, m1 + m2), dtype=complex)
        for i in range(m2):
            M[:, :, i, i:i + m1 + 1] = a[..., ::-1]
        for i in range(m1):
            M[:, :, m2 + i, i:i + m2 + 1] = b[..., ::-1]
        return np.fft.irfft(np.linalg.det(M), n=K, axis=1)[0], K

    def coeffs_mp(br, K):
        m1, m2 = br.m1, br.m2
        out = []
        for k in range(K):
            x = mp.exp(-2j * mp.pi * k / K)
            rows = []
            for m, which in ((m1, 0), (m2, 1)):
                th = mp.mpf("0.37") * 2 * mp.pi / (m + 1) if br.nu_div else mp.mpf(0)
                ys = [mp.exp(2j * mp.pi * j / (m + 1) + 1j * th) for j in range(m + 1)]
                X = np.array([[x] * (m + 1)], dtype=object)
                Y = np.array([ys], dtype=object)
                vals = br.chart_polys(X, Y)[which][0]
                c = [sum(vals[j] * mp.exp(-2j * mp.pi * j * l / (m + 1)) for j in range(m + 1)) / (m + 1) * mp.exp(-1j * th * l)
                     for l in range(m + 1)]
                rows.append(c)
            a, b = rows
            n = m1 + m2
            M = mp.matrix(n, n)
            for i in range(m2):
                for j in range(m1 + 1):
                    M[i, i + j] = a[m1 - j]
            for i in range(m1):
                for j in range(m2 + 1):
                    M[m2 + i, i + j] = b[m2 - j]
            out.append(mp.det(M))
        return [mp.re(sum(out[k] * mp.exp(2j * mp.pi * k * m / K) for k in range(K)) / K) for m in range(br.delta + 1)]

    def d_rand():
        w = np.sort(rng.normal(size=3))[::-1]
        return w / np.abs(w).max()

    def findley(d):
        return E.Branches("B", (d - d.mean())[None] / np.abs(d - d.mean()).max(), 0.3 * rsym()[None], _model_findley, 4, 6, 36, 4)

    makers = {
        "FS": lambda: E.Branches("A", d_rand()[None], 0.4 * rsym()[None], _model_fs, 5, 4, 29, 6),
        "Findley": lambda: findley(d_rand()),
        "MKBM": lambda: E.Branches("B", d_rand()[None], 0.5 * rsym()[None], _model_mkbm, 6, 10, 80, 6, nu_div=1),
    }
    return mp, rsym, coeffs_double, coeffs_mp, makers


def fft_errors():
    """Coefficient errors of the double-precision FFT against 60 digits, then MKBM on the FFT route (120 cases)."""
    section("Resultant coefficients, double-precision FFT against 60 digits; MKBM on the FFT route")
    mp, rsym, coeffs_double, coeffs_mp, makers = fft_tools()
    mp.mp.dps = 60

    def study(name, make, cases):
        errs, spreads = [], []
        for _ in range(cases):
            br = make()
            cd, K = coeffs_double(br)
            ce = np.array([float(v) for v in coeffs_mp(br, K)])
            peak = np.abs(ce).max()
            errs.append(np.abs(cd[:br.delta + 1] - ce).max() / peak)
            nz = np.abs(ce) > 1e-40 * peak
            spreads.append(np.log10(peak / np.abs(ce[nz]).min()))
        print(f"{name}: coefficient error (max over coefficients, relative to the largest): median {np.median(errs):.1e}, "
              f"max {np.max(errs):.1e}; spread of non-zero coefficients: median {np.median(spreads):.1f}, "
              f"max {np.max(spreads):.1f} decades", flush=True)

    study("FS (delta 29)", makers["FS"], 8)
    study("Findley (delta 36)", makers["Findley"], 8)
    study("MKBM (delta 80)", makers["MKBM"], 4)

    class MKBMfft(ecp.ModifiedKBM):
        def _branches(self, chunk):
            return [(p, replace(br, route="fft")) for p, br in super()._branches(chunk)]

    fft, cheb = MKBMfft(300.0), ecp.ModifiedKBM(300.0)
    miss, worst, n = 0, 0.0, 120
    for _ in range(n):
        S = [150 * rsym(), 150 * rsym()]
        D = 1e-3 * rsym()
        a, b = fft.critical_plane(S, D).damage, cheb.critical_plane(S, D).damage
        gap = (b - a) / b
        worst = max(worst, gap)
        miss += gap > 1e-6
    print(f"MKBM, monomial FFT route against the Chebyshev route, {n} generic cases: {miss} lower by more than 1e-6 "
          f"(worst {100*worst:.1f}%, {worst:.1e})", flush=True)


def spread_two_precisions():
    """Decades spanned by the coefficients that do not change between 40 and 80 digits (the others are zeros of the
    structure, which shrink with the precision)."""
    section("Spread of the genuine resultant coefficients (unchanged between 40 and 80 digits)")
    mp, rsym, coeffs_double, coeffs_mp, makers = fft_tools()
    for name, make in makers.items():
        for case in range(3 if name != "MKBM" else 2):
            br = make()
            _, K = coeffs_double(br)
            out = []
            for dps in (40, 80):
                mp.mp.dps = dps
                out.append(np.array([abs(float(v)) for v in coeffs_mp(br, K)]))
            lo, hi = out
            peak = hi.max()
            genuine = np.abs(lo - hi) <= 1e-6 * np.maximum(hi, 1e-300)
            rel = hi[genuine] / peak
            print(f"{name} case {case}: {int((~genuine).sum())} structural zeros; genuine coefficients span "
                  f"{np.log10(1 / rel.min()):.1f} decades; below 1e-13 of the largest: {int((rel < 1e-13).sum())} of "
                  f"{genuine.sum()}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["degenerate", "compressive", "fft", "spread"]
    print("exact_cp", ecp.__version__, " numpy", np.__version__, flush=True)
    if "degenerate" in which:
        noise_study(True)
        noise_study(False)
    if "compressive" in which:
        masked_hypothesis()
        cs_counterexample()
    if "fft" in which:
        fft_errors()
    if "spread" in which:
        spread_two_precisions()
