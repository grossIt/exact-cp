"""The SeAn-CP layer of the study (seancp_table1.py) against the published `seancp` package (github.com/achiocca1/SeAn-CP).

Checks, for FS:
  A  the layer: the package's plane families, sampled and zoomed, scored with the Table 1 FS
  B  the package's plane families (its _anchors and _family_normals) on 20000 angles each, Table 1 FS
  C  the package as published: seancp_fs_ext (FS_ext: per-plane shear amplitude, Macaulay bracket)
  D  exact_cp (Table 1 FS), and E the package's full scan of FS_ext
A == B says the layer searches the package's planes; C, E show what the FS_ext parameter changes.

usage (from this folder, with the benchmarks dependency group; the published datasets come from a clone of SeAn-CP):
  uv run --group benchmarks python seancp_crosscheck.py <path to a SeAn-CP clone at a3ade97> [n_random]
"""
import sys, os
import numpy as np
import exact_cp as ecp
from seancp import SampledHistory, seancp_fs_ext, full_plane_scan
from seancp.core import _anchors, _family_normals
from evaluate import evaluate
from seancp_table1 import seancp_many

SEANCP = sys.argv[1]
SY = 1002.0


def longest_chord(eps):
    v = eps.reshape(len(eps), -1, 9); g = np.einsum('enk,emk->enm', v, v); dn = np.einsum('enn->en', g)
    a, b = np.divmod((dn[:, :, None] + dn[:, None, :] - 2*g).reshape(len(eps), -1).argmax(1), v.shape[1])
    return a, b, eps[np.arange(len(eps)), a] - eps[np.arange(len(eps)), b]


def fs_eval(n, de, sig, k):
    """Table 1 FS with constant k / SY (k already scaled to SY)."""
    mat = dict(kFS=k, Sy=SY)
    return evaluate('FS', n[None], de[None], de[None], sig[None], mat)[0]

NR = int(sys.argv[2]) if len(sys.argv) > 2 else 100


def published_case(name):
    rows = np.loadtxt(os.path.join(SEANCP, name, "risultati_368.csv"), delimiter=",", skiprows=2)
    def tens(c, half):
        f = 0.5 if half else 1.0
        T = np.zeros((len(c), 3, 3))
        T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = c[:, 0], c[:, 1], c[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = f * c[:, 3]; T[:, 1, 2] = T[:, 2, 1] = f * c[:, 4]; T[:, 0, 2] = T[:, 2, 0] = f * c[:, 5]
        return T
    eps = tens(rows[:, 1:7], True) + tens(rows[:, 7:13], True)  # elastic + plastic, ANSYS engineering shear
    return tens(rows[:, 13:19], False), eps


def random_cases(n, rng):
    psi = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    out = []
    for _ in range(n):
        A, B, C = (0.5 * (m + m.T) for m in rng.normal(size=(3, 3, 3)))
        s = A + B * np.sin(psi)[:, None, None] + C * np.cos(psi)[:, None, None]
        s *= 400 / np.abs(s).max()
        e = (1.3 * s - 0.3 * np.trace(s, axis1=1, axis2=2)[:, None, None] * np.eye(3)) / 210e3
        out.append((s, e))
    return out


def public_families_table1(sig, eps, k_eff, samples=20000):
    diff, s0, s1, _ = _anchors(SampledHistory(sig, eps), None)
    ang = np.linspace(0, np.pi, samples, endpoint=False)
    best = -np.inf
    for T in (diff, s0, s1):
        best = max(best, fs_eval(_family_normals(T, ang), diff, sig, k_eff).max())
    return best, diff


def run(label, sig, eps, k, sy):
    k_eff = k * SY / sy                     # fs_eval divides by SY
    a, b, de = longest_chord(eps[None])
    fA = seancp_many('FS', de, de, sig[None], eps[None], dict(kFS=k_eff, Sy=SY))[0][0]
    fB, diff = public_families_table1(sig, eps, k_eff)
    same_range = np.allclose(np.abs(diff), np.abs(de[0]), rtol=0, atol=1e-15)
    h = SampledHistory(sig, eps)
    fC = seancp_fs_ext(h, k_fs=k, sigma_y=sy).value
    fD = ecp.fatemi_socie(sig, de[0], k=k, yield_strength=sy).damage
    fE = full_plane_scan(h, k_fs=k, sigma_y=sy)[0]
    return dict(label=label, same_range=same_range, A=fA, B=fB, C=fC, D=fD, E=fE)


if __name__ == "__main__":
    rows = [run(c, *published_case(c), 0.4, 300.0) for c in
            ("Results_2D_TE_TO_PROP", "Results_2D_TE_TO_NON_PROP_1", "Results_2D_TE_TO_NON_PROP_2")]
    for r in rows:
        print(f"{r['label']:28s} same range {r['same_range']}  A {r['A']:.10e}  B {r['B']:.10e}  "
              f"A/B-1 {r['A']/r['B']-1:+.1e}  deficit 1-A/D {1-r['A']/r['D']:.2e}  "
              f"FS_ext: SeAn-CP C {r['C']:.6e} scan E {r['E']:.6e} (1-C/E {1-r['C']/r['E']:.2e})")
    rng = np.random.default_rng(1)
    R = [run(f"random {i}", s, e, 1.0, 1002.0) for i, (s, e) in enumerate(random_cases(NR, rng))]
    AB = np.array([r["A"] / r["B"] - 1 for r in R]); dA = np.array([1 - r["A"] / r["D"] for r in R])
    dC = np.array([1 - r["C"] / r["E"] for r in R]); CA = np.array([r["C"] / r["A"] - 1 for r in R])
    print(f"\n{NR} random 3D harmonic histories (N = 36, k = 1, Sy = 1002):")
    print(f"  same anchor pair in all: {all(r['same_range'] for r in R)}")
    print(f"  A/B - 1: min {AB.min():+.1e}  max {AB.max():+.1e}")
    print(f"  deficit of SeAn-CP on Table 1 FS (1 - A/D): median {np.median(dA):.1e}  max {dA.max():.2e}")
    print(f"  deficit of public SeAn-CP on FS_ext (1 - C/E): median {np.median(dC):.1e}  max {dC.max():.2e}")
    print(f"  FS_ext value against Table 1 FS value (C/A - 1): min {CA.min():+.2e}  max {CA.max():+.2e}")
