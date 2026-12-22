"""Exact search (exact_cp) per point vs batched, against a GEMM plane scan, FS and Findley, N = 36, one thread."""
import os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import exact_cp as ecp
from exact_cp.criteria import FatemiSocie, Findley

rng = np.random.default_rng(0)
P, N = int(sys.argv[1]) if len(sys.argv) > 1 else 200, 36
E, nu, SY, KFS, KF = 210e3, 0.3, 1002.0, 1.0, 0.3


def sym(a):
    return 0.5 * (a + np.swapaxes(a, -1, -2))


# harmonic 3D histories, peak about 400 MPa
psi = np.linspace(0, 2 * np.pi, N, endpoint=False)
A, B, C = (sym(rng.normal(size=(P, 3, 3))) for _ in range(3))
sig = A[:, None] + B[:, None] * np.sin(psi)[None, :, None, None] + C[:, None] * np.cos(psi)[None, :, None, None]
sig *= 400 / np.abs(sig).max(axis=(1, 2, 3))[:, None, None, None]
I = np.eye(3)
eps = ((1 + nu) * sig - nu * np.trace(sig, axis1=2, axis2=3)[..., None, None] * I) / E
d = np.linalg.norm((eps[:, :, None] - eps[:, None, :]).reshape(P, N, N, 9), axis=3)
ia, ib = np.unravel_index(d.reshape(P, -1).argmax(1), (N, N))
de = eps[np.arange(P), ia] - eps[np.arange(P), ib]
ds = sig[np.arange(P), ia] - sig[np.arange(P), ib]


def fib(M):  # Fibonacci lattice, half sphere
    i = np.arange(M) + 0.5
    z = i / M
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def quad6(n):  # n n^T in Voigt-like order with doubled off-diagonals
    return np.c_[n[:, 0] ** 2, n[:, 1] ** 2, n[:, 2] ** 2, 2 * n[:, 0] * n[:, 1], 2 * n[:, 1] * n[:, 2], 2 * n[:, 0] * n[:, 2]]


def v6(T):
    return np.stack([T[..., 0, 0], T[..., 1, 1], T[..., 2, 2], T[..., 0, 1], T[..., 1, 2], T[..., 0, 2]], -1)


def scan(n, Q, crit, p):
    snn = (v6(sig[p]) @ Q.T).max(0)  # (M,)
    R = de[p] if crit == "FS" else ds[p]
    Rn = n @ R
    tau = np.sqrt(np.maximum((Rn * Rn).sum(1) - (Rn * n).sum(1) ** 2, 0))
    return (tau * (1 + KFS * snn / SY)).max() if crit == "FS" else (tau / 2 + KF * snn).max()


def scan_batched(n, Q, crit):  # all points in one GEMM per block of points
    out = np.empty(P)
    blk = max(1, int(2e7 // (N * len(n))))
    for s in range(0, P, blk):
        q = slice(s, s + blk)
        snn = (v6(sig[q]) @ Q.T).max(1)  # (b, M)
        R = de[q] if crit == "FS" else ds[q]
        Rn = np.einsum("mj,bij->bmi", n, R)
        tau = np.sqrt(np.maximum((Rn * Rn).sum(2) - np.einsum("bmi,mi->bm", Rn, n) ** 2, 0))
        f = tau * (1 + KFS * snn / SY) if crit == "FS" else tau / 2 + KF * snn
        out[q] = f.max(1)
    return out


def exact(crit, p=None):
    if p is None:
        return (ecp.fatemi_socie(sig, de, k=KFS, yield_strength=SY) if crit == "FS" else ecp.findley(sig, ds, k=KF)).damage
    return (ecp.fatemi_socie(sig[p], de[p], k=KFS, yield_strength=SY) if crit == "FS" else ecp.findley(sig[p], ds[p], k=KF)).damage


def timed(f):
    t = time.perf_counter(); r = f(); return r, (time.perf_counter() - t) / P * 1e3


if __name__ == "__main__":
    # sanity: GEMM scan equals the package's own damage on a few planes
    n = fib(50); Q = quad6(n)
    for crit, C_ in (("FS", FatemiSocie(KFS, SY)), ("F", Findley(KF))):
        ref = C_.damage(n, sig[0], de[0] if crit == "FS" else ds[0]).max()
        assert abs(scan(n, Q, crit, 0) - ref) < 1e-12 * abs(ref), (crit, scan(n, Q, crit, 0), ref)
    print(f"P = {P} points, N = {N} load cases, one thread")
    for crit in ("FS", "F"):
        fx, tb = timed(lambda: exact(crit))
        _, tp = timed(lambda: np.array([exact(crit, p) for p in range(P)]))
        print(f"\n{crit}: exact_cp batched {tb:7.2f} ms/pt   per point {tp:7.2f} ms/pt   (ratio {tp / tb:.1f})")
        for M in (1_000, 10_000, 100_000):
            n = fib(M); Q = quad6(n)
            fb, sb = timed(lambda: scan_batched(n, Q, crit))
            _, sp = timed(lambda: np.array([scan(n, Q, crit, p) for p in range(P)]))
            err = np.max(1 - fb / fx)
            print(f"   scan {M:>7d} planes: batched {sb:7.2f} ms/pt   per point {sp:7.2f} ms/pt   max rel. error {err:.1e}"
                  f"   min(exact - scan) {np.min(fx - fb):.1e}")
