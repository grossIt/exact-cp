"""Measure empirical scaling of exact-cp vs. Grid Search across P (nodes), N (load cases), and angular resolution."""
from __future__ import annotations

import time
import numpy as np
import exact_cp as ecp


def sym_tensors(rng, shape, scale=100.0):
    a = rng.normal(size=shape)
    return (a + np.swapaxes(a, -1, -2)) / 2 * scale


def grid_hemisphere(step_deg):
    th = np.radians(np.arange(0.0, 90.0 + step_deg, step_deg))
    ph = np.radians(np.arange(0.0, 360.0, step_deg))
    T, P = np.meshgrid(th, ph, indexing="ij")
    return np.c_[(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(), np.cos(T).ravel()]


def run_grid(S: np.ndarray, dE: np.ndarray, grid: np.ndarray, kappa: float = 0.4 / 300.0,
             chunk_p: int = 64, chunk_m: int = 50000) -> np.ndarray:
    P = len(S)
    best_damage = np.zeros(P)
    M = len(grid)
    for m_idx in range(0, M, chunk_m):
        m_end = min(m_idx + chunk_m, M)
        sub_grid = grid[m_idx:m_end]
        g_T = sub_grid.T
        for s_idx in range(0, P, chunk_p):
            e_idx = min(s_idx + chunk_p, P)
            b_S = S[s_idx:e_idx]
            b_dE = dE[s_idx:e_idx]
            Mn = b_dE @ g_T
            norm_proj = (Mn * g_T).sum(axis=1, keepdims=True)
            tang = Mn - norm_proj * g_T
            dgam_2 = np.sqrt((tang * tang).sum(axis=1))
            Sn = b_S @ g_T
            s_proj = (Sn * g_T).sum(axis=2)
            s_max = np.max(s_proj, axis=1)
            fs_vals = dgam_2 * (1.0 + kappa * s_max)
            max_val = np.max(fs_vals, axis=-1)
            best_damage[s_idx:e_idx] = np.maximum(best_damage[s_idx:e_idx], max_val)
    return best_damage


def main():
    rng = np.random.default_rng(42)
    print("=" * 80)
    print("EMPIRICAL SCALING ANALYSIS: exact-cp vs. Grid Search")
    print("=" * 80)

    # ---------------------------------------------------------
    # 1. SCALING WITH LOAD CASES N (P = 2,864 nodes, Fatemi-Socie)
    # ---------------------------------------------------------
    P = 2864
    grid_1deg = grid_hemisphere(1.0)  # 16,200 dirs
    grid_2deg = grid_hemisphere(2.0)  # 4,050 dirs
    grid_05deg = grid_hemisphere(0.5) # 64,800 dirs

    print("\n--- 1. SCALING WITH LOAD CASES N (P = 2,864 nodes) ---")
    print(f"{'N':<4} | {'exact-cp (16w)':<15} | {'exact-cp (1w)':<15} | {'Grid 1 deg':<15} | {'Speedup (16w vs 1 deg)'}")
    print("-" * 75)

    for N in [2, 6, 12, 24]:
        dE = sym_tensors(rng, (P, 3, 3), scale=1e-3)
        # Non-proportional out-of-phase cycle: S(t) = S0 * cos(t) + S1 * sin(t)
        t_steps = np.linspace(0, 2 * np.pi, N, endpoint=False)
        S0 = sym_tensors(rng, (P, 3, 3), scale=120.0)
        S1 = sym_tensors(rng, (P, 3, 3), scale=120.0)
        S = np.stack([S0 * np.cos(t) + S1 * np.sin(t) for t in t_steps], axis=1)

        # exact-cp 16 workers
        t0 = time.perf_counter()
        ecp.fatemi_socie(S, dE, k=0.4, yield_strength=300.0, workers=16)
        t_ecp_16 = time.perf_counter() - t0

        # exact-cp 1 worker
        t0 = time.perf_counter()
        ecp.fatemi_socie(S, dE, k=0.4, yield_strength=300.0, workers=1)
        t_ecp_1 = time.perf_counter() - t0

        # Grid 1 deg
        t0 = time.perf_counter()
        run_grid(S, dE, grid_1deg)
        t_grid1 = time.perf_counter() - t0

        speedup = t_grid1 / t_ecp_16
        print(f"{N:<4} | {t_ecp_16:<15.3f}s | {t_ecp_1:<15.3f}s | {t_grid1:<15.3f}s | {speedup:<.1f}x")

    # ---------------------------------------------------------
    # 2. SCALING WITH GRID ACCURACY (P = 2,864 nodes, N = 6)
    # ---------------------------------------------------------
    print("\n--- 2. SCALING WITH ANGULAR RESOLUTION Delta theta (P = 2,864 nodes, N = 6) ---")
    print(f"{'Resolution':<12} | {'Orientations M':<15} | {'Time (s)':<12} | {'Ratio vs exact-cp (16w)'}")
    print("-" * 70)
    dE = sym_tensors(rng, (P, 3, 3), scale=1e-3)
    t_steps = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    S0 = sym_tensors(rng, (P, 3, 3), scale=120.0)
    S1 = sym_tensors(rng, (P, 3, 3), scale=120.0)
    S = np.stack([S0 * np.cos(t) + S1 * np.sin(t) for t in t_steps], axis=1)

    t0 = time.perf_counter()
    ecp.fatemi_socie(S, dE, k=0.4, yield_strength=300.0, workers=16)
    t_ecp = time.perf_counter() - t0
    print(f"{'exact-cp (16w)':<12} | {'Analytical':<15} | {t_ecp:<12.3f}s | 1.0x (Baseline, Exact)")

    for name, grid in [("Grid 5 deg", grid_hemisphere(5.0)),
                       ("Grid 2 deg", grid_2deg),
                       ("Grid 1 deg", grid_1deg),
                       ("Grid 0.5 deg", grid_05deg)]:
        t0 = time.perf_counter()
        run_grid(S, dE, grid)
        t_g = time.perf_counter() - t0
        print(f"{name:<12} | {len(grid):<15d} | {t_g:<12.3f}s | {t_g / t_ecp:.1f}x slower")

    # ---------------------------------------------------------
    # 3. PROJECTION FOR FULL-SCALE FE MODELS (N = 10 load steps)
    # ---------------------------------------------------------
    print("\n--- 3. PROJECTED RUNTIME FOR LARGE INDUSTRIAL FE MODELS (N = 10 load steps) ---")
    print(f"{'Nodes P':<10} | {'exact-cp (16w)':<18} | {'Grid 1 deg (16w eq.)':<22} | {'Grid 0.5 deg':<18}")
    print("-" * 75)
    # Measure per-node cost
    ms_ecp = (t_ecp_16 / P) * 1000
    ms_g1 = (t_grid1 / P) * 1000
    ms_g05 = ms_g1 * 4.0

    for nodes in [2864, 10000, 50000, 200000, 1000000]:
        s_ecp = (ms_ecp * nodes) / 1000
        s_g1 = (ms_g1 * nodes) / 1000
        s_g05 = (ms_g05 * nodes) / 1000

        def fmt(sec):
            if sec < 60:
                return f"{sec:.1f} s"
            elif sec < 3600:
                return f"{sec / 60:.1f} min"
            else:
                return f"{sec / 3600:.1f} hours"

        print(f"{nodes:<10d} | {fmt(s_ecp):<18} | {fmt(s_g1):<22} | {fmt(s_g05):<18}")

    print("=" * 80)


if __name__ == "__main__":
    main()
