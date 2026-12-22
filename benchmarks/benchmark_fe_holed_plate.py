"""FE Holed-Plate Benchmark: exact-cp vs. SeAn-CP vs. Grid Search.

Loads the in-house 2D plane stress holed-plate biaxial fatigue FE dataset (2,864 nodes, 2 load steps),
evaluates Fatemi-Socie (k=0.4, Sy=300 MPa) using:
  1. exact-cp (serial, 1 process)
  2. exact-cp (parallel, workers=8)
  3. exact-cp (parallel, workers=16)
  4. SeAn-CP semi-analytical Mohr trajectory sweep (Sgamma et al., IJFatigue 2024)
  5. Discrete Grid Search (5 deg resolution, 1,368 orientations/node)
  6. Discrete Grid Search (1 deg resolution, 32,760 orientations/node)
  7. Discrete Grid Search (0.1 deg resolution, 3,243,600 orientations/node)
  8. Commercial Fatigue Suite Workflow: Grid 5 deg + Nelder-Mead local refinement

Reports timing, peak damage, notch root localization, and angular agreement across the mesh and in the critical zone.
"""
from __future__ import annotations

import concurrent.futures
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

import exact_cp as ecp


def load_holed_plate(csv_path: str | Path, E_mod: float = 200000.0, nu_poisson: float = 0.3):
    """Load stresses and compute elastic strain range for 2,864 nodes across 2 load steps."""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = None
        rows = []
        for r in reader:
            if not r or r[0].startswith("#"):
                continue
            if header is None:
                header = r
                continue
            rows.append(r)

    s1_dict: dict[int, tuple[list[float], list[float]]] = {}
    s2_dict: dict[int, list[float]] = {}
    for r in rows:
        nid = int(r[0])
        coords = [float(r[3]), float(r[4]), float(r[5])]
        s_comp = [float(r[6]), float(r[7]), float(r[8]), float(r[9]), float(r[10]), float(r[11])]
        step = int(r[12])
        if step == 1:
            s1_dict[nid] = (coords, s_comp)
        elif step == 2:
            s2_dict[nid] = s_comp

    node_ids = sorted(s1_dict.keys())
    P = len(node_ids)
    coords = np.zeros((P, 3))
    S = np.zeros((P, 2, 3, 3))

    for idx, nid in enumerate(node_ids):
        c, s1 = s1_dict[nid]
        s2 = s2_dict[nid]
        coords[idx] = c
        S[idx, 0] = [[s1[0], s1[3], s1[5]], [s1[3], s1[1], s1[4]], [s1[5], s1[4], s1[2]]]
        S[idx, 1] = [[s2[0], s2[3], s2[5]], [s2[3], s2[1], s2[4]], [s2[5], s2[4], s2[2]]]

    # Isotropic linear elastic strain range: eps = (1+nu)/E * S - nu/E * tr(S)*I
    trace_S = np.trace(S, axis1=-2, axis2=-1)[..., None, None]
    eye = np.eye(3)[None, None, :, :]
    eps = (1.0 + nu_poisson) / E_mod * S - (nu_poisson / E_mod) * trace_S * eye
    delta_eps = eps[:, 1] - eps[:, 0]

    return np.array(node_ids), coords, S, delta_eps


# ---------------------------------------------------------------- SeAn-CP Baseline
def run_sean_cp_single(delta_eps_i: np.ndarray, sig_1_i: np.ndarray, sig_2_i: np.ndarray,
                       kappa: float, d_omega: float = 0.001) -> tuple[float, np.ndarray]:
    """SeAn-CP algorithm (Sgamma, Chiocca, Frendo, IJFatigue 2024)."""
    def sorted_eig(mat: np.ndarray):
        w, v = np.linalg.eigh(mat)
        idx = np.argsort(w)[::-1]
        return w[idx], v[:, idx]

    _, v_eps = sorted_eig(delta_eps_i)
    _, v_s1 = sorted_eig(sig_1_i)
    _, v_s2 = sorted_eig(sig_2_i)

    omega_vals = np.arange(0, np.pi / 4 + d_omega, d_omega)
    best_fs = -1.0
    best_n = np.array([0.0, 0.0, 1.0])

    for v_mat in (v_eps, v_s1, v_s2):
        n_sub_list = []
        for ph_offset in (0.0, np.pi / 2):
            phase = omega_vals + ph_offset
            c, s = np.cos(phase), np.sin(phase)
            zeros = np.zeros_like(s)
            for sign in (1.0, -1.0):
                coords = np.vstack([sign * s, zeros, c])
                n_batch = (v_mat @ coords).T
                n_sub_list.append(n_batch)

        n_all = np.vstack(n_sub_list)
        # Vectorized evaluation
        e_n = n_all @ delta_eps_i
        tang = e_n - np.sum(e_n * n_all, axis=-1, keepdims=True) * n_all
        dgam_2 = np.sqrt(np.sum(tang * tang, axis=-1))
        s1_val = np.einsum("ij,jk,ik->i", n_all, sig_1_i, n_all)
        s2_val = np.einsum("ij,jk,ik->i", n_all, sig_2_i, n_all)
        s_max = np.maximum(s1_val, s2_val)
        fs_vals = dgam_2 * (1.0 + kappa * s_max)

        idx_max = int(np.argmax(fs_vals))
        if fs_vals[idx_max] > best_fs:
            best_fs = float(fs_vals[idx_max])
            best_n = n_all[idx_max]

    return best_fs, best_n


# ---------------------------------------------------------------- Grid Search Baseline
def hemisphere_grid(step_deg: float) -> np.ndarray:
    th = np.radians(np.arange(0.0, 90.0 + step_deg, step_deg))
    ph = np.radians(np.arange(0.0, 360.0, step_deg))
    T, P = np.meshgrid(th, ph, indexing="ij")
    return np.c_[(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(), np.cos(T).ravel()]


def _grid_worker(args: tuple[np.ndarray, np.ndarray, float, np.ndarray, int, int]) -> tuple[np.ndarray, np.ndarray]:
    sub_S, sub_dE, kappa, grid, chunk_p, chunk_m = args
    P = len(sub_S)
    best_damage = np.zeros(P)
    best_normals = np.zeros((P, 3))
    M = len(grid)

    for m_idx in range(0, M, chunk_m):
        m_end = min(m_idx + chunk_m, M)
        sub_grid = grid[m_idx:m_end]
        g_T = sub_grid.T  # shape (3, Mc)

        for s_idx in range(0, P, chunk_p):
            e_idx = min(s_idx + chunk_p, P)
            b_S = sub_S[s_idx:e_idx]          # (C, 2, 3, 3)
            b_dE = sub_dE[s_idx:e_idx]        # (C, 3, 3)

            # Strain range projection: Mn has shape (C, 3, Mc)
            Mn = b_dE @ g_T
            norm_proj = (Mn * g_T).sum(axis=1, keepdims=True)  # (C, 1, Mc)
            tang = Mn - norm_proj * g_T                        # (C, 3, Mc)
            dgam_2 = np.sqrt((tang * tang).sum(axis=1))        # (C, Mc)

            # Stress projection: Sn has shape (C, 2, 3, Mc)
            Sn = b_S @ g_T
            s_proj = (Sn * g_T).sum(axis=2)                    # (C, 2, Mc)
            s_max = np.max(s_proj, axis=1)                     # (C, Mc)

            fs_vals = dgam_2 * (1.0 + kappa * s_max)           # (C, Mc)
            max_idx = np.argmax(fs_vals, axis=-1)
            max_val = np.take_along_axis(fs_vals, max_idx[:, None], axis=-1).squeeze(-1)

            cur_best = best_damage[s_idx:e_idx]
            better = max_val > cur_best
            if np.any(better):
                best_damage[s_idx:e_idx] = np.where(better, max_val, cur_best)
                best_normals[s_idx:e_idx][better] = sub_grid[max_idx[better]]

    return best_damage, best_normals


def run_grid_search_nodes(S: np.ndarray, delta_eps: np.ndarray, kappa: float, grid: np.ndarray,
                          workers: int = 1, chunk_p: int = 64, chunk_m: int = 100000) -> tuple[np.ndarray, np.ndarray]:
    """Batched and optionally parallelized grid search across nodes."""
    P = len(S)
    if workers <= 1 or P < workers * 2:
        return _grid_worker((S, delta_eps, kappa, grid, chunk_p, chunk_m))

    node_chunks = [c for c in np.array_split(np.arange(P), workers) if len(c) > 0]
    tasks = [
        (S[idx], delta_eps[idx], kappa, grid, chunk_p, chunk_m)
        for idx in node_chunks
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_grid_worker, tasks))

    best_damage = np.concatenate([r[0] for r in results], axis=0)
    best_normals = np.concatenate([r[1] for r in results], axis=0)
    return best_damage, best_normals


def _polish_worker(args: tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Worker task: Nelder-Mead local optimization starting from coarse grid candidate."""
    import scipy.optimize as opt

    sub_S, sub_dE, kappa, init_damage, init_normals = args
    P = len(sub_S)
    refined_damage = np.zeros(P)
    refined_normals = np.zeros((P, 3))

    for p in range(P):
        S_p = sub_S[p]
        dE_p = sub_dE[p]
        n0 = init_normals[p]

        def obj(p_vec: np.ndarray) -> float:
            norm = float(np.linalg.norm(p_vec))
            if norm < 1e-14:
                return 0.0
            n = p_vec / norm
            Mn = dE_p @ n
            tang = Mn - np.dot(Mn, n) * n
            dgam_2 = float(np.linalg.norm(tang))
            s1 = float(np.dot(n, S_p[0] @ n))
            s2 = float(np.dot(n, S_p[1] @ n))
            s_max = max(s1, s2)
            return -dgam_2 * (1.0 + kappa * s_max)

        res = opt.minimize(obj, n0, method="Nelder-Mead",
                           options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 300})
        dmg = -float(res.fun)
        norm_res = float(np.linalg.norm(res.x))
        n_opt = res.x / (norm_res if norm_res > 1e-12 else 1.0)

        # Retain better of coarse vs polished (hill-climbing monotonically non-decreasing)
        if dmg >= init_damage[p]:
            refined_damage[p] = dmg
            refined_normals[p] = n_opt
        else:
            refined_damage[p] = init_damage[p]
            refined_normals[p] = n0

    return refined_damage, refined_normals


def run_grid_with_polishing(S: np.ndarray, delta_eps: np.ndarray, kappa: float,
                            grid: np.ndarray, workers: int = 1) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Mirror commercial fatigue suites (e.g. nCode, fe-safe): Coarse grid sweep + Nelder-Mead local refinement."""
    t0 = time.perf_counter()
    # Stage 1: Coarse discrete orientation search
    coarse_damage, coarse_normals = run_grid_search_nodes(S, delta_eps, kappa, grid, workers=workers)
    t_coarse = time.perf_counter() - t0

    # Stage 2: Local continuous optimization from grid maximum
    t1 = time.perf_counter()
    P = len(S)
    if workers <= 1 or P < workers * 2:
        refined_damage, refined_normals = _polish_worker((S, delta_eps, kappa, coarse_damage, coarse_normals))
    else:
        node_chunks = [c for c in np.array_split(np.arange(P), workers) if len(c) > 0]
        tasks = [
            (S[idx], delta_eps[idx], kappa, coarse_damage[idx], coarse_normals[idx])
            for idx in node_chunks
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_polish_worker, tasks))
        refined_damage = np.concatenate([r[0] for r in results], axis=0)
        refined_normals = np.concatenate([r[1] for r in results], axis=0)
    t_polish = time.perf_counter() - t1
    total_time = time.perf_counter() - t0
    return refined_damage, refined_normals, total_time, t_coarse, t_polish


def angle_between_normals(n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
    """Angle in degrees between planes (accounting for antipodal sign invariance)."""
    dots = np.abs(np.sum(n1 * n2, axis=-1))
    return np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))


def main():
    data_path = Path(__file__).parent / "data" / "hole_plate_fatigue.csv"
    if not data_path.exists():
        print(f"Error: {data_path} not found.")
        sys.exit(1)

    print(f"==========================================================================")
    print(f"FE HOLED-PLATE BENCHMARK: exact-cp vs. SeAn-CP vs. Grid Search")
    print(f"==========================================================================")
    node_ids, coords, S, delta_eps = load_holed_plate(data_path)
    P = len(node_ids)
    k_fs = 0.4
    Sy = 300.0
    kappa = k_fs / Sy
    print(f"FE Mesh: {P} corner nodes, 2 load steps (alternating 90 deg biaxial tension)")
    print(f"Criterion: Fatemi-Socie (k={k_fs}, Sy={Sy} MPa, kappa={kappa:.6f} 1/MPa)\n")

    results = {}

    # 1. exact-cp serial
    print(f"[*] Running exact-cp (workers=1)...", end="", flush=True)
    t0 = time.perf_counter()
    res_ecp_1 = ecp.fatemi_socie(S, delta_eps, k=k_fs, yield_strength=Sy, workers=1)
    t_ecp_1 = time.perf_counter() - t0
    results["exact-cp (1 w)"] = {
        "time": t_ecp_1, "damage": res_ecp_1.damage, "normals": res_ecp_1.normals,
        "notch_idx": res_ecp_1.most_critical
    }
    print(f" done ({t_ecp_1:.3f} s, {t_ecp_1/P*1000:.3f} ms/node)")

    # 2. exact-cp parallel (8 workers)
    print(f"[*] Running exact-cp (workers=8)...", end="", flush=True)
    t0 = time.perf_counter()
    res_ecp_8 = ecp.fatemi_socie(S, delta_eps, k=k_fs, yield_strength=Sy, workers=8)
    t_ecp_8 = time.perf_counter() - t0
    results["exact-cp (8 w)"] = {
        "time": t_ecp_8, "damage": res_ecp_8.damage, "normals": res_ecp_8.normals,
        "notch_idx": res_ecp_8.most_critical
    }
    print(f" done ({t_ecp_8:.3f} s, {t_ecp_8/P*1000:.3f} ms/node)")

    # 3. exact-cp parallel (16 workers)
    print(f"[*] Running exact-cp (workers=16)...", end="", flush=True)
    t0 = time.perf_counter()
    res_ecp_16 = ecp.fatemi_socie(S, delta_eps, k=k_fs, yield_strength=Sy, workers=16)
    t_ecp_16 = time.perf_counter() - t0
    results["exact-cp (16 w)"] = {
        "time": t_ecp_16, "damage": res_ecp_16.damage, "normals": res_ecp_16.normals,
        "notch_idx": res_ecp_16.most_critical
    }
    print(f" done ({t_ecp_16:.3f} s, {t_ecp_16/P*1000:.3f} ms/node)")

    # 4. SeAn-CP Mohr Trajectory Search
    print(f"[*] Running SeAn-CP (Mohr circle trajectory sweep, d_omega=0.001)...", end="", flush=True)
    t0 = time.perf_counter()
    sean_damage = np.zeros(P)
    sean_normals = np.zeros((P, 3))
    for p in range(P):
        d_p, n_p = run_sean_cp_single(delta_eps[p], S[p, 0], S[p, 1], kappa=kappa, d_omega=0.001)
        sean_damage[p] = d_p
        sean_normals[p] = n_p
    t_sean = time.perf_counter() - t0
    results["SeAn-CP (1 w)"] = {
        "time": t_sean, "damage": sean_damage, "normals": sean_normals,
        "notch_idx": int(np.argmax(sean_damage))
    }
    print(f" done ({t_sean:.3f} s, {t_sean/P*1000:.3f} ms/node)")

    # 5. Grid Search 5 deg (1,368 orientations)
    print(f"[*] Running Grid Search 5 deg (1,368 orientations/node)...", end="", flush=True)
    grid_5 = hemisphere_grid(step_deg=5.0)
    t0 = time.perf_counter()
    g5_damage, g5_normals = run_grid_search_nodes(S, delta_eps, kappa, grid_5, workers=1)
    t_g5 = time.perf_counter() - t0
    results["Grid 5 deg (1 w)"] = {
        "time": t_g5, "damage": g5_damage, "normals": g5_normals,
        "notch_idx": int(np.argmax(g5_damage))
    }
    print(f" done ({t_g5:.3f} s, {t_g5/P*1000:.3f} ms/node)")

    # 6. Grid Search 1 deg (32,760 orientations)
    print(f"[*] Running Grid Search 1 deg (32,760 orientations/node)...", end="", flush=True)
    grid_1 = hemisphere_grid(step_deg=1.0)
    t0 = time.perf_counter()
    g1_damage, g1_normals = run_grid_search_nodes(S, delta_eps, kappa, grid_1, workers=1)
    t_g1 = time.perf_counter() - t0
    results["Grid 1 deg (1 w)"] = {
        "time": t_g1, "damage": g1_damage, "normals": g1_normals,
        "notch_idx": int(np.argmax(g1_damage))
    }
    print(f" done ({t_g1:.3f} s, {t_g1/P*1000:.3f} ms/node)")

    # 7. Grid Search 0.1 deg (3,243,600 orientations)
    print(f"[*] Running Grid Search 0.1 deg (3,243,600 orientations/node, workers=16)...", end="", flush=True)
    grid_01 = hemisphere_grid(step_deg=0.1)
    t0 = time.perf_counter()
    g01_damage, g01_normals = run_grid_search_nodes(S, delta_eps, kappa, grid_01, workers=16)
    t_g01 = time.perf_counter() - t0
    results["Grid 0.1 deg (16 w)"] = {
        "time": t_g01, "damage": g01_damage, "normals": g01_normals,
        "notch_idx": int(np.argmax(g01_damage))
    }
    print(f" done ({t_g01:.3f} s, {t_g01/P*1000:.3f} ms/node)")

    # 8. Commercial Suite Workflow: Grid 5 deg + Nelder-Mead Polishing (workers=16)
    print(f"[*] Running Grid 5 deg + Nelder-Mead Polishing (workers=16)...", end="", flush=True)
    g5_pol_dmg_16, g5_pol_norm_16, t_g5_pol_16, t_c_16, t_p_16 = run_grid_with_polishing(
        S, delta_eps, kappa, grid_5, workers=16
    )
    results["Grid 5d + Polish (16w)"] = {
        "time": t_g5_pol_16, "damage": g5_pol_dmg_16, "normals": g5_pol_norm_16,
        "notch_idx": int(np.argmax(g5_pol_dmg_16))
    }
    print(f" done ({t_g5_pol_16:.3f} s, {t_g5_pol_16/P*1000:.3f} ms/node [coarse: {t_c_16:.3f}s, polish: {t_p_16:.3f}s])")

    # 9. Commercial Suite Workflow: Grid 5 deg + Nelder-Mead Polishing (workers=1)
    print(f"[*] Running Grid 5 deg + Nelder-Mead Polishing (workers=1)...", end="", flush=True)
    g5_pol_dmg_1, g5_pol_norm_1, t_g5_pol_1, t_c_1, t_p_1 = run_grid_with_polishing(
        S, delta_eps, kappa, grid_5, workers=1
    )
    results["Grid 5d + Polish (1w)"] = {
        "time": t_g5_pol_1, "damage": g5_pol_dmg_1, "normals": g5_pol_norm_1,
        "notch_idx": int(np.argmax(g5_pol_dmg_1))
    }
    print(f" done ({t_g5_pol_1:.3f} s, {t_g5_pol_1/P*1000:.3f} ms/node [coarse: {t_c_1:.3f}s, polish: {t_p_1:.3f}s])")

    # Baseline: exact-cp
    ref_damage = results["exact-cp (1 w)"]["damage"]
    ref_normals = results["exact-cp (1 w)"]["normals"]
    notch_p = results["exact-cp (1 w)"]["notch_idx"]
    notch_nid = node_ids[notch_p]
    notch_coord = coords[notch_p]
    peak_exact = ref_damage[notch_p]

    # Critical zone masks
    mask_high = ref_damage >= 0.50 * peak_exact
    mask_notch = ref_damage >= 0.80 * peak_exact
    n_high = int(np.sum(mask_high))
    n_notch = int(np.sum(mask_notch))

    print(f"\n==========================================================================")
    print(f"BENCHMARK RESULTS SUMMARY (2,864 FE NODES)")
    print(f"==========================================================================")
    print(f"{'Method':<20} | {'Time (s)':<9} | {'ms/node':<8} | {'Speedup':<8} | {'Peak FS':<11} | {'Rel Err %':<10} | {'Max Ang Err':<12}")
    print(f"---------------------+-----------+----------+----------+-------------+------------+-------------")

    base_time = results["exact-cp (1 w)"]["time"]
    for name, r in results.items():
        t = r["time"]
        ms_node = t / P * 1000
        speedup = base_time / t
        peak_val = float(np.max(r["damage"]))
        peak_err = (peak_val - peak_exact) / peak_exact * 100.0
        ang_err = float(np.max(angle_between_normals(r["normals"], ref_normals)))
        print(f"{name:<20} | {t:<9.3f} | {ms_node:<8.3f} | {speedup:<8.2f}x | {peak_val:<11.8f} | {peak_err:<+10.4f} | {ang_err:<11.2f} deg")

    print(f"--------------------------------------------------------------------------")
    print(f"ACCURACY IN CRITICAL NOTCH ZONE (Nodes with FS >= 50% Peak, N={n_high}):")
    print(f"{'Method':<20} | {'Max Dmg Rel Err %':<18} | {'Mean Ang Err':<14} | {'Max Ang Err':<14}")
    print(f"---------------------+--------------------+----------------+---------------")
    for name in ("SeAn-CP (1 w)", "Grid 5 deg (1 w)", "Grid 1 deg (1 w)", "Grid 0.1 deg (16 w)",
                 "Grid 5d + Polish (16w)", "Grid 5d + Polish (1w)"):
        r = results[name]
        dmg_err = np.max(np.abs(r["damage"][mask_high] - ref_damage[mask_high])) / peak_exact * 100.0
        angs = angle_between_normals(r["normals"][mask_high], ref_normals[mask_high])
        print(f"{name:<20} | {dmg_err:<18.4f} | {np.mean(angs):<11.2f} deg | {np.max(angs):<11.2f} deg")

    print(f"--------------------------------------------------------------------------")
    print(f"NOTCH ROOT PEAK NODE: ID {notch_nid} at (x={notch_coord[0]:.1f}, y={notch_coord[1]:.1f}, z={notch_coord[2]:.1f}) mm")
    print(f"Peak Damage: {peak_exact:.8f}")
    print(f"Critical Normal: [{ref_normals[notch_p, 0]:.6f}, {ref_normals[notch_p, 1]:.6f}, {ref_normals[notch_p, 2]:.6f}]")
    th_deg = float(np.degrees(np.arccos(np.clip(ref_normals[notch_p, 2], -1.0, 1.0))))
    ph_deg = float(np.degrees(np.arctan2(ref_normals[notch_p, 1], ref_normals[notch_p, 0])))
    print(f"Critical Plane Orientation: theta = {th_deg:.2f} deg, phi = {ph_deg:.2f} deg")
    print(f"==========================================================================\n")


if __name__ == "__main__":
    main()
