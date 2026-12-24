# Results of the notched-specimen study

Every file here is written by a script of `..` (nothing is edited by hand). The figures of the paper read these files.

Cases: `A1`, `A3` (specimen A) and `B1`, `B3` (specimen B), FS with k_FS = 1 or 3; `FA`, `FB`, Findley with
k_F = 0.30 on the histories of A1 and B1. Sy = 1002 MPa, E = 210 GPa, nu = 0.30, N = 36 load cases, peak von Mises
400 MPa. FS values are multiplied by 10^3 in the CSV files of the cases; Findley values are in MPa.

| File | Content | Script |
|---|---|---|
| `screening_specimen{A,B}.json` | FS screening of 256 histories, k_FS = 1 and 3 (25 nodes with the largest bound) | `search.py` |
| `summary_<case>.json` | Record of a case: coefficients, critical nodes, checks against the reference, timings | `analyze_case.py`, `analyze_case_g.py`, `post_cands.py`, `certify_F.py` |
| `history_<case>.csv` | Load cases: cycle fraction, p (MPa), F (kN), T (N m) | `analyze_case*.py` |
| `region_<case>.csv` | Processed nodes: id, x, y, z (mm), f_exact, f_sean, e_loc (%) | `analyze_case*.py`, `certify_F.py` |
| `map_<case>.csv` | Damage parameter on the half sphere at the critical node (phi, theta in deg, f) | `analyze_case*.py` |
| `path{1,2,3}_<case>.csv` | SeAn-CP circles (phi, theta; blank rows where a circle wraps) | `analyze_case*.py` |
| `cands_<case>.csv` | Stationary planes of the active branch | `post_cands.py` |
| `max_<case>.csv` | Row 1: exact critical plane; row 2: SeAn-CP maximum | `analyze_case*.py` |
| `cases_summary.csv` | Table of the six cases | `cases_table.py` |
| `ksweep.csv`, `ksweep_raw.json` | Certified regional deficit (%) against k_FS; `exact_max` = largest deviation from the reference (%) | `ksweep_cert.py` |
| `ksweep_findley.csv` | Deficit (%) against k_F, 150 nodes with the largest bound | `ksweep_findley.py` |
| `study_<geo>_<first>_<last>.json` | Raw records of the all-criteria study, per chunk of histories | `study_all.py` |
| `study_all_specimen{A,B}.json` | The same, merged | `agg_all.py` |
| `allcriteria.csv` | Median, 90th percentile, maximum of the deficit (%), share above 1 %, per criterion and specimen; `ref` = `exact*` where some points used max(exact, scan) | `agg_all.py` |
| `allcriteria_exact_vs_scan.json` | Range of exact/scan - 1, hypothesis notes per criterion and specimen | `agg_all.py` |
| `exceed_<crit>.csv`, `exceed_<crit>_band{A,B}.csv`, `exceed_summary.csv` | Exceedance probability of the deficit with 95 % bootstrap bands | `uq_exceed.py` |
| `population_<geo>.npz` | Deficits (FS, Findley) of the 2 x 512 histories of the convergence sample | `population_run.py` |
| `popconv_<S>_<C>.csv`, `population_convergence.csv` | Share of histories above 1 % against their number, 95 % intervals | `population_post.py` |
| `accuracy_cases.csv` | Critical node of each case: gap 1 - f_grid/f_exact and angle for regular grids of 2 to 0.125 deg and for the reference (0.5 deg grid + Nelder-Mead) | `accuracy.py` |
| `accuracy_population.csv` | All-criteria study: per-history maximum of exact/scan - 1 (median, 90th percentile, maximum), lowest value, histories where the scan is above | `accuracy.py` |
| `timing_<crit>.csv`, `timing_<crit>_info.json` | Work-precision data (methods `scan`, `scan_nm` = 1e3 planes + Nelder-Mead, `seancp`, `exact` batched per case, `exact_pp` one call per point, `exact_nostop` with `stop_at_bound = False`, `exact_noprune` with `prune_branches = False`); info: machine, versions, and per case the share of branches pruned, the share of points settled by the bound, the branches solved per point and the three exact times. `<crit>`: FS, Findley, SWT | `timing.py` |
| `timing_<crit>_N.csv` | Time per point against the number of load cases N (the histories of the timing set sampled with N load cases): exact search, the same without the stop, scans of 1e2 to 1e5 planes with their largest error, share of settled points | `timing_loadcases.py` |
| `nm_misses_<geo>_<first>_<last>.npz`, `nm_misses.csv` | Scan of 1e3 planes + Nelder-Mead against the exact search, FS and Findley, at the ten nodes of every history of the population: misses (error above 1e-10) per point and per history | `nm_misses.py` |
| `timing_<crit>_nm.csv` | Fig. 12 point of scan + Nelder-Mead: time per point from `timing_<crit>.csv`, largest error over the population from `nm_misses.csv` | `nm_misses.py summary` |
| `nm_diagnose.csv` | The misses of `nm_misses.py` classified (all above 1e-4, 150 smaller ones per criterion and specimen): angle to the exact plane, restart, local-maximum test, ties of sigma_nn,max | `nm_diagnose.py` |
| `spec{A,B}_{full,notch}.png` | Raster layers of the model figure | `make_model_images.py` |
| `gridpop_specimen{A,B}.npz` (merged from the chunks `gridpop_<geo>_*.npz`) | Regional deficit of scans of 10, 5, 2, 1 deg spacing and of SeAn-CP, all criteria, per history; FS and Findley also per node, with the angle to the exact plane | `grid_population.py`, `scan_post.py` |
| `gridregion_<case>.npz` | The same methods at the processed nodes of a case | `grid_population.py regions` |
| `methods_*.csv`, `methods_summary.json` | Deficits, exceedance shares, life errors, case table and parity data of the paper's figures | `scan_post.py` |
| `acceptance_*.csv` | Exact search against the reference, per point | `test_cp_exact.py` |
