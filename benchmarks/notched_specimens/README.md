# Notched specimens: exact search, SeAn-CP and plane scans on two FE models

The study of Section 3 of the paper (T. Grossi, A. Chiocca, M. Sgamma, "Exact Critical Plane Search for a Class of
Damage Criteria under General Load Histories"). Drivers by A. Chiocca, rewritten on
`exact_cp`.

- Exact search: `exact_cp` through `cp_exact.py`, taken as returned (no seeding, no polish).
- SeAn-CP: the published package, pinned (`../baselines/seancp_table1.py`), scored with the Table 1 parameters.
- Plane scans and the batched criteria: `../baselines/scans.py`, `../baselines/evaluate.py` (checked against the
  package by `../baselines/test_evaluate.py`). Accuracy reference: `exact_cp.reference.grid_maximum`.
- Shared inputs (material, histories, range pair): `common.py`.

## Inputs (`inputs/`)

- `ell20.npz` (specimen A, inclined elliptical notch, 30957 nodes) and `v40.npz` (specimen B, rotated V-groove,
  axisymmetric with torsion, 34096 nodes of the meridional plane): nodal stress and strain of the three unit loads
  (pressure 1 MPa, axial force 1 kN, torque 1 N m). Keys `sig`, `eps` (n, 3 unit loads, 3, 3; tensor strain),
  `elem` (node id), `xyz` (mm). Built by `load_fe.py` from the ANSYS results, which are not distributed.
- `specB_mesh_M4.npz`: mesh of specimen B for the model figure (`make_model_images.py`).

## Running

From this folder, with the `benchmarks` dependency group (`uv sync --group benchmarks`); on a workstation, with
`OPENBLAS_NUM_THREADS=1`. Every output goes to `results/` (listed in `results/README.md`).

```
uv run python search.py ell20 1,3 256                      # FS screening (same for v40)
uv run python analyze_case.py ell20 results/screening_specimenA.json <h> 1 A1   # A3, B1, B3 likewise
uv run python post_cands.py                                # stationary planes of the active branch (maps)
uv run python ksweep_cert.py                               # FS deficit against k_FS
uv run python analyze_case_g.py ell20 results/screening_specimenA.json <h> FA   # FB: v40; then certify_F.py FA
uv run python ksweep_findley.py
uv run python cases_table.py                               # table of the cases
uv run python study_all.py ell20 0 256 <workers>           # all criteria (same for v40); then agg_all.py, uq_exceed.py
uv run python population_run.py ell20 512                  # same for v40; then population_post.py
OMP_NUM_THREADS=1 uv run python timing.py FS               # and Findley, SWT, on an idle machine; `timing.py FS exact` times the exact search again and keeps the other rows
OMP_NUM_THREADS=1 uv run python timing_loadcases.py FS     # time against the number of load cases (about an hour)
uv run python make_model_images.py
uv run python nm_misses.py ell20 0 256; uv run python nm_misses.py v40 0 256; uv run python nm_misses.py summary
uv run python nm_diagnose.py          # after nm_misses.py: why the misses happen
uv run python accuracy.py                                  # exact against grids and the scan (cases, population)
uv run python grid_population.py ell20 0 256   # plain scans (10, 5, 2, 1 deg) and SeAn-CP over the population; same for v40, split the range
uv run python grid_population.py regions       # the same methods at the nodes of the six cases
uv run python scan_post.py                     # tables and figure data of the comparison (life error: life.py)
uv run python test_cp_exact.py random 36                   # acceptance: exact search against the reference
```

`uv run python run_study.py <log folder> <workers>` runs all of the above except the timings, the model images and
the acceptance, in that order, as single-thread processes side by side; after a stop the same command goes on.

`<h>` is the history picked by the screening (largest regional deficit). The generalized strain energy dominates the
cost of `study_all.py`: 20-35 s per point with 12 workers.

## Notes

- Where `exact_cp` attaches a note on hypothesis (iv) (Carpinteri-Spagnoli, generalized strain energy:
  sigma_nn,max >= 0 not certified, or failing on the returned plane), `study_all.py` takes max(exact, scan) and counts
  those points (`n_noted`, `n_scan_above`).
- `timing.py` calls the published SeAn-CP once per point to get its circles; that call is part of SeAn-CP's time.
