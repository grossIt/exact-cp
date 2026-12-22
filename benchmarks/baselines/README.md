# Baselines

The methods `exact_cp` is compared with, on the same problem: same load cases, same range pair, same damage parameter.

- `evaluate.py`: the Table 1 parameters on batches of points and planes (`test_evaluate.py` checks them against the
  package's `Criterion.objective` for every criterion of the study).
- `scans.py`: plane scans, a Fibonacci set (cost baseline) and an angular grid with local zooms.
- `seancp_table1.py`: SeAn-CP's three circles from the published package (github.com/achiocca1/SeAn-CP, pinned at
  `a3ade97` in the `benchmarks` dependency group), scored with the Table 1 parameters on the prescribed range pair.
  Checked once (2026-12-19) against the SeAn-CP of the paper's draft: equal to rounding on 2000 FE nodes, eight criteria.
- `seancp_crosscheck.py`: the layer against the package as published (its FS_ext parameter, its own full scan) on the
  package's datasets and on random histories.
- `published_example.py`: the example published with SeAn-CP (S355 notched specimen, three elastic-plastic histories; needs a
  local clone of the SeAn-CP repository): the exact search against the published Findley and Fatemi-Socie maxima and planes,
  and against a refined scan. End of the paper's Findley section.
- `batch_timing.py`: exact search per point and batched, against a GEMM scan.

The accuracy reference of the study is `exact_cp.reference.grid_maximum` (0.5 deg grid and Nelder-Mead), not these scans.
