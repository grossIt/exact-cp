# Symbolic verification of the theory

Checks of the statements of the paper's Theory section in exact arithmetic (SymPy, mpmath), for every criterion of
Table 1. They build each criterion's polynomial system from the damage parameter, take the resultants exactly and
compare the result with a dense grid polished by Nelder-Mead. They are the verification behind the theory, slow and
exact; the solver of record is the package `exact_cp`.

`uv sync --group benchmarks`, then from the repository root:

| Script | What it checks |
|---|---|
| `generality_systems.py` | Library: criteria of Table 1 as branch builders, the polynomial system, degree bounds, boundary and degenerate candidates, true damage parameters |
| `generality_check.py` | The critical plane solves the system; degree of the resultant against the bound |
| `generality_endtoend.py` | Exact route end to end (resultant, real roots at 60 digits, all candidates) against the grid |
| `generality_tangency.py` | Lemma L2 (tangency) for a non-polynomial damage parameter |
| `test_degenerate_eigenspaces.py` | Repeated eigenvalues of the range tensor (circles of rho = 0, hydrostatic case), FS, SWT, Findley |
| `test_edge_cases.py` | Part A: the package (FS) on proportional, coaxial, torsion, R == 0, near-degenerate and extreme data. Part B: the exact route for FS, SWT, Findley on the same classes. Part C: the exact route for CS, MKBM, MSWT, GSE on sparse data (300 s per case) |

```
uv run python benchmarks/symbolic/generality_check.py
uv run python benchmarks/symbolic/generality_endtoend.py
uv run python benchmarks/symbolic/generality_tangency.py
uv run python benchmarks/symbolic/test_degenerate_eigenspaces.py
uv run python benchmarks/symbolic/test_edge_cases.py --part all     # an hour or more; run on a workstation
```
