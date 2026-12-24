<h1 align="center">exact-cp</h1>

<h3 align="center">Exact critical planes for multiaxial fatigue</h3>

<p align="center">
  <img src=".github/assets/stationary_curves.png" width="430" alt="Sphere of plane orientations shaded by the damage parameter, with two curves crossing at the stationary planes and a star on the critical plane">
</p>

<p align="center">
  <a href="https://github.com/grossIt/exact-cp/actions/workflows/tests.yml"><img src="https://github.com/grossIt/exact-cp/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://exact-cp.readthedocs.io/"><img src="https://readthedocs.org/projects/exact-cp/badge/?version=latest" alt="Documentation"></a>
  <a href="https://pypi.org/project/exact-cp/"><img src="https://img.shields.io/pypi/v/exact-cp.svg?color=de6242" alt="PyPI version"></a>
  <a href="https://doi.org/10.5281/zenodo.25528771"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25528771-1f5082.svg" alt="DOI 10.5281/zenodo.25528771"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/pypi/pyversions/exact-cp.svg?color=3776ab&logo=python&logoColor=white" alt="Supported Python versions"></a>
  <a href="https://numpy.org"><img src="https://img.shields.io/badge/needs%20only-NumPy-013243.svg?logo=numpy" alt="Needs only NumPy"></a>
  <a href="LICENSE"><img src="https://img.shields.io/pypi/l/exact-cp.svg?color=green" alt="MIT license"></a>
  <a href="https://peps.python.org/pep-0561/"><img src="https://img.shields.io/badge/typing-typed-1f5082.svg" alt="Typed"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/paper-in%20preparation-5a1029.svg" alt="Paper in preparation"></a>
</p>

Give it the load history of a material point: it returns the critical plane and the damage parameter there, for
proportional, non-proportional and non-coaxial loading. It finds the planes by solving polynomial equations, so there is
no angular step to choose and no starting point to guess.

## Quick reference

```python
import exact_cp as ecp

# Two load cases of one point, in MPa (Voigt order: xx, yy, zz, yz, xz, xy) ...
stresses = ecp.from_voigt([[ -10, -140, -180,  40, 250, 250],
                           [-220, -450, -360, -20, 260, 210]])
# ... and the strain range between them (tensor shear strains)
strain_range = ecp.from_voigt([-2.8e-3, 3.8e-3, -1.4e-3, -6.0e-3, 5.6e-3, 0.4e-3])

result = ecp.fatemi_socie(stresses, strain_range, k=1.0, yield_strength=300.0)

result.damage      # 0.0076486...                   damage parameter on the critical plane
result.normal      # [0.4534, 0.2075, 0.8668]       unit normal, in the frame of the inputs
result.angles      # (29.91, 24.59)                 theta and phi, in degrees
result.load_case   # 0                              load case with the maximum normal stress there
result.notes       # ()                             warnings about the hypotheses, if any
```

This is the case drawn above ([`examples/stationary_curves.py`](examples/stationary_curves.py)).

**A whole finite element model.** Pass one range tensor per node, and let several processes share the work:

```python
field = ecp.fatemi_socie(stresses_per_node, strain_ranges, k=0.4, yield_strength=300.0, workers=8)

field.damage          # (P,)
field.normals         # (P, 3)
field.most_critical   # index of the most critical node
field[p]              # full result of node p
```

`stresses_per_node` has shape (P, N, 3, 3), or is a list of P arrays when the nodes have different numbers of load cases.
With `workers > 1` a script needs the usual `if __name__ == "__main__":` guard on Windows and macOS.

**From the history.** A range rule, any function of the stress and strain histories, can derive the ranges. Those of
[`multifat`](https://github.com/andreachiocca/multiaxial-fatigue) work as they are:

```python
from multifat.fe.ranges import LongestChord

result = ecp.fatemi_socie(stresses, strains=strains, range_rule=LongestChord(on="strain"), k=0.4, yield_strength=300.0)
```

## Installation

```bash
pip install exact-cp
```

or, in a project managed by [uv](https://docs.astral.sh/uv/), `uv add exact-cp`. It needs Python 3.10 or later and NumPy.

For the version under development, `pip install "exact-cp @ git+https://github.com/grossIt/exact-cp"`. To work on the code,
clone the repository and run `uv sync`, then `uv run pytest`.

## Criteria

| Function | Damage parameter | Constants | Ranges |
|---|---|---|---|
| `fatemi_socie` | Δγ/2 · (1 + k σₙ/σ<sub>y</sub>) | `k`, `yield_strength` | strain |
| `smith_watson_topper` | σₙ · Δεₙ/2 | | strain |
| `findley` | Δτ/2 + k σₙ | `k` | stress |
| `matake` | Δτ/2 + (2t₋₁/f₋₁ − 1) σₙ | `t_minus1`, `f_minus1` | stress |
| `mcdiarmid` | Δτ/2 + t₋₁ σₙ/(2σ<sub>u</sub>) | `t_minus1`, `ultimate_strength` | stress |
| `carpinteri_spagnoli` | √[(σₙ/f₋₁)² + (Δτ/2t₋₁)²] | `f_minus1`, `t_minus1` | stress |
| `liu` | Δσₙ Δεₙ + Δτ·Δγ/2 | `mode` (`"I"` or `"II"`) | stress and strain |
| `modified_kbm` | Δγ/2 + (1 + σₙ/σ<sub>y</sub>) Δεₙ/2 | `yield_strength` | strain |
| `modified_swt` | 2a⟨σₙ⟩ Δεₙ + (1 − a) Δγ Δτ/2 | `a` | strain and stress |
| `generalized_strain_energy` | τ<sub>max</sub> Δγ/2 + k σₙ Δεₙ/2 | `k` | strain |

Here σₙ is the maximum normal stress on the plane over the load cases, and Δεₙ is taken in modulus (except for Liu). Every
criterion is searched in its *maximum-damage form*: the critical plane is the one where the parameter is largest (for
Liu, where one of the two works is largest). For some criteria the original paper picks the plane differently, and
their docstrings say what changes.

Each function has a class (`FatemiSocie`, `Findley`, ...) whose `damage(normals, ...)` evaluates the parameter on any
planes you like.

## Documentation

The guide and the reference of every function are at **[exact-cp.readthedocs.io](https://exact-cp.readthedocs.io/)**. The
same reference is in the docstrings, for example `help(ecp.fatemi_socie)`, and the tests run its examples.

## Good to know

- **Load cases.** The maximum normal stress is taken over the load cases you give. That is exact when the stress moves
  along straight lines between them; add load cases where plasticity bends the path.
- **Ranges.** One range tensor holds for every plane: two reversal points, a longest chord, or any other rule that does
  not depend on the plane.
- **Notes.** Carpinteri-Spagnoli and the generalized strain energy need σₙ ≥ 0 on the critical plane. When this is not
  certain before the search, `result.notes` says so. An empty tuple means there is nothing to check.
- **Shear strains.** Tensor components, half the engineering ones. `from_voigt(..., engineering_shear=True)` converts
  them. Check the component order of your solver, too: some write xy, yz, xz.

<details>
<summary><b>How it works</b></summary>
<br>

1. **Branches.** Each load case gives a smooth branch of the damage parameter. A load case that can never give the
   maximum normal stress is dropped. For Fatemi-Socie, Smith-Watson-Topper and the Findley family, each branch also has
   an upper bound, the maximum of a concave function of the squared components of the normal. A branch whose bound is
   below a value already attained is dropped. Where a plane attains the largest bound, that plane is the critical plane
   and the search ends there.
2. **Two polynomials.** On each branch, the condition for a stationary plane becomes two polynomial equations in two
   unknowns: the two curves of the picture.
3. **One polynomial.** A Sylvester resultant eliminates one unknown, and its real roots lead to the stationary planes.
   Its degree goes from 13 (Smith-Watson-Topper) to 172 (modified SWT, generalized strain energy). It is sampled at
   roots of unity and inverted by an FFT or, for the high degrees, sampled at Chebyshev points.
4. **Special planes.** The planes where a square root vanishes, and those at infinity in the chosen coordinates, are
   added to the list.
5. **Selection.** The candidates are ranked, the best few are polished on the damage parameter, and the largest wins.

In exact arithmetic the list always contains a critical plane, under the hypotheses of "Good to know". In double precision,
degenerate data (uniaxial, equibiaxial, hydrostatic and the like) are recognized and solved a second time with a tiny
perturbation; the candidates are always evaluated on the original data. `result.resultant_tail` and `result.resolved`
report when that happened (both are zero at a point settled by the bound of step 1).

</details>

<details>
<summary><b>Validation</b></summary>
<br>

- Every criterion is compared with a dense grid polished by Nelder-Mead, on generic data and on 17 classes of degenerate
  data: proportional, coaxial, torsion, uniaxial, equibiaxial, hydrostatic, compressive, and data within 1e-10 of those
  (`tests/test_validation.py`; full sizes with `EXACT_CP_FULL=1`).
- The polynomial degrees are checked symbolically (`tests/test_degrees.py`), and the theory in exact arithmetic
  (`benchmarks/symbolic/`).
- The defects found by two campaigns against an independent implementation of the damage parameters, of about
  110 000 and 208 000 adversarial cases (`benchmarks/adversarial/`), are now tests (`tests/test_adversarial.py`).
- `benchmarks/notched_specimens/` holds the study of the paper, and `benchmarks/baselines/` the methods it compares.

</details>

<details>
<summary><b>Speed</b></summary>
<br>

Time per point on a Windows workstation, with two load cases per point (`benchmarks/timing.py`):

| Criterion | 1 process | 16 workers |
|---|---|---|
| Smith-Watson-Topper | 0.25 ms | 0.15 ms |
| Fatemi-Socie | 0.4 ms | 0.16 ms |
| Liu (either mode) | 0.5 ms | 0.16 ms |
| Findley, Matake, McDiarmid | 0.7 ms | 0.19 ms |
| Carpinteri-Spagnoli | 0.9 ms | 0.20 ms |
| Modified KBM | 11 to 14 ms | 5 ms |
| Modified SWT | 110 to 135 ms | 15 ms |
| Generalized strain energy | 190 to 215 ms | 24 ms |

For Fatemi-Socie, SWT and the Findley family, the bound of step 1 leaves about one branch per point whatever the
number of load cases, and at most points it ends the search. On finite element results with 36 load cases per node
(`benchmarks/notched_specimens/timing.py`, one thread of an Intel i7-3930K) the search takes 1.0 ms per node for
Fatemi-Socie and SWT and 0.3 ms for Findley. A scan of 1000 planes takes 2.4 ms there and is up to 0.7% low.
The time hardly changes up to a few tens of load cases, then it grows by 5 to 18 microseconds per load case
(`timing_loadcases.py`): from 36 to 360 load cases the search costs as much as a scan of 100 (Findley) to 400 planes.

For the other criteria the cost grows linearly with the number of load cases, and quadratically for the generalized
strain energy, which pairs every load case with every other one.

</details>

## Citation

The method is described in a paper in preparation:

> T. Grossi, A. Chiocca, M. Sgamma. *Exact Critical Plane Search for a Class of Damage Criteria under General Load
> Histories*. In preparation, 2026.

```bibtex
@unpublished{grossi2026exact,
  author = {Grossi, Tommaso and Chiocca, Andrea and Sgamma, Michele},
  title  = {Exact Critical Plane Search for a Class of Damage Criteria under General Load Histories},
  note   = {In preparation},
  year   = {2026}
}
```

The software, with the data of the study, is archived on Zenodo. This DOI always leads to the latest version, and each
version has its own there:

```bibtex
@software{grossi2026exactcp,
  author    = {Grossi, Tommaso and Chiocca, Andrea and Sgamma, Michele},
  title     = {exact-cp: exact critical planes for multiaxial fatigue},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25528771}
}
```

## License

[MIT](LICENSE)
