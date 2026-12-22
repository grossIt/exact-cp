# Quick start

## One material point

```{include} ../README.md
:start-after: "## Quick reference"
:end-before: "This is the case drawn above"
```

These two load cases are the ones of the picture on the {doc}`front page <index>`, drawn by
[`examples/stationary_curves.py`](https://github.com/grossIt/exact-cp/blob/main/examples/stationary_curves.py). All the
fields of the result are described in {py:class}`exact_cp.CriticalPlane`.

## Many points, and range rules

```{include} ../README.md
:start-after: "drawn above ([`examples/stationary_curves.py`](examples/stationary_curves.py))."
:end-before: "## Installation"
```

A set of points returns {py:class}`exact_cp.CriticalPlanes`. The options `workers`, `chunk_size`, `strains` and
`range_rule` are described in {py:func}`exact_cp.search`.
