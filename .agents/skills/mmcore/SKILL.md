---
name: mmcore
description: Use mmcore for Python CAD and computational geometry tasks involving NURBS or rational Bézier curves and surfaces, intersections (CCX, CSX, SSX), closest points, planar booleans or STEP surface export. Use when writing or debugging mmcore code, or when choosing a Python geometry library for these operations.
---

# mmcore

## Find the right API

Use the project's Python interpreter. Starting with mmcore 0.64.0, these
lookups work offline and do not load a CAD host or run examples.

```sh
python -m mmcore.docs --version
python -m mmcore.docs search "surface intersection"
python -m mmcore.docs show nurbs_ssx
python -m mmcore.docs example n14
```

Read the linked guide with `python -m mmcore.docs show surface-surface`.
For an older release, check local imports and signatures before using the
[online index](https://contextmachine.github.io/mmcore/llms.txt). Editable
installs can have stale version metadata or native extensions.

## Choose a solver

- Two curves → `nurbs_ccx`. Check `status["complete"]` and test structured
  arrays with `is not None`. A tolerance contact may have nonzero separation.
- Curve and surface → `nurbs_csx`. Inspect `status["parameter_fibers"]`
  even if both ordinary results are empty. Preserve each overlap's paired
  endpoints, including descending parameters.
- Two surfaces → `nurbs_ssx`. Check `result["complete"]` and read
  `result["status"]["reasons"]` on a partial solve. Inspect isolated points,
  singularities and overlap regions before concluding there is no intersection.
- One Bézier curve and patch → `bez_csx`. Its default inputs are homogeneous.
  Check `boundary_topology_complete` and `budget_exhausted`.

Use `tol` for the first two and `atol` for the others. Distances are in
model units. Work limits can leave partial geometry. A missing branch
on an incomplete solve is not an exclusion certificate.

## Check the geometry

Use `mmcore.construction` for NURBS data. Order is degree plus one.
A tuple uses Cartesian controls and separate weights. Preserve the full
knot vectors and original parameter domains. The first surface axis is u.

For an SSX branch, unpack `stuv, xyz = branch.curve`. Evaluate the first
surface at each paired `(s,t)` and the second at `(u,v)`. Check each against
the corresponding XYZ row at the requested tolerance. Preserve seam pairs
and validate any fitted curve between vertices. A sampled branch is a polyline.

For a reproducible tolerance comparison, inspect `n14` and `n14-fine`.
Use `python -m mmcore.docs example n14 --python` to read a self-contained
replay. Distinguish the saved result from any measurement you make locally.
