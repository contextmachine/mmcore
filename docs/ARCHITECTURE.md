# mmcore architecture and development

For a first intersection, see the [README](../README.md#slice-a-cylinder).
For the solver contracts, see [NURBS intersections](nurbs_intersections.md),
[Bézier CSX](bezier_csx.md) and [general SSX](general_ssx.md).

## Build and test

The [package metadata](../pyproject.toml) defines the Python versions,
dependencies and optional extras. [`build.py`](../build.py) compiles
the native modules and copies them into the source tree. Use a C and
C++17 toolchain. A Git pull alone leaves the previous binaries in place.

From the root of a new `tiny` checkout, use Poetry to install the project
and its development dependencies. The examples below use Poetry's selected
interpreter.

```sh
poetry install
poetry env info --executable
poetry run python examples/ssx/case_19.py
```

After pulling a change to native kernels, run `poetry run python build.py`
and start a new Python process. If you already use an in-project virtual
environment, the equivalent command on macOS and Linux is
`.venv/bin/python build.py`. Build separately for each Python ABI you run.
The interpreter needs the build dependencies, including Cython, NumPy
and setuptools.

### Verify the loaded code

Run this with the interpreter that launches your example or IDE console.

```python
import sys
import mmcore
from mmcore.nurbs import _core
from mmcore.numeric import _bern_homog
from mmcore.numeric.intersection.csx._hybrid import native
from mmcore.numeric.intersection.ssx import _ssx_kernels

print(sys.executable, mmcore.__version__)
for module in (mmcore, _core, _bern_homog, native, _ssx_kernels):
    print(module.__file__)
```

For an editable install the paths should resolve inside the intended
checkout. Test from outside the repository too if the working directory
might mask another install. If the paths are right but the installed
version is stale, `poetry install --only-root` refreshes the project
metadata. The version comes from installed distribution metadata.
It cannot tell you when the extensions were compiled.

### Optional dependencies

- The numerical examples in the README use the base package.
- Some standalone examples, including `overlap_nurbs_intersection_4.py` and
  `overlap_nurbs_intersection_5.py`, import `rich` to print results.
  In an active virtual environment use `python -m pip install rich`.
- For viewer examples use the `renderer` extra, for example
  `poetry install -E renderer`. The renderer needs a graphical session.
  The `rhino` and `torch` extras support their respective integrations.
  OpenCascade bindings are installed separately.

### Check the checkout

Run from the repository root because some test inputs use relative paths.
The [CI workflow](../.github/workflows/poetry-build.yml) runs the import
and layering checks and selects tests with `-m "not slow"`. Omit the
marker expression for the full suite.

```sh
poetry run python tools/check_imports.py
poetry run python tools/check_layering.py
poetry run python -m pytest -q tests
```

The [benchmark guide](nurbs_intersections.md#performance) explains which
fixtures ship in Git. Trusted SSX pickles under `examples/ssx/` contain
module paths. When moving a referenced class, use
[`pickle_module_migrate.py`](../tools/pickle_module_migrate.py) to remap the
existing data. Recomputing a fixture would also change the reference.

## The tree

```
mmcore/
├── nurbs/          L0 · the NURBS core
│   ├── _nurbs_eval.py      NURBSCurveTuple / NURBSSurfaceTuple — the tuple ABI (primary)
│   ├── _nurbs_knots.py     knot algebra: insertion, refinement, decompose, join
│   ├── _nurbs_ders.py  _nurbs_interp.py  _nurbs_join.py  _nurbs_construct.py
│   ├── _nurbs_transform.py  _nurbs_param_tol.py  nurbs_iso.py
│   ├── _core.pyx/.pxd      C++ NURBSCurve / NURBSSurface (Cython accelerator)
│   ├── parametric.pyx/.pxd knots.pxd  primitives.pyx     C base layer (cimport web)
│   └── _nurbs.cpp  portability.h                          handwritten C++ core
├── implicit/       L0 · implicit geometry, Bézier evaluator and dual contouring
├── numeric/        L0 · numeric substrate
│   ├── bern.py  sbern.py  bern_sq_dist.py  _bern_homog.pyx   Bernstein bases + sq-dist nets
│   ├── _bezier_common.py  _bern_zero_1d.py  _work_budget.py  shared solver substrate
│   ├── _bezier_correct.pxi                                 native Bézier correction
│   ├── closest_point.py  _bez_closest_point.py
│   ├── bvh/  octree.py                                       spatial acceleration
│   ├── newton/  interval/  integrate/  plane/  algorithms/
│   └── intersection/   L1 · the solver families
│       ├── _adapter_status.py  _parameter_mapping.py  _span_pairs.py
│       ├── ccx/   __init__ → ccx.py → _nccx4.py → _bez_ccx4.py
│       ├── csx/   __init__ → _ncsx4.py → _bez_csx4.py  (+ _hybrid/ and _knot_contacts.py)
│       └── ssx/   __init__ → _nssx5.py → _bez_ssx5.py  (+ _ssx_substrate.py, _ssx_kernels.pyx)
├── construction/   L2 · high-level builders (ruled, revolved, sweep1, torus, …)
├── topo/           L2 · BRep topology (Euler operators), meshing
├── compat/step/    L2 · STEP export
└── extras/         L3 · optional leaf integrations (renderer, rhino, occ, torch)
```

## The layer rule

Modules may import from their own layer and lower layers. This keeps the
geometry and intersection code usable without the optional integrations
in `extras`. The [layering check](../tools/check_layering.py) reports
upward imports. The [import check](../tools/check_imports.py) lists the
optional modules allowed to fail when their dependencies are absent.

## Intersection entry points

Import from `mmcore.numeric.intersection.ccx`, `.csx` or `.ssx`. The
package bindings select the maintained implementation. Public names stay
unversioned when the engine changes. The numbers in private filenames do
not determine which implementation is active.

| Public call | How the work is divided |
|---|---|
| [`nurbs_ccx`](ccx_v4_algorithm.md) | The adapter builds a BVH over curve spans. The Bézier engine tests the residual, finds overlaps and distinguishes crossings from tolerance contacts. |
| [`nurbs_csx`](nurbs_intersections.md) | The adapter selects span–patch pairs, shares a query context, maps results to source knots and checks contacts at internal cuts. |
| [`bez_csx`](bezier_csx.md) | The native interval search can use an implicit filter. The [parametric search](csx_v4_algorithm.md) handles unresolved cases within the remaining budget. |
| [`nurbs_ssx`](general_ssx.md) | The adapter filters patch pairs, allocates shared work and stitches paired traces. The Bézier engine handles regular tracing, tangency, singularities and coincident regions. |

The [span extraction code](../mmcore/nurbs/_nurbs_knots.py) operates on
homogeneous controls for rational inputs. CSX and SSX share
[span selection](../mmcore/numeric/intersection/_span_pairs.py). CCX and
CSX share [parameter mapping](../mmcore/numeric/intersection/_parameter_mapping.py)
and [status aggregation](../mmcore/numeric/intersection/_adapter_status.py).
SSX separately accounts for nested CSX calls, output and assembly in
[its NURBS adapter](../mmcore/numeric/intersection/ssx/_nssx5.py).

The [signed Bézier evaluator](bezier_implicit.md) is a separate API.
Ordinary CSX does not build a certified polynomial for each query.
The fast filter only needs to bound a scalar function on the source
control nets.

## NURBS representations

Prefer the named tuples for new Python code. The intersection adapters
also accept the native classes.

| Type | Knot fields | Degree |
|---|---|---|
| `NURBSCurveTuple` | `knot` | `order - 1` |
| `NURBSSurfaceTuple` | `knot_u`, `knot_v` | `(order_u - 1, order_v - 1)` |
| `NURBSCurve` | `knots` | `degree` |
| `NURBSSurface` | `knots_u`, `knots_v` | `degree` |

Import the tuples from `mmcore.construction` or
[`mmcore.nurbs._nurbs_eval`](../mmcore/nurbs/_nurbs_eval.py). The native
classes live in [`mmcore.nurbs._core`](../mmcore/nurbs/_core.pyx).
Tuples carry Cartesian control points and separate weights. Use
`._replace(...)` to change tuple fields. For operations returning
modified geometry preserve the input representation. The helpers
`_get_knots` and `_replace_curve` in `_nurbs_knots.py` handle the curve
field differences.

One construction path still depends on the distinction in 0.63.0.
The [ruled surface example](../examples/construction/ruled_surface.py)
works for the first pair of equal-degree curves. The mixed-degree pair
calls degree elevation with a native curve, and that function reads
`curve.knot`. This raises `AttributeError` before the example writes its
STEP file. The [revolved surface example](../examples/construction/revolved_surface.py)
demonstrates a working export.

## Development conventions

- Keep defect history and decision identifiers (`L##`) in commit subjects
  and the issue or plan documents under [`superpowers/`](superpowers/).
  Keep new code free of comments and historical notes.
- When sources disagree, check the implementation and Git history at
  the current revision first, then the tracked specifications, plans
  and issues. External session notes may describe a different build.
- Derive numerical error bounds from the operands in residual and
  classification tests. Keep arithmetic error separate from the caller's
  modeling tolerance.

The [restructure proposal](RESTRUCTURE.md) and
[implementation plan](superpowers/plans/2026-08-16-restructure-phase2-execution.md)
record the August 2026 reorganization.
