# mmcore

[![PyPI](https://img.shields.io/pypi/v/mmcore.svg)](https://pypi.org/project/mmcore/)
[![Python versions](https://img.shields.io/pypi/pyversions/mmcore.svg)](https://pypi.org/project/mmcore/)
[![Build and tests](https://github.com/contextmachine/mmcore/actions/workflows/poetry-build.yml/badge.svg?branch=tiny)](https://github.com/contextmachine/mmcore/actions/workflows/poetry-build.yml)
[![Docker](https://github.com/contextmachine/mmcore/actions/workflows/docker-publish.yml/badge.svg?branch=tiny)](https://github.com/contextmachine/mmcore/actions/workflows/docker-publish.yml)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](https://github.com/contextmachine/mmcore/blob/tiny/LICENSE)

**mmcore is a Python library for computational geometry and CAD.** Build rational
Bézier and NURBS geometry, intersect curves and surfaces, and recover the
parameters of each intersection on the original inputs. The solvers use
NumPy arrays and compiled Cython, C and C++ kernels.

**[Read the documentation](https://contextmachine.github.io/mmcore/)** ·
[Agent guide](https://contextmachine.github.io/mmcore/agents.html) ·
[Markdown index](https://contextmachine.github.io/mmcore/llms.txt)

## A NURBS intersection bestiary

Nineteen pairs of surfaces and one visiting curve. Green marks where they meet.

![Twenty NURBS intersection examples in five rows, from crossed cylinders and tangent cones to an interior loop. Two green dots mark the line through a cylinder.](https://raw.githubusercontent.com/contextmachine/mmcore/tiny/docs/nurbs-bestiary.svg)

[View full size](https://raw.githubusercontent.com/contextmachine/mmcore/tiny/docs/nurbs-bestiary.svg) ·
[Find the source for each case](https://github.com/contextmachine/mmcore/blob/tiny/docs/general_ssx.md#bestiary)

## Install

```sh
python -m pip install mmcore
```

mmcore requires Python `>=3.9,<4.0`. If no [wheel](https://pypi.org/project/mmcore/#files)
matches your interpreter and platform, pip builds from source and needs
C and C++17 compilers. A Linux image is also available for AMD64 and ARM64.

```sh
docker pull ghcr.io/contextmachine/mmcore:tiny
```

## Use mmcore with a coding agent

Search the installed version's guides, inspect a Python signature, or
retrieve a reproducible NURBS intersection. These commands work offline
in mmcore 0.64.0 and later.

```sh
python -m mmcore.docs search "surface intersection"
python -m mmcore.docs show nurbs_ssx
python -m mmcore.docs example n14
```

The [mmcore skill](https://github.com/contextmachine/mmcore/tree/tiny/.agents/skills/mmcore)
covers solver choice, tolerances and geometric checks. The
[API index](https://contextmachine.github.io/mmcore/api.json) and
[recorded cases](https://contextmachine.github.io/mmcore/cases.json)
are also available as JSON.

## Slice a cylinder

Cut a unit cylinder with the plane `z = x/2`. Both inputs are bounded
NURBS surfaces. This example needs only the base installation.

```python
from mmcore.construction import cylinder_surface, nurbs_surface
from mmcore.numeric.intersection.ssx import nurbs_ssx

cylinder = cylinder_surface(radius=1.0, height=2.0, origin=(0.0, 0.0, -1.0))
side = (-1.5, 1.5)
plane = nurbs_surface([[[x, y, 0.5 * x] for y in side] for x in side])

result = nurbs_ssx(cylinder, plane, atol=1e-3)
if not result["complete"]:
    raise RuntimeError(result["status"]["reasons"])

for branch in result["branches"]:
    stuv, xyz = branch.curve
    print(branch.kind, branch.closed)
```

This cut produces one closed branch and prints `transversal True`. Each row
of `xyz` is a point on the intersection polyline. In the corresponding row
of `stuv`, the first two coordinates locate it on the cylinder and the last
two on the plane.

![An elliptical section in 3D, the same trace unwrapped on the cylinder, and its parameter loop on the plane. Diamonds mark the cylinder seam.](https://raw.githubusercontent.com/contextmachine/mmcore/tiny/docs/ssx-section.svg)

*The diamonds mark one point in space. It appears at both ends of the
unwrapped cylinder trace in the middle. Keep both samples when working
in parameter space.*

## Choose an intersection solver

```python
from mmcore.numeric.intersection.ccx import nurbs_ccx
from mmcore.numeric.intersection.csx import nurbs_csx, bez_csx
from mmcore.numeric.intersection.ssx import nurbs_ssx
```

| Inputs | Call | Default return |
|---|---|---|
| Two NURBS curves | `nurbs_ccx(a, b, tol=1e-3)` | `isolated, overlaps, status` |
| NURBS curve and surface | `nurbs_csx(curve, surface, tol=1e-3)` | `isolated, overlaps, status` |
| Two NURBS surfaces | `nurbs_ssx(a, b, atol=1e-3)` | Dictionary with branches, points, singularities, overlap regions and status |
| Bézier curve and patch | `bez_csx(C, S, atol=1e-3)` | Dictionary with isolated events, overlaps, parameter fibers and diagnostics |

The distance tolerance defaults to `0.001` in model units. NURBS results
use the original knot domains. The direct Bézier solver uses `[0, 1]` for
each parameter.

**Check completion before interpreting an empty result.** For `nurbs_ccx`
and `nurbs_csx`, read `status["complete"]`. For `nurbs_ssx`, read
`result["complete"]`. For `bez_csx`, require `boundary_topology_complete`
to be true and `budget_exhausted` to be false. A partial result can
contain useful geometry and still omit an intersection.

- The [NURBS guide](https://github.com/contextmachine/mmcore/blob/tiny/docs/nurbs_intersections.md) covers input formats, parameter ranges, knots and seams.
- [Curve–curve intersection](https://github.com/contextmachine/mmcore/blob/tiny/docs/ccx_v4_algorithm.md) explains contact distances and paired overlap endpoints.
- [Bézier curve–surface intersection](https://github.com/contextmachine/mmcore/blob/tiny/docs/bezier_csx.md) covers tangency, implicit clipping and bounded search.
- [Surface–surface intersection](https://github.com/contextmachine/mmcore/blob/tiny/docs/general_ssx.md) shows how to read paired polylines, overlap regions and incomplete results.

## What changed in 0.63.0

The NURBS solvers extract Bézier spans directly from the knot vectors.
Curve–surface intersection reuses completed edge searches and checks
whether [a contact at an internal knot](https://github.com/contextmachine/mmcore/blob/tiny/docs/nurbs_intersections.md#distinguishing-a-cut-from-an-event)
is already explained by nearby crossings. Surface–surface intersection
batches control hull tests and reuses derivatives while tracing regular branches.

On the [tangential departure example](https://github.com/contextmachine/mmcore/blob/tiny/examples/csx/overlap_nurbs_intersection_4.py),
the median solve time fell from **4.70 s** in 0.61.0 to **269 ms** in
0.62.0 and **103 ms** in 0.63.0. All three returned the same single
overlap and no isolated points. These are six runs per version on an
Apple M4 Max on 2026-12-27. The [comparison and reproduction commands](https://github.com/contextmachine/mmcore/blob/tiny/docs/nurbs_intersections.md#performance)
also cover a second overlap example, 304 Bézier queries and 51 surface pairs.

## Query a rational Bézier patch

A quarter of the cylinder is a single rational Bézier patch. Build its
signed polynomial once, then evaluate points on either side of the wall.

```python
from math import pi
import numpy as np
from mmcore.construction import cylinder_surface
from mmcore.implicit.bezier import build_implicit
from mmcore.nurbs._nurbs_eval import to_homogeneous_2d

quarter = cylinder_surface(height=2.0, end_angle=pi / 2, origin=(0.0, 0.0, -1.0))
net = to_homogeneous_2d(quarter.control_points, quarter.weights)
field = build_implicit(net, abs_tol=1e-6)
points = np.array([[0.6 - 1e-7, 0.8, 0.5], [0.6 + 1e-7, 0.8, 0.5]])

assert field.report.error_bound <= 1e-6
assert field.validity_mask(points).all()
inside, outside = field(points)
assert inside < 0 < outside
```

The sign follows the surface orientation. The [geometric error bound](https://github.com/contextmachine/mmcore/blob/tiny/docs/bezier_implicit.md#what-the-report-certifies)
applies to the part of the zero set matched to the patch. The polynomial
can continue beyond the patch edges. Use `bez_csx` to check a bounded
intersection. It can [reuse a precomputed field](https://github.com/contextmachine/mmcore/blob/tiny/docs/bezier_implicit.md#reuse-a-model-in-csx).

## Find the closest set

The closest point on a surface need not be unique. For a query on the
axis of the full cylinder, every point on a ring is equally close.

```python
from mmcore.construction import cylinder_surface
from mmcore.numeric._bez_closest_point import nurbs_surface_closest_points

wall = cylinder_surface(radius=1.0, height=2.0, origin=(0.0, 0.0, -1.0))
stats = {}
entities = nurbs_surface_closest_points(wall, [0.0, 0.0, 0.0], atol=1e-6, stats=stats)
if stats["budget_exhausted"]:
    raise RuntimeError(stats)

ring, = entities
print(ring["kind"], ring["closed"], ring["distance"])
```

The result is `degenerate_curve True 1.0`. For another example, see
how [moving the query away from a circle's center](https://github.com/contextmachine/mmcore/blob/tiny/examples/closest_point/circle_center_degenerate.py)
changes the closest set from a full circle to one point.

## More geometry tools

- **Construction** · Create circles, arcs, cylinders, cones and tori, or
  [revolve a profile around an axis](https://github.com/contextmachine/mmcore/blob/tiny/examples/construction/revolved_surface.py).
- **Implicit geometry** · [Define your own implicit function](https://github.com/contextmachine/mmcore/blob/tiny/docs/bezier_implicit.md#custom-implicit-functions)
  or combine fields using union, intersection and difference.
- **Topology and exchange** · [Split a face along isocurves](https://github.com/contextmachine/mmcore/blob/tiny/examples/topo/simple_topo_example.py)
  or [write a NURBS surface to STEP](https://github.com/contextmachine/mmcore/blob/tiny/examples/step/write.py).

## Work from a checkout

The development branch is `tiny`. With [Poetry](https://python-poetry.org/)
and a native toolchain installed, run the following commands.

```sh
git clone --branch tiny https://github.com/contextmachine/mmcore.git
cd mmcore
poetry install
poetry run python examples/ssx/case_19.py
```

After pulling changes to native code, rebuild with the interpreter you use
for the examples. For an existing in-project Poetry environment on macOS
or Linux, run `.venv/bin/python build.py`. Restart any Python session that
already loaded the old extensions. The [development guide](https://github.com/contextmachine/mmcore/blob/tiny/docs/ARCHITECTURE.md)
covers import paths, optional dependencies, tests and the package layout.

The API is under active development and may change between releases.
mmcore is distributed under the [Apache License 2.0](https://github.com/contextmachine/mmcore/blob/tiny/LICENSE).
