# NURBS intersections

Use the NURBS functions when you need parameters in the knot domains of
the original curves or surfaces. Each adapter extracts Bézier pieces,
solves candidate pairs and maps the results back before assembly. You do
not need to split the inputs or normalize their knots.

| Function | Distance keyword | Where to check completion |
|---|---|---|
| [`nurbs_ccx`](ccx_v4_algorithm.md) | `tol` | Third return value, `status["complete"]` |
| [`nurbs_csx`](#intersect-a-line-with-a-cylinder) | `tol` | Third return value, `status["complete"]` |
| [`nurbs_ssx`](general_ssx.md) | `atol` | `result["complete"]`, then `result["status"]["reasons"]` |

All three default to `0.001` in model units. A solver can reach its work
limit with some intersections still unexamined. Keep partial results
separate from complete ones, especially when testing for an empty set.

## Intersect a line with a cylinder

The segment runs from `x = -2` to `x = 2` at `y = 0.5` and `z = 0`.
Giving it the parameter interval `[0, 4]` makes `t = x + 2`. On a
unit cylinder the two intersections satisfy `x² + 0.5² = 1`.

```python
import numpy as np
from mmcore.construction import cylinder_surface, nurbs_curve
from mmcore.numeric.intersection.csx import nurbs_csx

line = nurbs_curve([[-2.0, 0.5, 0.0], [2.0, 0.5, 0.0]], interval=(0.0, 4.0))
wall = cylinder_surface(radius=1.0, height=2.0, origin=(0.0, 0.0, -1.0))
hits, spans, status = nurbs_csx(line, wall, tol=1e-6)
if not status["complete"]:
    raise RuntimeError(status)

parameters = sorted(hit["t"] for hit in hits or [])
print(np.round(parameters, 6))
np.testing.assert_allclose(parameters, [2 - np.sqrt(0.75), 2 + np.sqrt(0.75)])
assert spans is None and not status["parameter_fibers"]
```

The result is `[1.133975 2.866025]`. Both parameters exceed 1 because
they refer to the **original line**, even though every local Bézier solve
takes place on a unit interval.

### Read the records

- **Isolated events** are dictionaries with `t` on the curve, `u` and `v`
  on the surface, and `point` in space. One curve parameter can have several
  surface parameter pairs. A touch can be a single event.
- **Overlaps** pair `t_range`, `u_range` and `v_range`. Read
  `(t_range[i], u_range[i], v_range[i])` for endpoint `i`. A surface
  parameter can decrease. Sorting the three ranges independently would
  change which endpoints correspond. The endpoints alone do not describe
  the interior UV path.
- **Parameter fibers** appear in `status["parameter_fibers"]`. For
  example, every value of one surface parameter can map to the same point
  on a collapsed edge. Check this list even when both other results are
  `None`.

![A curve follows the edge of a curved patch over one interval on the left. On the right a curve wraps around a torus, crossing the seam. Green marks the overlaps.](csx-overlaps.svg)

On the left, [example 4](../examples/csx/overlap_nurbs_intersection_4.py)
returns one overlap. Only the green part of the curve follows the edge.
On the right, [example 5](../examples/csx/overlap_nurbs_intersection_5.py)
returns two overlaps even though the green curve is continuous in space.
The first span ends and the second begins at `t = 65.51258758`. The two UV
pairs are approximately `(177.72, 0)` and `(0, 67.97)`. Joining solely by
the curve parameter would discard that change of surface coordinates.

In [example 3](../examples/csx/overlap_nurbs_intersection_3.py), the second
curve follows the surface across a sequence of patch boundaries. At
`tol=0.001` the overlap runs from `t ≈ 5.92375684` to `20.11190103`.
Near `u=22`, a surface knot and a curve knot cut out a piece only
`0.000675` wide in `t`. It belongs to the same overlap. Reducing the
tolerance to `0.000915` breaks the overlap elsewhere, near `t=7.77`.

For a closer look, read the first piece from `local_overlap_certificate`
and subsequent pieces from `joined_local_certificates` when present. Each
piece stores its original knot intervals in `parameter_bounds` and its
unit-domain data in `local_result`. Some tolerance overlaps include
`uv_controls`, four control pairs for a cubic Bézier path. At a fraction
of the local `t_range`, evaluate the cubic at the same fraction and map
each coordinate through its own knot interval. `residual_bound` bounds
the distance along that entire path on the extracted curve and patch.
`residual_max` records a sampled maximum. A local path is one witness
within tolerance and need not be the closest projection at every point.

For a straight boundary, `patch_edge` gives the fixed local parameter
and its value. For example, `(2, 1)` means `v = 1` and `(1, 0)` means
`u = 0`. [Example 2](../examples/csx/overlap_nurbs_intersection_2.py)
follows two adjacent edges before leaving the plane. The result is one
overlap with two local pieces. Interpolating directly between the outer
UV endpoints would cut across the corner.

`nurbs_csx` returns a list of dictionaries or `None` for each of the
first two values. [`nurbs_ccx`](ccx_v4_algorithm.md) returns structured
NumPy arrays or `None` instead. With either call, `return_status=False`
requests the older two-value return and raises `RuntimeError` on incomplete
output. CSX also raises in this mode if a parameter fiber would be lost.

### Tolerance and limits

The default modeling mode can accept a contact within the requested
distance. It does not report every parameter inside that distance band.
For CCX or CSX, `tolerance_tier=False` asks for the equality search
without tolerance-only contacts. Check completion in this mode too.
The [Bézier CSX guide](bezier_csx.md#reading-the-result) gives a near-tangent
example where the distinction matters.

| CCX and CSX diagnostic | How to use it |
|---|---|
| `cells_processed`, `max_cells` | Compare charged work with the shared cell allowance. |
| `results_processed`, `max_results` | Count local records before assembly. Several can contribute to one returned event. |
| `budget_exhausted`, `boundary_topology_complete` | Distinguish a work stop from unresolved topology. Check `complete` first because other diagnostics can also mark the answer partial. |
| `unrepresentable_parameters`, when present | Inspect the local solutions and span bounds when mapping to floating-point knot parameters loses information. |

An explicit `max_cells` or `max_results` applies across all candidate
pairs. The default cell allowance scales with the candidate count.
`max_depth` limits subdivision within a piece. The SSX adapter has
[separate limits for nested CSX calls and assembly](general_ssx.md#work-limits).

## Input conventions

Use the constructors in `mmcore.construction` for generated knots.
For existing CAD data, `NURBSCurveTuple` takes `(order, knot,
control_points, weights)` and `NURBSSurfaceTuple` takes `(order_u, order_v,
knot_u, knot_v, control_points, weights)`. Both are available from the
same module. Order is degree plus one. The native classes are accepted
as well. See the [representation table](ARCHITECTURE.md#nurbs-representations).

For a spatial curve, use Cartesian controls of shape `(n, 3)` and separate
weights of shape `(n,)`. For a surface, use `(nu, nv, 3)` and `(nu, nv)`
with the first axis varying in `u`. Use finite controls and strictly
positive weights. Unit weights give a polynomial spline. The
[direct rational Bézier API](bezier_csx.md) instead takes homogeneous
coordinates `(w*x, w*y, w*z, w)`. Passing `rational=True` to the
`nurbs_curve` or `nurbs_surface` construction helper also selects
homogeneous input, which the helper converts to the tuple representation.

## Work shared across spans

Curve and surface decomposition use the same local knot extraction matrices.
Only active, nonempty intervals participate. For a varying weight, extraction
acts on weighted coordinates and weights together. Repeatedly splitting the
remaining tail of a long curve would copy progressively shorter control nets.

For CSX and SSX, [candidate selection](../mmcore/numeric/intersection/_span_pairs.py)
tests inclusive, tolerance-expanded control boxes. Small products use a
Boolean matrix. Larger products use a bounding volume hierarchy (BVH).
Both return span pairs in lexicographic order. CCX uses a BVH for its curve pairs.
Explicit work limits apply to the entire call.

For a multispan curve, CSX can test the extracted surface control arrays
before constructing individual patch objects. The
[mixed search](../mmcore/numeric/intersection/csx/_hybrid/span.hpp)
clips each candidate in `t,u,v`. An interior box can yield a unique
crossing by interval inclusion. Where an overlap reaches a boundary,
the solver tests both curve ends and the relevant surface edges.
A very short piece can connect two longer verified pieces only when its
own distance bound passes and its paired ends agree with the neighbors.
A tangent departure also needs a bound on the possible locations of
any equation roots before it can be absorbed at a joint.

The [coverage test](../mmcore/numeric/intersection/csx/_hybrid/overlap.hpp)
works on positive-weight Bézier pieces of degrees one through three.
It fits a UV path, then bounds the homogeneous residual in the Bernstein
basis. Clipping and derivative bounds check the rest of each patch for
separate contacts. The adapter checks for holes in local parameter space
before joining across knots. A fold, an unresolved corner or a failed
bound leaves that region to the general solver. Explicit work limits
and `tolerance_tier=False` also select the general solver.

When a polyline follows a [straight patch edge](../mmcore/numeric/intersection/csx/_hybrid/edge.hpp),
the solver clips the two segments and maps the clipped ends through
their respective weights. Equal fractions of the two Cartesian chords
give a continuous correspondence even when the parameters advance at
different speeds. Their difference varies linearly, so the larger
endpoint bound controls the entire piece. The solver checks the
remaining parameter domain and keeps a separate contact unless it can
establish that an adjacent overlap already accounts for it.

The CSX overlap join uses a local bound on speed in the original parameter
domain. Each derivative control difference is divided by its knot width.
Multiplying the final tolerance by the domain length again would change a
join decision under a simple reparameterization. Only overlaps require this
calculation. Sorted start and end parameters limit which fragments need a
full seam, pole or paired-endpoint check.

An oriented edge and curve can occur in two neighboring patch solves. The
query context reuses complete CAD contact results for identical controls,
weights and tolerance. A hit requires sufficient remaining cells and a
result limit at least as large as before. It debits the original cell count.
The exact-only search and incomplete results bypass this cache.

## Distinguishing a cut from an event

Consider a quadratic with signed height
$4((t-1/2)^2-g^2)$ above a plane. Its two crossings occur at $1/2-g$ and
$1/2+g$. If $4g^2$ lies below the distance tolerance, a knot at $1/2$ can
make the local solvers report a third witness at the shared boundary.

Here the midpoint is only `1.6e-7` below the plane. Inserting a knot at
the midpoint leaves the same two crossings and no overlap.

```python
import numpy as np
from mmcore.construction import nurbs_curve, nurbs_surface
from mmcore.numeric.intersection.csx import nurbs_csx
from mmcore.nurbs._nurbs_knots import insert_knot_curve

gap = 2e-4
d = 4 * gap**2
curve = nurbs_curve([[0.125, 0.63, 1 - d], [0.5, 0.63, -1 - d], [0.875, 0.63, 1 - d]])
plane = nurbs_surface([[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)])

for source in (curve, insert_knot_curve(curve, 0.5)):
    hits, spans, status = nurbs_csx(source, plane, tol=1e-6)
    assert status["complete"] and spans is None
    ts = sorted(hit["t"] for hit in hits)
    np.testing.assert_allclose(ts, [0.5 - gap, 0.5 + gap], rtol=0, atol=1e-9)
```

The [regression cases](../tests/test_nurbs_knot_contacts.py) also exercise
the converse. A true third crossing at a knot or an independent minimum
separated by a ridge must survive assembly.

### When a knot witness can be removed

[Contact assembly](../mmcore/numeric/intersection/csx/_knot_contacts.py)
keeps the equation roots. To retire a positive-distance knot witness it
bounds the whole paired path through parameter space. Restricting the
curve and the surface to affine parameter paths gives two homogeneous
Bézier curves. Let $R_i$ and $W_i$ be the common-degree coefficients of
their cross-multiplied difference and weight product. If every
$\lVert R_i\rVert$ is at most $\mathrm{tol}\,W_i$ with the arithmetic
margin included, the entire path lies within tolerance by convexity.

* For a bracketed cut, the paths must connect to both crossings through
  the common knot. A discontinuous join cannot establish this connection.
  When curve and surface knots occur in succession, the solver can check
  the path one piece at a time through the incident patches.
* Two adjacent spans can report the same positive-distance contact. On
  their shared face the solver checks for a unique distance minimum,
  excludes equation roots there and bounds the distance on the whole
  candidate box. A nearby crossing takes precedence only if it agrees
  within parameter tolerance and a verified path connects the two.
* A one-sided test at a knot or structurally closed seam also requires
  strict initial descent. The first interior coefficient of the rational
  difference must have smaller norm than the starting one after accounting
  for errors. The endpoint derivative then points inward in the distance
  ball. A separate minimum beyond a ridge fails this test.
* When rounding maps two UV representatives to the same global endpoint,
  exact source agreement at the endpoint and a surface injectivity check
  can establish the common identity for a fixed curve end. Unresolved
  parameter aliases keep their explicit diagnostics.

A short internal curve span can lie entirely inside the distance band.
An optional recheck applies to full-span tolerance records in one patch
with interior UV endpoints and smooth homogeneous continuation through the
surrounding knots. The continuation test only selects candidates. After
the paired-path check, the adapter reconstructs the affected curve
controls with rational intermediate arithmetic and runs bounded exact-only
searches on the pieces. It validates recovered points on both original
NURBS operands. An empty span between two connected roots need not produce
an interval. For a connected graze without recovered roots, the adapter
can retain a closer interior witness along the verified path. This witness
is a tolerance contact. It does not certify a global nearest point.
These searches share the original work limits. A denied or incomplete
search cannot certify complete topology.

## Cell and surface costs

In the squared-distance classifier, a midpoint Lipschitz bound derived
from first differences cannot sharpen the minimum control coefficient.
For a tensor Bernstein net with degrees $n_j$, write $L_j$ for $n_j$
times the maximum absolute first difference along axis $j$. At the
midpoint the value is the expectation of the coefficient at independent
indices $I_j$ distributed as $\mathrm{Binomial}(n_j,1/2)$. For any index
$k_j$, convexity in $k_j$ gives
$E|I_j-k_j|\le n_j/2$. Telescoping differences from a minimum coefficient
therefore gives $F(1/2)-\sum_j L_j/2\le\min_i F_i$. The classifier uses
the control minimum directly. Constant axes contribute zero.

SSX projects the complete control hulls onto proposed axes before rejecting
a pair. It constructs normal nets with Bernstein products and uses the
existing four-parameter correction and midpoint check together on regular
marching steps. Singular steps and boundary exits retain the general path.
For a four-parameter de Casteljau split, grouping the untouched dimensions
into two indices allows the existing native splitter to handle the fibers.

## Performance

These measurements compare clean native builds of
[0.61.0](https://github.com/contextmachine/mmcore/commit/ea67fdbfe77a6ebbc699ac47d8fd5e1691f2cef7),
[0.62.0](https://github.com/contextmachine/mmcore/commit/7d38a4f68a107d4081595d80d50312b4bcfdeb0c)
and [0.63.0](https://github.com/contextmachine/mmcore/commit/d0b3339e5de1cab44cfacdd555e6382b3bdadce1)
on 2026-12-27. The machine was an Apple M4 Max running macOS 26.6.1,
CPython 3.14.6, NumPy 2.5.0, SciPy 1.18.0 and Cython 3.2.8 with one
BLAS thread. All times are in milliseconds. The
[measurement data](intersection_benchmarks.json) include timings per run,
input hashes, contact parameters and the surface checks.

| Workload | 0.61.0 | 0.62.0 | 0.63.0 | Result |
|---|---:|---:|---:|---|
| [CSX 4](../examples/csx/overlap_nurbs_intersection_4.py), `tol=0.001` | 4,700.7 | 268.9 | 103.1 | One joined overlap |
| [CSX 5](../examples/csx/overlap_nurbs_intersection_5.py), `tol=0.01` | 694.9 | 533.6 | 201.2 | Two overlaps |
| [Bézier CSX replay](bezier_csx.md#reproducing-the-comparison), 304 queries | 28.61 | 26.53 | 18.48 | Seven batches, target reuse enabled |
| SSX `n14` | 11.67 | 11.48 | 10.77 | One tangential branch |
| SSX `n18` | 78.66 | 78.13 | 14.82 | One overlap region |
| SSX `n19` | 247.49 | 244.54 | 156.74 | One closed branch |
| General SSX, all 51 tracked cases | 1,788.7 | 1,691.0 | 1,162.5 | All 51 complete on each release |

**CSX examples.** Each time is the median of six fresh processes using the
timer around `nurbs_csx` in the script. The run order covered all six
permutations of the three versions. Imports, printing and the viewer
are outside the timer. Separate validation runs found no isolated points
or parameter fibers. The endpoint triples agreed across releases within
`1.5e-14` in knot coordinates. Evaluating the original rational splines
independently with SciPy gave a maximum endpoint gap below `7.2e-9`
in model units.

**Bézier replay.** The time is the sum of the seven per-batch medians
over five runs in `cached` mode. The frozen inputs include the tolerance
and work allowances for each call.

**SSX.** For each input the benchmark used `atol=0.001`, one warmup and
five timed solves. The total is the sum of the per-input medians.
Input hashes, branch kinds and closure flags, point counts, singularity
kinds and region counts agreed across all three builds. For 0.63.0 the
largest sampled gap between the two source evaluations was below
`8.34e-4`. These checks cover reported geometry and selected analytic
references. They cannot rule out every missing component.

The [earlier general SSX comparison](general_ssx.md#measurements) includes
five additional local fixtures and an older starting revision. Its totals
use a different set of inputs.

### Reproduce the runs

Use a [built checkout](ARCHITECTURE.md#build-and-test) with the project
environment active. The two example scripts import `rich` for printing.
Run the following commands at the repository root for each revision.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.csx.overlap_nurbs_intersection_4
python -m examples.csx.overlap_nurbs_intersection_5
python -m examples.csx.benchmark_bezier_csx --repeats 5 --ssx
python -m examples.ssx.benchmark_general_ssx --include-singular --warmup 1 --repeats 5 --check --output ssx.json
```

For the two standalone scripts repeat each command six times. The benchmark
drivers handle their own repeats. For the 51-case comparison use only
tracked fixtures. The SSX report lists `n1`, `n2`, `n4`, `n7` and `n9`
as skipped in a clean checkout. Use `--fixtures` with a trusted directory
of pickle files to change the available set.

The [adapter](../tests/test_nurbs_intersection_adapters.py),
[knot contact](../tests/test_nurbs_knot_contacts.py) and
[native kernel](../tests/test_nurbs_intersection_kernels.py) tests cover
knot scaling, separate minima, paired parameters and source geometry.

```sh
python -m pytest -q tests/test_nurbs_intersection_adapters.py tests/test_nurbs_knot_contacts.py tests/test_nurbs_intersection_kernels.py
```
