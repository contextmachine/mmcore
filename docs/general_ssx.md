# General Bézier and NURBS surface intersection

`nurbs_ssx(first, second, atol=1e-3)` intersects two bounded NURBS surfaces.
It accepts [named tuples and native surfaces](ARCHITECTURE.md#nurbs-representations).
The tolerance is a distance in model units. Results include positions in
space and parameters on both surfaces in their original knot domains.

## Read a branch

![One closed elliptical section, its two seam endpoints on the cylinder and its closed parameter loop on the plane.](ssx-section.svg)

The [README example](../README.md#slice-a-cylinder) cuts a cylinder along
`z = x/2`. On the left, the green curve is an ellipse in space. In the
middle, the same curve runs between opposite edges of the cylinder's
parameter rectangle. On the right, it looks circular because the plane's
parameters `u` and `v` scale the horizontal coordinates `x` and `y` equally.

The following check evaluates both surfaces at every returned vertex.

```python
import numpy as np
from mmcore.construction import cylinder_surface, nurbs_surface
from mmcore.numeric.intersection.ssx import nurbs_ssx
from mmcore.nurbs._nurbs_eval import evaluate_nurbs_surface

wall = cylinder_surface(radius=1.0, height=2.0, origin=(0.0, 0.0, -1.0))
side = (-1.5, 1.5)
plane = nurbs_surface([[[x, y, 0.5 * x] for y in side] for x in side])
tol = 1e-3
result = nurbs_ssx(wall, plane, atol=tol)
if not result["complete"]:
    raise RuntimeError(result["status"])

branch, = result["branches"]
assert branch.closed and branch.kind == "transversal"
stuv, xyz = branch.curve
for surface, params in ((wall, stuv[:, :2]), (plane, stuv[:, 2:])):
    points = [evaluate_nurbs_surface(surface, a, b, d_order=0)["S"] for a, b in params]
    assert np.max(np.linalg.norm(points - xyz, axis=1)) <= tol

# This section crosses the cylinder seam. Inspect both parameter limits.
s = stuv[:, 0]
seam = [s.argmin(), s.argmax()]
np.testing.assert_allclose(s[seam], [0.0, 1.0], atol=1e-10)
assert np.linalg.norm(xyz[seam[0]] - xyz[seam[1]]) <= tol
```

`branch.curve` holds two synchronized arrays, `stuv` of shape `(N, 4)` and
`xyz` of shape `(N, 3)`. The solver returns sampled polylines. The fields
`curve_xyz`, `curve_st` and `curve_uv` remain `None`. If a downstream
operation needs fitted splines, fit them separately and check the fit
against both sources.

**At the seam**, `(s, t) = (0, 0.75)` and `(1, 0.75)` both map to
`(1, 0, 0.5)`. On the plane that point has `(u, v) = (5/6, 0.5)`.
The final row can repeat the first to close the polyline. Looking only
at those two rows would miss the `s = 1` sample in this example.
Keep the paired rows. Interpolating directly from `s = 1` to `s = 0`
would send the path around the cylinder. Split the parameter trace at
the seam or unwrap that coordinate before interpolation.

## Identify the result

Check every collection that matters to the application. An empty
`branches` list alone does not establish that the surfaces are disjoint.

![A cylinder crosses a bounded plane, two curved sheets touch, and two free-form surfaces meet along five branches.](ssx-examples.svg)

*The green traces show a [clipped arc](../examples/ssx/nurbs_nurbs_intersection_6.py),
a [tangential branch](../examples/ssx/nurbs_nurbs_intersection_10.py)
and [four loops plus one open arc](../examples/ssx/nurbs_nurbs_intersection_1.py).*

| Result key | How to use it |
|---|---|
| `branches` | Read `kind`, `closed` and `curve` on each branch. Kinds include `transversal`, `tangential` and `overlap`. |
| `points` | Isolated point records carry `xyz` and `stuv`. |
| `singularities` | Inspect `kind` and `branch_links`. Each link addresses a branch and a vertex on it. A singularity can lie on a branch or be isolated. |
| `overlap_regions` | Each region has paired `uv1_loops` and `uv2_loops`, an interior sample, normal agreement and boundary references into `branches`. |
| `complete`, `status` | A complete search has no reasons left in `status["reasons"]`. `status["work"]` reports counts and limits. |

A branch marked `overlap` can be a curve on a knot line where the
neighboring pairs reported the same boundary intersection. The surfaces
can cross there. Use `overlap_regions` to find two-dimensional coincidence.
For each region, `boundary` contains loops of `(branch_index, reversed)`
pairs. The outer loop comes first. If you need a particular winding for a
trim, check it in the chosen parameter domain.

## Work limits

`complete=False` means some part of the result remains unresolved. The
solver returns the geometry assembled so far. Inspect the reason before
choosing a retry.

| Reason in `status["reasons"]` | What to inspect |
|---|---|
| `work_budget` | Compare `cells_processed` and `csx_calls` with `max_cells` and `max_csx_calls`. A nested CSX query can also exhaust its own allowance. |
| `output_cap` or `postprocess_cap` | Inspect `max_output_items` or `max_postprocess_work` and the corresponding usage. |
| `depth_limit` | Check the subdivision limit `max_depth`. |
| `unresolved_multiplicity`, `parameter_fiber`, `trace_unverified` or `parameter_representation` | Inspect the local geometry and parameterization. More cells alone may leave the ambiguity unresolved. |

Explicit cell, CSX call and output limits apply to the whole NURBS query.
Their defaults scale with the number of candidate patch pairs. Nested
calls also accept `csx_max_cells`, `boundary_csx_max_cells`,
`csx_max_results` and `csx_max_depth` through the adapter. See
[work accounting](../mmcore/numeric/_work_budget.py) for the reason codes
and [NURBS assembly](nurbs_intersections.md) for shared span selection.

## Measurements

For 0.63.0 see the [dated release comparison](nurbs_intersections.md#performance)
using only tracked inputs. The following **historical comparison** was
recorded on 2026-12-20 with the [general SSX changes](https://github.com/contextmachine/mmcore/commit/a7334a06939661cfb6862bf6390a688c9aa6b0b3).
It starts at `be50cf9` (0.60.1), which already includes hybrid CSX. The
two builds used the same control arrays, an Apple M4 Max, CPython 3.14.6,
NumPy 2.5.0, one BLAS thread, `atol=0.001` and default work limits.
Times include NURBS decomposition and assembly where applicable.
Input loading and verification ran outside the timer.

Across the **16 NURBS pairs that already completed**, the sum of per-input
medians fell from 22.136 s to 0.885 s. The median individual speedup was
25.5×. The number of CSX calls fell from 4,774 to 272. Across all 33
previously complete inputs in the primary set, the corresponding totals
were 41.157 s and 1.390 s. These groups exclude the old partial results.

| Input | Before, ms | After, ms | CSX calls before → after | Result at 0.001 |
|---|---:|---:|---:|---|
| Bézier 5–11, summed | 5,397.9 | 285.27 | 304 → 195 | Seven complete results |
| NURBS 1 | 7,355.8 | 262.91 | 198 → 68 | Five branches, four closed |
| NURBS 2 | 4,595.3 | 100.80 | 3,568 → 34 | Eleven branches |
| NURBS 4 | 424.2 | 34.13 | 107 → 30 | Two closed loops |
| NURBS 5 | 363.1 | 13.20 | 32 → 8 | One closed loop |
| NURBS 7 | 18,832.4 † | 186.47 | 340 → 116 | One closed loop |
| NURBS 8 | 95.4 | 63.91 | 8 → 8 | Two arms with a linked tangent junction |
| NURBS 11 | 920.8 | 105.34 | 28 → 29 | One closed loop |
| Bézier 13 | 5,021.0 † | 5.91 | 40 → 2 | One tangent point |
| NURBS 14 | 102,856.4 † ‡ | 11.09 | 12 → 8 | One tangent branch |
| Five sections in case 16, summed | 4,228.3 | 157.90 | 680 → 22 | One open branch each |
| NURBS 17 | 167.8 | 40.48 | 0 → 0 | One overlap region |
| NURBS 18 as written | 995,861.8 † ‡ | 81.08 | 6,986 → 0 | One overlap region |
| NURBS 18 with the offset surface | 871,662.1 † ‡ | 46.58 | 856 → 55 | One tangent branch |
| NURBS 18 with the third surface | 493,046.2 † ‡ | 20.65 | 846 → 34 | One tangent branch |
| NURBS 19 | 75,116.6 † | 248.23 | 2,348 → 263 | One closed loop |
| Toroidal fixture | 3,765.1 | 83.24 | 103 → 49 | One closed loop |
| Nearby circles | 29,930.9 † | 24.24 | 470 → 4 | Two closed loops |

† The old solver reported a partial result. ‡ A single baseline run was
used for each of the five slowest jobs, including the Bézier form of case
14. The other 37 primary baselines used one warmup and three timed solves.
The 14 supplemental singularity baselines used three solves from cold.
Updated times use one warmup and five timed solves. Treat small differences
as timing noise.

The primary set went from 33/42 to 42/42 complete. The supplemental set
went from 1/14 to 14/14 complete. Independent SciPy spline evaluation on
the 56 updated results gave a largest reported-vertex error of
`6.81e-8` or less on either source. At 25%, 50% and 75% of each ordinary
chord, the largest error was `8.40e-4` or less. The largest sampled
distance between the two source evaluations was `8.52e-4` or less.
Parameter jumps between copies of the same periodic seam are excluded
from interpolation. Both seam vertices are still checked.

## How the solver chooses a method

### Regular patch pairs

The [native regular solver](../mmcore/numeric/intersection/ssx/_ssx_regular.pxi)
uses the four-parameter equation `F = A(s,t) - B(u,v)`. For any row
`m`, a root satisfies `q_i = q_i - m F`. Degree elevation represents
`q_i W` in the same Bernstein basis as the lifted control points.
Projection of both complete control hulls therefore bounds each candidate
parameter. The rows from inverses of three-column Jacobians tend to
cancel variation in two other parameters. Even an inaccurate direction
can safely propose a bound. Exclusion uses the controls and a roundoff
allowance. A separate tighter contraction locates possible exact boundary
crossings. Failure in that stage sends the pair back to the general search.

For a fixed parameter, let `M` be an approximate inverse of the remaining
Jacobian and `E` an entrywise upper bound on `abs(I - M J)` over the
restricted box. The solver checks a positive vector `k` satisfying
`k > row_norms(M) + E k`. This proves contraction in a weighted maximum
norm and converts a residual into a parameter error bound. It checks the
endpoints are interior in the three free coordinates and the only two
possible exit faces have unique roots. A strictly monotone coordinate
rules out a hidden loop. A valid coordinate on each surface also excludes
a doubled preimage in the active box. If the checks fail, ordinary
boundary registration, subdivision, singularity detection and tracing
remain available.

### Implicit information

[ImplicitPair](../mmcore/numeric/intersection/ssx/_ssx_implicit_graph.py)
proposes a linear or quadratic homogeneous form `Q` on one patch. It
composes that form with **both original homogeneous nets** using integer
products of binary input coefficients and binomial weights. The final
coefficients are rounded once. The residual on the fitted source bounds
the relevant band on the second patch. Bounds on the tangential gradient
on the first chart limit how much a derivative on the second must
dominate to prove a monotone parameter. The graph tracer verifies boundary
sections and corrects against both originals, falling back to higher
precision at ill-conditioned stations.

When a linear projection recovers the first chart parameters with
coefficient-level accuracy, the [contour solver](../mmcore/numeric/intersection/ssx/_ssx_contour.py)
can work in two parameters. It checks the field derivative across the
projected source hulls, chart regularity, containment and paired source
positions. It subdivides the scalar field into monotone arcs and checks
stationary points using curvature bounds. A split favors the direction
that still has sign changes in its coefficient slices. A shared projection of both
parameter squares can establish a repeated component directly. Ordinary
open crossings retain independent face checks.

[Deflation](../mmcore/numeric/intersection/ssx/_ssx_deflation.py) proposes
a repeated factor from the polynomial and its derivatives. Every accepted
factorization is checked against the original coefficient grid using
integer arithmetic on the binary values. For a representation
`P ≈ g² R + c`, a separate remainder can contain an isolated touch or
another closed branch. A resolved offset with constant `R` can instead
give two levels of `g` or prove absence. Each chord stays on its own
side of the separating level. Proposals can spend at most half the
remaining cell allowance. Once every component has been partitioned,
sampling can use the full unspent balance. Closely spaced face roots remain available
to the contour check before the ordinary tolerance clustering step.

These reductions have degree, conditioning and work limits. A low-degree
fit alone establishes neither intersection nor coverage. General free-form
pairs also benefit from native residual clipping, rational derivatives,
conditional Gauss-map construction, shorter Newton searches, adaptive
cuts, and filtering whole blocks of disjoint segments before the
self-intersection search.

### Common projections of free-form patches

The [projection solver](../mmcore/numeric/intersection/ssx/_ssx_projection.py)
looks for a common projection even when neither surface has a usable
low-degree implicit form. Positive fractional-linear changes of parameter
balance the endpoint weights. Boundary data and a small grid then propose
a pairing of parameter axes, offsets and scales. This fit cannot exclude
a solution. All acceptance tests use the original charts or their
homogeneous restrictions.

Let `z` be a common coordinate on the overlap of the two proposed
rectangles. The solver bounds the projected residual there and checks
strict row diagonal dominance of both projected Jacobians over their
full domains. For a true intersection at coordinates `p` and `q`, choose
each coordinate of `z` inside the overlap and between those of `p` and
`q`. In the row of largest displacement, the two diagonal contributions
from `p` to `z` and from `z` to `q` have the same sign. The diagonal
margin therefore bounds the parameter mismatch by the projected residual
divided by that margin. Speed and second-derivative bounds carry this
error into the remaining scalar equation and its derivatives. The
contour search checks the chords in the common chart and again on both
original surfaces. An inconclusive projection leaves the ordinary search
responsible for that pair.

### Contacts and assembly

An edge collapsed to a single position still has a free parameter.
The solver bounds its projection onto the other patch, accounts for the
whole parameter fiber and checks which branches can reach it. Supporting
planes and lifted parameter graphs bound possible unreported geometry.
The [CSX engine](bezier_csx.md) can still accelerate the remaining
boundary and internal queries. Unresolved incidences keep a partial status.

### Case 14 at two tolerances

The same general solver handles these rational patches and free-form
surfaces. Case 14 does not dispatch to a cone recognizer.

Case 14 previously spent 80.05 s in 12 nested CSX calls in a 103.20 s
profile, including 66.35 s on one internal cut. Another 22.95 s went into
searching for tangencies off a traced component. A cell-local witness
also escaped with parameters in the wrong frame. Its extra point missed
one of the original surfaces by about 48.31 model units.

![Two views of the same opposed cone patches. At tolerance 0.001 the green trace reaches both tips. At 0.0001 it folds back before reaching the upper tip.](ssx-case14.svg)

*Same camera and scale. The green trace on the right folds back on
itself. Its two passes nearly coincide in this view.*

The supplied control nets are rounded. On the left, at `atol=0.001`,
a tangential branch of length 48.31185 connects the two tips. The two
`cusp_curve` records describe the endpoint preimages. On the right, at
`atol=0.0001`, the solver resolves a folded transversal arc of length
59.99642 that turns at `z = 28.88546928`. This shorter spatial extent
persists down to `atol=1e-8`. Use the tighter tolerance to resolve the
turn.

### Other regression cases

Case 10 now keeps its terminal arc. Case 19 keeps a patch crossing shorter
than the modeling tolerance. Case 18 had two assignments to `s2`. The
original effective pair stays unchanged and the shadowed surface is
available as `s2_offset`. The identical pair returns one region with ten
parameter-space rim pieces, including the collapsed boundary and seam.

## Reproduction and limits

Run the [benchmark](../examples/ssx/benchmark_general_ssx.py) from a
[built checkout](ARCHITECTURE.md#build-and-test). For a quick comparison
of a tangential branch, an overlap region and a closed loop, use the
first command. The second runs the full matrix and writes a JSON report.

```sh
python -m examples.ssx.benchmark_general_ssx n14 n18 n19 --check
python -m examples.ssx.benchmark_general_ssx --include-singular --warmup 1 --repeats 5 --check --output ssx.json
python -m pytest -q tests/test_ssx_general.py tests/test_ssx_bernstein_kernels.py tests/test_nurbs_surface_extraction.py
```

A clean checkout supplies 51 inputs. The other five cases require local
NURBS pickles 1, 2, 4, 7 and 9. Use `--fixtures` only with a trusted
directory. The default run records missing fixtures in `skipped`.
Explicitly requesting a missing case fails.

`--check` tests completion, reported geometry and analytic references
where available. It evaluates vertices and three interior points of
ordinary chords on the source surfaces, skipping interpolation across
periodic jumps. Finite probes cannot prove that every branch was found.
Very singular charts, extreme weight ratios, unresolved multiplicity or
exhausted work limits can still produce partial results.

## Bestiary

The [README gallery](nurbs-bestiary.svg) shows the cases in the same
order as this table. Each view uses the same camera direction and its
own scale. The green curves come from `nurbs_ssx` at `atol=0.001`.
The bottom row uses Bézier patches represented as single-span NURBS.
The two green points in row four come from the line–cylinder CSX example.

| Row | Left | Center left | Center right | Right |
|---|---|---|---|---|
| 1 | [SSX · Oblique section](#read-a-branch) | [n1 · Four loops and an arc](../examples/ssx/nurbs_nurbs_intersection_1.py) | [n2 · Eleven branches](../examples/ssx/nurbs_nurbs_intersection_2.py) | [n3 · Four cuts](../examples/ssx/nurbs_nurbs_intersection_3.py) |
| 2 | [n4 · Crossed cylinders](../examples/ssx/nurbs_nurbs_intersection_4.py) | [n6 · Clipped section](../examples/ssx/nurbs_nurbs_intersection_6.py) | [n7 · Two spheres](../examples/ssx/nurbs_nurbs_intersection_7.py) | [n8 · Tangent junction](../examples/ssx/nurbs_nurbs_intersection_8.py) |
| 3 | [n9 · Skew cylinders](../examples/ssx/nurbs_nurbs_intersection_9.py) | [n10 · Curve of tangency](../examples/ssx/nurbs_nurbs_intersection_10.py) | [n11 · Inclined section](../examples/ssx/nurbs_nurbs_intersection_11.py) | [n14 · Opposed cones](../examples/ssx/bez_ssx5_case14.py) |
| 4 | [n19 · Bent tubes](../examples/ssx/case_19.py) | [n18offset · Tangent cones](../examples/ssx/case_18.py#L52) | [tor · Closed loop](../tests/test_nssx5_toroidal_loop.py) | [CSX · Line and cylinder](nurbs_intersections.md#intersect-a-line-with-a-cylinder) |
| 5 | [b5 · Two arcs](../examples/ssx/bez_ssx5_baseline.py#L66-L78) | [b6 · A loop and an arc](../examples/ssx/bez_ssx5_baseline.py#L80-L100) | [b11 · Interior loop](../examples/ssx/bez_ssx5_baseline.py#L102-L148) | [b15 · Near an edge](../examples/ssx/bez_ssx5_case15.py) |
