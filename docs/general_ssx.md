# General Bézier and NURBS surface intersection

The public entry point remains `mmcore.numeric.intersection.ssx.nurbs_ssx`.
The solver accepts either surface representation described in
[the architecture guide](ARCHITECTURE.md). It returns synchronized 3D and
four-parameter polylines, points, singularities and overlap regions.
`atol` is a distance in model units. Check `complete` and
`status["reasons"]` before using the topology.
See [NURBS intersection and knot contacts](nurbs_intersections.md) for
span selection, assembly and the treatment of internal knots.

The same algorithm handles the two rational patches in case 14 and
free-form patches. There is no cone recognizer in the solver.

## Measurements

These are local measurements on Apple M4 Max, CPython 3.14.6 and NumPy
2.5.0 with one BLAS thread, `atol=0.001`, default work limits and the
same control arrays on both revisions. The starting revision was
`be50cf9`, which includes the hybrid CSX implementation. Timings cover
the public solve, including NURBS decomposition and assembly where
applicable. Input loading and verification run outside the timer.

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

## What changed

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

Case 14 previously spent 80.05 s in 12 nested CSX calls in a 103.20 s
profile, including 66.35 s on one internal cut. Another 22.95 s went into
searching for tangencies off a traced component. A cell-local witness
also escaped with parameters in the wrong frame. Its extra point missed
one of the original surfaces by about 48.31 model units.

The supplied nets are rounded. At `0.001` a supported contact spans both
collapsed edges, length 48.31185. The two `cusp_curve` records describe
endpoint preimages. At `0.0001` through `1e-8` the solver resolves one
folded transversal arc, length 59.99642, with a turning point at
`z = 28.88546928`. The two descriptions have different extents. A caller
that needs the algebraic branches near the turn should use the tighter
tolerance.

Case 10 now keeps its terminal arc. Case 19 keeps a patch crossing shorter
than the modeling tolerance. Case 18 had two assignments to `s2`. The
original effective pair stays unchanged and the shadowed surface is
available as `s2_offset`. The identical pair returns one region with ten
parameter-space rim pieces, including the collapsed boundary and seam.

## Reproduction and limits

Run these commands from the repository root with the project environment.
Rebuild the extensions after updating an existing checkout.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python build.py
python -m examples.ssx.benchmark_general_ssx --include-singular --warmup 1 --repeats 5 --check --output ssx.json
python -m examples.csx.benchmark_bezier_csx --repeats 5 --ssx
python -m pytest -q tests/test_ssx_general.py tests/test_ssx_bernstein_kernels.py tests/test_nurbs_surface_extraction.py
```

The [benchmark](../examples/ssx/benchmark_general_ssx.py) also accepts
individual case names and a trusted fixture directory via `--fixtures`.
NURBS pickles 1, 2, 4, 7 and 9 were local to the measurement checkout.
A clean checkout skips these and records their names. Explicitly requesting
a missing input fails. The other 51 cases come from tracked sources.

`--check` checks completion, reported data and analytical reference curves
where available. A finite sample audit cannot establish absence of
missing branches on arbitrary surfaces. The public status remains
numerical. Very singular charts, extreme weight ratios, unresolved
multiplicity or exhausted shared budgets can still produce a partial
answer. Look for its stated reason before relying on the result.
