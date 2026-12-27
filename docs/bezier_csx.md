# Bézier curve–surface intersection

`bez_csx` intersects a spatial Bézier curve with a **bounded** tensor-product
patch. The curve parameter `t` and both surface parameters `u, v` lie in
`[0, 1]`. If your inputs have knots, use [`nurbs_csx`](nurbs_intersections.md)
to recover parameters in the original domains.

With `rational=True` (the default), supply homogeneous controls
`(w*x, w*y, w*z, w)` with finite positive weights. The curve array has
shape `(p+1, 4)` and the surface array has shape `(m+1, n+1, 4)` for
degrees `p` and `(m, n)`. With `rational=False` the last dimension of
both arrays is 3 and contains Cartesian coordinates. Give `atol` in model
units.

## A line near a tangency

The following patch has a minimum height of zero. Move a horizontal line
through that height while keeping the tolerance fixed.

```python
import numpy as np
from mmcore.numeric.intersection.csx import bez_csx

profile = [(-60.0, 15.0, 17/16), (0.0, -17.0, 15/16), (60.0, 15.0, 17/16)]
patch = np.array([[[x*w, y*w, z*w, w] for y in (-20.0, 20.0)]
                  for x, z, w in profile])

for height in (-0.0005, 0.0, 0.0005):
    line = np.array([[-40.0, 0.0, height, 1.0], [40.0, 0.0, height, 1.0]])
    result = bez_csx(line, patch, atol=0.001)
    if result["budget_exhausted"] or not result["boundary_topology_complete"]:
        raise RuntimeError(result)
    print(height, len(result["isolated"]), len(result["overlaps"]))
```

| Height | Isolated events | Overlaps | Geometry |
|---:|---:|---:|---|
| −0.0005 | 0 | 0 | The line passes below the patch. |
| 0 | 1 | 0 | The line touches at `t = u = v = 0.5`. |
| +0.0005 | 2 | 0 | A crossing on each side of the minimum. |

The gap in the first case is smaller than `atol`. CSX does not perform
a general search for interior distance minima. Boundary contacts and
sustained coincidence have separate tolerance tests. A small gap alone
does not determine the number of events.

## Reading the result

- `isolated` contains records with `t`, `u`, `v` and `point`. Inspect the
  full triples. Several UV pairs can map to the same point on the curve.
- `overlaps` contains paired `t_range`, `u_range` and `v_range` endpoints
  in curve order. UV coordinates can decrease. A tolerance overlap can
  retain `boundary_contacts` needed by a surface intersection.
- `parameter_fibers` represents free parameters, for example along an edge
  that collapses to a point. These three collections are lists in the
  direct Bézier API.
- Read `budget_exhausted` and `boundary_topology_complete` together.
  `cells_processed` includes work spent on earlier attempts. On partial
  results inspect `truncation_cause` and `unresolved_parameter_boxes`
  when present.
- The default modeling mode can resolve close crossings but does not
  guarantee a census of all algebraic roots. `tolerance_tier=False` asks
  for the equality search. That search can return unresolved boxes.

## How a query runs

For supported degrees, the default path first tries a local implicit
filter and an interval search on the original operands. It can retry
difficult boxes using exact reductions or higher precision. If the
attempt is inconclusive, the [parametric solver](csx_v4_algorithm.md)
uses the remaining work allowance. An explicit `max_depth`, the
equality-only mode and expert source-residual queries select the
parametric path directly.

## Implicit separation

`field="quadric"` fits a quadratic in a local frame for each distinct
target. `field="none"` allows comparison with the same interval search
without this filter. These options belong to `bez_csx`. The NURBS adapter
manages its own per-query context. A previously built [signed implicit evaluator](bezier_implicit.md)
of degree 1 through 12 may be supplied as `field=model`. CSX does not call
`build_implicit` internally. Fitting the full signed model for each cut can
cost more than solving the intersection.

For a polynomial $F$ of degree $d$ and positive homogeneous net $H=(A,W)$,
the native code builds scaled Bernstein coefficients of

$$
N_H=W^d F((A-oW)/(sW)),\qquad D_H=W^d.
$$

Here $o,s$ are the field origin and scale. At any source intersection
$F(C(t))=F(S(u,v))$. The hull of coefficient ratios $N_S/D_S$ encloses
the field on the actual patch. If this hull is $[a,b]$, the curve must
satisfy $N_C-aD_C\geq0$ and $N_C-bD_C\leq0$. A bound on the gradient in
the expanded target hull pads the interval for CAD boundary contacts.
The code recomputes these bounds on the supplied controls even for a
cached signed model. A zero of the fitted polynomial alone cannot establish
a hit or its multiplicity.

## Source search

The [native kernel](../mmcore/numeric/intersection/csx/_hybrid/search.hpp)
clips the two positive-weight control nets in Cartesian directions and
along rows of a midpoint inverse Jacobian. Each direction supplies a
necessary range for all three parameters. The implementation avoids
building a full trivariate distance tensor on this path.

For the residual $G=C-S$ in a local unit box and a fixed approximate
inverse $B$, it encloses $x-BG(x)$. Disjointness excludes a root.
Strict containment with $\|I-BJ_G\|_\infty<1$ establishes a unique root.
An a posteriori correction bound localizes the representative. Curve
ends and patch edges have separate stationarity, Hessian, distance
and local injectivity checks. Unresolved regions remain the responsibility
of the next solver.

An inconclusive search can trigger exact dyadic reductions for full-rank
bilinear patches, lines against ruled patches and affine parallelograms.
For example, with $M=[H_{00},H_{01},H_{10},H_{11}]$ and
$Z=\mathrm{sign}(\det M)\,\mathrm{adj}(M)H_C$, the bilinear carrier equation
is $Z_0 Z_3-Z_1 Z_2=0$. Nonnegative coordinates enforce chart membership.
For an identity, sign partition gives paired intervals and isolated cuts.
The scalar multiplicity, when reported, belongs to this eliminant.

For a general stalled box the solver tries a stationary triple. Exact
source coincidence and tangency plus a strict signed curvature bound
can establish a single regular double contact in a neighborhood. The
complement is still searched. A precision retry can instead re-restrict
and recenter the operands with rational arithmetic. A rounded contact
requires an empty equality search, exact stationarity, a componentwise
weighted half-ULP input allowance at fixed weights and the geometric
residual check. For SSX cuts the parent surface supplies the controls
for this last rounding check. This preserves the distinction between
a rounded input isoline and the original surface. The witness is labeled
`tolerance`.

## Tangential contacts at patch edges

The bounded solver intersects a curve with each candidate patch edge. A
curve can follow an edge over several spans and leave it tangentially. The
neighboring spans can then contain a long stretch within tolerance of a
single endpoint. Subdividing that stretch into many candidate contacts and
projecting between each pair can dominate the cost of the entire NURBS job.

The [curve solver](../mmcore/numeric/intersection/ccx/_bez_ccx4.py) first
checks the unsquared residual hull. In a planar problem embedded in 3D,
the direction of smallest variation can be perpendicular to the plane.
The solver tries the remaining principal directions too. A direction only
excludes zero when its projected control coefficients have one strict sign
beyond the roundoff bound.

For curves $P(u)/w(u)$ and $Q(v)/z(v)$ with positive weights, let
$R=Pz-Qw$, $A=P'w-Pw'$ and $B=Q'z-Qz'$. Once equality is excluded, an
interior minimum of the distance must satisfy both $R\cdot A=0$ and
$R\cdot B=0$. Differentiating the squared numerator alone would include
terms from the changing weights. With nearly parallel tangents both
equations can straddle zero over a long strip. The solver also tests

$$
(A\wedge B)\cdot(R\wedge B)=0,\qquad
(A\wedge B)\cdot(R\wedge A)=0.
$$

Here $X\wedge Y$ collects $X_iY_j-X_jY_i$ for $i<j$. In 3D these are
the components of a cross product up to order and sign. The first
equation is $(A\cdot R)(B\cdot B)-(A\cdot B)(R\cdot B)=0$. Both
equations follow from stationarity. Restricting the factors separately
before bounding their dot products retains precision when both the
separation and the angle between the tangents are small.

The solver builds the Bernstein nets once per search, carrying absolute
operand sums alongside the coefficients through the same products and
restrictions. A strict sign must clear the resulting arithmetic envelope.
The additional tests only apply inside a search interval without unresolved
overlap evidence. Boundary contacts retain their separate endpoint search.
Cells that can contain crossings continue through ordinary root isolation.

For a surviving minimum, the bounded correction includes normal curvature
when the resulting Hessian is positive definite. The original operands
determine distance membership. Two tolerance candidates can share a
representative when a Bernstein bound proves the whole affine path between
their parameter pairs lies within tolerance. An inconclusive bound falls
back to following the curved pairing. This step never merges two roots.

The [tangential departure example](../examples/csx/overlap_nurbs_intersection_4.py)
returns one joined overlap with no isolated points. See the [NURBS measurements](nurbs_intersections.md#performance)
for timings and the command to run it.

## Work limits and integration

The native path supports degrees 1 through 8 in each parameter. It
requires IEEE binary64, gradual underflow and round-to-nearest. The
Cython extension is built by `python build.py` with C++17 and strict
floating-point options. It owns the copied target data and releases
the GIL during preparation and search.

Each NURBS CSX or Bézier SSX job reuses up to 32 targets keyed by controls,
shape, tolerance and field. A standalone call keeps no global cache.
The first attempt reserves at most 512 units and one third of the cell
allowance. A bounded exact or precision retry draws at most 4,096 units
and one third of what remains. The parametric fallback receives the
unspent balance. Its Newton and projection loops stop on an accepted
step that leaves every parameter unchanged.

Collapsed curves and small cell budgets can also bypass the native search.
A precision retry can recenter several disjoint parameter boxes. The native
search checks separation before accepting any additional box and continues
searching the complement.

[SSX](general_ssx.md) selects the solver per face. A collapsed edge can be
handled as a point with a free parameter when a distance bound verifies a
unique target preimage. Other edges on the same pair can still use the
implicit filter. The remaining SSX search budget pays for every attempt.

## Reproducing the comparison

Run from the root of a [built checkout](ARCHITECTURE.md#build-and-test).
The [release comparison](nurbs_intersections.md#performance) reports the
`cached` column of the replay alongside NURBS examples.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_csx_hybrid.py
python -m examples.csx.benchmark_bezier_csx --repeats 5 --ssx
```

The [frozen replay](../examples/csx/bez_csx_replay.jsonl) contains the
304 boundary and cut queries captured from Bézier SSX cases 5–11 on
[1dfb037](https://github.com/contextmachine/mmcore/commit/1dfb0372b51ec918fc2539177fa5a4a4390abec5).
Each line carries the homogeneous inputs, original calling convention,
allowances and reference parameter triples, paired spans and contacts.
All 304 reference calls completed without a fiber. The replay checks
the records, status, budget and original-operand distances outside the
timed call. It reports the sum of per-case median times and per-query
percentiles. The SSX option runs the seven surface pairs three times and
checks branch type, closure, point count, status and vertex residuals.
It also checks that the terminal arc of case 10 reaches the domain boundary.
The old extra point was an endpoint of that arc.

The optional `--smlib` comparison expects a local `_smlib_bridge` exposing
`csx(curve_dict, surface_dict, tolerance)`. It times the complete batch of
homogeneous queries through both Python interfaces, including conversion
and event extraction, and reports the median of three runs after warmup.
It counts each engine's points and ranges separately. SMLib is not a
dependency of mmcore or of the tests.
