# Parametric search in Bézier curve–surface intersection

Start with the [public CSX guide](bezier_csx.md) for ordinary queries,
the implicit filter and the return format. This page describes the
bounded parametric search in
[`_bez_csx4.py`](../mmcore/numeric/intersection/csx/_bez_csx4.py).
It runs when the [native search](../mmcore/numeric/intersection/csx/_hybrid/search.hpp)
cannot settle a pair or the caller selects a mode such as
`tolerance_tier=False`. Both paths use the same public `bez_csx` function.

## An overlap clipped to the patch

A line lies in the plane of a unit square. Only half the segment lies
on the bounded patch. The equality search can recover this interval
without tracing it point by point.

```python
import numpy as np
from mmcore.numeric.intersection.csx import bez_csx

line = np.array([[-0.5, 0.5, 0.0], [1.5, 0.5, 0.0]])
patch = np.array([[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)])
result = bez_csx(line, patch, rational=False, atol=1e-6, tolerance_tier=False)
assert not result["budget_exhausted"] and result["boundary_topology_complete"]
assert not result["isolated"] and not result["parameter_fibers"]
span, = result["overlaps"]
assert span["certification"] == "exact"
np.testing.assert_allclose(span["t_range"], [0.25, 0.75])
np.testing.assert_allclose(span["u_range"], [0.0, 1.0])
np.testing.assert_allclose(span["v_range"], [0.5, 0.5])
```

Here `rational=False` selects Cartesian control points. The
[planar overlap test](../mmcore/numeric/intersection/csx/_planar_overlap.py)
checks plane identity and containment in a supported convex bilinear
chart. It can clip a line against the chart edges or prove containment
of a curved segment using its control hull. A separate
[planar root solver](../mmcore/numeric/intersection/csx/_planar_roots.py)
handles isolated roots for supported inputs. A folded chart or an
inconclusive hull test needs other evidence.

## Keep the vector residual

Write the rational operands as $C(t)=P(t)/w(t)$ and
$S(u,v)=Q(u,v)/z(u,v)$ with positive weights. On the parameter cube
define

$$
G(t,u,v) = P(t)z(u,v)-Q(u,v)w(t), \qquad F=G\cdot G.
$$

With degrees $(p,m,n)$ the Bernstein net of $F$ has shape
$(2p+1,2m+1,2n+1)$. The squared distance is $F/(wz)^2$.
The vector net preserves directional information that can be lost when
forming the squared numerator. In particular, a plane separating the
residual control hull from zero can rule out equality even if the
squared coefficients give a weak lower bound.

In modeling mode a cell can also be excluded by a weight-adjusted lower
bound on distance or strict derivative signs. A weak sign allows a root
on a shared subdivision face. Equality mode uses the bounded source
residual for exclusion. The [Bernstein bound](nurbs_intersections.md#cell-and-surface-costs)
explains why a midpoint Lipschitz estimate based on first differences
cannot improve the minimum control coefficient.

## Separate boundary events, overlaps and fibers

A face of the parameter cube fixes one parameter. Fixing `t` gives
a curve endpoint against the patch. Fixing `u` or `v` gives the curve
against a [patch edge](ccx_v4_algorithm.md). These lower-dimensional
queries supply boundary candidates. They draw from the same work
allowance as the interior search.

- **Isolated contact.** Retain the full parameter triple. One point in
  space can have more than one surface preimage.
- **Curve on surface.** An affine parameter pairing can sometimes be
  established by a polynomial identity. For a curved UV path, a straight
  segment between its endpoint parameters can leave the surface even
  when the entire curve lies on it. Modeling mode uses sampled projection
  and residual checks for such overlaps. Two nearby endpoints alone do
  not establish coincidence along the interval.
- **Free parameter.** If the curve collapses to a point on the surface,
  every `t` may represent that one spatial location. The result can carry
  a `parameter_fibers` entry with `t_range`, `u` and `v`. A collapsed
  surface edge can similarly leave a surface parameter free.

Accepted overlaps can retain `boundary_contacts` for the SSX solver.
When assembling a [NURBS result](nurbs_intersections.md#read-the-records),
look at the top-level mapped ranges. Diagnostics inside
`local_overlap_certificate` and `joined_local_certificates` describe
individual Bézier pieces in their local coordinates.

## Resolve the remaining boxes

The search restricts the curve and residual nets to the remaining
intervals. Each active box represents a product of ranges in `t`, `u`
and `v`. It tests exclusion, checks whether an already identified root
accounts for the box and attempts Newton correction.

A converged Newton iterate outside the box says where that iteration
went. It cannot rule out a different root inside. The same applies to
a stalled iteration. In either case the search continues to subdivide
unless another test resolves the box. In modeling mode a cut around an
accepted isolated event acts in all three parameters. In equality mode
the solver also tracks [root existence and uniqueness](../mmcore/numeric/intersection/_root_box_certificate.py)
and unresolved parameter boxes. Subdivision alone cannot turn missing
evidence into a root.

An expert caller can provide `source_residual=(net, coefficient_error)`
when the numerical curve or patch is a rounded proxy. This selects the
full product search. The net encloses the source residual over the unit
cube with shape `(nt, nu, nv, 3)`. The error is a bound per coefficient,
either scalar or per coordinate. The caller must still check the
reported spatial positions against the original geometry. See the
[source residual tests](../tests/test_csx_source_residual.py).

## Interpret an unfinished search

`max_cells` bounds the shared search work and `max_results` limits
materialized results, including contacts retained on overlaps. A
`max_depth` cutoff can leave a surviving cell unresolved even when
many cells remain. Inspect `truncation_cause` when present. An empty
event list with `budget_exhausted=True` or
`boundary_topology_complete=False` is inconclusive.

Run these checks in a [built checkout](ARCHITECTURE.md#build-and-test).

```sh
python -m pytest -q tests/test_csx_exact_planar_overlap.py tests/test_csx_exact_planar_roots.py tests/test_csx_owned_root_cells.py tests/test_csx_source_residual.py
```
