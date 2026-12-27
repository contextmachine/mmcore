# Signed implicit evaluator for rational Bézier patches

Use `build_implicit` when you need many spatial queries against the same
bounded patch. It builds one polynomial and checks a geometric error bound
over the whole parameter square. The model stores polynomial coefficients
and a set of boxes for validity queries. It does not tessellate the patch.

## Evaluate a rational patch

This patch covers the unit square in the XY plane. Doubling the weights
on its second column changes the parameterization while leaving the square
in place. The first three coordinates have already been multiplied by
their weights.

```python
import numpy as np
from mmcore.implicit.bezier import build_implicit

net = np.array([[[0.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 2.0]],
                [[1.0, 0.0, 0.0, 1.0], [2.0, 2.0, 0.0, 2.0]]])
model = build_implicit(net, abs_tol=1e-6)
probes = np.array([[0.5, 0.5, -1e-7], [0.5, 0.5, 1e-7]])
values = model(probes)
gradients = model.gradient(probes)

assert model.report.error_bound <= 1e-6
assert model.validity_mask(probes).all()
assert values[0] < 0 < values[1]
assert np.all(gradients[:, 2] > 0)
```

The sign follows the oriented surface normal. Field values have a
polynomial scale, so comparing `abs(model(p))` directly with a distance
tolerance can give the wrong answer.

`control_net` is a finite floating NumPy array of shape `(N, M, 4)`
containing `(w*x, w*y, w*z, w)`. Weights must be positive. Multiply the
first three channels by the weights before calling if your data starts in
Euclidean coordinates. `abs_tol` is a positive Euclidean distance in model
units. Evaluation accepts `(..., 3)` points in those same units and returns
a scalar or an array of shape `(...)`. The analytic gradient has shape
`(..., 3)`. The model is immutable and `model(points)` calls `evaluate`.
Nonfinite query coordinates yield NaNs and a false validity mask.

## What the report certifies

The representation is a single polynomial $F$ in translated, uniformly
scaled spatial coordinates. Its sign increases along the input
orientation $S_u \times S_v$ at the matched zero sheet. Reversing one
parameter or interchanging the axes reverses that orientation. The
scale of the values is set by the median sampled normal derivative during
construction. The gradient returned by the model is with respect to the
original spatial coordinates.

For each point of the full closed parameter square, there is exactly one
root along its segment of radius `report.normal_segment_radius` in the
oriented unit normal direction. The roots vary continuously with the
parameters. The Hausdorff distance between their image and the source
patch is at most `report.error_bound` in model units.

`validity_mask` tests the union of closed spatial boxes used in the proof.
Each box contains exactly one connected zero graph and that graph meets
the matched sheet. It can extend beyond the parameter boundary. The
polynomial also evaluates outside the boxes. The two-sided error bound
applies to the matched portion of the sheet. Use the mask for field
applicability and a separate parameter-domain test when patch membership
matters.

For a valid point `p`, if `report.box_slope_lower_bound` is positive,
`abs(F(p)) / report.box_slope_lower_bound` is an upper
bound on the distance to the zero graph in a containing box. This
conversion follows a certified coordinate direction and may reach the
continuation. It uses the real polynomial value. Query arithmetic is
binary64 and signs close to a root can be sensitive to rounding.

## Reuse a model in CSX

For a single intersection use [`bez_csx`](bezier_csx.md) directly. By
default it tries a lightweight quadratic filter. If you already built a
model of degree 1 through 12, you can pass it as `field`. The solver
bounds the field on the actual input controls and checks the bounded
curve and patch. It does not assume the zero set ends at the patch edges.

On the same weighted square, a vertical line through `(0.5, 0.5)` hits
the patch. A line through `(2, 0.5)` crosses the same plane outside the
parameter square.

```python
import numpy as np
from mmcore.implicit.bezier import build_implicit
from mmcore.numeric.intersection.csx import bez_csx

net = np.array([[[0.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 2.0]],
                [[1.0, 0.0, 0.0, 1.0], [2.0, 2.0, 0.0, 2.0]]])
model = build_implicit(net, abs_tol=1e-6)
for x in (0.5, 2.0):
    line = np.array([[x, 0.5, -1.0, 1.0], [x, 0.5, 1.0, 1.0]])
    answer = bez_csx(line, net, atol=1e-6, field=model)
    assert answer["boundary_topology_complete"] and not answer["budget_exhausted"]
    print(x, len(answer["isolated"]))
```

The counts are 1 and 0. For the first line the intersection has
`t = 0.5`, `u = 0.5` and `v = 1/3`. The weights give the relation
`y = 2v/(1+v)`, so `v` differs from the Cartesian Y coordinate.

## Construction and error bound

Construction first tries low-degree singular vectors of a sampled
polynomial composition matrix. It can also fit a general three-variable
polynomial using least squares on values and oriented derivatives, with
derivative samples off the surface to reduce oscillation. The candidate
generator uses samples and numerical regularization. Every candidate must
pass the same independent geometric certificate. This follows the
linear-algebra approach to implicitization and its guidance on
controlling singularities. [Barrowclough and Dokken, sections 7.2–7.3 and 8.1](https://arxiv.org/pdf/1605.08638)

For a degree-$d$ candidate, construction composes the homogeneous
numerator $R=W^d F(A/W,B/W,C/W)$. On each parameter cell, write the
Bernstein coefficients of $R$ and $W^d$ as $r_i$ and $w_i$.
The weights are positive, so
$\epsilon=\max_i |r_i|/w_i$ bounds the residual on the entire cell.
The code encloses these coefficients and the homogeneous normal
numerator using outward-rounded arithmetic, including bounds for direct
convolution and floating-point reductions.

The spatial box for a cell encloses all of its source normal segments.
Interval bounds on the polynomial gradient and source normals give a
strictly positive lower bound $m$ on the normal derivative. When
$\epsilon/m$ is smaller than the segment radius, the endpoints bracket
a root and monotonicity makes it unique. This bounds the displacement
in both directions by correspondence. A separate strict derivative
along one coordinate direction and opposite signs over its entire pair
of box faces certify a single zero graph throughout that box. All boxes
use the same polynomial, including where they meet. This normal-line
argument uses a directional derivative and an explicit bracket.
[Aigner et al., sections 4–5](https://www.ag.jku.at/pubs/2006assj.pdf)

Projective base points are permitted. For the Busé–Chen chart, the
degree-five algebraic carrier has a second branch meeting the supplied
chart at $u=0$. The builder certifies a regular local approximation
through that edge. The independent fixture confirms the exact
coefficient-identity ranks of 35 and 55 for degrees four and five.
[Busé and Chen, Theorem 4.4 and Example 5.7](https://arxiv.org/pdf/2006.16655v2)
[Abbott, Bigatti and Robbiano, sections 4.2, 5 and 6](https://arxiv.org/pdf/1602.03993v2)

Malformed input raises `ValueError` or `TypeError`. A collapsed or
numerically unresolved parameterization raises `DegeneratePatchError`
when detected. Other construction failures raise `ImplicitizationError`
with the limiting condition. Regularity and separation must be
certified for every cell. Folded or singular charts, extreme numerical
scales, or tolerances that require more than the available degree or proof budget
can fail. The defaults are spatial degree 12 and 8,192 visited cells per
candidate. `max_degree` and `max_cells` can be set up to 14 and 32,768.
Each input parameter degree is limited to 16, and each cell can be
bisected 20 times from the root of the subdivision.

## Independent checks and benchmarks

Run from the root of a [built checkout](ARCHITECTURE.md#build-and-test).

```sh
python -m pytest tests/test_bezier_implicit.py -q
VECLIB_MAXIMUM_THREADS=1 python examples/benchmark_bezier_implicit.py
```

The fixtures check analytic carriers, the regular Busé–Chen chart,
positive-weight warped bicubics, transverse signs, boundaries and
continuation, near-coincident and tangent Bézier curves, equivalent
representations, and explicit failures. For the perturbed sphere,
PCG64 seed 9473 gives a maximum Euclidean control displacement of about
$5.54\times10^{-3}$. Its sampled radial deviation is
$3.84\times10^{-3}$, against a requested $5\times10^{-6}$.
The origin lies inside the convex hull of sampled oriented normals with
a margin of about 0.329, ruling out a single height graph. The benchmark
JSON records the seed and full homogeneous control net. The largest
normal-line root displacement observed on an independent 41×41 grid
was $1.69\times10^{-6}$ on the perturbed sphere, $4.43\times10^{-8}$
on Busé–Chen, and $9.91\times10^{-7}$ and $2.14\times10^{-6}$ on the
two warped bicubics. These are sample measurements.

### Measured costs

The [benchmark snapshot](bezier_implicit_benchmark.json) was recorded in
[the evaluator commit](https://github.com/contextmachine/mmcore/commit/1dfb0372b51ec918fc2539177fa5a4a4390abec5)
on 2026-12-12. It used an Apple M4 Max, macOS 26.6.1, CPython 3.14.6,
NumPy 2.5.0 and SciPy 1.18.0,
with Accelerate and `VECLIB_MAXIMUM_THREADS=1`. Builds are medians of three fresh
constructions. Query medians use a reused model and batches of 4,096
points. Traced build peak includes Python and NumPy allocations. The
full results also include isolated-process high-water RSS before and
after construction, per-query allocation peaks, gradient throughput,
and validity-mask throughput.

| Fixture | Degree | Boxes | Certified bound | Build ms | Traced peak MiB | Cache bytes | Scalar kpts/s | Batch Mpts/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plane | 1 | 1 | 1.17e−14 | 1.82 | 0.26 | 112 | 269 | 77.8 |
| Ruled | 2 | 1 | 8.00e−14 | 2.67 | 0.52 | 256 | 188 | 49.3 |
| Paraboloid | 2 | 36 | 1.08e−13 | 7.23 | 0.52 | 1,936 | 189 | 50.6 |
| Cylinder | 2 | 20 | 1.73e−14 | 5.29 | 0.52 | 1,168 | 189 | 50.6 |
| Non-graph sphere | 2 | 80 | 1.38e−12 | 9.72 | 1.14 | 4,048 | 186 | 50.8 |
| Perturbed sphere | 6 | 979 | 2.71e−6 | 185 | 8.85 | 64,012 | 115 | 9.89 |
| Busé–Chen | 3 | 4 | 1.09e−7 | 5.63 | 0.94 | 1,344 | 115 | 24.2 |
| Warped bicubic 2019 | 7 | 734 | 1.63e−6 | 234 | 10.73 | 54,016 | 112 | 8.11 |
| Warped bicubic 2027 | 8 | 215 | 3.13e−6 | 130 | 11.53 | 21,392 | 104 | 4.98 |

The zero-weight input raised `ValueError`. The folded patch, which
visits the same location with opposite orientations, raised
`ImplicitizationError` after about 220 ms. These measurements apply to
the recorded fixtures and environment.

## Custom implicit functions

If you already have an equation, you can define its values and bounds
directly. The generic `Implicit2D` and `Implicit3D` classes support
operations such as union and intersection. A user-defined field does not
acquire the Bézier builder's certificate.

```python
import numpy as np
from mmcore.implicit import Implicit2D

class UnitDisk(Implicit2D):
    def implicit(self, xy):
        x, y = xy
        return x*x + y*y - 1.0

    def bounds(self):
        return np.array([-1.0, -1.0]), np.array([1.0, 1.0])

disk = UnitDisk()
assert disk([0.0, 0.0]) < 0
assert disk([1.0, 0.0]) == 0
```
