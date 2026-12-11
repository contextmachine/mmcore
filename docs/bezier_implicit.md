# Signed implicit evaluator for rational Bézier patches

```python
from mmcore.implicit.bezier import build_implicit

model = build_implicit(control_net, abs_tol)
values = model.evaluate(points)
gradients = model.gradient(points)
valid = model.validity_mask(points)
report = model.report
```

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

## Construction and error bound

Construction first tries low-degree singular vectors of a sampled
polynomial composition matrix. It can also fit a general three-variable
polynomial using least squares on values and oriented derivatives, with
derivative samples off the surface to reduce oscillation. The candidate
generator uses samples and numerical regularization. Every candidate must
pass the same independent geometric certificate. This follows the
linear-algebra approach to implicitization and its guidance on
controlling singularities. [Barrowclough and Dokken, §§7.2–7.3 and 8.1](https://arxiv.org/pdf/1605.08638)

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
[Aigner et al., §§4–5](https://www.ag.jku.at/pubs/2006assj.pdf)

Projective base points are permitted. For the Busé–Chen chart, the
degree-five algebraic carrier has a second branch meeting the supplied
chart at $u=0$. The builder certifies a regular local approximation
through that edge. The independent fixture confirms the exact
coefficient-identity ranks of 35 and 55 for degrees four and five.
[Busé and Chen, Theorem 4.4 and Example 5.7](https://arxiv.org/pdf/2006.16655v2)
[Abbott, Bigatti and Robbiano, §§4.2, 5 and 6](https://arxiv.org/pdf/1602.03993v2)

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

Apple M4 Max, macOS 26.6.1, CPython 3.14.6, NumPy 2.5.0 and SciPy 1.18.0,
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
the recorded fixtures and environment. [Full benchmark results](bezier_implicit_benchmark.json)
