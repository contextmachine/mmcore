# NURBS intersection and knot contacts

The NURBS adapters decompose the inputs into bounded Bézier pieces, solve the
candidate pairs and assemble their results in the original knot domains.
The public calls are `nurbs_csx(curve, surface, tol=...)` and
`nurbs_ssx(first, second, atol=...)`. Check the returned completion flag
before relying on the complete topology. Rebuild the native extensions with
`python build.py` after updating a source checkout.

## Work shared across spans

Curve and surface decomposition use the same local knot extraction matrices.
Only active, nonempty intervals participate. For a varying weight, extraction
acts on weighted coordinates and weights together. Repeatedly splitting the
remaining tail of a long curve would copy progressively shorter control nets.

[Candidate selection](../mmcore/numeric/intersection/_span_pairs.py) tests
inclusive, tolerance-expanded control boxes. Small products use a bounded
Boolean matrix. Larger products use the BVH. Both return span pairs in
lexicographic order. A limited CSX query can therefore visit a different
subset than in earlier BVH traversal order. Work limits still apply to the
entire call.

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

## Verification

Run the [CSX replay](bezier_csx.md) and [general SSX benchmark](general_ssx.md)
from a built checkout. The targeted regression suites cover knot scaling,
true and artificial contacts, native buffer checks and source geometry.

```sh
python -m pytest -q tests/test_nurbs_intersection_adapters.py tests/test_nurbs_knot_contacts.py tests/test_nurbs_intersection_kernels.py
python -m examples.csx.benchmark_bezier_csx --repeats 5 --ssx
python -m examples.ssx.benchmark_general_ssx --include-singular --check
```
