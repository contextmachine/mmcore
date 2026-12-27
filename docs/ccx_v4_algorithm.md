# Curve–curve intersection

Use `nurbs_ccx` for a pair of NURBS curves. It returns isolated contacts,
paired overlaps and a completion report. The internal Bézier engine also
handles curve–edge queries in [curve–surface intersection](bezier_csx.md).
The module filename includes a version number. The public import does not.

## A contact at a nonzero distance

These two segments cross in the XY projection but are `0.0005` apart in Z.
At `tol=0.001` their closest approach gives one tolerance contact.

```python
import numpy as np
from mmcore.construction import nurbs_curve
from mmcore.numeric.intersection.ccx import nurbs_ccx

a = nurbs_curve([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
b = nurbs_curve([[0.0, -1.0, 0.0005], [0.0, 1.0, 0.0005]])
hits, overlaps, status = nurbs_ccx(a, b, tol=1e-3)
if not status["complete"]:
    raise RuntimeError(status)

hit, = hits
assert hit["certification"] == "tolerance" and overlaps is None
np.testing.assert_allclose([hit["u"], hit["v"], hit["d_min"]], [0.5, 0.5, 0.0005])
```

At `tol=0.0001` the same input has no contact. To request an equality
search at the original tolerance, pass `tolerance_tier=False`. An
unresolved search is still possible. Check `status["complete"]` in both
modes. This near-miss policy belongs to CCX. The [CSX solver](bezier_csx.md#reading-the-result)
does not search for every interior minimum of curve–surface distance.

## Read the arrays

Each of the first two results is a structured NumPy array, or `None` if
empty. Test `hits is not None` before indexing. A multi-row array has no
single truth value.

| Field | Isolated record | Overlap record |
|---|---|---|
| `u`, `v` | One parameter on each original curve | Endpoint pairs in corresponding order |
| `point` | Spatial representative | Two spatial endpoints |
| `d_min` | Measured separation in model units | Absent |
| `certification` | `"exact"` or `"tolerance"` | Absent |

The `"exact"` tag identifies the solver's root tier. The reported numbers
still use floating-point arithmetic. A tolerance contact records a
representative minimum rather than the whole interval in which the distance
is small. For an isolated minimum the distance test includes equality
with `tol`. If rounding leaves the decision unresolved, the adapter can
return `status["uncertified_contacts"]` and mark the answer incomplete.

### A reversed overlap

```python
import numpy as np
from mmcore.construction import nurbs_curve
from mmcore.numeric.intersection.ccx import nurbs_ccx

a = nurbs_curve([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
b = nurbs_curve([[0.75, 0.0, 0.0], [0.25, 0.0, 0.0]])
hits, overlaps, status = nurbs_ccx(a, b, tol=1e-6)
assert status["complete"] and hits is None
span, = overlaps
np.testing.assert_allclose(span["u"], [0.25, 0.75])
np.testing.assert_allclose(span["v"], [1.0, 0.0])
```

The point at `u = 0.25` on the first curve corresponds to `v = 1` on
the second. Sorting `v` independently breaks that correspondence.
A NURBS overlap can span several returned records.

For a collection of curves, import `nurbs_ccx_multiple` from the same
package. The arrays also carry `curve1_i` and `curve2_i`. Pass
`self_intersections=True` to include pairs of spans on the same curve.
See the [shared NURBS guide](nurbs_intersections.md#tolerance-and-limits)
for work limits and partial results.

## How the solver finds contacts

### Bound the separation

The [NURBS adapter](../mmcore/numeric/intersection/ccx/_nccx4.py) extracts
Bézier spans and compares tolerance-expanded control boxes in a bounding
volume hierarchy. For a surviving pair of rational curves $P(u)/w(u)$ and
$Q(v)/z(v)$, the [Bézier engine](../mmcore/numeric/intersection/ccx/_bez_ccx4.py)
works with the residual $R=Pz-Qw$. The squared distance is

$$
d^2(u,v)=\frac{R(u,v)\cdot R(u,v)}{(w(u)z(v))^2}.
$$

For degrees $p$ and $q$ the squared numerator has a Bernstein net of
shape $(2p+1,2q+1)$. The control coefficients bound the polynomial on
the parameter rectangle. The weights convert the bound to distance
units. The unsquared vector residual also gives useful separating
directions when cancellation makes the squared bound inconclusive.

### Resolve boundaries and overlaps

The [classifier](../mmcore/numeric/intersection/_sq_dist_classify.py)
examines the original parameter rectangle. Its edges fix one curve
endpoint and leave a one-dimensional search on the other curve.
A proposed affine overlap can be checked by a Bernstein identity.
The modeling tier also accepts some non-affine or near-coincident
pairings using sampled inversion and residual checks. These samples
do not establish an algebraic identity. An unresolved overlap can
leave boundary topology incomplete.

### Search the remaining parameter boxes

Subdivision restricts the nets and the active parameter intervals
together. Newton correction proposes a pair of parameters. A step
outside a box does not prove that the box is empty. Exclusion,
localization and checks on the original curves decide what can be
retired. The search handles the neighborhood of a resolved pair in
both parameters so that another crossing can survive nearby.

Excluding equality still leaves a possible minimum within tolerance.
In those boxes the solver bounds the stationarity equations of the
**rational** distance and looks for endpoint and interior contacts.
The [tangential edge analysis](bezier_csx.md#tangential-contacts-at-patch-edges)
derives the additional tests for nearly parallel curves. The solver
checks whether nearby tolerance candidates belong to the same connected
part of the distance band before choosing a representative.

The adapter maps results back to the original knots and reevaluates
isolated contacts on the NURBS curves. During pairwise deduplication
two root-tier records require equal paired parameters. When tolerance
contacts participate, the adapter uses the parameter resolution of
each curve and prefers a root over a tolerance representative.

## Verify the behavior

Run from the [built checkout](ARCHITECTURE.md#build-and-test).

```sh
python -m pytest -q tests/test_bez_ccx4.py tests/test_nccx4.py tests/test_ccx4_tolerance_tier.py
```
