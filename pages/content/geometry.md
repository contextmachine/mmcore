# Curves and surfaces

Start with `mmcore.construction` when you have control points or want a
primitive. These helpers create NURBS named tuples. A tuple keeps Cartesian
coordinates, weights and knots in separate arrays, so you can inspect
exactly what the solver receives.

## A quadratic curve

Three controls and degree two define a single Bézier span. Give it a
non-unit parameter domain to see how parameters and derivatives behave.

```python
import numpy as np
from mmcore.construction import nurbs_curve
from mmcore.nurbs._nurbs_eval import evaluate_nurbs_curve

curve = nurbs_curve(
    [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [2.0, 0.0, 0.0]],
    degree=2,
    interval=(2.0, 6.0),
)
at_midpoint = evaluate_nurbs_curve(curve, 4.0, d_order=1)
np.testing.assert_allclose(at_midpoint["C"], [1, 1, 0])
np.testing.assert_allclose(at_midpoint["C1"], [0.5, 0, 0])
```

The middle control is at `y = 2` while the curve reaches `y = 1`.
The derivative is with respect to the supplied parameter interval.
Order is degree plus one. For this curve `curve.order` is 3 and
`curve.knot` is `[2, 2, 2, 6, 6, 6]`.

## Evaluate many parameters

The native curve class accepts a one-dimensional float64 array in
`evaluate_multi`. Each row of the result is a Cartesian point.

```python
import numpy as np
from mmcore.nurbs._core import NURBSCurve

controls = np.array([[0., 0., 0.], [1., 2., 0.], [2., 0., 0.]])
curve = NURBSCurve(controls, degree=2)
parameters = np.linspace(*curve.interval(), 101)
points = curve.evaluate_multi(parameters)
assert points.shape == (101, 3)
np.testing.assert_allclose(points[50], [1, 1, 0])
```

## Knots and spans

Knot insertion changes the representation while preserving the curve.
A split creates another place where two local results must agree.

```python
import numpy as np
from mmcore.construction import nurbs_curve
from mmcore.nurbs._nurbs_knots import insert_knot_curve, decompose_curve
from mmcore.nurbs._nurbs_eval import evaluate_nurbs_curve

c = nurbs_curve([[0., 0., 0.], [1., 2., 0.], [2., 0., 0.]])
refined = insert_knot_curve(c, 0.5)
pieces = decompose_curve(refined)
assert [part.interval() for part in pieces] == [(0., 0.5), (0.5, 1.)]
for t in np.linspace(0, 1, 21):
    before = evaluate_nurbs_curve(c, t, d_order=0)["C"]
    after = evaluate_nurbs_curve(refined, t, d_order=0)["C"]
    np.testing.assert_allclose(before, after, atol=1e-13)
```

For intersection queries pass the full NURBS inputs. The
[adapters](nurbs-intersections.html#distinguishing-a-cut-from-an-event)
handle decomposition and return parameters in the original domains.

## A surface from a grid

The first control index varies in `u` and the second in `v`. A two-by-two
grid with unit weights defines a bilinear surface. The four corners do
not have to be coplanar.

```python
import numpy as np
from mmcore.construction import nurbs_surface
from mmcore.nurbs._nurbs_eval import evaluate_nurbs_surface

patch = nurbs_surface([
    [[0., 0., 0.], [0., 1., 0.]],
    [[1., 0., 0.], [1., 1., 1.]],
])
sample = evaluate_nurbs_surface(patch, 0.5, 0.5, d_order=1)
np.testing.assert_allclose(sample["S"], [0.5, 0.5, 0.25])
normal = np.cross(sample["Su"], sample["Sv"])
print(normal / np.linalg.norm(normal))
```

At a singular parameter the cross product can vanish. Check its
length before normalizing when the patch is arbitrary.

## Rational controls

A rational Bézier control is `(w*x, w*y, w*z, w)`. A NURBS tuple holds
`(x, y, z)` and `w` separately. Use `to_homogeneous_2d` when preparing
one patch for a direct Bézier solver.

```python
from math import pi
import numpy as np
from mmcore.construction import cylinder_surface
from mmcore.nurbs._nurbs_eval import to_homogeneous_2d

quarter = cylinder_surface(end_angle=pi / 2)
net = to_homogeneous_2d(quarter.control_points, quarter.weights)
assert net.shape == (3, 2, 4)
np.testing.assert_allclose(net[..., :3] / net[..., 3:], quarter.control_points)
```

The quarter cylinder has one span in each direction. For a full cylinder,
extract its individual patches first. See the [signed field example](bezier-implicit.html)
and the [NURBS input conventions](nurbs-intersections.html#input-conventions)
for positive weights and explicit knot vectors.
