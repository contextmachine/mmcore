# Planar geometry

Use curves with three Cartesian coordinates and put a planar sketch in
the XY plane at `z = 0` before constructing Boolean regions. The
intersection functions can also work with spatial curves.

## Intersect two circles

Two unit circles with centers one unit apart meet at two points.
Each hit gives a pair of curve parameters. The X coordinates of both
points are 0.5.

```python
import numpy as np
from mmcore.construction import circle
from mmcore.numeric.intersection.ccx import nurbs_ccx

a = circle(radius=1.0)
b = circle(radius=1.0, center=(1., 0., 0.))
hits, spans, status = nurbs_ccx(a, b, tol=1e-6)
if not status["complete"]:
    raise RuntimeError(status)
assert len(hits) == 2 and spans is None
np.testing.assert_allclose(hits["point"][:, 0], 0.5, atol=1e-6)
print(hits["point"])
```

See [curve–curve contacts](curve-curve.html) to distinguish a crossing
from a tolerance contact.

## Intersect two regions

Use an ordered, closed chain for each loop. In XY, counterclockwise
loops enclose material and clockwise loops describe holes. The
`boolean2d` functions operate in this plane. Projecting a nonplanar
model can introduce intersections that were absent in space.

```python
from mmcore.construction import nurbs_curve
from mmcore.topo.brep.boolean2d import intersection, make_region_2d

def square(x, y):
    p = [[x, y, 0.], [x + 2, y, 0.], [x + 2, y + 2, 0.], [x, y + 2, 0.]]
    return [nurbs_curve([a, b], degree=1) for a, b in zip(p, p[1:] + p[:1])]

first = make_region_2d([square(0., 0.)])
second = make_region_2d([square(1., 1.)])
common = intersection(first, second, tol=1e-6)
assert common.validate() == []
body_faces = [face for face in common.F.values() if face.outer is not None]
assert len(body_faces) == 1
```

The overlap is the square between `(1, 1)` and `(2, 2)`. The boundary
representation includes a wire face, so counting every entry in `F`
would overcount the region. The same module exposes `union`,
`difference` and `xor`.

## Plane coordinates

`plane_from_3pt` takes three noncollinear points and returns a frame
and plane equation. The frame stores the origin, two in-plane directions
and the unit normal as rows.

```python
import numpy as np
from mmcore.numeric.plane import plane_from_3pt, project

frame, equation = plane_from_3pt([0., 0., 0.], [1., 0., 0.], [0., 1., 0.])
p = project(frame, np.array([3., 2., 4.]))
np.testing.assert_allclose(p, [3., 2., 0.])
```

This projection returns a point on the plane in world coordinates.
To get local XY coordinates, subtract the origin and take dot products
with the two in-plane axes.
