# Closest points

A query can have one nearest point, several equally close points, or a
whole family of minimizers. The plural closest-point functions return a
list of entities ordered by distance. They use a band of width `atol`
above the smallest distance found.

## A circle and its center

At the center of the unit circle, every point on the circumference is one
unit away. Move the query point along the X axis and the closest set
shrinks to one point.

```python
from mmcore.construction import circle
from mmcore.numeric._bez_closest_point import nurbs_curve_closest_points

curve = circle()
for point in ([0., 0., 0.], [0.3, 0., 0.]):
    stats = {}
    nearest = nurbs_curve_closest_points(curve, point, atol=1e-6, stats=stats)
    if stats["budget_exhausted"]:
        raise RuntimeError(stats)
    for entity in nearest:
        print(entity["kind"], round(entity["distance"], 6))
```

The first query returns `degenerate_segment` with `t_range = (0, 1)`
and distance 1. The second returns `min` with distance 0.7. A single
representative `point` on an interval is only one of its members.

## A ring on a cylinder

@CLOSEST_CODE@

For a point on the cylinder axis, the closest set is a closed ring
one unit away. A `degenerate_curve` record carries a parameter path
in `uv` and spatial samples in `points`. Check `closed` before treating
the path as a loop.

## Choose a representative

| Returned geometry | Read these fields |
|---|---|
| An isolated minimum on a curve | `t`, `point`, `distance` |
| An equidistant curve segment | `t_range`, `distance` |
| An isolated minimum on a surface | `u`, `v`, `point`, `distance` |
| A curve of surface minima | `uv`, `points`, `closed`, `distance` |

A whole surface patch can also be equidistant. Inspect `kind` before
assuming that a particular record contains one isolated point.

## Work limits

Pass a dictionary as `stats` to inspect `cells_processed` and
`budget_exhausted`. A shared `max_cells` limit can end the search while a
closer solution is still unexamined. In this case the returned list can
include local minima outside the final distance band.

See the [cone axis](../examples/closest_point/cone_axis_ring.py),
[two isolated minima](../examples/closest_point/elliptical_cone_two_minima.py)
and [sphere center](../examples/closest_point/sphere_center_degenerate.py)
examples for other shapes.
