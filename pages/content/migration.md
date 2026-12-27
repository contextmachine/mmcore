# Moving from the old docs

The earlier GitHub Pages site described mmcore 0.1. In @VERSION@ the
maintained geometry APIs live under `mmcore.construction`, `mmcore.nurbs`,
`mmcore.numeric` and `mmcore.topo`. Use the recipes here when an older
example imports `mmcore.geom` or `mmcore.base`.

## Points, arrays and vectorization

Represent a point with three coordinates and a collection with an
`(n, 3)` NumPy array. To find the bounds of a point cloud use
`points.min(axis=0)` and `points.max(axis=0)`. For evaluating a curve
at many parameters, see [native batch evaluation](geometry.html#evaluate-many-parameters).
The [signed evaluator](bezier-implicit.html) accepts batches of query
points and returns a matching array of values.

## Planes, curves and regions

| Earlier topic | Current route |
|---|---|
| Plane and point projection | [Construct a frame and project a point](planar-geometry.html#plane-coordinates) |
| PolyLine, PolyCurve and rectangles | [Build ordered chains of NURBS segments](planar-geometry.html#intersect-two-regions) |
| Circle interactions | [Intersect rational circles](planar-geometry.html#intersect-two-circles) |
| Polygon clipping | [Boolean operations on planar regions](planar-geometry.html#intersect-two-regions) |
| Mesh fusion | [Combine indexed geometry and split the result](mesh.html#combine-and-split-meshes) |

For a polyline with a single knot vector, use `nurbs_curve(points, degree=1)`.
For an edge chain with distinct parameter domains, keep one curve per edge.
To create a closed region, supply the closing edge explicitly.

## Differential geometry

The old PDE decorators and `PlaneLinePointSurface` examples used a
different representation. For an existing spline, use
[`evaluate_nurbs_surface`](geometry.html#a-surface-from-a-grid) and
read `S`, `Su` and `Sv`. With `d_order=2` the evaluator also computes
`Suu`, `Suv` and `Svv`. These are derivatives of the spline in its own
parameter domain.

## Earlier integrations

The old `GroupFabric`, viewer and variable-offset examples do not have a
direct replacement in this guide. For current input and export formats,
see [construction](geometry.html), [optional packages](installation.html#optional-packages)
and [STEP output](mesh.html#write-a-step-surface). The
[2024 source archive](https://github.com/contextmachine/mmcore/tree/6cfcd252d93fb2126c332305e4229cba173c24a7/Writerside/topics)
is available when maintaining code pinned to the older API.

## Intersection return values

Start from the [solver table](first-intersection.html#choose-a-solver).
The two curve-based NURBS calls return status as a third value. Surface
intersection returns a dictionary with a completion flag and separate
collections of branches, points, singularities and overlap regions. Inspect
the paired polyline arrays in `branch.curve` when you need parameters on
both surfaces.
