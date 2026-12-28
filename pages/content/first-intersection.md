# Your first intersection

Slice a cylinder with a tilted plane. You will get one closed ellipse,
the coordinates of its vertices in space and a matching path on each
surface. The example uses the [base installation](installation.html).

## Run the solve

@SECTION_CODE@

The result prints `transversal True`. The surfaces cross along one closed
branch. If you change the input, check `complete` before counting the
branches or interpreting an empty list.

## Read the coordinates

![The oblique section on a cylinder, the unwrapped cylinder path with a seam at each end, and the plane coordinates.](ssx-section.svg)

The green line shows the same curve three times. The diamond is at
`(1, 0, 0.5)` in space. On the cylinder it appears at both `(0, 0.75)`
and `(1, 0.75)`, the two edges of the parameter domain. On the plane it
appears once, at `(5/6, 0.5)`.

| Array | Meaning of row `i` |
|---|---|
| `xyz[i]` | The spatial position `(x, y, z)` |
| `stuv[i, :2]` | The position `(s, t)` on the cylinder |
| `stuv[i, 2:]` | The position `(u, v)` on the plane |

Keep both parameter samples at the seam. A closing row can repeat the
first row, so [check both parameter limits](surface-surface.html#read-a-branch).
Interpolating directly between
the two cylinder parameters would take the long way around the wall.
[Inspect the vertices](case-section.html) to follow the correspondence.

## Choose a tolerance

The value `1e-3` is a distance in the units of the input coordinates.
If those coordinates are in millimeters, the tolerance is one micrometer.
A parameter step of the same numerical size can correspond to very
different distances on different surfaces.

Changing the tolerance can change the topology reported near a tangency.
In the [opposed cones example](case-n14.html) you can compare two solves
on the same input without changing the camera.

## Choose a solver

@SOLVER_CODE@

@SOLVER_TABLE@

For `nurbs_ccx` and `nurbs_csx` read the third return value, `status`,
and check `status["complete"]`. For `nurbs_ssx` inspect
`result["complete"]` and `result["status"]["reasons"]`. For the direct
Bézier call, require `boundary_topology_complete` to be true and
`budget_exhausted` to be false.

The [surface intersection guide](surface-surface.html#read-a-branch)
shows how to reevaluate every vertex against both original surfaces.
