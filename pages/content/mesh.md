# Meshes and STEP

Use indexed triangles for a mesh. Use the original NURBS surfaces for
STEP export when you want to retain the surface parameterization.

## Mesh arrays

The `Mesh` type describes a dictionary with `position` and `faces`.
Each row of `position` is a point in space. Each row of `faces` contains
three zero-based integer indices.

## Combine and split meshes

`fuse_meshes` concatenates the vertex arrays and shifts the indices
of later meshes. Equal coordinates remain separate vertices. Save the
returned `FuseInfo` to recover each part.

```python
import numpy as np
from mmcore.topo.mesh import Mesh
from mmcore.topo.mesh.fuse import fuse_meshes, split_mesh

points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
faces = np.array([[0, 1, 2]])
a = Mesh(position=points, faces=faces)
b = Mesh(position=points + [0., 0., 1.], faces=faces)
combined, info = fuse_meshes([a, b])
np.testing.assert_array_equal(combined["faces"], [[0, 1, 2], [3, 4, 5]])

arrays = (combined["position"], combined["faces"])
parts = split_mesh(arrays, info)
np.testing.assert_array_equal(parts[1]["position"], b["position"])
np.testing.assert_array_equal(parts[1]["faces"], b["faces"])
```

In @VERSION@, `split_mesh` unpacks its first argument as two arrays.
Pass the pair shown here. Passing the dictionary directly would unpack
its string keys. Fusing alone does not weld edges, compute a Boolean
union or remove duplicate faces.

## Write a STEP surface

`to_step` accepts a sequence of NURBS surface tuples or native surfaces.
The example writes one cylindrical wall into a temporary directory
and checks that the file has a STEP header.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from mmcore.construction import cylinder_surface
from mmcore.compat.step import to_step

wall = cylinder_surface(radius=2.0, height=5.0)
with TemporaryDirectory() as folder:
    path = Path(folder) / "wall.step"
    to_step(path, [wall])
    assert path.read_text().startswith("ISO-10303-21")
```

Supply a persistent path to keep the export. A single wall is an open
surface. A closed solid also needs end faces and topology.

For finer control, see [StepWriter](../examples/step/write.py).
The [face splitting example](../examples/topo/simple_topo_example.py)
builds a boundary representation and validates it after inserting
isocurves.
