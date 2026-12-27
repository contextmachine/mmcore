# Installation

Install mmcore in the Python environment that will run your application.
The core geometry examples work without a graphics window or a CAD host.

## Install from PyPI

```sh
python -m pip install mmcore
```

[Slice a cylinder](first-intersection.html) and inspect the
returned branch on both surfaces.

mmcore supports Python `>=3.9,<4.0`. To reproduce this edition of the docs,
pin the package version.

```sh
python -m pip install mmcore==@VERSION@
```

If a compatible [wheel](https://pypi.org/project/mmcore/@VERSION@/#files)
is available, pip uses it. Otherwise pip builds from the source distribution
and needs C and C++17 compilers. The @VERSION@ release includes wheels
for CPython 3.9–3.13 on Linux x86-64 and macOS ARM64, and 3.9–3.12 on
Windows x86-64. Platform and OS versions also matter. Python 3.14 builds
from source.

## Verify the interpreter

```python
import sys
import mmcore
from mmcore.nurbs import _core

print(sys.executable)
print(mmcore.__version__)
print(mmcore.__file__)
print(_core.__file__)
```

Check the interpreter path as well as the package version. In an editable
installation, the distribution metadata and the compiled extension can
have different ages. Run this check in the same terminal, notebook or
IDE console as your geometry code.

## Optional packages

| Task | Install in the active environment |
|---|---|
| Print the standalone CSX overlap examples | `python -m pip install rich` |
| Open interactive renderer examples | `python -m pip install "mmcore[renderer]"` |
| Work with Rhino data using rhino3dm | `python -m pip install "mmcore[rhino]"` |
| Use the PyTorch integration | `python -m pip install "mmcore[torch]"` |

A working graphical session is required for the native viewer. The
[interactive examples](bestiary.html) on this site run in the browser.

## Docker

The `tiny` image tracks the development branch and includes Linux builds
for AMD64 and ARM64.

```sh
docker run --rm -it ghcr.io/contextmachine/mmcore:tiny
```

The container starts a shell. Run `python` inside it to try a code example.

## Build from a checkout

@CHECKOUT@

The [development guide](architecture.html) covers compiled modules,
optional dependencies and test commands. If you have updated an existing
checkout, rebuild its extensions and restart any process that imported
the old binaries.
