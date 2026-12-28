# Geometry benchmarks

Run the suite from the root of a [built checkout](../docs/ARCHITECTURE.md). It exercises the public intersection APIs, inspects the returned geometry independently, and times surface evaluation separately. The default engine is mmcore. Benchmark outputs stay under `build/benchmarks/` unless you specify a new or empty `--out` directory.

## Start here

Use the project interpreter with Python 3.11 or newer, NumPy and SciPy with `NdBSpline`. Checking the archived study and exporting its inputs need only the standard library.

```sh
.venv/bin/python -m benchmarks check
.venv/bin/python -m benchmarks list
.venv/bin/python -m benchmarks ssx n1611 n19 gnearby_circles --out build/section-run
.venv/bin/python -m benchmarks compare build/section-run
```

`n1611` is `surf0` against `surf11` from [case 16](../examples/ssx/case16.py). `n19` crosses a seam. The shallow graph `gnearby_circles` has two known rings. Running `ssx` with no names also includes the folded sheet `n3`.

To compare two revisions, keep each output directory and use `.venv/bin/python -m benchmarks compare build/after --against build/before`. Rebuild the native extensions after a revision change. Each run records the checkout version, Git revision when available, Python and distribution metadata, native extension fingerprints and the selected inputs. An editable installation can report a distribution version different from the source.

| Command after `python -m benchmarks` | Workload |
| --- | --- |
| `ssx --matrix` | All 66 main configurations and the controls for the selected solvers |
| `csx` | Seven NURBS example groups, contact tests, two timed 304-query batches and equivalent parameterizations |
| `eval` | Four surfaces, 1,024 scattered UV pairs and a 32 × 32 grid on each |
| `full` | All three workloads and the applicable post-processing, seam, fitting and exchange checks |
| `export --out build/inputs` | Standalone JSON inputs, expected endpoints, analytic controls, replay and run plan |

Use `--repeats 1 --rounds 1` to exercise a workload quickly. For a single untimed geometry check, use `.venv/bin/python -m benchmarks ssx n18offset_4 --once`. A matrix run still includes the two tight case 18 controls. Those can take minutes even on one call.

## Optional engines

Use `--engines mm,sm,oc` for all intersection interfaces or `--engines all` for every applicable engine. Unavailable requested engines cause a setup error. No command installs software.

| Name | Interface | Interpreter or library setting |
| --- | --- | --- |
| `mm` | `nurbs_ssx`, `nurbs_csx`, `bez_csx` and both surface evaluation paths | Current built checkout |
| `sm` | SMLib with numeric control nets and full intersection results | `SMLIB_PYEXT_LIB` or a compatible installed `_smlib_bridge` |
| `oc` | pythonocc-core with `GeomInt_IntSS`, `GeomAPI_IntCS` and `Value` | `MMCORE_OCC_PYTHON` |
| `geomdl`, `splipy`, `rhino3dm` | Surface evaluation | `MMCORE_PEER_PYTHON` |
| `scipy` | Homogeneous `NdBSpline` evaluation | Project interpreter |

The alternate Python settings default to the project interpreter. Point them to the executables inside the environments. A symlink to a virtual environment’s Python is kept intact. The optional libraries can use separate Python versions. The [reference environment](baseline/0.64.0/environment.json) records the package versions in the initial study.

### Building the SMLib adapter

The optional [C++ adapter](smlib/bridge.cpp) builds only the two required libraries from an existing [USD BRep checkout](https://github.com/NVIDIA-Omniverse/usd-brep/tree/c9c5979f04cea8c38213004d4f04df0dcfb40d05). It needs a C++17 compiler, CMake 3.20+, CPython development headers and pybind11. The following commands assume pybind11 is visible to the project interpreter. If it is installed separately, supply its CMake package directory instead.

```sh
export USD_BREP_ROOT=/absolute/path/to/usd-brep
cmake -S benchmarks/smlib -B build/bench-smlib -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PWD/.venv/bin/python" -Dpybind11_DIR="$(.venv/bin/python -m pybind11 --cmakedir)"
cmake --build build/bench-smlib --parallel 3
export SMLIB_PYEXT_LIB="$PWD/build/bench-smlib/lib"
.venv/bin/python -m benchmarks ssx n19 n1611 --engines mm,sm
```

The archived timings used a local pybind11 bridge. The included adapter reproduced its saved geometry on the same SMLib revision. For new performance comparisons, use the same binding on both revisions.

To exercise all supported paths with the external Python environments and adapter configured, run `.venv/bin/python -m benchmarks full --engines all --native-smlib`. The optional `--native-smlib` check compiles [a separate C++ executable](direct_smlib.cpp) against the headers and libraries selected above and checks selected results without Python bindings. The build was tested on macOS arm64.

## What to inspect

- Each workload writes a CSV and raw per-round records. `measurements.json` includes the geometric checks, timings, input information and completion flags. `environment.json` records the execution environment. Existing output directories containing files are never reused. The archived replay summary leaves interval-distance cells blank. New runs measure those distances and include them in the CSV.
- `compare` defaults to the [0.64.0 baseline](baseline/0.64.0). The multiplier is current median divided by reference median. It flags incompatible inputs, changed record counts and status changes. Equal counts alone do not prove equal geometry.
- A solver can return a partial result or a failure status without crashing. The suite records that outcome. Missing geometry has no distance score. A worker crash, timeout or failed audit makes the run exit unsuccessfully. Inspect `logs/` and `failures.json`. The default timeout is 240 seconds per subprocess, including warm-up and all its repetitions. Override it with `--timeout`. On macOS and Linux a worker exceeding 4 GiB RSS is stopped when detected.
- Surface intersection uses 0.001 model units unless the fixture specifies a different value. `sm` passes the fit tolerance explicitly. `smdef` records the separate size-based SMLib default. `oc` requests the 3D curve and both parameter curves. `ocapi` is the alternate `GeomAPI_IntSS` control. API settings have different semantics.
- `max_distance` reports the largest observed distance to either bounded operand, using constrained nearest-point searches. `paired_peak` uses the coordinates supplied by each solver. `max_vertex_residual` covers mmcore vertices only. The audit samples inside chords and reconstructs native splines from their own poles, weights and knots. Selected peaks receive denser sampling, a native recheck and numerical control-hull bounds. Finite probes cannot guarantee the entire curve stays in tolerance.
- For CSX, inspect individual points and both ends of each interval. The replay target is 0.0005 where supported. `GeomAPI_IntCS` has no tolerance argument. `bez-cold` has no explicitly shared context. `bez-cache` shares one per batch. The weighted replay changes only the parameterization. Controls map hits back to the original domains before matching them in 3D.
- `full` keeps the case 19 least-squares fit separate from the native result. It matches the observed cubic pole budget, compares both paired and nearest distances, and applies the same recipe to eligible open branches. It also checks a file round trip when both `mm` and `rhino3dm` are enabled.

## Reproducing the reference protocol

[The plan](data/plan.json) selects the cases and peak checks. The [frozen inputs](data/inputs.json.gz) store each shared control net and its 65 validation positions once. They come from the [general surface benchmark](../examples/ssx/benchmark_general_ssx.py), [recorded surfaces](../pages/models), [CSX examples](../examples/csx) and [contact fixtures](../tests/csx_hybrid_fixtures.py). The [304 original queries](../examples/csx/bez_csx_replay.jsonl) remain in their original location. `check` verifies the expanded records against the input hashes in [the archived measurements](baseline/0.64.0/measurements.json.gz).

Timing workers run serially with one warm-up each. The matrix times seven calls on each main input and two additional rounds on 33 selected examples. Thirteen Open CASCADE controls have one timed round. The remaining controls are untimed. CSX uses three rounds of seven batches. Evaluation uses three rounds of thirteen normalized measurements with an independent 55-digit de Boor reference. `call_ms` and `prepared_ms` exclude preparation outside the called binding. `from_arrays_ms` adds conversion. External geometric audits are excluded.

Run the harness tests with `.venv/bin/python -m pytest -q tests/test_comparison_benchmarks.py`. They use no peer bindings and impose no speed thresholds.

The baseline was measured on 28 December 2026. Its 465 SSX rows include diagnostics and repeated inputs. The examples stress particular cases and are not an application-wide performance score.
