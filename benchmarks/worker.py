"""Subprocess entry point. Imports only the selected binding and its workload."""

import gc
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from . import engines
from .fixtures import catalog, digest, surface_case
from .records import write
from .runtime import family


def versions(engine):
    from importlib import import_module

    name = family(engine)
    details = dict(python=platform.python_version(), numpy=np.__version__)
    if name in ("mm", "oc", "sm"):
        engines.init(name)
    if name == "mm":
        from mmcore.nurbs import _core

        module = _core
    elif name == "sm":
        module = engines.sm
        for function in ("ssx", "csx", "curve_roundtrip", "surface_eval"):
            if not hasattr(module, function):
                raise ImportError(f"{module.__name__} has no {function}")
    elif name == "oc":
        module = import_module("OCC")
        details["version"] = module.VERSION
    else:
        module = import_module(name)
    package = {"mm": "mmcore", "sm": "smlib-pyext", "oc": "pythonocc-core"}.get(name, name)
    try:
        if module.__name__ != "_mmcore_bench_smlib":
            details["distribution_version"] = metadata.version(package)
    except metadata.PackageNotFoundError:
        pass
    if name == "mm":
        details["scipy"] = metadata.version("scipy")
    if name in ("mm", "sm"):
        details["extension"] = Path(module.__file__).name
        details["extension_sha256"] = digest(Path(module.__file__).read_bytes())
    return details


def measure_ssx(out, engine, key, round_index, repeats):
    record = surface_case(key)
    tol = record["tol"]
    engines.init(engine)
    values = [engines.arrays(s) for s in record["surfaces"]]
    pair = engines.prepare(engine, values)
    errors = engines.validate(engine, pair, record)
    gc.collect()
    start = time.perf_counter_ns()
    result = engines.call(engine, pair, tol)
    warm = (time.perf_counter_ns() - start) * 1e-6
    initial = engines.summary(engine, result)
    times = []
    setup = []
    shapes = []
    for _ in range(repeats):
        result = None
        start = time.perf_counter_ns()
        fresh = engines.prepare(engine, values)
        ready = time.perf_counter_ns()
        result = engines.call(engine, fresh, tol)
        end = time.perf_counter_ns()
        setup.append((ready - start) * 1e-6)
        times.append((end - ready) * 1e-6)
        shapes.append(engines.summary(engine, result))
        pair = fresh
    row = dict(
        case=key,
        engine=engine,
        tol=tol,
        sha256=catalog()[key]["sha256"],
        input_errors=errors,
        warm_ms=warm,
        **initial,
        repeat_shapes=shapes,
        times_ms=times,
        setup_ms=setup,
    )
    folder = out / "raw" / "ssx"
    write(folder / f"{key}.{engine}.{round_index}.json", row)
    if any(v != initial for v in shapes):
        raise ValueError(f"{key} {engine}: result shapes changed between repeats")
    if round_index == 0:
        item = engines.materialize(engine, result, pair, tol)
        write(folder / f"{key}.{engine}.json.gz", item)


def main():
    if not __debug__:
        raise RuntimeError("Run benchmarks without disabling assertions")
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, ValueError, OSError):
        pass
    folder, engine, task, *args = sys.argv[1:]
    out = Path(folder)
    if task == "versions":
        write(out / "versions" / f"{engine}.json", versions(engine))
    elif task == "ssx":
        key, index, n = args
        measure_ssx(out, engine, key, int(index), int(n))
    elif task == "csx":
        from .csx import measure

        measure(out, engine, *map(int, args))
    elif task == "eval":
        from .evaluation import measure

        measure(out, engine, *map(int, args))
    elif task == "rhino":
        from .rhino import roundtrip

        roundtrip(out)
    elif task == "native":
        from .native import evaluate

        evaluate(out, engine, *args)
    else:
        raise ValueError(task)


if __name__ == "__main__":
    main()
