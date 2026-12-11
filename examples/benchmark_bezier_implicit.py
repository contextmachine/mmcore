"""Benchmark fresh construction and repeated queries of certified fields.

Run from the checkout with ``python examples/benchmark_bezier_implicit.py``.
Times exclude allocation tracing and data generation. Memory is measured in
separate passes with tracemalloc (Python and traced NumPy allocations).
On macOS and Linux, a separate process also measures peak resident build memory,
including the interpreter, imports, and native library allocations.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tracemalloc
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy


_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO), str(_REPO / "tests")]

from bezier_implicit_fixtures import (  # noqa: E402
    PERTURBED_SPHERE_SEED,
    TOLERANCES,
    WARPED_BICUBIC_SEEDS,
    buse_chen,
    cylinder,
    paraboloid,
    perturbed_sphere,
    plane,
    ruled,
    sphere,
    surface_frame,
    warped_bicubic,
)
from mmcore.implicit.bezier import ImplicitizationError, build_implicit  # noqa: E402


def _zero_weight():
    net = plane()
    net[0, 0, 3] = 0.0
    return net


def _folded():
    # Same spatial point at v and 1-v with opposite parametric orientation.
    net = np.ones((2, 3, 4))
    net[..., 0] = np.arange(2)[:, None]
    net[..., 1] = [1.0, -1.0, 1.0]
    net[..., 2] = 0.0
    return net


_CASES = {
    fixture.__name__: (fixture, TOLERANCES[fixture.__name__], False)
    for fixture in (plane, ruled, paraboloid, cylinder, sphere, perturbed_sphere, buse_chen)
}
_CASES.update({
    f"warped_bicubic_{seed}": (partial(warped_bicubic, seed=seed), TOLERANCES["warped_bicubic"], False)
    for seed in WARPED_BICUBIC_SEEDS
})
_CASES.update({"zero_weight": (_zero_weight, 1e-5, True), "folded": (_folded, 1e-5, True)})


def _cpu():
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return platform.processor() or platform.machine()


def _environment():
    variables = ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    scipy_blas = scipy.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return {
        "platform": platform.platform(),
        "cpu": _cpu(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numpy_blas": f"{blas['name']} {blas['version']}".strip(),
        "scipy_blas": f"{scipy_blas['name']} {scipy_blas['version']}".strip(),
        "thread_environment": {key: os.environ[key] for key in variables if key in os.environ},
    }


def _peak_bytes(operation):
    tracemalloc.start()
    try:
        baseline = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        operation()
        return tracemalloc.get_traced_memory()[1] - baseline
    finally:
        tracemalloc.stop()


def _build(net, tolerance):
    try:
        return build_implicit(net, tolerance), None
    except (ImplicitizationError, TypeError, ValueError) as error:
        return None, {"type": type(error).__name__, "reason": str(error)}


def _build_rss_worker(name):
    import resource

    factory, tolerance, _ = _CASES[name]
    net = factory()
    multiplier = 1 if sys.platform == "darwin" else 1024
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier
    model, _ = _build(net, tolerance)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier
    return {"process_peak_before_build_bytes": before, "process_peak_after_build_bytes": peak, "built_model": model is not None}


def _measure_build_rss(name):
    output = subprocess.check_output([sys.executable, __file__, "--build-rss-worker", name], text=True)
    return json.loads(output)


def _query_points(net, tolerance, count):
    rng = np.random.default_rng(4137)
    points, du, dv = surface_frame(net, rng.uniform(0.0, 1.0, size=(count, 2)))
    normals = np.cross(du, dv)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return points + rng.uniform(-4 * tolerance, 4 * tolerance, size=(count, 1)) * normals


def _time_queries(operation, count, repeats):
    operation()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        elapsed.append(perf_counter() - start)
    seconds = median(elapsed)
    return {"seconds": seconds, "points_per_second": count / seconds}


def _measure_case(name, args):
    factory, tolerance, expect_failure = _CASES[name]
    net = factory()
    build = partial(_build, net, tolerance)

    model = None
    build_times = []
    for _ in range(args.build_repeats):
        del model
        start = perf_counter()
        model, error = build()
        build_times.append(perf_counter() - start)
    details = {
        "fixture": name,
        "status": "failure" if error else "success",
        "expected_status": "failure" if expect_failure else "success",
        "abs_tol": tolerance,
        "build_seconds_median": median(build_times),
        "build_peak_traced_bytes": _peak_bytes(build),
    }
    if sys.platform in {"darwin", "linux"}:
        details["build_isolated_rss"] = _measure_build_rss(name)
    if name == "perturbed_sphere":
        details.update(seed=PERTURBED_SPHERE_SEED, homogeneous_control_net=net.tolist())
    if error:
        return dict(details, diagnostic=error)

    points = _query_points(net, tolerance, max(args.scalar_queries, args.batch_size))
    scalar_points = points[:args.scalar_queries]
    batch = points[:args.batch_size]

    def evaluate_scalar():
        for point in scalar_points:
            model.evaluate(point)

    queries = {"scalar_evaluate": _time_queries(evaluate_scalar, len(scalar_points), args.query_repeats)}
    queries["scalar_evaluate"]["peak_traced_bytes"] = _peak_bytes(evaluate_scalar)
    for method in (model.evaluate, model.gradient, model.validity_mask):
        query = partial(method, batch)
        timing = _time_queries(query, len(batch), args.query_repeats)
        timing["peak_traced_bytes"] = _peak_bytes(query)
        queries[f"batch_{method.__name__}"] = timing
    return dict(
        details,
        method=model.report.method,
        degree=model.report.degree,
        coefficients=model.report.coefficient_count,
        regions=model.report.region_count,
        error_bound=model.report.error_bound,
        normal_segment_radius=model.report.normal_segment_radius,
        box_slope_lower_bound=model.report.box_slope_lower_bound,
        cached_bytes=model.cached_nbytes,
        queries=queries,
    )


def _positive_int(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="append", choices=_CASES, help="repeat to select several fixtures (default: all)")
    parser.add_argument("--build-repeats", type=_positive_int, default=3)
    parser.add_argument("--scalar-queries", type=_positive_int, default=2048)
    parser.add_argument("--batch-size", type=_positive_int, default=4096)
    parser.add_argument("--query-repeats", type=_positive_int, default=5)
    parser.add_argument("--build-rss-worker", choices=_CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    worker = args.build_rss_worker
    if worker:
        print(json.dumps(_build_rss_worker(worker)))
        return 0
    del args.build_rss_worker
    results = [_measure_case(name, args) for name in (args.fixture or _CASES)]
    print(json.dumps({"environment": _environment(), "settings": vars(args), "results": results}, indent=2))
    return int(any(result["status"] != result["expected_status"] for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
