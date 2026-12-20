from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import platform
import runpy
import statistics
import time
import warnings

import numpy as np
from scipy.interpolate import NdBSpline

from examples.ssx import ssx5_analytic_audit as analytic
from mmcore.numeric.intersection.ssx import nurbs_ssx
from mmcore.numeric.intersection.ssx._bez_ssx5 import bez_ssx
from mmcore.nurbs._nurbs_eval import NURBSSurfaceTuple

HERE = Path(__file__).resolve().parent
PICKLES = tuple(f"n{i}" for i in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11))
BEZIER = tuple(f"b{i}" for i in range(1, 16)) + ("x11",)
SECTIONS = tuple(f"n16{i}" for i in (11, 12, 21, 22, 31))
CAD = ("n14", *SECTIONS, "n17", "n18", "n18offset", "n18s3", "n19", "tor")
GRAPHS = tuple("g" + name for name in analytic.CASES if "circle" in name)
CASES = BEZIER + PICKLES + CAD + GRAPHS
SINGULAR = (
    "line",
    "line10",
    "line5",
    "side",
    "ring",
    "ruling",
    "near_ruling",
    "mixed",
    "one",
    "two",
    "eps0.04",
    "eps.005",
    "eps.001",
    "shift",
)


@lru_cache(maxsize=None)
def _test_data(module):
    return runpy.run_path(str(HERE.parents[1] / "tests" / (module + ".py")))


def _singular_pair(name):
    if name == "mixed":
        return _test_data("test_ssx5_mixed_components")["mixed_pair"]()
    if name in ("one", "two"):
        loops = [(0.3125, 0.1875, 0.125), (0.75, 0.8125, 0.09375)]
        build = _test_data("test_ssx5_tangent_regular_remainder")["_line_and_circles"]
        return build(loops[:1] if name == "one" else loops)
    if name == "ruling":
        cusp = np.array(
            [
                [[x, y, float(t)] for t in (0, 1)]
                for x, y in zip((3.0, -1.0, -1.0, 3.0), (-1.0, 1.0, -1.0, 1.0))
            ]
        )
        plane = np.array([[[0.0, y, z] for z in (-0.5, 1.5)] for y in (-1.5, 1.5)])
        return tuple(
            np.concatenate((z * w, np.full(z.shape[:2] + (1,), w)), axis=2)
            for z, w in ((plane, 0.5), (cusp.swapaxes(0, 1), 2.0))
        )
    data = _test_data("test_bez_ssx5_singular")
    if name.startswith("eps"):
        return data["_touch_plus_loop"](float(name[3:]))
    if name.startswith("line"):
        return data["_line_plus_touch"]({"line": 0.2, "line10": 0.49, "line5": 0.495}[name])
    return data[
        {
            "near_ruling": "_skew_ruled_touch_near_overlap",
            "side": "_offlattice_tangent_ring",
            "ring": "_closed_tangent_loop",
            "shift": "_touch_plus_loop_offlattice",
        }[name]
    ]()


def _patch(net):
    if net.shape[2] == 3:
        return analytic._nurbs(net)
    return NURBSSurfaceTuple(
        *net.shape[:2],
        np.repeat([2.0, 5.0], len(net)),
        np.repeat([7.0, 10.0], net.shape[1]),
        net[..., :3] / net[..., 3:],
        net[..., 3].copy(),
    )


def inputs(name, directory=HERE):
    if name in SINGULAR:
        return _singular_pair(name)
    if name in PICKLES:
        with (directory / f"nurbs_nurbs_intersection_{name[1:]}.pkl").open("rb") as stream:
            return pickle.load(stream)[0]
    if name in SECTIONS:
        from examples.ssx import _case16_data as sections

        return sections.surf0, getattr(sections, "surf" + name[3:])
    if name == "tor":
        data = _test_data("test_nssx5_toroidal_loop")
        return data["_toroid_1"](), data["_toroid_2"]()
    if name == "n14":
        return tuple(_patch(net) for net in inputs("b14"))
    if name == "n17":
        from examples.ssx.case_17 import s1, s2

        return s1, s2
    if name.startswith("n18"):
        data = runpy.run_path(str(HERE / "case_18.py"))
        other = {"n18": "s2", "n18offset": "s2_offset", "n18s3": "s3"}[name]
        return data["s1"], data[other]
    if name == "n19":
        from examples.ssx._case_19_data import surf1, surf2

        return surf1, surf2
    if name in GRAPHS:
        return analytic.graph_pair(analytic.case_components(name[1:]))
    if name.startswith("b") and int(name[1:]) <= 11:
        with warnings.catch_warnings():
            from examples.ssx.bez_ssx5_baseline import make_cases
        item = make_cases()[int(name[1:]) - 1]
        return item.S1, item.S2
    example = importlib.import_module("examples.ssx.bez_ssx5_case" + name[1:])
    return example.S1, example.S2


def _fingerprint(pair):
    digest = hashlib.sha256()
    for source in pair:
        for part in (source,) if isinstance(source, np.ndarray) else source:
            values = np.asarray(part, dtype="<f8")
            digest.update(str(values.shape).encode())
            digest.update(values.tobytes())
    return digest.hexdigest()


class _Source:
    def __init__(self, source):
        self.bezier = isinstance(source, np.ndarray)
        original = source
        if self.bezier:
            source = _patch(source)
        self.domain = np.asarray(source.interval())
        self.periodic = []
        for axis in (0, 1):
            cp = np.moveaxis(source.control_points, axis, 0)
            weights = np.moveaxis(source.weights, axis, 0)
            margin = 16.0 * np.finfo(float).eps * np.ptp(cp, axis=0)
            self.periodic.append(
                np.array_equal(weights[0], weights[-1]) and np.all(abs(cp[0] - cp[-1]) <= margin)
            )
        w = source.weights[..., None]
        h = (
            original
            if self.bezier and original.shape[-1] == 4
            else np.concatenate((source.control_points * w, w), axis=2)
        )
        self.evaluate = NdBSpline(
            (source.knot_u, source.knot_v),
            h,
            (source.order_u - 1, source.order_v - 1),
            extrapolate=False,
        )

    def __call__(self, uv):
        if self.bezier:
            uv = self.domain[:, 0] + np.ptp(self.domain, axis=1) * uv
        if not np.all((uv >= self.domain[:, 0]) & (uv <= self.domain[:, 1])):
            raise ValueError("Parameters outside source domain")
        raw = self.evaluate(uv)
        if not np.isfinite(raw).all() or not (raw[:, 3] > 0.0).all():
            raise ValueError("Invalid source evaluation")
        return raw[:, :3] / raw[:, 3:]


def audit(pair, result):
    a, b = map(_Source, pair)
    metrics = dict(
        vertices=0,
        chord_probes=0,
        max_vertex_error=0.0,
        max_chord_error=0.0,
        max_pair_gap=0.0,
        max_cloud_gap=0.0,
        seam_steps=0,
    )

    def measure(q, x, middle=False):
        if not len(q):
            return
        left, right = a(q[:, :2]), b(q[:, 2:])
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite output point")
        error = max(np.linalg.norm(side - x, axis=1).max() for side in (left, right))
        key = "max_chord_error" if middle else "max_vertex_error"
        metrics[key] = max(metrics[key], float(error))
        metrics["chord_probes" if middle else "vertices"] += len(q)
        metrics["max_pair_gap"] = max(
            metrics["max_pair_gap"], float(np.linalg.norm(left - right, axis=1).max())
        )

    for branch in result["branches"]:
        q, x = map(np.asarray, branch.curve)
        measure(q, x)
        seam = np.zeros(len(x) - 1, dtype=bool)
        if not a.bezier:
            domains = np.vstack((a.domain, b.domain))
            width = np.ptp(domains, axis=1)
            jumps = np.abs(np.diff(q, axis=0))
            wrapped = np.array(a.periodic + b.periodic) & (
                np.abs(jumps - width) <= 128.0 * np.finfo(float).eps * width
            )
            scale = max(1.0, float(np.max(abs(x))))
            seam = (
                wrapped.any(axis=1)
                & np.all(wrapped | (jumps <= 0.5 * width), axis=1)
                & (
                    np.linalg.norm(np.diff(x, axis=0), axis=1)
                    <= 128.0 * np.finfo(float).eps * scale
                )
            )
            metrics["seam_steps"] += int(seam.sum())
        for t in (0.25, 0.5, 0.75):
            measure(
                ((1.0 - t) * q[:-1] + t * q[1:])[~seam],
                ((1.0 - t) * x[:-1] + t * x[1:])[~seam],
                middle=True,
            )
    for record in result["points"] + result["singularities"]:
        measure(np.asarray([record.stuv]), np.asarray([record.xyz]))
        samples = getattr(record, "samples", None)
        if samples is not None and len(samples):
            q = np.asarray(samples)
            gap = np.linalg.norm(a(q[:, :2]) - b(q[:, 2:]), axis=1)
            metrics["max_cloud_gap"] = max(metrics["max_cloud_gap"], float(gap.max()))
        if getattr(record, "stuv_mate", None) is not None:
            measure(np.asarray([record.stuv_mate]), np.asarray([record.xyz]))
    return metrics


def run_case(name, pair, atol, repeats, warmup):
    a, b = pair
    if isinstance(a, np.ndarray):

        def solve():
            return bez_ssx(a, b, atol=atol, rational=a.shape[2] == 4)
    else:

        def solve():
            return nurbs_ssx(a, b, atol=atol)

    seconds = []
    for _ in range(warmup + repeats):
        start = time.perf_counter()
        result = solve()
        seconds.append(time.perf_counter() - start)
    branches = []
    for item in result["branches"]:
        x = np.asarray(item.curve[1])
        branches.append(
            dict(
                kind=item.kind,
                closed=bool(item.closed),
                samples=len(x),
                length=float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum()),
            )
        )
    checks = audit(pair, result)
    if name in GRAPHS:
        checks["analytic"] = analytic.audit_result(name[1:], result, atol)
    return dict(
        name=name,
        input_sha256=_fingerprint(pair),
        atol=atol,
        seconds=seconds[warmup:],
        median=statistics.median(seconds[warmup:]),
        warmup=seconds[:warmup],
        complete=bool(result["complete"]),
        status=result["status"],
        branches=branches,
        points=len(result["points"]),
        singularities=[g.kind for g in result["singularities"]],
        regions=len(result["overlap_regions"]),
        checks=checks,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES + SINGULAR))
    parser.add_argument("--include-singular", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="Fail on a partial result or failed accuracy check"
    )
    parser.add_argument("--atol", type=float, default=0.001)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--fixtures", type=Path, default=HERE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or not (args.atol > 0.0 and np.isfinite(args.atol)):
        parser.error("Expected positive repeats and tolerance and a nonnegative warmup")
    for key in args.cases:
        if key not in CASES + SINGULAR:
            parser.error(f"Unknown case {key}")
    report = dict(python=platform.python_version(), numpy=np.__version__, cases=[], skipped=[])
    for key in args.cases or (CASES + SINGULAR if args.include_singular else CASES):
        try:
            pair = inputs(key, args.fixtures)
        except FileNotFoundError:
            if args.cases:
                raise
            report["skipped"].append(key)
            print(f"{key} missing local fixture", flush=True)
            continue
        row = run_case(key, pair, args.atol, args.repeats, args.warmup)
        report["cases"].append(row)
        counts = row["status"]["work"]
        print(
            f"{key:18} {row['median'] * 1000:10.3f} ms  {counts['csx_calls']:5} CSX  "
            f"{len(row['branches']):3} branches  {row['points']:3} points  "
            f"{row['regions']:2} regions  {row['status']['reasons'] or 'complete'}",
            flush=True,
        )
        if args.output is not None:
            args.output.write_text(
                json.dumps(report, indent=2, default=analytic._json_ready) + "\n"
            )
    if args.check:
        failures = []
        for row in report["cases"]:
            checks = row["checks"]
            if (
                not row["complete"]
                or not checks.get("analytic", {}).get("passed", True)
                or any(not v <= args.atol for k, v in checks.items() if k.startswith("max_"))
            ):
                failures.append(row["name"])
        if failures:
            parser.error("Failed checks for " + ", ".join(failures))


if __name__ == "__main__":
    main()
