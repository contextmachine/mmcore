import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from mmcore.numeric._bezier_common import eval_curve, eval_surface
from mmcore.numeric.intersection.csx import bez_csx
from mmcore.numeric.intersection.csx._hybrid import CSXContext
from mmcore.numeric.intersection.ssx._bez_ssx5 import bez_ssx


def load_queries(homogeneous=False):
    batches = {}
    path = Path(__file__).with_name("bez_csx_replay.jsonl")
    for line in path.read_text().splitlines():
        row = json.loads(line)
        c, s = np.array(row["curve"]), np.array(row["surface"])
        options = {k: row[k] for k in ("atol", "rational", "max_cells", "max_results")}
        if not homogeneous and not options["rational"]:
            c, s = c[:, :3].copy(), s[..., :3].copy()
        batches.setdefault(row["case"], []).append((c, s, options, row))
    return batches


def check_result(result, c, s, options, expected):
    assert not result["budget_exhausted"] and result["boundary_topology_complete"]
    assert not result["parameter_fibers"] and result.get("truncation_cause") is None
    assert 0 <= result["cells_processed"] <= options["max_cells"]
    spans = result["overlaps"]
    contacts = [p for span in spans for p in span.get("boundary_contacts", ())]
    largest = 0.0
    for point in result["isolated"] + contacts:
        a = eval_curve(c, point["t"], rational=options["rational"])
        b = eval_surface(s, point["u"], point["v"], rational=options["rational"])
        for delta in (a - b, a - point["point"], b - point["point"]):
            assert np.linalg.norm(delta) <= options["atol"]
    for span in spans:
        for t, u, v in zip(span["t_range"], span["u_range"], span["v_range"]):
            a = eval_curve(c, t, rational=options["rational"])
            b = eval_surface(s, u, v, rational=options["rational"])
            assert np.linalg.norm(a - b) <= options["atol"]

    def triples(points):
        return sorted([p[k] for k in "tuv"] for p in points)

    paired = sorted([x for k in "tuv" for x in span[k + "_range"]] for span in spans)
    for key, actual in (("points", triples(result["isolated"])), ("spans", paired), ("contacts", triples(contacts))):
        assert len(actual) == len(expected[key]), (expected["case"], key, actual, expected[key])
        if actual:
            error = float(np.max(np.abs(np.array(actual) - expected[key])))
            assert error <= 1e-7, (expected["case"], key, error)
            largest = max(largest, error)
    return largest


def run_batch(queries, context):
    samples = []
    error = 0.0
    for c, s, options, expected in queries:
        start = perf_counter_ns()
        result = bez_csx(c, s, _context=context, **options)
        samples.append((perf_counter_ns() - start) * 1e-6)
        error = max(error, check_result(result, c, s, options, expected))
    return samples, error


def replay(repeats):
    modes = {"cached": CSXContext, "cold": lambda: None, "no_field": lambda: CSXContext("none")}
    times = {key: {} for key in modes}
    samples = {key: [] for key in modes}
    routes = Counter()
    error = 0.0
    batches = load_queries()
    for make in modes.values():
        run_batch(batches["case5"][:1], make())
    for name, queries in batches.items():
        order = list(modes)
        for rep in range(repeats):
            for mode in order:
                context = modes[mode]()
                elapsed, delta = run_batch(queries, context)
                samples[mode].extend(elapsed)
                times[mode].setdefault(name, []).append(sum(elapsed))
                error = max(error, delta)
                if mode == "cached" and rep == 0:
                    routes.update(context.counters)
            order = order[1:] + order[:1]
    return dict(
        median_sum_ms={key: sum(map(median, totals.values())) for key, totals in times.items()},
        p50_p95_p99_max_ms={key: np.percentile(values, [50, 95, 99, 100]).tolist() for key, values in samples.items()},
        largest_parameter_change=error,
        cached_work=routes,
        runs_ms=times,
    )


def surface_pairs(repeats):
    from examples.ssx.bez_ssx5_baseline import make_cases

    expected = {
        "case5": ([False, False], 0),
        "case6": ([False, True], 0),
        "case7": ([True], 0),
        "case8": ([False], 0),
        "case9": ([False, False], 0),
        "case10": ([False, False], 0),
        "case11": ([True], 0),
    }
    times = {}
    for case in make_cases():
        if case.name not in expected:
            continue
        times[case.name] = []
        for _ in range(repeats):
            start = perf_counter_ns()
            result = bez_ssx(case.S1, case.S2, atol=0.001, rational=False)
            times[case.name].append((perf_counter_ns() - start) * 1e-6)
            assert result["complete"] and not result["status"]["reasons"]
            assert not result["singularities"] and not result["overlap_regions"]
            assert all(b.kind == "transversal" for b in result["branches"])
            assert (sorted(b.closed for b in result["branches"]), len(result["points"])) == expected[case.name]
            if case.name == "case10":
                terminal = min(result["branches"], key=lambda br: br.curve[0][:, 0].min())
                q, xyz = terminal.curve
                assert 0. in (q[0, 0], q[-1, 0])
                endpoint = int(np.argmax(q[:, 3]))
                assert endpoint in (0, len(q)-1) and q[endpoint, 3] == 1.
                np.testing.assert_allclose(xyz[endpoint], [39.66180486, -64.58301224, 2.55052199],
                                           atol=1e-6, rtol=0.)
            stations = [(p.stuv, p.xyz) for p in result["points"]]
            for branch in result["branches"]:
                stations.extend(zip(*branch.curve))
            for params, xyz in stations:
                a = eval_surface(case.S1, *params[:2], rational=False)
                b = eval_surface(case.S2, *params[2:], rational=False)
                assert max(np.linalg.norm(d) for d in (a - b, a - xyz, b - xyz)) <= 0.001
    assert times.keys() == expected.keys()
    return dict(median_sum_ms=sum(map(median, times.values())), runs_ms=times)


def peer_timings():
    import _smlib_bridge as bridge

    def spline(a):
        return {"control_points": a[..., :3] / a[..., 3:], "weights": None if (a[..., 3] == 1.0).all() else a[..., 3].copy()}

    def knots(n):
        return np.repeat([0.0, 1.0], n)

    def smlib(c, s, tol):
        curve = dict(spline(c), knots=knots(len(c)), degree=len(c) - 1)
        surface = dict(spline(s), knots_u=knots(len(s)), knots_v=knots(len(s[0])), degree_u=len(s) - 1, degree_v=len(s[0]) - 1)
        answer = bridge.csx(curve, surface, tol)
        return dict(
            ok=answer["status"] == 1000,
            status=answer["status"],
            raw=answer,
            points=[a["start"] for a in answer["solutions"] if a["type"] == "point"],
            ranges=[[a["start"][0], a["end"][0]] for a in answer["solutions"] if a["type"] == "range"],
        )

    def mmcore(c, s, tol):
        answer = bez_csx(c, s, atol=tol, _context=context)
        return dict(
            points=[[r[k] for k in "tuv"] for r in answer["isolated"]],
            ranges=[r["t_range"] for r in answer["overlaps"]],
            ok=not answer["budget_exhausted"] and answer["boundary_topology_complete"],
        )

    queries = [(c, s, opt["atol"]) for batch in load_queries(homogeneous=True).values() for c, s, opt, _ in batch]
    timings = {}
    for fn in (smlib, mmcore):
        samples = []
        for _ in range(4):
            context = CSXContext()
            start = perf_counter_ns()
            answers = [fn(*q) for q in queries]
            samples.append((perf_counter_ns() - start) * 1e-6)
            assert all(a["ok"] for a in answers)
        timings[fn.__name__] = dict(
            median_ms=median(samples[1:]),
            runs_ms=samples,
            points=sum(len(r["points"]) for r in answers),
            ranges=sum(len(r["ranges"]) for r in answers),
        )
    return timings


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--ssx", action="store_true")
    parser.add_argument("--smlib", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = {"csx": replay(args.repeats)}
    if args.ssx:
        report["ssx"] = surface_pairs(3)
    if args.smlib:
        report["peers"] = peer_timings()
    print(json.dumps(report, indent=2))
