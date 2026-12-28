"""Evaluate contact parameters on the original curves and bounded surfaces."""

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq, linear_sum_assignment

from .csx import VARIANTS, modify, neutral, phi, signature
from .fixtures import inputs, load, replay, REPLAY, encode, digest
from .geometry import cart, norm, Surface, to_hom
from .records import stats, table, write
from .runtime import WorkerError


def orig(c, s):
    A = BSpline(
        c["knot"],
        to_hom(np.array(c["control_points"]), np.array(c["weights"])),
        c["order"] - 1,
        extrapolate=False,
    )
    B = Surface(s)
    return A, B


def checks(c, s, r):
    A, B = orig(c, s)

    def evalp(z):
        t = np.array(z, float)
        if not len(t) or t.shape[1] != 3:
            return None
        uv = (t[:, 1:] - B.lo) / B.span
        pad = t[:, 0]
        lo, hi = c["knot"][0], c["knot"][-1]
        outside = ((uv < -1e-10) | (uv > 1 + 1e-10)).any(1) | ((pad < lo - 1e-10) | (pad > hi + 1e-10))
        a = cart(A(np.clip(pad, lo, hi)))
        b = B.at(np.clip(uv, 0, 1))
        return dict(n=len(t), outside=int(outside.sum()), worst=norm(a - b).max())

    return dict(points=evalp(r["points"]), ends=evalp([q for span in r["ranges"] for q in span]))


def overlap4(d):
    c, s = d["c"], d["s"]
    assert np.all(np.asarray(c["weights"]) == 1) and np.all(np.asarray(s["weights"]) == 1)
    assert c["order"] == s["order_v"] == 3
    a, b = orig(c, s)
    knots = np.unique(c["knot"])[1:-1]
    vs = np.unique(s["knot_v"])

    def v_of(t):
        result = brentq(lambda v: cart(a(t))[1] - b.at(np.array([[0.0, v]]))[0, 1], 0, 1, xtol=1.0e-14)
        return b.lo[1] + b.span[1] * result

    vknots = np.array([v_of(knots[0]), vs[1], v_of(knots[2])])
    pairs = []
    worse = 0.0
    for i in [0, 1]:
        t = np.linspace(*knots[i : i + 2], 3)
        v = np.linspace(*vknots[i : i + 2], 3)
        p0 = cart(a(t))
        p1 = b.at(np.column_stack([np.zeros(3), (v - b.lo[1]) / b.span[1]]))
        delta = p1 - p0
        cps = [delta[0], 2 * delta[1] - 0.5 * (delta[0] + delta[2]), delta[2]]
        val = norm(np.array(cps)).max()
        worse = max(worse, val)
        pairs.append(dict(t=knots[i : i + 2], v=vknots[i : i + 2], max_bernstein=val, delta=cps))
    return dict(bound=worse, pieces=pairs)


def intervals(c, s, result, tol):
    """Check continuous ranges on the original curve, including interior knots.

    Store a lower bound at a suspected violation. A large local projection
    distance alone is insufficient to disprove an overlap.
    """
    if not result["ranges"]:
        return []
    curve, surface = orig(c, s)
    records = []
    for interval in result["ranges"]:
        t = np.array([v[0] for v in interval])
        probes = np.unique(np.r_[np.linspace(t[0], t[1], 513), np.clip(curve.t, *sorted(t))])
        points = cart(curve(probes))
        dist, uv = surface.distance(points)
        worst = int(np.argmax(dist))
        upper = dist[worst]
        lower = surface.lower(points[worst], uv[worst], upper * 0.9999)[0] if upper > tol else 0
        ends = cart(curve(t))
        gaps, loc = surface.distance(ends)
        end_lower = [surface.lower(x, u, tol)[0] if gap > tol else 0.0 for x, u, gap in zip(ends, loc, gaps)]
        records.append(
            dict(
                t=t,
                peak_t=probes[worst],
                xyz=points[worst],
                upper=upper,
                lower=lower,
                end_distances=gaps,
                end_lower=end_lower,
            )
        )
    return records


def compare_parameters(records, controls):
    """Map equivalent inputs back to their original domains before matching hits."""
    bases = [orig(neutral(d["curve"]), neutral(d["surface"])) for d in records]
    results = {}
    for mode, capture in controls.items():
        rows = capture["answers"]
        reference = controls["same"]["answers"]
        factors = VARIANTS[mode]
        changes = []
        shifts = []
        paired = []
        dt = []
        for i, (new, prev, (curve, surface)) in enumerate(zip(rows, reference, bases, strict=True), 1):
            before = signature([prev])[0]
            after = signature([new])[0]
            if before != after:
                changes.append(dict(line=i, before=before, after=after))
                continue
            for field in ("points", "ranges"):
                if not new[field]:
                    continue
                old, current = map(np.asarray, (prev[field], new[field]))
                mapped = phi(current, np.array(factors[: current.shape[-1]]))
                xyz = cart(curve(mapped[..., 0]))
                cost = norm(xyz[:, None] - cart(curve(old[..., 0]))[None])
                if field == "ranges":
                    cost = cost.max(-1)
                u, v = linear_sum_assignment(cost)
                shifts.append((cost[u, v].max(), i))
                dt.append((np.max(abs(mapped[u, ..., 0] - old[v, ..., 0])), i))
                if mapped.shape[-1] == 3:
                    val = norm(xyz - surface.at(np.clip(mapped[..., 1:], 0, 1)))
                    paired.append((val.max(), i))
        results[mode] = dict(
            points=sum(len(x["points"]) for x in rows),
            ranges=sum(len(x["ranges"]) for x in rows),
            done=sum(x["done"] for x in rows),
            changes=changes,
            max_position_shift=max(shifts, default=None),
            max_t_shift=max(dt, default=None),
            max_paired_among_matched=max(paired, default=None),
        )
    return results


def validate_transform(records):
    """The weights are geometric progressions, hence a change of parameter only."""
    generator = np.random.default_rng(41119)
    t = np.linspace(0, 1, 65)
    uv = generator.random((65, 2))
    peak = 0.0
    a, b, c, _ = VARIANTS["weighted"]
    for d in records:
        C, S = map(np.asarray, (d["curve"], d["surface"]))
        if not (np.all(C[:, 3] == 1.0) and np.all(S[:, :, 3] == 1.0)):
            raise ValueError("Expected the unit-weight replay")
        p, q = modify(d, "weighted")
        A, B = orig(neutral(C), neutral(S))
        X, Y = orig(neutral(p), neutral(q))
        peak = max(
            peak,
            norm(cart(A(phi(t, a))) - cart(X(t))).max(),
            norm(B.at(phi(uv, np.array([b, c]))) - Y.at(uv)).max(),
        )
    if peak > 1e-10:
        raise ValueError(f"Weighted replay changed the geometry by {peak}")
    return peak


def audit_batch(engine, workload, pairs, trials):
    reference = trials[0]["answers"]
    if any(t["answers"] != reference for t in trials):
        raise ValueError(f"{engine} {workload}: contact records changed across rounds")
    details = []
    for i, ((curve, surface, tol), answer) in enumerate(zip(pairs, reference, strict=True), 1):
        info = checks(curve, surface, answer)
        info["intervals"] = intervals(curve, surface, answer, tol)
        info["query"] = i
        details.append(info)
    prepared = stats([v for t in trials for v in t["elapsed_ms"]["prepared"]])
    loaded = stats([v for t in trials for v in t["elapsed_ms"].get("from_arrays", [])])
    peak = max((u["upper"] for x in details for u in x["intervals"]), default=None)
    totals = dict(
        workload=workload,
        calls=len(reference),
        interface=engine,
        requested="native" if engine == "oc" else pairs[0][2],
        repeats=prepared["n"],
        prepared_ms=prepared["median"],
        p25=prepared["q1"],
        p75=prepared["q3"],
        from_arrays_ms=loaded.get("median"),
        points=sum(len(r["points"]) for r in reference),
        intervals=sum(len(r["ranges"]) for r in reference),
        finished=sum(r["done"] for r in reference),
        max_sampled_distance_on_intervals=peak,
    )
    return dict(summary=totals, prepared=prepared, loaded=loaded, answers=reference, checks=details)


def audit_engine(engine, records, rounds):
    samples = rounds[0]["replay"]
    batches = {}
    for mode, key in [("same", "bezier-replay"), ("weighted", "reparameterized-replay")]:
        if mode not in samples:
            continue
        pairs = [(*map(neutral, modify(row, mode)), row["atol"]) for row in records]
        batches[key] = audit_batch(engine, key, pairs, [r["replay"][mode] for r in rounds])
    result = dict(batches=batches, parameters=compare_parameters(records, samples))
    if engine.startswith("bez"):
        return result
    for name, group in inputs()["examples"].items():
        keys = [item["examples"][name] for item in rounds]
        pairs = [(d["c"], d["s"], d["tol"]) for d in group]
        trials = [dict(answers=z["answers"], elapsed_ms=dict(prepared=z["ms"])) for z in keys]
        batches[name] = audit_batch(engine, name, pairs, trials)
        batches[name]["max_input_delta"] = float(np.max([k["delta"] for k in keys]))
    result["contacts"] = {}
    for name, answer in rounds[0]["contacts"].items():
        example = inputs()["csx"][name]
        roots = example.get("roots", [])
        times = sorted(p[0] for p in answer["points"])
        root_error = (
            max((abs(x - y) for x, y in zip(roots, times)), default=None)
            if len(roots) == len(times)
            else None
        )
        result["contacts"][name] = dict(
            answers=answer,
            roots=roots,
            max_t_error=root_error,
            checks=checks(example["c"], example["s"], answer),
        )
    return result


def run_suite(run, engines, rounds, repeats):
    paths = list(engines)
    if "mm" in engines:
        paths += ["bez-cold", "bez-cache"]
    output = dict(
        source_sha256=digest(REPLAY.read_bytes()),
        examples_sha256=digest(encode(inputs()["examples"]) + b"\n"),
        factors=VARIANTS,
        original_edge_bound=overlap4(inputs()["csx"]["overlap4_0.001"]),
        engines={},
    )
    records = replay()
    output["max_transform_delta"] = validate_transform(records)
    failed = set()
    for r in range(rounds):
        for engine in paths[r % len(paths) :] + paths[: r % len(paths)]:
            if engine in failed:
                continue
            label = f"csx-{engine}-{r}"
            print(f"CSX {engine} round {r+1}/{rounds}", flush=True)
            try:
                run.launch(label, engine, "csx", r, repeats)
            except (OSError, WorkerError) as exc:
                run.record_failure(label, exc)
                failed.add(engine)
    rows = []
    for engine in paths:
        if engine in failed:
            continue
        trials = [load(run.out / "raw" / "csx" / f"{engine}.{r}.json.gz") for r in range(rounds)]
        result = audit_engine(engine, records, trials)
        output["engines"][engine] = result
        write(run.out / "checks" / f"csx-{engine}.json", result)
        for key, batch in result["batches"].items():
            s = batch["summary"]
            rows.append(s)
            print(
                f"{key:26s} {engine:10s} {s['prepared_ms']:10.3f} ms  {s['points']} points  {s['intervals']} ranges  "
                f"{s['finished']}/{s['calls']} complete"
            )
    table(run.out / "csx.csv", rows)
    return output
