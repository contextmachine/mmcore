"""Surface/surface timing protocol and geometric audit of the actual outputs."""

import random
from functools import lru_cache

import numpy as np

from . import geometry, native, residuals, topology
from .bicubic import isolate_loop
from .fixtures import catalog, load, plan, surface_case
from .records import stats, table, write
from .runtime import WorkerError

DEFAULT_CASES = ("n3", "n1611", "n19", "gnearby_circles")


def schedule(keys, engines, *, matrix, rounds, repeats):
    """Yield serial worker calls. Zero repeats means an untimed control."""
    config = plan()
    for r in range(rounds if rounds is not None else (3 if matrix else 1)):
        order = list(keys)
        if matrix and r > 0 and rounds is None:
            order = [k for k in config["timingB"] if k in keys]
            if r == 2:
                order.reverse()
        rng = random.Random((658, 227, 564)[r] if r < 3 else 658 + r)
        for k in order:
            choices = list(engines)
            if matrix:
                if k.endswith("_oc7"):
                    choices = ["oc", "ocapi"] if "oc" in engines else []
                elif "source" not in catalog()[k] and "sm" in engines:
                    choices.append("smdef")
            rng.shuffle(choices)
            for e in choices:
                count = repeats
                if matrix and (
                    e in ("smdef", "ocapi")
                    or ("source" in catalog()[k] and not (k in config["timingCtrl"] and e == "oc"))
                ):
                    if r:
                        continue
                    count = 0
                yield k, e, r, count


def read_raw(out, key, engine):
    return load(out / "raw" / "ssx" / f"{key}.{engine}.json.gz")


def timing(out, key, engine, rounds):
    trials = [load(out / "raw" / "ssx" / f"{key}.{engine}.{i}.json") for i in rounds]
    raw = read_raw(out, key, engine)
    for trial in trials:
        if trial["sha256"] != catalog()[key]["sha256"]:
            raise ValueError("SSX input changed between trials")
        for field in ("ok", "branches", "regions", "points", "singularities", "status", "reasons"):
            if field in trial and trial[field] != raw[field]:
                raise ValueError(f"{field} changed between rounds")
    calls = [x for q in trials for x in q["times_ms"]]
    loaded = [x + t for q in trials for x, t in zip(q["times_ms"], q["setup_ms"], strict=True)]
    return raw, dict(
        call=stats(calls),
        loaded=stats(loaded),
        warmups_ms=[q["warm_ms"] for q in trials],
        max_input_delta=max(max(q["input_errors"]) for q in trials),
    )


@lru_cache(maxsize=1)
def separated_loop():
    return isolate_loop()


def reference(key, raw):
    """Use independent controls. Never equate a different record count with an error."""
    base = catalog()[key].get("source", key)
    if base.startswith(("g", "ring")):
        return topology.graph(key, raw)
    if base in ("n18offset", "n18s3"):
        truth = topology.meridian(base)
        return dict(reference=truth, output=topology.legs(truth, raw))
    if base == "n1":
        proof = separated_loop()
        lo, hi = np.array(proof["projected_box"])
        gaps = []
        inside = []
        for i, rec in enumerate(raw["curves"]):
            c = rec["xyz"]
            xy = np.asarray(c.get("control_points", c["samples"]))[:, :2]
            gaps.append(geometry.norm(np.maximum(0.0, np.maximum(xy.min(0) - hi, lo - xy.max(0)))))
            which = 0 if key.endswith("_swap") else 1
            if "stuv" in rec:
                uv = np.array(rec["stuv"])[:, 2 * which : 2 * which + 2]
            elif rec.get("uv" + str(which + 1)):
                uv = np.asarray(rec["uv" + str(which + 1)]["control_points"])[:, :2]
            else:
                continue
            u, v = proof["uv"]
            if (uv > u).all() and (uv < v).all() and geometry.norm(xy[0] - xy[-1]) < 1e-7:
                inside.append(i)
        return dict(reference=proof, control_box_gaps=gaps, contained_closed_traces=inside)


def inspect(run, key, engine, rounds, *, refine=True):
    raw, out = timing(run.out, key, engine, rounds)
    data = surface_case(key)
    tol = data["tol"]
    sources = [geometry.Surface(s) for s in data["surfaces"]]
    depth = 32 if engine == "ocapi" else 64
    report = geometry.audit(key, engine, sources, data, raw, subdiv=depth)
    peak = (report["xyz"] or {}).get("worst")
    lower = max((z[2] for z in report["overruns"]), default=None)
    label = f"{key}:{engine}"
    if refine and label in plan()["refine"] and report["n_branches"]:
        probe = residuals.refine(engine, key, data, raw)
        out["fit_audit"] = probe
        if probe["worst"] is not None:
            peak = max(peak, probe["worst"])
        if probe["lower"] and probe["lower"] > tol:
            lower = probe["lower"]
        if label in plan()["native"] and probe["points"]:
            out["native_check"] = native.confirm(run, key, engine, raw, sources, probe)
    n = 256 if key in ("n19", "n19fine", "n19swap") else 64
    curves = [c for c in report["branches"] if not c["point"]]
    paired = [dict(index=c["i"], **residuals.sample_piece(raw["curves"][c["i"]], sources, n)) for c in curves]
    paired_peak = (
        max((b["peak"] for b in paired), default=None) if all(b["peak"] is not None for b in paired) else None
    )
    vertex = (
        max((z["vertex_direct"] for c in curves for z in c["error_by_operand"]), default=None)
        if engine == "mm"
        else None
    )
    closed = sum(bool(c["closed"]) for c in curves) if not engine.startswith("sm") else None
    out.update(
        ok=raw["ok"],
        status=raw.get("status", raw.get("reasons")),
        n_curves=len(curves),
        n_records=len(report["branches"]),
        n_isolated=report["n_isolated"],
        n_touching=report["n_touching"],
        n_regions=report["regions"],
        singularities=report["nodes"],
        closed=closed,
        subdivisions=depth,
        max_distance=peak,
        paired_peak=paired_peak,
        max_vertex_residual=vertex,
        lower_if_over=lower,
        tol_reached=report["tol_reached"],
        end_errors=report.get("ends"),
        one_chain_endpoint_error=report.get("best_single_max"),
        reconstruction_delta=report["curve_reconstruction"],
        paired_check=dict(subdivisions=n, arcs=paired),
        audit=report,
        topology=reference(key, raw),
    )
    if len(curves) == 2:
        a, b = [np.array(c["endpoints"]) for c in curves]
        dist = geometry.norm(a[:, None, :] - b[None, :, :])
        out["nearest_join"] = dist.min()
        out["max_join"] = min(max(dist[0, 0], dist[1, 1]), max(dist[0, 1], dist[1, 0]))
    return out


def measure(run, keys, engines, *, rounds, repeats, matrix):
    trials = {}
    failed = set()
    jobs = list(schedule(keys, engines, matrix=matrix, rounds=rounds, repeats=repeats))
    for index, (key, engine, r, n) in enumerate(jobs, 1):
        if index == 1 or index % 20 == 0 or key in ("n18offset_4", "n18s3_4"):
            print(f"SSX {index}/{len(jobs)}: {key} {engine}, round {r+1}", flush=True)
        if (key, engine) in failed:
            continue
        task = f"ssx-{key}-{engine}-{r}"
        try:
            run.launch(task, engine, "ssx", key, r, n)
        except (WorkerError, OSError) as exc:
            run.record_failure(task, exc)
            failed.add((key, engine))
            continue
        trials.setdefault((key, engine), []).append(r)
    results = {}
    rows = []
    for (key, engine), tr in trials.items():
        if (key, engine) in failed:
            continue
        info = catalog()[key]
        arm = "control" if "source" in info else "main"
        try:
            result = inspect(run, key, engine, tr)
        except Exception as exc:
            run.record_failure(f"audit-{key}-{engine}", exc)
            continue
        case = results.setdefault(key, dict(info=info, arm=arm, results={}))
        case["results"][engine] = result
        row = flat(key, engine, result, arm, info["tol"], info["sha256"])
        rows.append(row)
        ms = f"{row['call_ms']:.3f} ms" if row["n"] else "untimed"
        print(
            f"{key:24s} {engine:7s} {ms:>14s}  ok={row['ok']}  curves={row['nondegenerate']}  "
            f"nearest={row['max_distance']}  paired={row['paired_peak']}",
            flush=True,
        )
        write(run.out / "checks" / f"{key}.{engine}" / "geometry.json", result)
    table(run.out / "ssx.csv", rows)
    return results


def flat(key, engine, info, arm, tol, sha):
    t = info.get("call", {})
    b = info.get("loaded", {})
    end = info.get("end_errors")
    return dict(
        case=key,
        arm=arm,
        engine=engine,
        input_sha256=sha,
        requested=tol if engine != "smdef" else "auto",
        audit_source="solve",
        audit_distance=tol,
        ok=info["ok"],
        status=info["status"],
        n=t.get("n"),
        call_ms=t.get("median"),
        p25=t.get("q1"),
        p75=t.get("q3"),
        from_arrays_ms=b.get("median"),
        curve_records=info["n_records"],
        nondegenerate=info["n_curves"],
        native_closed=info["closed"],
        point_like_sm=info["n_touching"],
        isolated=info["n_isolated"],
        singularities="|".join(info["singularities"]),
        regions=info["n_regions"],
        max_distance=info["max_distance"],
        paired_peak=info["paired_peak"],
        max_vertex_residual=info["max_vertex_residual"],
        witness_lower=info["lower_if_over"],
        max_endpoint_error=max(end) if end is not None else None,
        returned_tol=info["tol_reached"],
        max_input_delta=info["max_input_delta"],
    )
