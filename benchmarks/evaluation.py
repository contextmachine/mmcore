"""Evaluate the same UV requests and return an (n,3) Cartesian array.

Grid mode uses the package's tensor evaluators where available. Pairs mode
is scattered parameter pairs, never a Cartesian product. Setup excluded.
"""

import gc
import math
import platform
import random
import statistics
import time
from bisect import bisect_right
from decimal import Decimal as D, localcontext

import numpy as np
from . import engines as en
from .fixtures import surface_case, load
from .records import write, table, stats
from .runtime import WorkerError

KEYS = ["section-0", "n1-0", "n19-0", "n1611-0"]


def spatial_ref(s, uv):
    # de Boor over the active tensor block, 55-digit decimal arithmetic
    # (convert the actual binary64 inputs exactly, round the final output).
    du, dv = [s["order_" + k] - 1 for k in "uv"]
    ku, kv = [[D.from_float(float(v)) for v in s["knot_" + k]] for k in "uv"]
    w = s["weights"]
    p = s["control_points"]

    def mix(t, knot, d, i, Q):
        Q = Q.copy()
        for r in range(1, d + 1):
            for j in range(d, r - 1, -1):
                k = i - d + j
                alpha = (t - knot[k]) / (knot[k + 1 + d - r] - knot[k])
                Q[j] = tuple(a + alpha * (b - a) for a, b in zip(Q[j - 1], Q[j]))
        return Q[d]

    with localcontext() as ctx:
        ctx.prec = 55
        cp = []
        for row, wr in zip(p, w):
            cp.append(
                [
                    tuple(D.from_float(float(v)) * D.from_float(float(ww)) for v in xyz)
                    + (D.from_float(float(ww)),)
                    for xyz, ww in zip(row, wr)
                ]
            )
        pts = []
        for u, v in uv:
            a, b = D.from_float(float(u)), D.from_float(float(v))
            i = min(bisect_right(ku, a) - 1, len(cp) - 1)
            j = min(bisect_right(kv, b) - 1, len(cp[0]) - 1)
            mid = [mix(b, kv, dv, j, row[j - dv : j + 1]) for row in cp[i - du : i + 1]]
            raw = mix(a, ku, du, i, mid)
            pts.append([float(c / raw[3]) for c in raw[:3]])
    return np.array(pts)


def surface(key):
    source, axis = key.split("-")
    return en.arrays(surface_case(source)["surfaces"][int(axis)])


def sample(out, key):
    s = surface(key)
    lo, hi = np.stack([s["knot_" + d][[0, -1]] for d in "uv"]).T
    uv = lo + np.random.default_rng(41119).random((1024, 2)) * (hi - lo)
    u, v = np.linspace(*np.array([lo, hi]), 32).T
    grid = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1).reshape(-1, 2)
    ref = spatial_ref(s, np.vstack([uv, grid]))
    np.savez(
        out / f"eval-{key}.npz",
        uv=uv,
        grid=grid,
        u=u,
        v=v,
        scattered_ref=ref[: len(uv)],
        grid_ref=ref[len(uv) :],
    )


def make_jobs(e, s, z):
    cp = s["control_points"]
    w = s["weights"]
    ou, ov = [s["order_" + k] for k in "uv"]
    ku, kv = s["knot_u"], s["knot_v"]
    u, v = z["u"], z["v"]
    xy = np.ascontiguousarray(z["uv"])
    grid = np.ascontiguousarray(z["grid"])
    rational = not np.all(w == 1)
    h = np.dstack((cp * w[..., None], w))
    if e in ("mm", "mmtuple"):
        en.init("mm")
        if e == "mm":
            from mmcore.nurbs._core import NURBSSurface

            surf = NURBSSurface(h, (ou - 1, ov - 1), ku, kv)

            def run(x):
                return lambda: surf.evaluate_multi(x)

        else:
            surf = en.ns(**s)

            def run(x):
                pts = x.tolist()
                return lambda: np.asarray([en.mm_eval(surf, a, b, d_order=0)["S"] for a, b in pts])

    elif e == "sm":
        en.init(e)
        data = en.prepare(e, [s])[0]

        def run(x):
            return lambda: en.sm.surface_eval(**data, uv=x)[0]

    elif e == "oc":
        en.init(e)
        surf = en.prepare(e, [s])[0]

        def run(x):
            pts = x.tolist()
            return lambda: np.array([surf.Value(a, b).Coord() for a, b in pts])

    elif e == "rhino3dm":
        import rhino3dm as r

        surf = r.NurbsSurface.Create(3, rational, ou, ov, *w.shape)
        for k, vals in [(surf.KnotsU, ku), (surf.KnotsV, kv)]:
            for i, val in enumerate(vals[1:-1]):
                k[i] = float(val)
        for i, j in np.ndindex(*w.shape):
            if not surf.Points.SetPoint(i, j, r.Point3d(*cp[i, j]), float(w[i, j])):
                raise ValueError(f"rhino3dm rejected point {i},{j}")
        assert surf.IsValid

        def run(x):
            pts = x.tolist()

            def op():
                q = [surf.PointAt(a, b) for a, b in pts]
                return np.array([(s.X, s.Y, s.Z) for s in q])

            return op

    elif e == "splipy":
        from splipy import Surface, BSplineBasis

        surf = Surface(
            BSplineBasis(ou, ku), BSplineBasis(ov, kv), h if rational else cp, rational=rational, raw=True
        )
        return lambda: surf.evaluate(xy[:, 0], xy[:, 1], tensor=False), lambda: surf.evaluate(
            u, v, tensor=True
        ).reshape(-1, 3)
    elif e == "geomdl":
        from geomdl import NURBS, BSpline

        surf = (NURBS if rational else BSpline).Surface(normalize_kv=False)
        surf.degree_u, surf.degree_v = ou - 1, ov - 1
        surf.set_ctrlpts((h if rational else cp).reshape(-1, 4 if rational else 3).tolist(), *w.shape)
        surf.knotvector_u = ku.tolist()
        surf.knotvector_v = kv.tolist()
        surf.delta = (1.0 / 32, 1.0 / 32)
        pts = xy.tolist()

        def grid_op():
            surf.evaluate()
            return np.asarray(surf.evalpts)

        return lambda: np.asarray(surf.evaluate_list(pts)), grid_op
    elif e == "scipy":
        from scipy.interpolate import NdBSpline

        ev = NdBSpline((ku, kv), h if rational else cp, (ou - 1, ov - 1), extrapolate=False)

        def run(x):
            def op():
                q = ev(x)
                return q[:, :3] / q[:, 3:] if rational else q

            return op

    else:
        raise KeyError(e)
    return run(xy), run(grid)


def bench(e, key, loops, out):
    import importlib.metadata as md

    s = surface(key)
    with np.load(out / f"eval-{key}.npz", allow_pickle=False) as data:
        z = dict(data)
    pair = make_jobs(e, s, z)
    paths = []
    for mode, op in zip(("scattered", "grid"), pair):
        ref = z[mode + "_ref"]
        gc.collect()
        y = np.asarray(op())
        assert ref.shape == y.shape, (e, y.shape, ref.shape)
        assert np.isfinite(y).all(), e
        err = np.linalg.norm(y - ref, axis=1)
        assert np.max(err) < 1.0e-7, (e, key, np.max(err), y[0], ref[0])
        op()
        start = time.perf_counter_ns()
        op()
        n = max(1, min(250, int(6.0e6 / max(1, time.perf_counter_ns() - start))))
        samples = []
        for _ in range(loops):
            t = time.perf_counter_ns()
            for idx in range(n):
                r = op()
            samples.append((time.perf_counter_ns() - t) / n * 1.0e-6)
            assert np.array_equal(r, y)
        d = dict(
            case=key,
            engine=e,
            mode=mode,
            n=1024,
            repeat=n,
            python=platform.python_version(),
            numpy=np.__version__,
            times_ms=samples,
            median_ms=statistics.median(samples),
            max_error=err.max(),
            rms=math.sqrt(np.mean(err**2)),
        )
        if e in ("scipy", "geomdl", "splipy", "rhino3dm"):
            d["version"] = md.version(e)
        if e == "oc":
            import OCC

            d["version"] = OCC.VERSION
        paths.append(d)
    return paths


def measure(out, engine, index, repeats):
    results = [row for key in KEYS for row in bench(engine, key, repeats, out / "raw" / "eval")]
    write(out / "raw" / "eval" / f"{engine}.{index}.json", results)


def run_suite(run, engines, rounds, repeats):
    folder = run.out / "raw" / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    for k in KEYS:
        sample(folder, k)
    choices = list(engines)
    if "mm" in engines:
        choices.append("mmtuple")
    failed = set()
    for r in range(rounds):
        order = choices.copy()
        random.Random(2008 + 59 * r).shuffle(order)
        for engine in order:
            if engine in failed:
                continue
            label = f"eval-{engine}-{r}"
            print(f"Evaluation {engine} round {r+1}/{rounds}", flush=True)
            try:
                run.launch(label, engine, "eval", r, repeats)
            except (OSError, WorkerError) as exc:
                run.record_failure(label, exc)
                failed.add(engine)
    rows = []
    results = []
    for engine in choices:
        if engine in failed:
            continue
        trials = [load(folder / f"{engine}.{r}.json") for r in range(rounds)]
        for group in zip(*trials, strict=True):
            entry = {key: group[0][key] for key in ("case", "engine", "mode", "n", "python", "numpy")}
            assert all(all(row[k] == v for k, v in entry.items()) for row in group)
            times = stats([t for row in group for t in row["times_ms"]])
            peak = max(row["max_error"] for row in group)
            entry.update(max_error=peak, batch_repeats=[row["repeat"] for row in group], times=times)
            results.append(entry)
            rows.append(
                dict(
                    surface=entry["case"],
                    engine=engine,
                    mode=entry["mode"],
                    points=entry["n"],
                    peak_distance=peak,
                    repeat_count=times["n"],
                    ms=times["median"],
                    p25=times["q1"],
                    p75=times["q3"],
                    python=entry["python"],
                    numpy=entry["numpy"],
                )
            )
    table(run.out / "evaluation.csv", rows)
    return results
