"""CSX binding calls and serial timings. Workers do not need SciPy."""

import time
import numpy as np
from . import engines as en
from .fixtures import inputs, replay
from .records import write


def neutral(a):
    a = np.asarray(a, float)
    w = a[..., 3].copy()
    assert np.all(w > 0) and np.isfinite(a).all()
    base = dict(control_points=a[..., :3] / w[..., None], weights=w)
    if a.ndim == 2:
        return dict(base, order=len(a), knot=np.repeat([0.0, 1.0], len(a)))
    return dict(
        base,
        order_u=len(a),
        order_v=len(a[0]),
        knot_u=np.repeat([0.0, 1.0], len(a)),
        knot_v=np.repeat([0.0, 1.0], len(a[0])),
    )


def prepare(e, c, s):
    if e == "sm":
        w = c["weights"]
        return dict(
            degree=c["order"] - 1,
            knots=c["knot"],
            control_points=c["control_points"],
            weights=w if not np.all(w == 1) else None,
        ), en.smlib_surface(s)
    if e == "oc":
        n = len(c["control_points"])
        p = en.TColgp.TColgp_Array1OfPnt(1, n)
        w = en.TColStd.TColStd_Array1OfReal(1, n)
        for i, v in enumerate(c["control_points"], 1):
            p.SetValue(i, en.gp.gp_Pnt(*v))
            w.SetValue(i, float(c["weights"][i - 1]))
        args = [p, w] if not np.all(c["weights"] == 1) else [p]
        return en.Geom.Geom_BSplineCurve(*args, *en.occ_knots(c["knot"]), c["order"] - 1), en.occ_surface(s)
    return en.nc(**c), en.ns(**s)


def solve(e, pair, tol):
    if e == "sm":
        return en.sm.csx(*pair, tol)
    if e == "oc":
        sol = en.GeomAPI.GeomAPI_IntCS(*pair)
        return sol
    return en.mm_csx(*pair, tol=tol)


def result(e, r):
    points = []
    spans = []
    if e == "oc":
        done = r.IsDone()
        if done:
            for i in range(1, r.NbPoints() + 1):
                u, v, t = r.Parameters(i)
                points.append([t, u, v])
            for i in range(1, r.NbSegments() + 1):
                seg = r.Segment(i)
                spans.append([[seg.FirstParameter()], [seg.LastParameter()]])
    elif e == "sm":
        done = r["status"] == 1000
        for sol in r["solutions"]:
            if sol["type"] == "point":
                points.append(list(sol["start"]))
            elif sol["type"] == "range":
                spans.append([list(sol["start"]), list(sol["end"])])
            else:
                raise ValueError(sol["type"])
    else:
        if e == "mm":
            hits, overlaps, st = r
            done = st["complete"]
        else:
            hits, overlaps = r["isolated"], r["overlaps"]
            done = r["boundary_topology_complete"] and not r["budget_exhausted"]
        for p in hits or []:
            points.append([p[k] for k in "tuv"])
        for span in overlaps or []:
            spans.append([[span[k + "_range"][i] for k in "tuv"] for i in [0, 1]])
    return dict(points=points, ranges=spans, done=bool(done))


def validate(e, pair, d):
    t, uv, xx, yy = [np.asarray(d["tests"][z]) for z in ("t", "uv", "x", "y")]
    c, s = pair
    if e == "sm":
        x = en.sm.curve_roundtrip(**c, n_samples=len(t))["samples"]
        y = en.sm.surface_eval(**s, uv=uv.copy())[0]
    elif e == "mm":
        from mmcore.nurbs._nurbs_eval import evaluate_nurbs_curve

        x = [evaluate_nurbs_curve(c, v, d_order=0)["C"] for v in t]
        y = [en.mm_eval(s, a, b, d_order=0)["S"] for a, b in uv]
    else:
        x = [c.Value(a).Coord() for a in t]
        y = [s.Value(a, b).Coord() for a, b in uv]
    errors = [float(np.linalg.norm(q - z, axis=1).max()) for q, z in ((x, xx), (y, yy))]
    if max(errors) >= 1e-7:
        raise ValueError(f"{e} CSX conversion error {errors}")
    return errors


VARIANTS = {
    "same": (1, 1, 1, 1),
    "gauge": (1, 1, 1, 8),
    "t": (2, 1, 1, 1),
    "u": (1, 0.5, 1, 1),
    "v": (1, 1, 2, 1),
    "weighted": (2, 0.5, 2, 1),
    "reciprocal": (0.5, 2, 0.5, 1),
}


def modify(data, variant):
    at, au, av, scale = VARIANTS[variant]
    C = np.asarray(data["curve"])
    S = np.asarray(data["surface"])
    u, v = np.indices(S.shape[:2])
    return C * (scale * at ** np.arange(len(C)))[:, None], S * (scale * au**u * av**v)[..., None]


def phi(t, k):
    return k * t / (1.0 + (k - 1) * t)


def signature(rows):
    return [(v["done"], len(v["points"]), len(v["ranges"])) for v in rows]


def batch(e, rows, nreps):
    bezier = e.startswith("bez")
    if bezier:
        from mmcore.numeric.intersection.csx import bez_csx
        from mmcore.numeric.intersection.csx._hybrid import CSXContext

        def call(pair, tol, cache):
            return bez_csx(*pair, atol=tol, _context=cache)

    else:

        def call(pair, tol, cache):
            return solve(e, pair, tol)

    def args(c, s):
        return (c, s) if bezier else prepare(e, neutral(c), neutral(s))

    prepared = [(args(c, s), tol) for c, s, tol in rows]

    def invoke(pre):
        ctx = CSXContext() if e == "bez-cache" else None
        if pre:
            return [call(p, tol, ctx) for p, tol in prepared]
        return [call(args(c, s), tol, ctx) for c, s, tol in rows]

    warm = invoke(False)
    expected = [result(e, r) for r in warm]
    del warm
    samples = {"prepared": [], "from_arrays": []}
    for i in range(nreps):
        for pre in ([True, False] if i % 2 == 0 else [False, True]):
            start = time.perf_counter_ns()
            res = invoke(pre)
            samples["prepared" if pre else "from_arrays"].append((time.perf_counter_ns() - start) * 1e-6)
            if signature([result(e, r) for r in res]) != signature(expected):
                raise ValueError(f"{e} replay changed shape")
            del res

    return dict(answers=expected, elapsed_ms=samples)


def examples(engine, n):
    results = {}
    for name, group in inputs()["examples"].items():
        pairs = [prepare(engine, en.arrays(q["c"]), en.arrays(q["s"])) for q in group]
        errors = [validate(engine, p, q) for p, q in zip(pairs, group)]
        tol = group[0]["tol"]

        def run():
            return [solve(engine, p, tol) for p in pairs]

        def parse(res):
            return [result(engine, r) for r in res]

        warm = parse(run())
        ms = []
        for _ in range(n):
            start = time.perf_counter_ns()
            res = run()
            ms.append((time.perf_counter_ns() - start) * 1.0e-6)
            if signature(parse(res)) != signature(warm):
                raise ValueError(f"{engine} {name} changed shape")
            del res
        results[name] = dict(tol=tol, ms=ms, answers=warm, delta=errors)
    return results


def measure(out, engine, index, repeats):
    en.init("mm" if engine.startswith("bez") else engine)
    rows = replay()
    beziers = {}
    for mode in VARIANTS:
        timed = mode == "same" or (mode == "weighted" and engine != "bez-cache")
        if not timed and (index != 0 or engine == "bez-cache"):
            continue
        samples = [(*modify(row, mode), row["atol"]) for row in rows]
        beziers[mode] = batch(engine, samples, repeats if timed else 0)
    data = {"replay": beziers}
    if not engine.startswith("bez"):
        data["examples"] = examples(engine, repeats)
        if index == 0:
            data["contacts"] = {}
            for key, case in inputs()["csx"].items():
                pair = prepare(engine, en.arrays(case["c"]), en.arrays(case["s"]))
                data["contacts"][key] = result(engine, solve(engine, pair, case["tol"]))
    write(out / "raw" / "csx" / f"{engine}.{index}.json.gz", data)
