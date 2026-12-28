"""Reference geometry independent of all three SSX outputs."""

import numpy as np
from .geometry import Surface, Curve, cart, dot, norm, profile, split, extract_bezier
from .fixtures import surface_case as read_data
from scipy.optimize import least_squares


def meridian(key):
    data = read_data(key)
    s = [Surface(p) for p in data["surfaces"]]
    w = [np.array(p["weights"]) for p in data["surfaces"]]
    for p, weight in zip(data["surfaces"], w):
        assert np.all(weight[:, 0] == weight[:, 1])
        assert p["order_v"] == 2 and weight.shape[1] == 2
        assert np.ptp(np.array(p["control_points"])[:, 0, :], axis=0).max() == 0.0
    tips = np.array([p["control_points"][0][0] for p in data["surfaces"]])
    refs = []
    for j, f in enumerate(s):

        def target(t):
            return f.at(np.array([[t[0], 1.0]]))[0] - tips[1 - j]

        candidates = []
        for a, b in zip(np.unique(f.knots[0])[:-1], np.unique(f.knots[0])[1:]):
            q = least_squares(target, [(a + b) / 2], bounds=(a, b), gtol=1.0e-14, xtol=1.0e-14, ftol=1.0e-14)
            candidates.extend((a, b, q.x[0]))
        t = min(candidates, key=lambda v: norm(target([v])))
        uv = np.array([[t, v] for v in [0.0, 1.0]])
        ends = f.at(uv)
        dist = norm(ends - tips[[j, 1 - j]])
        refs.append(dict(uv=uv * f.span + f.lo, endpoints=ends, error=dist, bound=dist.max()))
    return dict(tips=tips, length=norm(tips[0] - tips[1]), rulings=refs)


def to_line(a, b, pts):
    v = b - a
    t = np.clip((pts - a) @ v / max(1e-300, float(v @ v)), 0, 1)
    return norm(pts - (a + t[:, None] * v))


def point_to_segmentset(x, vs):
    a = vs[:-1]
    b = vs[1:]
    v = b - a
    t = np.clip(dot(x - a, v) / np.maximum(1e-300, dot(v, v)), 0, 1)
    return float(norm(x - a - t[:, None] * v).min())


def legs(ref, d):
    a, b = ref["tips"]
    v = b - a
    curve_proofs = []
    for item in d["curves"]:
        xyz = item["xyz"]
        poly = xyz["kind"] == "polyline"
        poles = np.array(xyz["samples"] if poly else xyz["control_points"])
        ts = (poles - a) @ v / (v @ v)
        err = to_line(a, b, poles)
        if poly:
            distances = [point_to_segmentset(x, poles) for x in [a, b]]
        else:
            assert xyz["weights"] is None or min(xyz["weights"]) > 0
            distances = Curve(xyz).distance(np.stack([a, b]))
        curve_proofs.append(
            dict(
                range=[min(ts), max(ts)],
                max_hull_line_distance=err.max(),
                tip_gaps=distances,
                kind=item["type"],
            )
        )
    return dict(curves=curve_proofs, isolated=d.get("isolated"), status=d["ok"])


def target_graph(key):
    data = read_data(key)
    base = key.split("_swap")[0].split("_rev")[0].split("_trans")[0]
    truth = data.get("truth", [dict(kind="circle", data=[0.5, 0.5, 0.25])])
    q = np.random.default_rng(42).random((513, 2))
    fs = [Surface(x) for x in data["surfaces"]]
    s = fs[1] if key.endswith("_swap") else fs[0]
    p = s.at(q)
    if base.startswith("ring"):
        z = (4 * ((p[:, 0] - 0.5) ** 2 + (p[:, 1] - 0.5) ** 2) - 0.25) ** 2
    else:
        z = np.ones(len(p))
        for comp in truth:
            if comp["kind"] == "line":
                z *= p[:, 0] - comp["data"][0]
            else:
                x, y, r = comp["data"]
                z *= (p[:, 0] - x) ** 2 + (p[:, 1] - y) ** 2 - r**2
    if key.endswith("_z64"):
        z *= 64
    discrepancy = abs(p[:, 2] - z).max()
    assert discrepancy < 5e-13, (key, discrepancy)
    return truth, discrepancy


def spans(c):
    if c["kind"] == "polyline":
        rows = np.asarray(c["samples"])
        return np.stack((rows[:-1], rows[1:]), axis=1)
    b = Curve(c)
    h, starts = extract_bezier(b.t, b.f.c, b.f.k, 0)
    assert h[:, 3].min() > 0 and abs(b.t[0]) < 1e-13 and abs(b.t[-1] - 1) < 1e-13
    pieces = np.stack([h[a : a + b.f.k + 1] for a in starts])
    # Sharpen the hull bound without changing the curve. Split homogeneous
    # nets, retaining exact Bernstein geometry up to floating-point rounding.
    for _ in range(6):
        left, right = split(pieces, 1)
        pieces = np.stack([left, right], axis=1).reshape(-1, b.f.k + 1, 4)
    return cart(pieces)


def radial_bound(c, center, radius, tol):
    # Positive rational Beziers are in the convex hull of Cartesian poles.
    # A half-plane bound holds on a whole piece, including between probes.
    # The sum of continuous argument changes identifies a complete turn.
    patches = spans(c)
    x = patches[:, :, :2] - center
    origin = x[:, 0]
    unit = origin / norm(origin)[:, None]
    proj = np.einsum("ijk,ik->ij", x, unit)
    assert np.min(proj) > 0
    ang = np.arctan2(origin[:, 0] * x[:, -1, 1] - origin[:, 1] * x[:, -1, 0], dot(origin, x[:, -1]))
    gap = norm(patches[0, 0] - patches[-1, -1])
    internal = norm(patches[:-1, -1] - patches[1:, 0]).max(initial=0)
    mid = x[:, 0] + x[:, -1]
    d = mid / norm(mid)[:, None]
    lower = np.einsum("ijk,ik->ij", x, d).min(axis=1)
    upper = norm(x).max(axis=1)
    z = abs(patches[:, :, 2]).max(axis=1)
    distance = np.hypot(np.maximum(abs(radius - upper), abs(radius - lower)), z)
    return dict(
        gap=gap,
        join_gap=internal,
        winding=ang.sum() / (2 * np.pi),
        radial_bound=distance.max(),
        within=bool(distance.max() <= tol),
    )


def graph(label, r):
    truth, discrepancy = target_graph(label)
    data = read_data(label)
    answers = []
    tol = data["tol"]
    for b in r["curves"]:
        c = b["xyz"]
        p = profile(b, 8)[0]
        if truth[0]["kind"] == "circle":
            vals = [(np.abs(norm(p[:, :2] - np.array(t["data"][:2])) - t["data"][2]).max()) for t in truth]
            j = int(np.argmin(vals))
            comp = truth[j]["data"]
            vals = radial_bound(c, np.array(comp[:2]), comp[2], tol)
            whole = bool(
                abs(abs(vals["winding"]) - 1) < 1e-6 and vals["gap"] < 1.0e-7 and vals["join_gap"] < 1.0e-7
            )
        else:
            err = np.array([np.abs(p[:, 0] - t["data"][0]).max() for t in truth])
            j = int(np.argmin(err))
            comp = truth[j]["data"]
            a, b1 = [np.array([comp[0], q, 0.0]) for q in (0.0, 1.0)]
            controls = spans(c).reshape(-1, 3)
            distance = to_line(a, b1, controls)
            vals = dict(hull_distance=distance.max(), within=bool(distance.max() <= tol))
            whole = bool(
                np.min([norm(p[[0, -1]] - np.stack(s)).max() for s in [(a, b1), (b1, a)]]) <= max(1e-9, tol)
            )
        answers.append(dict(component=j, kind=b["type"], whole=whole, **vals))
    return dict(
        truth=truth,
        representation_error=discrepancy,
        curves=answers,
        complete_turns=[z["component"] for z in answers if z["whole"]],
        native_points=len(r["isolated"]),
        status=r["ok"],
    )


def compare(a, b):
    targets = [Curve(c["xyz"]) for c in b["curves"] if c["type"] != "touching"]
    if not targets:
        return []
    out = []
    for c in a["curves"]:
        x = np.array(c["xyz"]["samples"])
        ds = np.stack([r.distance(x) for r in targets], axis=1)
        mins = ds.min(axis=1)
        out.append(
            dict(
                n=len(x),
                closed=c["closed"],
                kind=c["type"],
                max=mins.max(),
                p95=np.percentile(mins, 95),
                min=mins.min(),
                nearest_counts=np.bincount(np.argmin(ds, axis=1), minlength=len(targets)),
            )
        )
    return out
