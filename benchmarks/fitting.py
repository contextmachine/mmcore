"""Postprocessing experiments kept separate from native SSX results and timings."""

import time

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.optimize import linear_sum_assignment

from .fixtures import surface_case
from .geometry import Curve, Surface, norm, parameter_grid, measures
from .ssx import read_raw


def clean(x):
    delta = norm(np.diff(x, axis=0))
    keep = np.r_[True, delta > 128 * np.finfo(float).eps * max(1.0, np.max(np.abs(x)))]
    return x[keep], keep


def param(x):
    t = np.r_[0, np.cumsum(norm(np.diff(x, axis=0)))]
    assert np.min(np.diff(t)) > 0.0
    return t / t[-1]


def residual(S, curve, x, q, level=64):
    t = param(x)
    splits = np.unique(np.clip(np.r_[t, curve.t], 0.0, 1.0))
    ts = parameter_grid(splits, level, 513)
    ys = curve(ts)
    d = np.searchsorted(t, ts, side="right").clip(1, len(x) - 1)
    choose = np.where(ts - t[d - 1] < t[d] - ts, d - 1, d)
    assert np.isfinite(ys).all()
    result = []
    for j, s in enumerate(S):
        errors, uv = s.distance(ys, q[choose, j * 2 : j * 2 + 2])
        # At a merged seam the retained vertex has only one of its two UVs.
        # Test seeds from both sides of each chord, including across boundaries.
        for seed in (d - 1, d):
            ids = np.flatnonzero((errors > 1e-8) & (seed != choose))
            if not len(ids):
                continue
            ds, us = s.solve(ys[ids], (q[seed[ids], j * 2 : j * 2 + 2] - s.lo) / s.span)
            better = ds < errors[ids]
            errors[ids[better]] = ds[better]
            uv[ids[better]] = us[better]
        worst = int(errors.argmax())
        upper = errors[worst]
        lower = s.lower(ys[worst], uv[worst], upper * 0.999)[0] if upper > 1.0e-6 else 0
        result.append(dict(errors=measures(errors), peak_xyz=ys[worst], lower=lower, peak_t=ts[worst]))
    return dict(
        poles=len(curve.c),
        degree=curve.k,
        n=len(x),
        checks=result,
        worst=max(z["errors"]["worst"] for z in result),
        vertices=norm(curve(t) - x).max(),
        endpoints=norm(curve([0, 1]) - x[[0, -1]]).max(),
    )


def interp(x, closed):
    y = x.copy()
    if closed:
        assert norm(y[0] - y[-1]) < 1e-7
        y[-1] = y[0]
    return make_interp_spline(param(y), y, k=3, bc_type="periodic" if closed else None)


def parts(raw, T):
    """Split case 19 at paired seam rows. Return no parts if the topology changes."""
    if len(raw["curves"]) != 1 or not raw["curves"][0]["closed"]:
        return []
    (c,) = raw["curves"]
    x = np.asarray(c["xyz"]["samples"])
    q = np.asarray(c["stuv"])
    widths = np.concatenate([s.span for s in T])
    jumps = np.where((abs(np.diff(q, axis=0)) / widths > 0.8).any(1))[0]
    if len(jumps) != 2:
        return []
    a, b = jumps
    if max(norm(x[a] - x[a + 1]), norm(x[b] - x[b + 1]), norm(x[0] - x[-1])) >= 1e-8:
        return []
    idx = [np.arange(a + 1, b + 1), np.r_[b + 1 : len(x), 1 : a + 1]]
    out = []
    for ids in sorted(idx, key=lambda ids: norm(np.diff(x[ids], axis=0)).sum(), reverse=True):
        w, mask = clean(x[ids])
        uv = q[ids][mask]
        if len(uv) < 2 or np.max(abs(np.diff(uv, axis=0)) / widths) >= 0.5:
            return []
        out.append(np.column_stack([w, uv]))
    return out


def fit(data, poles):
    """Fit XYZ and four parameters jointly using clamped cubic least squares.

    Fix endpoints and place knots at quantiles of sample index in chord-length
    space. The caller specifies the pole budget of the fitting experiment.
    """
    t = param(data[:, :3])
    k = 3
    breaks = np.linspace(0, 1, poles - k + 1)[1:-1]
    breaks = np.interp(breaks, np.linspace(0, 1, len(t)), t)
    knots = np.r_[np.zeros(k + 1), breaks, np.ones(k + 1)]
    H = BSpline.design_matrix(t, knots, k).toarray()
    b = data - H[:, [0]] * data[0] - H[:, [-1]] * data[-1]
    c, _, rank, _ = np.linalg.lstsq(H[:, 1:-1], b, rcond=None)
    if rank != poles - 2:
        raise ValueError((len(t), rank, poles - 2))
    return BSpline(knots, np.vstack([data[0], c, data[-1]]), k)


def sampled(curve, k, T):
    if isinstance(curve, dict):
        s = [Curve(curve[name]) for name in ["xyz", "uv1", "uv2"]]
        knots = np.unique(np.clip(np.concatenate([m.t for m in s]), 0.0, 1.0))
        x = lambda t: np.hstack([s[0].at(t), s[1].at(t)[:, :2], s[2].at(t)[:, :2]])
    else:
        knots = np.unique(curve.t)
        x = curve
    ts = parameter_grid(knots, k, 4097)
    vals = x(ts)
    d = []
    phys = []
    outside = []
    bounds = []
    for i, sp in enumerate(T):
        uv = vals[:, 3 + 2 * i : 5 + 2 * i]
        uv01 = (uv - sp.lo) / sp.span
        missing = np.maximum(-uv01, uv01 - 1).max()
        outside.append(max(0.0, float(missing)))
        orig = sp.at(np.clip(uv01, 0, 1))
        d.append(norm(orig - vals[:, :3]).max())
        error, us = sp.distance(vals[:, :3], uv)
        imax = error.argmax()
        phys.append(error[imax])
        bounds.append(
            sp.lower(vals[imax, :3], us[imax], error[imax] * 0.99)[0] if error[imax] > 1.0e-7 else 0
        )
    return dict(paired=d, nearest=phys, max_outside=outside, lower=bounds, count=len(vals))


def interpolate(root, key):
    surfaces = list(map(Surface, surface_case(key)["surfaces"]))
    curves = read_raw(root, key, "mm")["curves"]
    values = []
    for c in curves:
        x, keep = clean(np.asarray(c["xyz"]["samples"]))
        if len(x) < 4:
            continue
        if c["closed"] and norm(x[0] - x[-1]) >= 1e-7:
            values.append(dict(skipped="Open seam in closed branch"))
            continue
        uv = np.array(c["stuv"])[keep]
        values.append(residual(surfaces, interp(x, c["closed"]), x, uv))
    return values


def paired_fit(root, key, engines):
    T = list(map(Surface, surface_case(key)["surfaces"]))
    raw = read_raw(root, key, "mm")
    other = sorted(
        read_raw(root, key, "sm")["curves"], key=lambda c: len(c["xyz"]["control_points"]), reverse=True
    )
    if len(other) != 2 or len(raw["curves"]) != 1:
        return dict(skipped="Matching requires one closed trace and two fitted arcs")
    counts = [len(c["xyz"]["control_points"]) for c in other]
    for c, n in zip(other, counts):
        if not all(
            c[b] and c[b]["degree"] == 3 and len(c[b]["control_points"]) == n for b in ("uv1", "uv2", "xyz")
        ):
            return dict(skipped="Incompatible degree or control count")
    pairs = parts(raw, T)
    if len(pairs) != 2:
        return dict(skipped="Expected two continuous arcs split at paired seam rows")

    def fits():
        return [fit(x, n) for x, n in zip(parts(raw, T), counts, strict=True)]

    splines = fits()
    times = []
    for _ in range(21):
        t = time.perf_counter_ns()
        fits()
        times.append((time.perf_counter_ns() - t) * 1e-6)
    result = {"fitting_ms": times, "budget": counts, "sizes": list(map(len, pairs))}
    choices = {"mm_lsq": splines, "sm": other}
    if "oc" in engines:
        curves = read_raw(root, key, "oc")["curves"]
        if all(c.get("uv1") and c.get("uv2") for c in curves):
            choices["oc"] = curves
    for engine, curves in choices.items():
        result[engine] = [sampled(c, 256, T) for c in curves]
    return result


def transfer(root, key):
    d = surface_case(key)
    tol = d["tol"]
    T = list(map(Surface, d["surfaces"]))
    m = read_raw(root, key, "mm")
    sm = read_raw(root, key, "sm")
    a = m["curves"]
    b = sm["curves"]
    if not (a and b and m["ok"] and sm["ok"]) or m.get("regions") or len(a) != len(b):
        return dict(skipped="need equal nonzero record counts, success and no region")
    if any(c["closed"] for c in a):
        return dict(skipped="closed")
    aa = np.array([np.array(c["xyz"]["samples"])[[0, -1]] for c in a])
    bb = np.array([np.array(c["xyz"]["samples"])[[0, -1]] for c in b])
    if np.min(norm(aa[:, 0] - aa[:, 1])) <= tol or np.min(norm(bb[:, 0] - bb[:, 1])) <= tol:
        return dict(skipped="point or endpoints within tolerance")
    both = np.stack([norm(aa[:, None] - ends).max(2) for ends in [bb, bb[:, ::-1]]])
    costs = both.min(0)
    i, j = linear_sum_assignment(costs)
    if costs[i, j].max() > tol or (costs <= tol).sum() != len(a):
        return dict(skipped="ambiguous or unmatched ends")
    results = []
    for im, ism in zip(i, j):
        branch = a[im]
        other = b[ism]
        xyz, mask = clean(np.array(branch["xyz"]["samples"]))
        uv = np.asarray(branch["stuv"])[mask]
        w = np.hstack([xyz, uv])
        N = len(other["xyz"]["control_points"])
        record = dict(mm=im, sm=ism, vertices=len(w), poles=N, endpoint_gap=costs[im, ism])
        results.append(record)
        if not all(
            other[k] and other[k].get("degree") == 3 and len(other[k]["control_points"]) == N
            for k in ("xyz", "uv1", "uv2")
        ):
            record.update(skipped="incompatible spline degree or pole count")
            continue
        if len(xyz) < N:
            record.update(skipped="fewer samples than poles")
            continue
        if (abs(np.diff(uv, axis=0)) / np.concatenate([s.span for s in T])).max() >= 0.5:
            record.update(skipped="potential seam")
            continue
        try:
            f = fit(w, N)
        except ValueError:
            record.update(skipped="insufficient rank")
            continue
        record.update(mm_lsq=sampled(f, 256, T), sm_fit=sampled(other, 256, T))
    return dict(results=results)
