"""Audit synchronized parameters independently of the nearest-point check."""

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from .geometry import Curve, Surface, norm, parameter_grid


def sample_piece(c, T, N=64):
    span = np.concatenate([s.span for s in T])
    if "stuv" in c:
        x = np.array(c["xyz"]["samples"])
        q = np.array(c["stuv"])
        jumps = np.abs(np.diff(q, axis=0)) / span
        closed = [
            np.max(abs(s.h.take(0, axis=i) - s.h.take(-1, axis=i))) < 1.0e-10 for s in T for i in [0, 1]
        ]
        # Do not interpolate a chart jump at a repeated XYZ seam point.
        wrap = (abs(jumps - 1.0) < 2.0e-12) & np.array(closed)
        seam = (
            wrap.any(1)
            & ((jumps < 0.5) | wrap).all(1)
            & (norm(np.diff(x, axis=0)) <= 128.0 * np.finfo(float).eps * max(1.0, np.max(abs(x))))
        )
        jump_indices = np.where(seam)[0].tolist()
        xx = np.hstack([x, q])
        d = np.diff(xx, axis=0)
        f = np.arange(1, N)[None, :, None] / N
        middle = (xx[:-1][~seam, None, :] + d[~seam, None, :] * f).reshape(-1, 7)
        raw = np.vstack([xx, middle])
        vals = raw[:, :3]
        uv = [raw[:, 3:5], raw[:, 5:]]
    else:
        curves = [c.get(k) for k in ("xyz", "uv1", "uv2")]
        if any(not q or q["kind"] != "bspline" for q in curves):
            return dict(peak=None, reason="missing parameter spline")
        if np.ptp(np.array([q["interval"] for q in curves]), axis=0).max() > 1.0e-10:
            return dict(peak=None, reason="different parameter intervals")
        curves = list(map(Curve, curves))
        grid = parameter_grid(
            np.clip(np.concatenate([s.t for s in curves]), 0.0, 1.0), N, 4097 if N >= 256 else 257
        )
        vals = curves[0].at(grid)
        uv = [s.at(grid)[:, :2] for s in curves[1:]]
        jump_indices = []
    loc = [(q - s.lo) / s.span for q, s in zip(uv, T)]
    outside = np.any((np.hstack(loc) < -2.0e-10) | (np.hstack(loc) > 1 + 2.0e-10), axis=1)
    if np.any(outside):
        return dict(peak=None, reason="parameters outside original domain", outside_count=int(outside.sum()))
    xyz = [s.at(np.clip(un, 0.0, 1.0)) for s, un in zip(T, loc)]
    residual = np.array([norm(y - vals) for y in xyz])
    i, j = np.unravel_index(residual.argmax(), residual.shape)
    return dict(
        peak=residual[i, j],
        operand=i,
        parameters=[q[j] for q in uv],
        xyz=vals[j],
        evaluated=[y[j] for y in xyz],
        pair_gap=norm(xyz[0] - xyz[1]).max(),
        probes=len(vals),
        skipped_seams=jump_indices,
    )


def refine(e, k, src, raw, depth=512):
    tol = src["tol"]
    bounds = list(map(Surface, src["surfaces"]))
    results = []
    for i, c in enumerate(raw["curves"]):
        if c["type"] == "touching":
            continue
        pos = Curve(c["xyz"])
        anchors = [Curve(c["uv1"]), Curve(c["uv2"])] if c.get("uv1") and c.get("uv2") else [None, None]
        # Include uniform native parameters in addition to the nonempty knot spans.
        t = np.unique(np.r_[pos.grid(depth), np.linspace(0, 1, 4097)])
        x = pos.at(t)
        for j, s in enumerate(bounds):
            seed = anchors[j].at(t)[:, :2] if anchors[j] else None
            di, us = s.distance(x, seed)
            peaks = np.r_[0, np.flatnonzero((di[1:-1] >= di[:-2]) & (di[1:-1] >= di[2:])) + 1, len(t) - 1]
            pick = peaks[np.argsort(di[peaks])[::-1][:6]]
            best = di.argmax()
            dt = float(t[best])
            upper = float(di[best])
            uv = us[best]

            def local(a, guess):
                p = pos.at(np.array([a]))
                deviation, q = s.solve(p, np.array([guess]))
                return deviation[0], q[0]

            for ip in pick:
                if ip == 0 or ip == len(t) - 1:
                    continue
                l, r = t[ip - 1], t[ip + 1]

                def goal(a):
                    f = (a - l) / (r - l)
                    q = (1 - f) * us[ip - 1] + f * us[ip + 1]
                    return -local(a, q)[0]

                res = minimize_scalar(goal, method="bounded", bounds=(l, r), options={"xatol": 3e-14})
                if -res.fun > upper:
                    point = pos.at(np.array([res.x]))
                    dnew, qnew = s.distance(point, us[ip : ip + 1] * s.span + s.lo)
                    if dnew[0] > upper:
                        dt = res.x
                        upper = dnew[0]
                        uv = qnew[0]
            spot = pos.at(np.array([dt]))[0]
            adjust = least_squares(
                lambda q: s.at(q[None, :])[0] - spot,
                uv,
                xtol=1.0e-14,
                ftol=1.0e-14,
                gtol=1.0e-14,
                bounds=([0.0, 0.0], [1.0, 1.0]),
                max_nfev=100,
            )
            if norm(adjust.fun) < upper:
                uv = adjust.x
                upper = norm(adjust.fun)
            guard = max(0.0, upper * (1.0 - 2.0e-5) - 128 * s.eps)
            lower = 0.0
            n = 0
            if guard > 0 and upper > 1.0e-8:
                lower, n = s.lower(spot, uv, guard, cap=20000)
                if lower <= 0:
                    guard = upper * 0.99 - 128 * s.eps
                    if guard > 0:
                        lower, n = s.lower(spot, uv, guard, cap=20000)
            # Check reported input-domain coordinates independently in physical units.
            results.append(
                dict(
                    branch=i,
                    operand=j,
                    probes=len(t),
                    normalized_t=dt,
                    parameter=pos.lo + pos.span * dt,
                    p=spot,
                    uv=uv * s.span + s.lo,
                    upper=upper,
                    lower=lower,
                    leaves=n,
                    atol=tol,
                )
            )
    return dict(
        case=k,
        engine=e,
        tol=tol,
        points=results,
        worst=max((q["upper"] for q in results), default=None),
        lower=max((q["lower"] for q in results), default=None),
    )
