"""A continuous, order-preserving comparison in world space for case 19.
Cover both ways without assuming that vertices are uniformly spaced.
"""

import numpy as np
from scipy.spatial import cKDTree

from .fixtures import surface_case
from .fitting import parts
from .geometry import Curve, Surface, cart, dot, norm, split
from .ssx import read_raw


def matched(c, x):
    ts = c.grid(24)
    q = ts[cKDTree(c.at(ts)).query(x)[1]]
    for _ in range(25):
        h = c.f(q)
        dh = c.f(q, nu=1)
        tangent = (dh[:, :3] - cart(h) * dh[:, 3:]) / h[:, 3:]
        delta = cart(h) - x
        trial = np.clip(q - dot(delta, tangent) / dot(tangent, tangent), 0.0, 1.0)
        keep = norm(c.at(trial) - x) < norm(delta)
        if not keep.any():
            break
        q[keep] = trial[keep]
    q[0] = 0.0
    q[-1] = 1.0
    assert (np.diff(q) > 0.0).all(), np.diff(q).min()
    return q


def aligned(c, x):
    """Segment i of the polyline maps affinely to [q_i, q_(i+1)] on c.
    Split the rational spline at these parameters and internal knots.
    For C(t) = N(t)/W(t) and an affine chord L(t), degree elevate N
    and subtract W L. Divide each control vector by its elevated weight.
    Positive weights make the difference a convex combination. Repeat
    de Casteljau subdivisions to tighten the bound where needed.
    """
    rev = bool(norm(c.at(0) - x[0]) > norm(c.at(0) - x[-1]))
    if rev:
        x = x[::-1].copy()
    f = c.f
    assert min(f.t) == 0 and max(f.t) == 1
    t = matched(c, x)
    gap = norm(c.at(t) - x)
    p = f.k
    for v in t[1:-1]:
        count = int(np.sum(f.t == v))
        if count < p:
            f = f.insert_knot(v, p - count)
    for v, count in zip(*np.unique(f.t, return_counts=True)):
        if count < p:
            f = f.insert_knot(v, int(p - count))
    k = np.flatnonzero(np.diff(f.t) > 0.0)
    q = f.t[k]
    r = f.t[k + 1]
    nets = np.stack([f.c[i - p : i + 1] for i in k])
    probes = (q + r) * 0.5
    assert np.max(norm(cart(f(probes)) - c.at(probes))) < 1e-10
    a, b = (np.stack([np.interp(u, t, col) for col in x.T], 1) for u in (q, r))
    assert np.min(nets[:, :, 3]) > 0.0
    # (1-z)*[N(z)-W(z) A] + z*[N(z)-W(z) B]
    err = np.zeros((len(k), p + 2, 4))
    w = nets[:, :, -1:]
    coef = np.arange(p + 1, 0, -1)[None, :, None] / (p + 1)
    err[:, :-1] += coef * np.concatenate([nets[:, :, :3] - w * a[:, None], w], axis=2)
    err[:, 1:] += coef[:, ::-1] * np.concatenate([nets[:, :, :3] - w * b[:, None], w], axis=2)
    assert (err[:, :, 3] > 0).all()
    for _ in range(4):
        err = np.concatenate(split(err, 1), axis=0)
    upper = float(norm(cart(err)).max())
    probe = np.stack([np.interp(probes, t, col) for col in x.T], 1)
    mid = norm(probe - c.at(probes)).max()
    assert upper + 1e-10 >= max(mid, gap.max())
    return dict(
        reverse=rev,
        segments=len(x) - 1,
        subspans=len(k),
        endpoint_gap=max(gap[0], gap[-1]),
        max_vertex_gap=gap.max(),
        midpoint_gap=mid,
        min_step=np.min(np.diff(t)),
        upper=upper,
    )


def split_chords(x):
    y = np.stack([x[:-1], (x[1:] + x[:-1]) * 0.5], 1).reshape(-1, 3)
    return np.vstack([y, x[-1]])


def compare(root, key, engines):
    T = list(map(Surface, surface_case(key)["surfaces"]))
    paths = parts(read_raw(root, key, "mm"), T)
    if not paths:
        return dict(skipped="No closed branch with two paired seam crossings")
    out = {}
    for e in engines:
        curves = [Curve(c["xyz"]) for c in read_raw(root, key, e)["curves"]]
        if len(curves) != 2:
            out[e] = dict(skipped="Expected two fitted arcs")
            continue
        order = np.argsort([-norm(np.diff(c.at(c.grid(4)), axis=0)).sum() for c in curves])
        d = [aligned(curves[j], p[:, :3]) for p, j in zip(paths, order)]
        sub = [aligned(curves[j], split_chords(p[:, :3])) for p, j in zip(paths, order)]
        out[e] = dict(curves=order, original=d, arcs=sub, upper=max(q["upper"] for q in sub))
    return out
