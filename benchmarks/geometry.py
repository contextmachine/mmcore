"""Independent distance audits on native geometry. No engine is the reference.

A feasible point gives an upper bound on the distance to a bounded patch.
A separating plane or box for each positive rational Bezier piece gives
a lower bound. Refine pieces when checking a witness for an overrun.
"""

from functools import cached_property

import numpy as np
from scipy.interpolate import NdBSpline, BSpline
from scipy.spatial import cKDTree


def norm(a):
    return np.linalg.norm(a, axis=-1)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def split(q, axis):
    q = np.moveaxis(q, axis, 0)
    left, right = [q[0]], [q[-1]]
    while len(q) > 1:
        q = (q[:-1] + q[1:]) * 0.5
        left.append(q[0])
        right.append(q[-1])
    return np.moveaxis(np.stack(left), 0, axis), np.moveaxis(np.stack(right[::-1]), 0, axis)


def extract_bezier(t, h, p, axis):
    b = BSpline(t, np.moveaxis(h, axis, 0), p, extrapolate=False)
    k, m = np.unique(t, return_counts=True)
    assert m[0] == m[-1] == p + 1
    for v, z in zip(k[1:-1], m[1:-1]):
        if z < p:
            b = b.insert_knot(v, int(p - z))
    starts = np.nonzero(np.diff(b.t) > 0)[0] - p
    return np.moveaxis(b.c, 0, axis), starts


def parameter_grid(t, per, minimum=17):
    ts = np.unique(t)
    return np.unique(np.r_[np.linspace(0, 1, minimum), np.linspace(ts[:-1], ts[1:], per + 1).ravel()])


def to_hom(p, w):
    return np.concatenate([p * w[..., None], w[..., None]], axis=-1)


def cart(h):
    return h[..., :-1] / h[..., [-1]]


class Surface:
    def __init__(self, src):
        self.deg = tuple(src["order_" + k] - 1 for k in "uv")
        weight = np.asarray(src["weights"], float)
        assert np.all(weight > 0)
        self.h = to_hom(np.asarray(src["control_points"]), weight)
        old = [np.array(src["knot_" + k], float) for k in "uv"]
        self.lo = np.array([v[0] for v in old])
        self.span = np.array([v[-1] - v[0] for v in old])
        self.knots = tuple((v - a) / s for v, a, s in zip(old, self.lo, self.span))
        self.f = NdBSpline(self.knots, self.h, self.deg, extrapolate=False)
        self.magnitude = max(1.0, np.max(abs(np.asarray(src["control_points"]))))
        self.eps = 32 * np.finfo(float).eps * self.magnitude

    def at(self, x):
        return cart(self.f(x))

    @cached_property
    def tree(self):
        grids = [parameter_grid(t, max(3, min(7, d + 1)), 25) for t, d in zip(self.knots, self.deg)]
        uv = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 2)
        return cKDTree(self.at(uv)), uv

    @cached_property
    def nets(self):
        h = self.h
        starts = []
        for i, k in enumerate(self.knots):
            h, st = extract_bezier(k, h, self.deg[i], i)
            starts.append(st)
        p, q = self.deg
        nets = np.stack([h[i : i + p + 1, j : j + q + 1] for i in starts[0] for j in starts[1]])
        assert np.all(nets[..., 3] > 0)
        return nets

    def solve(self, xyz, guess):
        # Box-constrained least squares in normalized native UV. Try the
        # interior step and optima on the edges when it leaves the box.
        uv = np.clip(guess, 0.0, 1.0).copy()
        h = self.f(uv)
        delta = cart(h) - xyz
        sq = dot(delta, delta)
        active = np.where(sq > self.eps**2)[0]
        for it in range(32):
            if not len(active):
                break
            x = uv[active]
            q = h[active]
            d = delta[active]
            base = cart(q)
            a, b = [self.f(x, nu=nu) for nu in ((1, 0), (0, 1))]
            a = (a[:, :3] - base * a[:, 3:]) / q[:, 3:]
            b = (b[:, :3] - base * b[:, 3:]) / q[:, 3:]
            aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
            au, bv = -dot(a, d), -dot(b, d)
            det = aa * bb - ab * ab
            singular = det <= 1e-15 * aa * bb
            det = np.where(singular, 1.0, det)
            move = np.column_stack(((bb * au - ab * bv) / det, (aa * bv - ab * au) / det))
            trial = x + move
            edge = singular | (trial < 0).any(1) | (trial > 1).any(1)
            if np.any(edge):
                z = np.flatnonzero(edge)
                u, v = x[z].T
                moves = []
                for du in (-u, 1 - u, np.zeros_like(u)):
                    dv = np.clip((bv[z] - ab[z] * du) / np.maximum(1e-200, bb[z]), -v, 1 - v)
                    moves.append(np.stack((du, dv), 1))
                for dv in (-v, 1 - v, np.zeros_like(v)):
                    du = np.clip((au[z] - ab[z] * dv) / np.maximum(1e-200, aa[z]), -u, 1 - u)
                    moves.append(np.stack((du, dv), 1))
                m = np.stack(moves, 1)
                resid = d[z, None, :] + a[z, None, :] * m[:, :, [0]] + b[z, None, :] * m[:, :, [1]]
                best = np.argmin(dot(resid, resid), axis=1)
                move[z] = m[np.arange(len(z)), best]
            good = np.max(abs(move), axis=1) > 1.0e-15
            active = active[good]
            move = move[good]
            if not len(active):
                break
            x = uv[active]
            new = np.clip(x + move, 0.0, 1.0)
            nh = self.f(new)
            dd = cart(nh) - xyz[active]
            ns = dot(dd, dd)
            for _ in range(7):
                bad = ns >= sq[active]
                if not bad.any():
                    break
                new[bad] = (new[bad] + x[bad]) * 0.5
                nh[bad] = self.f(new[bad])
                dd[bad] = cart(nh[bad]) - xyz[active[bad]]
                ns[bad] = dot(dd[bad], dd[bad])
            prev = sq[active]
            improve = ns < prev
            ix = active[improve]
            uv[ix] = new[improve]
            h[ix] = nh[improve]
            delta[ix] = dd[improve]
            sq[ix] = ns[improve]
            keep = improve & (ns > self.eps**2) & ((prev - ns) > 1.0e-12 * prev)
            active = active[keep]
        return np.sqrt(sq), uv

    def distance(self, xyz, seed=None):
        tree, grid = self.tree
        nearest = grid[tree.query(xyz)[1]]
        known = seed is not None
        original = np.clip((seed - self.lo) / self.span, 0.0, 1.0) if known else nearest
        best, uv = self.solve(xyz, original)
        if known:
            # A second, unrelated start handles seam or collapsed parameters.
            test = np.flatnonzero(best > self.eps * 4)
            if len(test):
                ds, us = self.solve(xyz[test], nearest[test])
                mask = ds < best[test]
                ids = test[mask]
                best[ids] = ds[mask]
                uv[ids] = us[mask]
        if not known:
            # Folds can hide the right sheet from the closest coarse grid point.
            # Only relevant when an API supplies no pcurves (GeomAPI_IntSS).
            for off in (1, -1, 4, -4, 16, -16, 64, -64):
                totry = np.flatnonzero(best > max(1e-7, self.eps * 16))
                if not len(totry):
                    break
                trial = uv[np.clip(totry + off, 0, len(xyz) - 1)]
                ds, us = self.solve(xyz[totry], trial)
                good = ds < best[totry]
                ids = totry[good]
                best[ids] = ds[good]
                uv[ids] = us[good]
            bad = np.flatnonzero(best > max(1e-7, self.eps * 16))
            if len(bad):
                k = 12
                alt = grid[tree.query(xyz[bad], k=k)[1]].reshape(-1, 2)
                ds, us = self.solve(np.repeat(xyz[bad], k, 0), alt)
                pick = np.arange(len(bad)) * k + np.argmin(ds.reshape(-1, k), axis=1)
                good = ds[pick] < best[bad]
                ids = bad[good]
                best[ids] = ds[pick[good]]
                uv[ids] = us[pick[good]]
        return best, uv

    def lower(self, target, uv, threshold, cap=120000):
        """Conservative numerical witness. All leaves must exclude threshold."""
        foot = self.at(uv[None, :])[0]
        delta = target - foot
        if norm(delta) < threshold:
            return 0.0, 0
        unit = delta / norm(delta)

        def bound(net):
            dx = target - cart(net)
            corners = np.maximum(dx.min(axis=(-2, -3)), -dx.max(axis=(-2, -3)))
            return np.maximum(norm(np.maximum(0.0, corners)), (dx @ unit).min(axis=(-1, -2))) - self.eps * 64

        nets = self.nets
        bounds = bound(nets)
        ids = np.flatnonzero(bounds <= threshold)
        best = bounds[bounds > threshold].min(initial=np.inf)
        q = [(nets[i], 0) for i in ids]
        count = len(nets)
        while q:
            if count > cap:
                return 0.0, count
            n, t = q.pop()
            if t >= 70:
                return 0.0, count
            pts = cart(n)
            lens = [np.max(norm(np.diff(pts, axis=i))) for i in [0, 1]]
            for seg in split(n, int(lens[1] > lens[0])):
                count += 1
                val = bound(seg)
                if val <= threshold:
                    q.append((seg, t + 1))
                else:
                    best = min(best, val)
        return best, count


class Curve:
    def __init__(self, data):
        t = np.array(data["knots"])
        p = np.array(data["control_points"])
        w = data["weights"]
        w = np.ones(len(p)) if w is None else np.array(w)
        assert np.all(w > 0) and data["kind"] == "bspline"
        self.lo, self.hi = data["interval"]
        self.span = self.hi - self.lo
        self.t = (t - self.lo) / self.span
        self.f = BSpline(self.t, to_hom(p, w), data["degree"], extrapolate=False)
        expected = np.asarray(data["samples"])
        self.check = np.max(norm(self.at(np.linspace(0, 1, len(expected))) - expected))
        assert self.check <= 1e-7, self.check

    def at(self, t):
        return cart(self.f(t))

    def grid(self, n=16):
        return parameter_grid(np.clip(self.t, 0, 1), n, 257)

    def distance(self, xyz):
        # Point to exact output spline, using several parameter-space starts.
        ts = self.grid(12)
        ps = self.at(ts)
        k = min(3, len(ts))
        near = cKDTree(ps).query(xyz, k=k)[1]
        q = ts[near].reshape(-1)
        x = np.repeat(xyz, k, 0)
        h = self.f(q)
        d = cart(h) - x
        for _ in range(18):
            tangent = self.f(q, nu=1)
            der = (tangent[:, :3] - cart(h) * tangent[:, 3:]) / h[:, 3:]
            s = -dot(d, der) / np.maximum(1e-80, dot(der, der))
            tnew = np.clip(q + s, 0, 1)
            hnew = self.f(tnew)
            dn = cart(hnew) - x
            keep = dot(dn, dn) < dot(d, d)
            if not keep.any():
                break
            q[keep] = tnew[keep]
            h[keep] = hnew[keep]
            d[keep] = dn[keep]
        return norm(d).reshape(-1, k).min(1)


def measures(values):
    if not len(values):
        return None
    return dict(
        n=len(values),
        p50=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        worst=float(np.max(values)),
    )


def profile(c, subdiv=16):
    b = c["xyz"]
    vertices = None
    if b["kind"] == "bspline":
        curve = Curve(b)
        grid = curve.grid(subdiv)
        xyz = curve.at(grid)
        uv = []
        check = curve.check
        for k in ["uv1", "uv2"]:
            p = c.get(k)
            if p is None:
                uv.append(None)
            else:
                uvc = Curve(p)
                uv.append(uvc.at(grid)[:, :2])
                check = max(check, uvc.check)
        return xyz, uv, grid, vertices, check
    if b["kind"] != "polyline":
        raise ValueError(
            "This native curve has no reconstructable B-spline. Do not score a sampled surrogate."
        )
    x = np.array(b["samples"])
    uv = np.array(c["stuv"])

    def fill(a):
        if len(a) < 2:
            return a
        grid = (np.arange(subdiv) / subdiv)[None, :, None]
        return np.vstack(
            [(a[:-1, None] + grid * (a[1:, None] - a[:-1, None])).reshape(-1, a.shape[1]), a[-1]]
        )

    xyz = fill(x)
    uv = fill(uv)
    vertices = (np.arange(len(xyz)) % subdiv) == 0
    return xyz, [uv[:, :2], uv[:, 2:]], np.linspace(0, 1, len(xyz)), vertices, 0.0


def audit(key, engine, surfaces, data, raw, subdiv=64):
    tol = data["tol"]
    records = []
    misses = []
    check = 0.0
    nodes = raw.get("nodes", [])
    global_errors = []
    vertex_errors = []
    for i, c in enumerate(raw["curves"]):
        points, uv, _, isvertex, test = profile(c, subdiv)
        check = max(check, test)
        endpoints = points[[0, -1]].copy()
        length = float(norm(np.diff(points, axis=0)).sum())
        gap = norm(points[-1] - points[0])
        label = c["type"]
        ispoint = label == "touching" or length < 1e-11
        if ispoint:
            points = points[:1]
            uv = [x[:1] if x is not None else None for x in uv]
            if isvertex is not None:
                isvertex = isvertex[:1]
        branch = dict(
            i=i,
            kind=label,
            point=bool(ispoint),
            length=length,
            endpoints=endpoints,
            gap=gap,
            closed=c.get("closed"),
            deviation=c.get("deviation"),
            n=len(points),
            error_by_operand=[],
        )
        if isvertex is not None:
            branch["vertices"] = int(isvertex.sum())
        else:
            branch["poles"] = len(c["xyz"]["control_points"])
            branch["degree"] = c["xyz"]["degree"]
        diff = []
        for j, s in enumerate(surfaces):
            seed = uv[j]
            err, us = s.distance(points, seed)
            peak = np.argmax(err)
            item = dict(upper=err[peak], point=points[peak], normalized_uv=us[peak], probe=int(peak))
            if seed is not None:
                un = (seed - s.lo) / s.span
                valid = ((un >= -2e-10) & (un <= 1 + 2e-10)).all(axis=1)
                item["outside_n"] = int((~valid).sum())
                direct = norm(s.at(np.clip(un, 0.0, 1.0)) - points)
                if isvertex is not None:
                    item["vertex_direct"] = float(np.max(direct[isvertex]))
                    item["vertex_outside_n"] = int((~valid[isvertex]).sum())
                else:
                    item["direct"] = measures(direct[valid])
            if err[peak] > tol:
                # AABB/convex-hull proof of a missed tolerance at the measured witness.
                item["lower"], item["bounds_tested"] = s.lower(points[peak], us[peak], tol)
                misses.append((i, j, item["lower"], item["upper"]))
            diff.append(err)
            branch["error_by_operand"].append(item)
        combined = np.max(diff, axis=0)
        branch["error"] = measures(combined)
        if isvertex is not None:
            branch["vertex_error"] = measures(combined[isvertex])
            vertex_errors.extend(combined[isvertex])
        global_errors.extend(combined)
        records.append(branch)
    aux = []
    for name, q in [("isolated", raw.get("isolated", [])), ("singular", [n["xyz"] for n in nodes])]:
        if not len(q):
            continue
        qq = np.asarray(q)
        ds = np.stack([s.distance(qq)[0] for s in surfaces], 1)
        for p, dist in zip(qq, ds):
            aux.append(dict(type=name, xyz=p, error=dist))
    nondeg = [row for row in records if not row["point"]]
    info = dict(
        case=key,
        engine=engine,
        tol=tol,
        done=raw["ok"],
        times_subdiv=subdiv,
        n_branches=len(nondeg),
        near_ends=sum(r["gap"] <= tol for r in nondeg),
        n_touching=sum(r["kind"] == "touching" for r in records),
        nonempty=bool(records or aux or raw.get("regions")),
        n_isolated=len(raw["isolated"]),
        nodes=[s["kind"] for s in nodes],
        regions=raw.get("regions"),
        tol_reached=raw.get("tol_reached"),
        branches=records,
        aux=aux,
        xyz=measures(global_errors),
        vertex=measures(vertex_errors),
        curve_reconstruction=check,
        overruns=misses,
    )
    if "ends" in data and nondeg:
        expected = np.array(data["ends"])
        endpoints = np.stack([r["endpoints"] for r in nondeg])
        distances = norm(expected[:, None, None] - endpoints)
        info["ends"] = distances.min(axis=(1, 2))
        info["best_single_max"] = np.minimum(
            np.maximum(distances[0, :, 0], distances[1, :, 1]),
            np.maximum(distances[0, :, 1], distances[1, :, 0]),
        ).min()
    if len(nondeg) == 2:
        a, b = [r["endpoints"] for r in nondeg]
        info["join_gaps"] = np.minimum(norm(a - b).max(), norm(a - b[::-1]).max())
    return info
