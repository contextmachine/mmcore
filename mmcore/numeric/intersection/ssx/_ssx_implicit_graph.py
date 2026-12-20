from __future__ import annotations

from math import comb

import numpy as np

from mmcore.numeric._bezier_common import eval_surface, eval_surface_d1
from mmcore.numeric._bern_homog import bernstein_basis_fast
from mmcore.numeric.bern import de_casteljau_split_nd
from mmcore.numeric.intersection.ssx._ssx5_overlap import _surface_chord_error
from mmcore.numeric.intersection.ssx._ssx5_singular import (
    _HULL_MARGIN_K_EPS,
    _normal_product,
    _rational_jacobian_numerator_columns,
    _same_param_product_vec_scalar,
)
from mmcore.numeric.intersection.ssx._ssx_bernstein_clip import (
    clip_residual_box,
    residual_coordinate_scale,
)
from mmcore.numeric.intersection.ssx._ssx_isolines import _surface_speed_bound
from mmcore.numeric.intersection.ssx._ssx_kernels import (
    invert_point,
    regular_station,
    restrict_tensor,
)
from mmcore.numeric.intersection.ssx._ssx_support import (
    collapsed_edges,
    parameter_graph,
    project_uv,
    regular_projection,
)

_EPS = np.finfo(float).eps
_TERMS = tuple((i, j) for i in range(4) for j in range(i, 4))


def _field(surface):
    control = surface.reshape(-1, 4)
    try:
        _, sv, vectors = np.linalg.svd(control, full_matrices=False)
        if sv[-1] <= _HULL_MARGIN_K_EPS * sv[0]:
            return np.array([vectors[-1, i] if j == 3 else 0.0 for i, j in _TERMS])
        columns = [
            _same_param_product_vec_scalar(surface[..., i : i + 1], surface[..., j]).ravel()
            for i, j in _TERMS
        ]
        system = np.column_stack(columns)
        _, sv, vectors = np.linalg.svd(system, full_matrices=len(system) < len(_TERMS))
        if len(sv) == len(_TERMS) and sv[-1] > _HULL_MARGIN_K_EPS * max(system.shape) * sv[0]:
            return None
        return vectors[-1]
    except np.linalg.LinAlgError:
        return None


def _integers(data):
    parts = [float(v).as_integer_ratio() for v in data.ravel()]
    scale = max(q for _, q in parts)
    return [p * (scale // q) for p, q in parts], scale


def _compose(surface, field, frame):
    m, n = surface.shape[0] - 1, surface.shape[1] - 1
    h, a = _integers(surface)
    offsets, scale = _integers(np.r_[frame[0], frame[1]])
    for i in range(0, len(h), 4):
        for j in range(3):
            h[i + j] = h[i + j] * scale - h[i + 3] * offsets[j]
        h[i + 3] *= offsets[3]
    a *= offsets[3]
    f, b = _integers(field)
    q = [[0] * 4 for _ in range(4)]
    for c, (i, j) in zip(f, _TERMS):
        q[i][j] = c
    pts, rows = [], []
    for i, j in np.ndindex(m + 1, n + 1):
        k = 4 * (i * (n + 1) + j)
        w = comb(m, i) * comb(n, j)
        v = [w * x for x in h[k : k + 4]]
        pts.append((i, j, v))
        rows.append((i, j, [sum(c * x for c, x in zip(row, v)) for row in q]))
    out = [[0 for _ in range(2 * n + 1)] for _ in range(2 * m + 1)]
    for i, j, v in pts:
        for k, l, u in rows:
            out[i + k][j + l] += v[0] * u[0] + v[1] * u[1] + v[2] * u[2] + v[3] * u[3]
    denominator = a * a * b
    return np.array(
        [
            [x / (denominator * comb(2 * m, i) * comb(2 * n, j)) for j, x in enumerate(row)]
            for i, row in enumerate(out)
        ]
    )


def _max_norm(net):
    return float(np.max(np.linalg.norm(net, axis=-1)))


def _derivative(net, axis):
    return (net.shape[axis] - 1) * np.diff(net, axis=axis)


def _separate_cap(surface, other, axis, side, anchors, charge):
    reference, du, dv = eval_surface_d1(other, *anchors[1], rational=True)
    normal = np.cross(du, dv)
    length = np.linalg.norm(normal)
    if not length > 0.0:
        return None
    normal /= length

    def height(net):
        return (net[..., :3] / net[..., 3:] - reference) @ normal

    normal *= np.copysign(1.0, np.mean(height(other)))
    scale = max(_max_norm(p[..., :3] / p[..., 3:]) for p in (surface, other))
    guard = _HULL_MARGIN_K_EPS * (sum(surface.shape[:2]) + sum(other.shape[:2])) * scale
    if not charge(other.size):
        return None
    floor = (
        min(
            float(np.min(height(piece)))
            for piece in de_casteljau_split_nd(other, axis=0, t=anchors[1][0])
        )
        - guard
    )
    free = 1 - axis
    for level in range(1, np.finfo(float).nmant):
        width = 2.0**-level
        if not charge(surface.size):
            return None
        cap = de_casteljau_split_nd(surface, axis=axis, t=1.0 - width if side else width)[side]
        pending = list(de_casteljau_split_nd(cap, axis=free, t=anchors[0][free]))
        for _ in range(np.finfo(float).nmant):
            if not pending or not charge(1):
                break
            piece = pending.pop()
            values = np.moveaxis(height(piece), free, 0)
            if np.max(values) + guard < floor:
                continue
            if np.max(values[[0, -1]]) + guard >= floor:
                pending.append(piece)
                break
            pending.extend(de_casteljau_split_nd(piece, axis=free, t=0.5))
        if not pending:
            return (0.0, 1.0 - width) if side else (width, 1.0)
    return None


def _active_rectangle(a, b, anchors, charge, atol):
    box = [(0.0, 1.0), (0.0, 1.0)]
    for axis, side in collapsed_edges(a, atol):
        region = _separate_cap(a, b, axis, side, anchors, charge)
        if region is None:
            return None
        box[axis] = max(box[axis][0], region[0]), min(box[axis][1], region[1])
    if any(low >= high for low, high in box):
        return None
    restricted = restrict_tensor(a, box)
    graph = parameter_graph(b, ((0.0, 1.0), (0.0, 1.0))).reshape(-1, 6)
    try:
        direction = np.linalg.lstsq(graph[:, :4], graph[:, 5], rcond=None)[0][:3]
    except np.linalg.LinAlgError:
        return None
    if not np.linalg.norm(direction) > 0.0:
        return None
    direction /= np.linalg.norm(direction)
    x = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
    basis = np.array([x, np.cross(direction, x), direction])
    tight, stats = clip_residual_box(
        restricted, b, source_scale=residual_coordinate_scale(a, b), projection=basis, charge=charge
    )
    if tight is None or not stats["valid"] or stats["denied"]:
        return None
    return restricted, tight[3]


def _gradient_limits(a, b, fa, active):
    weight = active[..., 3]
    min_w = float(np.min(a[..., 3]))
    max_w = float(np.max(weight))
    if not min_w > 0.0:
        return None
    du, dv = _rational_jacobian_numerator_columns(active)
    normal = _normal_product(du, dv)
    axis = normal.mean(axis=(0, 1))
    norm = float(np.linalg.norm(axis))
    if not norm > 0.0:
        return None
    controls = normal.reshape(-1, 3)
    lower = max(
        np.min(controls @ (axis / norm)),
        np.max(controls.min(axis=0)),
        -np.min(controls.max(axis=0)),
    )
    area = lower - _HULL_MARGIN_K_EPS * _max_norm(normal)
    if not area > 0.0:
        return None
    peak = float(np.max(abs(fa))) * (1.0 + _HULL_MARGIN_K_EPS)
    error = peak / (min_w * min_w)
    bounds = [
        (
            np.max(abs(_derivative(fa, i)))
            + (fa.shape[i] - 1) * _HULL_MARGIN_K_EPS * peak
            + 2.0 * error * max_w * np.max(abs(_derivative(weight, i)))
        )
        for i in (0, 1)
    ]
    slope = (bounds[0] * _max_norm(dv) + bounds[1] * _max_norm(du)) / area
    bw = b[..., 3]
    columns = _rational_jacobian_numerator_columns(b)
    threshold = [
        slope * _max_norm(columns[j]) + 2.0 * error * np.max(bw) * np.max(abs(_derivative(bw, j)))
        for j in (0, 1)
    ]
    return error * np.max(bw) ** 2, threshold


def _prove_direction(a, b, fa, fb, active, interval, charge):
    limits = _gradient_limits(a, b, fa, active)
    if limits is None:
        return False
    limit, (_, threshold) = limits
    derivative = _derivative(fb, 1)
    domain = ((0.0, 1.0), interval)
    p = restrict_tensor(fb, domain)
    d = restrict_tensor(derivative, domain)
    if np.max(abs(d)) <= threshold:
        return False
    scale = float(np.max(abs(fb)))
    perturbation = 2.0 * (fb.shape[1] - 1) * scale
    pending = [(p, d, 0)]
    units = (p.size + d.size + 127) // 128
    for _ in range(8 * np.finfo(float).nmant):
        if not pending:
            return True
        if not charge(units):
            return False
        p, d, depth = pending.pop()
        gamma = 8.0 * (depth + 2) * sum(fb.shape) * _EPS
        off = limit + gamma * scale
        if p.min() > off or p.max() < -off:
            continue
        required = threshold * (1.0 + gamma) + gamma * perturbation
        if d.min() > required or d.max() < -required:
            continue
        variation = [
            max(
                np.max(abs(np.diff(p, axis=k))),
                np.max(abs(np.diff(d, axis=k))) if d.shape[k] > 1 else 0.0,
            )
            for k in (0, 1)
        ]
        if max(variation) <= gamma * scale:
            return False
        axis = int(np.argmax(variation))
        halves = [de_casteljau_split_nd(net[..., None], axis=axis, t=0.5) for net in (p, d)]
        pending.extend((v[..., 0], w[..., 0], depth + 1) for v, w in zip(*halves))
    return False


def _predict(field, s, interval):
    values = bernstein_basis_fast(field.shape[0] - 1, s) @ field
    degree = len(values) - 1
    lo, hi = interval

    def sign(t):
        return float(bernstein_basis_fast(degree, t) @ values) > 0.0

    left = sign(lo)
    if left == sign(hi):
        return None
    for _ in range(np.finfo(float).nmant // 2):
        mid = 0.5 * (lo + hi)
        if sign(mid) == left:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class _Inconclusive(Exception):
    pass


def _trace(a, b, originals, endpoints, field, interval, anchors, atol, step, charge):
    from mmcore.numeric.intersection.ssx._bez_ssx5 import (
        _ssx_correct_fixed_multiplicity,
        _strict_ssx_root_tol,
    )

    strict = min(atol, _strict_ssx_root_tol(a, b))
    chord = np.array([eval_surface(a, *q[:2], rational=True) for q in anchors])
    delta = chord[1] - chord[0]
    length2 = float(delta @ delta)
    if not length2 > 0.0 or not step > 0.0:
        return None
    max_speed = max(_surface_speed_bound(source, i) for source in (a, b) for i in (0, 1))
    parameter_limit = min(np.sqrt(_EPS), atol / (16.0 * max_speed)) if max_speed > 0.0 else 0.0
    saved = {}
    start, stop = endpoints[:, 2]
    if not start < stop:
        return None

    def station(s):
        if s in saved:
            return saved[s]
        if not charge(max(1, (a.size + b.size + 15) // 16)):
            raise _Inconclusive
        q = None
        if s == start or s == stop:
            seed = endpoints[int(s == stop)]
        else:
            t = _predict(field, s, interval)
            if t is None:
                raise _Inconclusive
            p = eval_surface(b, s, t, rational=True)
            frac = np.clip(float((p - chord[0]) @ delta) / length2, 0.0, 1.0)
            seed = (1.0 - frac) * anchors[0] + frac * anchors[1]
            seed[2], seed[3] = s, t
            trial = seed.copy()
            trial[:2] = invert_point(a, p, trial[:2], 8)[:2]
            q = regular_station(*originals, trial, 2, parameter_limit)
            if q is not None:
                delta_p = eval_surface(a, *q[:2], rational=True) - eval_surface(
                    b, *q[2:], rational=True
                )
                if not np.linalg.norm(delta_p) <= strict or not interval[0] <= q[3] <= interval[1]:
                    q = None
            if q is None:
                project_uv(a, seed[:2], p)
        if q is None:
            q = _ssx_correct_fixed_multiplicity(
                *originals, seed, 2, s, rational=True, max_iter=12, require_convergence=True
            )
        if (
            q is None
            or not np.all((0.0 <= q) & (q <= 1.0))
            or not interval[0] <= q[3] <= interval[1]
        ):
            raise _Inconclusive
        x, au, av = eval_surface_d1(a, *q[:2], rational=True)
        y, bs, _ = eval_surface_d1(b, *q[2:], rational=True)
        if not np.linalg.norm(x - y) <= strict:
            raise _Inconclusive
        vertex = q, 0.5 * (x + y), float(np.cross(au, av) @ bs)
        saved[s] = vertex
        return vertex

    def validate(left, middle, right):
        q, x, _ = left
        p, y, _ = right
        _, z, _ = middle
        w = y - x
        size = float(w @ w)
        if not 0.0 < size <= step * step:
            return False
        frac = np.clip(float((z - x) @ w) / size, 0.0, 1.0)
        if not np.linalg.norm(x + frac * w - z) <= 0.5 * atol:
            return False
        return (
            _surface_chord_error(a, q[:2], p[:2], (x, y)) <= 0.5 * atol
            and _surface_chord_error(b, q[2:], p[2:], (x, y)) <= 0.5 * atol
        )

    try:
        left, right = station(start), station(stop)
        split = 0.5 * (start + stop)
        if (left[2] > 0.0) != (right[2] > 0.0) and np.linalg.norm(
            left[1] - right[1]
        ) < 0.5 * np.sqrt(length2):
            lo, hi = start, stop
            for _ in range(np.finfo(float).nmant):
                mid = 0.5 * (lo + hi)
                if not lo < mid < hi:
                    break
                if (station(mid)[2] > 0.0) == (left[2] > 0.0):
                    lo = mid
                else:
                    hi = mid
            split = 0.5 * (lo + hi)
        knots = [start, split, stop] if start < split < stop else [start, stop]
        pending = list(zip(knots, knots[1:]))[::-1]
        path = [left]
        while pending:
            lo, hi = pending.pop()
            mid = 0.5 * (lo + hi)
            if not lo < mid < hi:
                return None
            if validate(station(lo), station(mid), station(hi)):
                path.append(station(hi))
            else:
                pending.extend(((mid, hi), (lo, mid)))
    except (ArithmeticError, _Inconclusive, ValueError):
        return None
    return np.array([v[0] for v in path]), np.array([v[1] for v in path])


def _bands(endpoints, interval, fa, fb, a, b):
    ordered = endpoints[np.argsort(endpoints[:, 3])]
    cuts = [interval[0]]
    error = np.max(abs(fa)) * (np.max(b[..., 3]) / np.min(a[..., 3])) ** 2
    clearance = error + _HULL_MARGIN_K_EPS * fb.shape[1] * np.max(abs(fb))
    for j in range(2, len(ordered), 2):
        t = 0.5 * (ordered[j - 1, 3] + ordered[j, 3])
        if not cuts[-1] < t < interval[1]:
            return
        values = fb @ bernstein_basis_fast(fb.shape[1] - 1, t)
        if not (np.min(values) > clearance or np.max(values) < -clearance):
            return
        cuts.append(t)
    cuts.append(interval[1])
    for j, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        pair = ordered[2 * j : 2 * j + 2]
        yield pair[np.argsort(pair[:, 2])], (lo, hi)


class ImplicitPair:
    def __init__(self, surfaces, originals, frame, charge):
        self.surfaces = surfaces
        self.originals = originals
        self.frame = frame
        self.charge = charge
        self.fields = {}
        self.forms = {}
        self.derivatives = {}

    def on_surface(self, index):
        if index in self.fields:
            return self.fields[index]
        self.fields[index] = None
        a, b = self.surfaces[1 - index], self.surfaces[index]
        if max(*a.shape[:2], *b.shape[:2]) > 9 or not self.charge(a.size):
            return None
        field = _field(a)
        if field is None or not np.isfinite(field).all():
            return None
        if not self.charge((a.size // 4) ** 2 + (b.size // 4) ** 2):
            return None
        fa = _compose(self.originals[1 - index], field, self.frame)
        fb = _compose(self.originals[index], field, self.frame)
        if np.isfinite(fa).all() and np.isfinite(fb).all():
            self.fields[index] = fa, fb
            matrix = np.zeros((4, 4))
            for value, (i, j) in zip(field, _TERMS):
                matrix[i, j] = value
            self.forms[index] = matrix + matrix.T
        return self.fields[index]

    def transverse(self, index, inverse):
        direction = np.cross(*inverse[:3].T)
        linear = self.forms[index][:, :3] @ direction
        low, high = np.inf, -np.inf
        for surface in self.surfaces:
            values = surface @ linear
            pad = _HULL_MARGIN_K_EPS * np.max(abs(surface) @ abs(linear))
            low, high = min(low, values.min() - pad), max(high, values.max() + pad)
        return low > 0.0 or high < 0.0

    def field_resolution(self, index, scale):
        bounds = []
        for source, net in zip(self.originals, self.surfaces):
            gradient = np.max(abs(net @ self.forms[index][:, :3]), axis=(0, 1))
            steps = np.max(abs(np.spacing(source[..., :3])), axis=(0, 1)) / self.frame[1]
            bounds.append(float(steps @ gradient))
        return min(_HULL_MARGIN_K_EPS, 16.0 * _EPS + sum(bounds) / scale)

    def _directions(self, i):
        if i not in self.derivatives:
            self.derivatives[i] = []
            field = self.on_surface(i)
            if field is not None:
                a, b = self.surfaces[1 - i], self.surfaces[i]
                fa, fb = field
                limits = _gradient_limits(a, b, fa, a)
                if limits is not None:
                    _, threshold = limits
                    pad = _HULL_MARGIN_K_EPS * sum(fb.shape) * np.max(abs(fb))
                    self.derivatives[i] = [
                        (_derivative(fb, j), threshold[j] + 2 * fb.shape[j] * pad) for j in (0, 1)
                    ]
        return self.derivatives[i]

    def regular(self, box, active):
        region = np.asarray(box)
        bounds = region[:, :1] + np.asarray(active) * (region[:, 1:] - region[:, :1])
        for i in (0, 1):
            for d, tolerance in self._directions(i):
                if not self.charge((d.size + 127) // 128):
                    return False
                values = restrict_tensor(d, np.clip(bounds[2 * i : 2 * i + 2], 0.0, 1.0))
                if np.min(values) > tolerance or np.max(values) < -tolerance:
                    return True
        return False


def _direction(pair_data, anchors, crossings, first_axis, atol, step):
    surfaces, originals, charge = pair_data.surfaces, pair_data.originals, pair_data.charge
    owner, axis = divmod(first_axis, 2)
    field = pair_data.on_surface(owner)
    if field is None:
        return None
    fa, fb = field
    a, b = surfaces[1 - owner], surfaces[owner]
    raw_a, raw_b = originals[1 - owner], originals[owner]
    if axis:
        b = b.swapaxes(0, 1)
        raw_b = raw_b.swapaxes(0, 1)
        fb = fb.T
    if not all(regular_projection(p, collapsed_edges(p, atol)) for p in (a, b)):
        return None
    indices = [2 - 2 * owner, 3 - 2 * owner, first_axis, first_axis ^ 1]
    endpoints = np.asarray([q for _, _, q in crossings])[:, indices]
    paired = anchors[:, indices] if anchors is not None else endpoints
    midpoint = paired.mean(axis=0).reshape(2, 2)
    rectangle = _active_rectangle(a, b, midpoint, charge, atol)
    if rectangle is None:
        return None
    active, interval = rectangle
    if not _prove_direction(a, b, fa, fb, active, interval, charge):
        return None
    paths = []
    for pair, band in _bands(endpoints, interval, fa, fb, a, b):
        path = _trace(
            a,
            b,
            (raw_a, raw_b),
            pair,
            fb,
            band,
            paired if anchors is not None else pair,
            atol,
            step,
            charge,
        )
        if path is None:
            return None
        paths.append((path[0][:, np.argsort(indices)], path[1]))
    return paths if len(paths) * 2 == len(crossings) else None


def trace_graph(pair, anchors, crossings, atol, step):
    if not crossings or len(crossings) % 2 or (anchors is not None and len(crossings) != 2):
        return None
    axes = sorted(set(k for k, _, _ in crossings))
    for axis in axes:
        if not pair.charge(sum(p.size for p in pair.surfaces)):
            return None
        paths = _direction(pair, anchors, crossings, axis, atol, step)
        if paths:
            return paths
    return None


def boundary_sections(sources, tol, budget, limit, cap, box):
    from mmcore.numeric.intersection.csx._hybrid import exact, refine
    from mmcore.numeric.intersection.csx._hybrid.native import REASONS, Target

    faces = sum((lo == 0.0) + int(hi == 1.0) for lo, hi in box)
    if (
        budget.max_csx_calls - budget.csx_calls < faces
        or limit < 1
        or cap < 1
        or any(min(net.shape[:2]) < 2 or max(net.shape[:2]) > 9 for net in sources)
    ):
        return None
    roots = []
    for owner in (0, 1):
        a, b = sources[owner], sources[1 - owner]
        if not budget.charge_cells(b.size, "implicit_graph"):
            return None
        try:
            target = Target(b, tol)
        except ArithmeticError:
            return None
        for axis in (0, 1):
            for side in (0, 1):
                lo, hi = box[2 * owner + axis]
                if not lo <= side <= hi:
                    continue
                if not budget.charge_csx_call():
                    return None
                edge = np.take(a, -side, axis=axis)
                allowance = min(limit, budget.remaining_cells)
                points, info = target.test(edge, cad=False, limit=allowance, cap=cap, depth=24)
                if not budget.charge_cells(info["work"], "csx"):
                    return None
                if points is None and REASONS[info["reason"]] == "unresolved":
                    work = exact.Work(min(4096, allowance - info["work"]))
                    try:
                        points, _ = refine.isolate(
                            edge, b, target, info, work, cap, work.remaining, cad=False, depth=24
                        )
                    except (exact.Unknown, exact.Exhausted, ArithmeticError):
                        return None
                    finally:
                        budget.charge_cells(work.processed, "csx")
                if points is None:
                    return None
                for t, u, v in points[:, :3]:
                    q = np.empty(4)
                    q[2 * owner + axis] = side
                    q[2 * owner + 1 - axis] = t
                    q[2 - 2 * owner : 4 - 2 * owner] = u, v
                    roots.append((2 * owner + axis, side, q))
    return roots


def implicit_point_cover(pair, q, xyz, atol, ptol):
    from mmcore.numeric.intersection.ssx._ssx_kernels import contract_residual

    surfaces, charge = pair.surfaces, pair.charge
    if not all(regular_projection(p, []) for p in surfaces):
        return False
    for i, patch in enumerate(surfaces):
        target = surfaces[1 - i]
        field = pair.on_surface(i)
        if field is None:
            return False
        fa, fb = field
        margin = np.max(abs(fa)) * (np.max(patch[..., 3]) / np.min(target[..., 3])) ** 2
        margin += _HULL_MARGIN_K_EPS * sum(fb.shape) * np.max(abs(fb))
        unit = (3 * fb.size + 127) // 128
        if not np.isfinite(margin) or not np.max(abs(fb)) > margin:
            return False
        j = 2 * i
        uv = q[j : j + 2]
        for x in ((0.0, uv[0]), (uv[0], 1.0)):
            for y in ((0.0, uv[1]), (uv[1], 1.0)):
                if not charge(unit):
                    return False
                part = restrict_tensor(fb, (x, y))
                values = np.zeros(part.shape + (1, 1, 3))
                values[:, :, 0, 0, 0] = part
                stats = dict(passes=0, axes=0, work=0, denied=False)
                bounds = contract_residual(
                    values, margin, np.finfo(float).nmant, None, charge, unit, stats
                )
                if stats["denied"]:
                    return False
                if bounds is None:
                    continue
                box = np.array((x, y))
                active = box[:, :1] + np.asarray(bounds[:2]) * (box[:, 1:] - box[:, :1])
                if np.any(abs(active - uv[:, None]) > ptol[j : j + 2, None]):
                    return False
                piece = restrict_tensor(patch, active)
                points = piece[..., :3] / piece[..., 3:]
                pad = _HULL_MARGIN_K_EPS * max(np.max(abs(points)), np.max(abs(xyz)))
                if not _max_norm(points - xyz) + pad <= atol:
                    return False
    return True
