from __future__ import annotations

import numpy as np

from mmcore.numeric._bezier_common import eval_surface
from mmcore.numeric._bern_homog import bernstein_basis_fast
from mmcore.numeric.bern import de_casteljau_split_nd
from mmcore.numeric.intersection.ssx._ssx5_singular import _HULL_MARGIN_K_EPS, _product_weights
from mmcore.numeric.intersection.ssx._ssx_deflation import factor_field
from mmcore.numeric.intersection.ssx._ssx_implicit_graph import _derivative, _gradient_limits
from mmcore.numeric.intersection.ssx._ssx_isolines import _surface_speed_bound
from mmcore.numeric.intersection.ssx._ssx_kernels import chord_bounds, restrict_tensor
from mmcore.numeric.intersection.ssx._ssx_polyline import point_matches_polyline
from mmcore.numeric.intersection.ssx._ssx_projection import ProjectedChart, aligned_projection
from mmcore.numeric.intersection.ssx._ssx_substrate import SSXBranch
from mmcore.numeric.intersection.ssx._ssx_support import parameter_graph, regular_projection

_EPS = np.finfo(float).eps


class _Decline(Exception):
    pass


def _value(net, q):
    return float(
        bernstein_basis_fast(len(net) - 1, q[0])
        @ net
        @ bernstein_basis_fast(net.shape[1] - 1, q[1])
    )


def _stationary(field, box, slack, allowance):
    if min(field.shape) < 3:
        return None
    du, dv = (_derivative(field, i) for i in (0, 1))
    uu, vv, uv = _derivative(du, 0), _derivative(dv, 1), _derivative(du, 1)
    curvature = max(min(uu.min(), vv.min()), -max(uu.max(), vv.max())) - np.max(abs(uv))
    if not curvature > _HULL_MARGIN_K_EPS * np.max(abs(field)):
        return None
    q = np.full(2, 0.5)
    for _ in range(12):
        cross = _value(uv, q)
        h = [[_value(uu, q), cross], [cross, _value(vv, q)]]
        step = np.linalg.solve(h, [_value(du, q), _value(dv, q)])
        q = np.clip(q - step, 0.0, 1.0)
        if np.max(abs(step)) <= _HULL_MARGIN_K_EPS:
            break
    gap = abs(_value(field, q)) + abs(_value(du, q)) + abs(_value(dv, q))
    radius = np.sqrt(2.0 * (slack + gap) / curvature)
    widths = np.ptp(box, axis=1)
    if not (
        gap <= slack
        and np.all((q > radius) & (q < 1.0 - radius))
        and np.max(widths) * radius < allowance
    ):
        return None
    return box[:, 0] + q * widths


def _separate(g, rest, error, allowance, depth, spend):
    gmin, rmin = np.inf, np.inf
    pending = [(g, rest, 0)]
    while pending:
        spend(1)
        a, b, level = pending.pop()
        x = _signed_min(a) - _HULL_MARGIN_K_EPS
        y = _signed_min(b) - _HULL_MARGIN_K_EPS * np.max(abs(rest))
        if y > error / allowance**2 and y >= x * x:
            rmin = min(rmin, y)
            continue
        if x > np.sqrt(error / allowance):
            gmin = min(gmin, x)
            continue
        if y > error / allowance**2:
            rmin = min(rmin, y)
            continue
        if level >= 2 * depth:
            raise _Decline
        axis = level % 2
        left = de_casteljau_split_nd(a[..., None], axis=axis, t=0.5)
        right = de_casteljau_split_nd(b[..., None], axis=axis, t=0.5)
        pending.extend((u[..., 0], v[..., 0], level + 1) for u, v in zip(left, right))
    return gmin, rmin


def _components(field, residual, threshold, allowance, depth, spend, resolution):
    factor = factor_field(field, spend, resolution)
    if factor is None:
        yield field, residual + _HULL_MARGIN_K_EPS, threshold, "transversal", np.inf
        return
    g, rest, error, constant = factor
    uncertainty = residual + error + 2.0 * _EPS
    if abs(constant) > uncertainty:
        coefficient = float(rest[0, 0])
        if coefficient == 0.0:
            raise _Decline
        if constant * coefficient > 0.0:
            return
        radius = np.sqrt(-constant / coefficient)
        lower = np.sqrt((abs(constant) - uncertainty) / abs(coefficient))
        gap = uncertainty / ((lower + radius) * abs(coefficient))
        limit = (threshold + 2.0 * max(field.shape) * uncertainty) / (
            2.0 * abs(coefficient) * lower
        )
        for level in (-radius, radius):
            yield g - level, gap + _HULL_MARGIN_K_EPS, limit, "transversal", radius
        return
    slack = uncertainty + abs(constant) + 14.0 * _EPS
    gmin, rmin = _separate(g, rest, slack, allowance, depth, spend)
    if np.isfinite(rmin):
        yield (
            g,
            np.sqrt(slack / rmin),
            np.full(2, _HULL_MARGIN_K_EPS * sum(g.shape)),
            "tangential",
            np.inf,
        )
    if np.isfinite(gmin):
        slopes = np.array(
            [np.max(abs(_derivative(g, i))) if g.shape[i] > 1 else 0.0 for i in (0, 1)]
        )
        gap = slack / gmin**2
        limit = (threshold + 2.0 * max(field.shape) * slack) / gmin**2 + 2.0 * gap * slopes / gmin
        yield rest, gap, limit, "transversal", np.inf


def _root(values):
    degree = len(values) - 1
    lo, hi = 0.0, 1.0
    left = values[0] > 0.0
    if left == (values[-1] > 0.0):
        raise _Decline
    for _ in range(54):
        t = 0.5 * (lo + hi)
        if (bernstein_basis_fast(degree, t) @ values > 0.0) == left:
            lo = t
        else:
            hi = t
    return 0.5 * (lo + hi)


def _signed_min(values):
    return max(float(values.min()), -float(values.max()))


def _cut(field, axis, side):
    return field[-side] if axis == 0 else field[:, -side]


def _edge_pair(field, width, slack, threshold):
    slopes = [
        _signed_min(_derivative(field, k)) / width[k] if field.shape[k] > 1 else 0.0 for k in (0, 1)
    ]
    dependent = int(np.argmax(slopes))
    if slopes[dependent] <= threshold[dependent]:
        return None
    edges = []
    for axis in (0, 1):
        for side in (0, 1):
            values = _cut(field, axis, side)
            if _signed_min(values) > slack:
                continue
            if min(abs(values[0]), abs(values[-1])) <= slack or values[0] * values[-1] >= 0.0:
                return None
            slope = (len(values) - 1) * _signed_min(np.diff(values)) / width[1 - axis]
            if slope <= threshold[1 - axis]:
                return None
            edges.append((axis, side, slope))
    if len(edges) != 2:
        return None
    return dependent, slopes[dependent], edges


def _cells(field, slack, threshold, max_depth, spend, allowance, contacts):
    pending = [(field, np.array([[0.0, 1.0], [0.0, 1.0]]), 0)]
    ratio = np.sqrt(2.0) - 1.0
    while pending:
        spend(1)
        p, box, depth = pending.pop()
        if _signed_min(p) > slack:
            continue
        widths = np.ptp(box, axis=1)
        cut = _edge_pair(p, widths, slack, threshold)
        if (
            cut is not None
            and slack < allowance * cut[1]
            and all(slack < allowance * edge[2] for edge in cut[2])
        ):
            yield box, p, cut
            continue
        if _signed_min(p[:: max(1, len(p) - 1), :: max(1, p.shape[1] - 1)]) > slack:
            q = _stationary(p, box, slack, allowance)
            if q is not None:
                contacts.append(q)
                continue
        if depth >= 2 * max_depth:
            raise _Decline
        axis = int(np.argmax(widths))
        if np.all((p.min(axis=axis) > slack) | (p.max(axis=axis) < -slack)):
            axis = 1 - axis
        split = box[axis, 0] + ratio * widths[axis]
        if not box[axis, 0] < split < box[axis, 1]:
            raise _Decline
        pieces = de_casteljau_split_nd(p[..., None], axis=axis, t=ratio)
        for side, piece in enumerate(pieces):
            bounds = box.copy()
            bounds[axis, 1 - side] = split
            pending.append((piece[..., 0], bounds, depth + 1))


def _partition(field, slack, threshold, allowance, depth, spend, contacts):
    vertices, boundary, pieces = [], {}, []
    for box, p, (dependent, slope, edges) in _cells(
        field, slack, threshold, depth, spend, allowance, contacts
    ):
        pair = []
        for axis, side, _ in edges:
            xy = box[:, side].copy()
            span = box[1 - axis]
            xy[1 - axis] = span[0] + (span[1] - span[0]) * _root(_cut(p, axis, side))
            key = axis, xy[axis]
            peers = boundary.setdefault(key, [[], []])
            peers[side].append((xy[1 - axis], span, len(vertices)))
            pair.append(len(vertices))
            vertices.append(xy)
        pieces.append((*pair, dependent, slope, box[dependent]))
    representative = list(range(len(vertices)))
    for (_, coord), (left, right) in boundary.items():
        if coord == 0.0 or coord == 1.0:
            continue
        if len(left) != len(right):
            raise _Decline
        for (u, a, i), (v, b, j) in zip(sorted(left), sorted(right)):
            if not (a[0] < v < a[1] and b[0] < u < b[1]):
                raise _Decline
            representative[j] = i
    return vertices, [
        (representative[i], representative[j], d, m, span) for i, j, d, m, span in pieces
    ]


def _diagonal(field, x, y):
    p = restrict_tensor(field, list(zip(np.minimum(x, y), np.maximum(x, y))))
    if x[0] > y[0]:
        p = p[::-1]
    if x[1] > y[1]:
        p = p[:, ::-1]
    weights = _product_weights(*p.shape)
    curve = np.zeros(sum(p.shape) - 1)
    for i, row in enumerate(p * weights):
        curve[i : i + len(row)] += row
    return float(np.max(abs(curve)))


def _between(field, dependent, interval, x, y):
    free = 1 - dependent
    q = 0.5 * (x + y)
    mat = field if dependent else field.T
    values = bernstein_basis_fast(len(mat) - 1, q[free]) @ mat
    lo, hi = interval
    q[dependent] = lo + (hi - lo) * _root(restrict_tensor(values, [interval]))
    return q


def _chain(vertices, pieces, trace, kind):
    neighbors = {}
    for k, (i, j, _, _, _) in enumerate(pieces):
        neighbors.setdefault(i, []).append(k)
        neighbors.setdefault(j, []).append(k)
    if any(len(ids) > 2 for ids in neighbors.values()):
        raise _Decline
    used = set()
    for start in sorted(neighbors, key=lambda x: len(neighbors[x])):
        v = start
        path = []
        while True:
            k = next((idx for idx in neighbors[v] if idx not in used), None)
            if k is None:
                break
            used.add(k)
            i, j, dependent, slope, span = pieces[k]
            other = j if v == i else i
            points = trace(vertices[v], vertices[other], dependent, slope, span)
            path.extend(points[1:] if path else points)
            v = other
        if path:
            yield SSXBranch(curve=tuple(map(np.asarray, zip(*path))), kind=kind, closed=v == start)


def _boundary_remainder(field, edge, offset, surfaces, slack, allowance, atol, depth, spend):
    q, x = edge.curve
    if len(q) < 2 or not edge.overlap:
        raise _Decline
    spend(len(q))
    for axis in (0, 1):
        fixed, running = q[:, offset + axis], q[:, offset + 1 - axis]
        side = int(fixed[0] == 1.0)
        if not (
            np.all(fixed == side)
            and {running[0], running[-1]} == {0.0, 1.0}
            and _signed_min(np.diff(running)) > 0.0
        ):
            continue
        line = np.moveaxis(field, axis, 0)
        if side:
            line = line[::-1]
        error = np.max(abs(line[0]))
        if error > _HULL_MARGIN_K_EPS:
            continue
        degree = len(line) - 1
        rest = line[1:] * (degree / np.arange(1, degree + 1))[:, None]
        if side:
            rest = rest[::-1]
        rest = np.moveaxis(rest, 0, axis)
        g = np.array([side, 1 - side], float)[:, None]
        numerator = slack + error + _HULL_MARGIN_K_EPS
        near, far = _separate(g if axis == 0 else g.T, rest, numerator, allowance, depth, spend)
        if not np.isfinite(near) or numerator / far >= allowance:
            raise _Decline
        touch = _stationary(rest, np.array([[0.0, 1.0], [0.0, 1.0]]), numerator / near, allowance)
        if touch is None:
            raise _Decline
        error = sum(
            chord_bounds(
                p, _product_weights(*p.shape[:2]), q[:, 2 * i : 2 * i + 2], np.ascontiguousarray(x)
            )
            for i, p in enumerate(surfaces)
        )
        if np.max(error) <= 0.5 * atol:
            return touch
    raise _Decline


def _shared_projection(surface, center, inverse, offset, guard):
    graph = parameter_graph(surface, ((0.0, 1.0), (0.0, 1.0)))
    weights = graph[..., 3:]
    projected = (graph[..., :3] / weights[..., :1] - center) @ inverse + offset
    corners = np.rint(projected[(0, -1, 0), (0, 0, -1)])
    transform = corners[1:] - corners[0]
    if not np.array_equal(transform @ transform.T, np.eye(2)):
        return False
    expected = weights[..., 1:] / weights[..., :1] @ transform + corners[0]
    return bool(np.max(abs(expected - projected)) <= guard)


def _implicit_chart(pair, index, crossings, atol, ptol, spend):
    a, b = pair.surfaces[1 - index], pair.surfaces[index]
    if max(b.shape[:2]) > 7 or max(a.shape[:2]) > 9:
        return None
    spend((a.size + b.size + 7) // 8)
    graph = parameter_graph(a, ((0.0, 1.0), (0.0, 1.0))).reshape(-1, 6)
    xyz, params = graph[:, :3] / graph[:, 3:4], graph[:, 4:] / graph[:, 3:4]
    center, offset_uv = xyz.mean(axis=0), params.mean(axis=0)
    inverse = np.linalg.lstsq(xyz - center, params - offset_uv, rcond=_HULL_MARGIN_K_EPS)[0]
    inverse_error = np.max(abs((xyz - center) @ inverse + offset_uv - params))
    guard = _HULL_MARGIN_K_EPS * sum(a.shape[:2])
    if not inverse_error <= guard:
        return None
    projected = (b[..., :3] / b[..., 3:] - center) @ inverse + offset_uv
    if not (projected.min() >= -guard and projected.max() <= 1.0 + guard):
        return None
    if crossings is None and not _shared_projection(b, center, inverse, offset_uv, guard):
        return None
    if not (regular_projection(a, []) and regular_projection(b, [])):
        return None
    composed = pair.on_surface(index)
    if composed is None or not pair.transverse(index, inverse):
        return None
    fa, fb = composed
    scale = np.max(abs(fb))
    limits = _gradient_limits(a, b, fa, a)
    if limits is None or not scale > 0.0 or not np.isfinite(scale):
        return None
    residual, slopes = limits
    slack = residual / scale + _HULL_MARGIN_K_EPS
    if slack >= np.sqrt(_EPS):
        return None
    threshold = np.array(slopes) / scale + _HULL_MARGIN_K_EPS * sum(fb.shape)
    field = fb / scale
    speed = np.array([_surface_speed_bound(b, k) for k in (0, 1)])
    offset = 2 * index
    tolerance = np.minimum(ptol[offset : offset + 2], atol / speed)
    other = np.min(ptol[2 - offset : 4 - offset] / np.linalg.norm(inverse, axis=0))
    allowance = 0.25 * min(np.min(tolerance), other / np.max(speed))
    if not allowance > 0.0:
        return None

    def parameters(q):
        x = eval_surface(b, *q, rational=True)
        uv = (x - center) @ inverse + offset_uv
        if not np.all((-guard <= uv) & (uv <= 1.0 + guard)):
            raise _Decline
        uv = np.clip(uv, 0.0, 1.0)
        return np.concatenate((q, uv) if index == 0 else (uv, q))

    return ProjectedChart(
        field,
        residual / scale,
        threshold,
        speed,
        allowance,
        parameters,
        pair.field_resolution(index, scale),
    )


def _contours(pair, index, crossings, atol, ptol, step, depth, spend, edge, observations):
    from mmcore.numeric.intersection.ssx._bez_ssx5 import SSXSingularity

    if index is None:
        chart = aligned_projection(pair.surfaces, atol, ptol, spend, observations or crossings)
    else:
        chart = _implicit_chart(pair, index, crossings, atol, ptol, spend)
    if chart is None:
        return None
    offset = 2 * index if index is not None else None
    field, speed, allowance = chart.field, chart.speed, chart.allowance
    if chart.local is not None:
        local_blend = _product_weights(*chart.local.shape[:2])

    def point(q):
        z = chart.parameters(q)
        if not np.all((0.0 <= z) & (z <= 1.0)):
            raise _Decline
        x = eval_surface(pair.surfaces[0], *z[:2], rational=True)
        y = eval_surface(pair.surfaces[1], *z[2:], rational=True)
        if not np.linalg.norm(x - y) <= 0.125 * atol:
            raise _Decline
        return z, 0.5 * (x + y)

    blends = [_product_weights(*z.shape[:2]) for z in pair.surfaces]

    def trace(x, y, dependent, slope, interval):
        pending = [(x, y, point(y))]
        path = [point(x)]
        while pending:
            spend(1, sampling=True)
            lo, hi, end = pending.pop()
            q0, x0 = path[-1]
            q1, x1 = end
            if np.linalg.norm(x1 - x0) <= step:
                band = _diagonal(field, lo, hi) + slack
                error = band / slope
                if band < clearance and error * speed[dependent] < atol:
                    params, xyz = np.stack((q0, q1)), np.stack((x0, x1))
                    chord = sum(
                        chord_bounds(net, w, params[:, 2 * i : 2 * i + 2], xyz)[0]
                        for i, (net, w) in enumerate(zip(pair.surfaces, blends))
                    )
                    if chart.local is not None:
                        local_gap = chord_bounds(chart.local, local_blend, np.stack((lo, hi)), xyz)[
                            0
                        ]
                        chord = max(chord, local_gap + chart.drift)
                    if chord + error * speed[dependent] <= atol:
                        path.append(end)
                        continue
            mid = _between(field, dependent, interval, lo, hi)
            if mid[1 - dependent] in (lo[1 - dependent], hi[1 - dependent]):
                raise _Decline
            pending.extend(((mid, hi, end), (lo, mid, point(mid))))
        return path

    branches, touches = [], []
    if offset is not None and edge is None and crossings is not None and len(crossings) >= 2:
        for axis in (0, 1):
            for side in (0, 1):
                if np.max(abs(_cut(field, axis, side))) > _HULL_MARGIN_K_EPS:
                    continue
                uv = np.empty((2, 2))
                uv[:, axis] = side
                uv[:, 1 - axis] = 0.0, 1.0
                ends = tuple(map(np.asarray, zip(*(point(q) for q in uv))))
                count = max(1, int(np.ceil(np.linalg.norm(ends[1][1] - ends[1][0]) / step)))
                spend(count)
                path = tuple(np.linspace(*p, count + 1) for p in ends)
                edge = SSXBranch(curve=path, kind="overlap", overlap=True)
    if edge is None:
        components = list(
            _components(
                field,
                chart.residual,
                chart.threshold,
                allowance,
                depth,
                spend,
                chart.resolution,
            )
        )
        if crossings is None and not any(item[3] == "tangential" for item in components):
            return None
        partitions = [
            _partition(net, band, limit, allowance, depth, spend, touches)
            for net, band, limit, _, _ in components
        ]
        for (field, slack, _, kind, clearance), (vertices, pieces) in zip(components, partitions):
            branches.extend(_chain(vertices, pieces, trace, kind))
    else:
        touches.append(
            _boundary_remainder(
                field, edge, offset, pair.surfaces, chart.residual, allowance, atol, depth, spend
            )
        )
        branches.append(edge)
    endpoints = [
        (q, x)
        for branch in branches
        if not branch.closed
        for q, x in zip(branch.curve[0][[0, -1]], branch.curve[1][[0, -1]])
    ]
    if crossings is None:
        if not endpoints or any(b.kind != "tangential" and not b.closed for b in branches):
            return None
        crossings = []
    elif all(br.kind == "transversal" for br in branches) and len(crossings) != len(endpoints):
        if observations is None or len(observations) != len(endpoints):
            return None
        crossings = observations
    seen = set()
    for hit in crossings:
        if edge is not None:
            spend(len(edge.curve[0]))
            if not point_matches_polyline(hit.stuv, hit.xyz, *edge.curve, ptol, atol):
                return None
            continue
        spend(len(endpoints))
        matches = sorted(
            (max(np.max(abs(hit.stuv - q) / ptol), np.linalg.norm(x - hit.xyz) / atol), i)
            for i, (q, x) in enumerate(endpoints)
        )
        if (
            not matches
            or not matches[0][0] <= 1.0
            or matches[0][1] in seen
            or (len(matches) > 1 and not 2.0 * matches[0][0] < matches[1][0])
        ):
            return None
        seen.add(matches[0][1])
    contacts = []
    for touch in touches:
        q, x = point(touch)
        contacts.append(SSXSingularity("tangent_point", q, x))
    return branches, contacts


def trace_contours(pair, crossings, atol, ptol, step, depth, budget, edge=None, observations=None):
    proposal_limit = budget.remaining_cells // 2

    def spend(n, *, sampling=False):
        nonlocal proposal_limit
        if not sampling and n > proposal_limit:
            raise _Decline
        if not budget.charge_cells(n, "implicit_contour"):
            raise _Decline
        if not sampling:
            proposal_limit -= n
        return True

    if not step > 0.0 or proposal_limit < sum(p.size for p in pair.surfaces):
        return None
    sizes = [k for p in pair.surfaces for k in p.shape[:2]]
    aligned = (
        crossings is not None
        and edge is None
        and min(sizes) >= 3
        and max(sizes) <= 7
        and (not crossings or len(crossings) >= 4)
    )
    for index in (0, 1, None) if aligned else (0, 1):
        try:
            result = _contours(
                pair, index, crossings, atol, ptol, step, depth, spend, edge, observations
            )
        except (ArithmeticError, _Decline, np.linalg.LinAlgError):
            if budget.exhausted:
                return None
            continue
        if result is not None:
            return result
    return None
