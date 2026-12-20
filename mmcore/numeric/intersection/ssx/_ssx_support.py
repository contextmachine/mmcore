from __future__ import annotations

import numpy as np

from mmcore.numeric._bezier_common import eval_surface, eval_surface_d1, geometry_collapsed
from mmcore.numeric.bern import de_casteljau_split_nd
from mmcore.numeric.intersection.ssx._ssx5_overlap import _surface_chord_error
from mmcore.numeric.intersection.ssx._ssx5_singular import (
    _HULL_MARGIN_K_EPS,
    _normal_product,
    _rational_jacobian_numerator_columns,
)

_EPS = np.finfo(float).eps


def _collapsed(edge, scale, atol):
    if geometry_collapsed(edge):
        return True
    motion = np.max(np.linalg.norm(edge - edge[0], axis=1))
    return motion <= min(_HULL_MARGIN_K_EPS * scale, np.sqrt(np.sqrt(_EPS)) * atol)


def collapsed_edges(surface, atol=0.0):
    points = surface[..., :3] / surface[..., 3:]
    scale = np.linalg.norm(np.ptp(points.reshape(-1, 3), axis=0))
    return [
        (axis, side)
        for axis in (0, 1)
        for side in (0, 1)
        if _collapsed(np.take(points, -side, axis=axis), scale, atol)
    ]


def _strict_positive(field, omit):
    values = np.asarray(field)
    scale = float(np.max(np.abs(values)))
    slices = tuple(
        slice(1 if (i, 0) in omit else 0, -1 if (i, 1) in omit else None) for i in (0, 1)
    )
    interior = values[slices]
    return bool(interior.size and np.min(interior) > _HULL_MARGIN_K_EPS * scale)


def regular_projection(surface, edges):
    _, ds, dt = eval_surface_d1(surface, 0.5, 0.5, rational=True)
    basis = np.column_stack((ds, dt))
    try:
        dual = np.linalg.pinv(basis)
    except np.linalg.LinAlgError:
        return False
    cols = _rational_jacobian_numerator_columns(surface)
    normals = _normal_product(*cols)

    def works(rows):
        if not all(
            _strict_positive(cols[i] @ rows[i], [e for e in edges if e[0] != i]) for i in range(2)
        ):
            return False
        return _strict_positive(normals @ np.cross(*rows), edges)

    if works(dual):
        return True
    graph = parameter_graph(surface, ((0.0, 1.0), (0.0, 1.0))).reshape(-1, 6)
    try:
        fit = np.linalg.lstsq(graph[:, :4], graph[:, 4:], rcond=None)[0]
    except np.linalg.LinAlgError:
        return False
    return works(fit[:3].T)


def _lift(net, axis, low=1.0, high=1.0):
    moved = np.moveaxis(net, axis, 0)
    n = len(moved)
    result = np.zeros((n + 1,) + moved.shape[1:])
    a = (np.arange(1, n + 1, dtype=float) / n).reshape((n,) + (1,) * (net.ndim - 1))
    result[:-1] = a[::-1] * (low * moved)
    result[1:] += a * (high * moved)
    return np.moveaxis(result, 0, axis)


def parameter_graph(surface, box):
    h = _lift(_lift(surface, 0), 1)
    w = surface[..., 3]
    uw = _lift(_lift(w, 0, *box[0]), 1)
    vw = _lift(_lift(w, 0), 1, *box[1])
    return np.concatenate((h, uw[..., None], vw[..., None]), axis=2)


def _offset_graph(surface, edges, origin, delta, params):
    net = surface / np.max(surface[..., 3])
    net[..., :3] -= net[..., 3:] * origin
    graph = parameter_graph(net, ((0.0, 1.0), (0.0, 1.0)))
    alpha = (graph[..., :3] @ delta) / float(delta @ delta)
    graph[..., 4:] -= graph[..., 3:4] * params[0] + alpha[..., None] * (params[1] - params[0])
    for axis, side in edges:
        low, high = np.ones(6), np.ones(6)
        (high if side else low)[5 - axis] = 0.0
        graph = _lift(graph, axis, low, high)
    return graph


def _contained(graph, normal, delta, q_step, atol, ptol, slack, charge):
    limit = 4 * (np.finfo(float).nmant + 1)
    cost = (graph.size + 127) // 128
    norm2 = float(delta @ delta)
    scale = max(float(np.max(np.abs(graph[..., :3]))), np.sqrt(norm2))
    min_weight = float(np.min(graph[..., 3]))
    if not min_weight > 0.0:
        return False
    pending = [(graph, 0)]
    while pending:
        if limit <= 0 or not charge(cost):
            return False
        limit -= 1
        tile, depth = pending.pop()
        guard = (depth + 1) * (sum(graph.shape[:2]) + 4) * 16.0 * _EPS / min_weight
        error = guard * scale
        controls = tile.reshape(-1, 6)
        xyz = controls[:, :3] / controls[:, 3:4]
        heights = xyz @ normal
        h_min = float(np.min(heights))
        if h_min > slack + error:
            continue
        if h_min >= error - slack:
            alpha = (xyz @ delta) / norm2
            excess = np.abs(alpha - np.clip(alpha, 0.0, 1.0))
            distances = np.linalg.norm(xyz - np.clip(alpha, 0.0, 1.0)[:, None] * delta, axis=1)
            parameters = np.abs(controls[:, 4:] / controls[:, 3:4]) + excess[:, None] * q_step
            quotient_error = guard + error * q_step / np.sqrt(norm2)
            bounds = np.column_stack((distances + error, parameters + quotient_error))
            inside = heights <= slack + error
            peak = np.max(bounds[inside], axis=0)
            allowed = np.r_[atol, ptol]
            if np.all(peak < allowed):
                if np.all(inside):
                    continue
                t = (slack + error - h_min) / (heights[~inside] - h_min)
                if np.all(peak + t[:, None] * (bounds[~inside] - peak) < allowed):
                    continue
        height = heights.reshape(tile.shape[:2])
        if np.min(height[:: len(tile) - 1, :: tile.shape[1] - 1]) < -slack - error:
            return False
        curvature = [
            np.max(np.abs(np.diff(height, n=2, axis=i))) if tile.shape[i] > 2 else 0.0
            for i in (0, 1)
        ]
        axis = int(np.argmax(curvature))
        if curvature[axis] <= error:
            return False
        for child in de_casteljau_split_nd(tile, axis=axis, t=0.5):
            pending.append((child, depth + 1))
    return True


def contact_cover(surfaces, parameters, atol, ptol, charge):
    if not charge(max(1, sum(net.size for net in surfaces) // 8)):
        return None
    local = [parameters[:, :2], parameters[:, 2:]]
    ends, normals, edges = [], [], []
    for surface, params in zip(surfaces, local):
        edge_set = collapsed_edges(surface, atol)
        edges.append(edge_set)
        if not regular_projection(surface, edge_set):
            return None
        ends.append(np.array([eval_surface(surface, *q, rational=True) for q in params]))
        _, du, dv = eval_surface_d1(surface, *params.mean(axis=0), rational=True)
        normal = np.cross(du, dv)
        m = np.linalg.norm(normal)
        if not m > 0.0:
            return None
        normals.append(normal / m)
    xyz = 0.5 * (ends[0] + ends[1])
    delta = xyz[1] - xyz[0]
    length = float(np.linalg.norm(delta))
    if not np.isfinite(length) or length <= atol:
        return None
    error = max(
        _surface_chord_error(surface, *params, xyz) for surface, params in zip(surfaces, local)
    )
    if not error < 0.5 * atol:
        return None
    if length * np.linalg.norm(np.cross(*normals)) > 0.5 * atol:
        return None
    n = normals[0] + np.copysign(1.0, normals[0] @ normals[1]) * normals[1]
    n -= delta * ((n @ delta) / (delta @ delta))
    if not np.linalg.norm(n) > 0.0:
        return None
    n /= np.linalg.norm(n)
    centers = [np.mean(net[..., :3] / net[..., 3:], axis=(0, 1)) for net in surfaces]
    n *= np.copysign(1.0, n @ (centers[0] - centers[1]))
    for i, (surface, params) in enumerate(zip(surfaces, local)):
        graph = _offset_graph(surface, edges[i], xyz[0], delta, params)
        if not _contained(
            graph,
            n if i == 0 else -n,
            delta,
            abs(params[1] - params[0]),
            atol,
            ptol[2 * i : 2 * i + 2],
            2.0 * error,
            charge,
        ):
            return None
    return xyz


def _incident_parameters(surface, coords, atol):
    return [(axis, side) for axis, side in collapsed_edges(surface, atol) if coords[axis] == side]


def _point_pieces(surface, params, free):
    pieces = [(surface, ((0.0, 1.0), (0.0, 1.0)))]
    for axis, t in enumerate(params):
        if axis in free or not 0.0 < t < 1.0:
            continue
        next_pieces = []
        for net, box in pieces:
            children = de_casteljau_split_nd(net, axis=axis, t=t)
            for child, span in zip(children, ((0.0, t), (t, 1.0))):
                bounds = list(box)
                bounds[axis] = span
                next_pieces.append((child, tuple(bounds)))
        pieces = next_pieces
    return pieces


def point_cover(surfaces, parameters, xyz, atol, ptol, charge, max_depth):
    from mmcore.numeric.intersection.ssx._ssx_bernstein_clip import (
        clip_residual_box,
        residual_coordinate_scale,
        restrict_source_pair,
    )

    if not charge(max(1, sum(net.size for net in surfaces) // 8)):
        return False
    pieces, free, directions = [], set(), []
    for i, surface in enumerate(surfaces):
        local = parameters[2 * i : 2 * i + 2]
        incident = _incident_parameters(surface, local, atol)
        if not regular_projection(surface, collapsed_edges(surface, atol)):
            return False
        inactive = {1 - axis for axis, _ in incident}
        free.update(2 * i + axis for axis in inactive)
        pieces.append(
            _point_pieces(surface, local, inactive)
            if max_depth > 0
            else [(surface, ((0.0, 1.0), (0.0, 1.0)))]
        )
        if not inactive:
            _, a, b = eval_surface_d1(surface, *local, rational=True)
            normal = np.cross(a, b)
            if np.linalg.norm(normal) > 0.0:
                directions.append(normal / np.linalg.norm(normal))
    if not directions:
        return False
    n = directions[0]
    axis = np.eye(3)[np.argmin(np.abs(n))]
    y = np.cross(n, axis)
    y /= np.linalg.norm(y)
    projection = np.array([y, np.cross(n, y), n])
    scale = residual_coordinate_scale(*surfaces)
    for first, a in pieces[0]:
        for second, b in pieces[1]:
            box = np.array(a + b)
            bounds, status = clip_residual_box(
                first,
                second,
                source_scale=scale,
                max_passes=np.finfo(float).nmant,
                projection=projection,
                charge=charge,
            )
            if not status["valid"] or status["denied"]:
                return False
            if bounds is None:
                continue
            global_box = box[:, :1] + np.asarray(bounds) * (box[:, 1:] - box[:, :1])
            for i in range(4):
                if i not in free and np.max(np.abs(global_box[i] - parameters[i])) > ptol[i]:
                    return False
            for net in restrict_source_pair(first, second, bounds):
                pts = net[..., :3] / net[..., 3:]
                margin = _HULL_MARGIN_K_EPS * max(np.max(abs(pts)), np.max(abs(xyz)))
                if not np.max(np.linalg.norm(pts - xyz, axis=2)) + margin <= atol:
                    return False
    return True


def _difference(net, axis):
    if net.shape[axis] < 2:
        return np.zeros_like(net)
    return (net.shape[axis] - 1) * np.diff(net, axis=axis)


def _upper(net):
    return float(np.max(np.linalg.norm(net, axis=-1)))


def _convex_distance(net, error):
    w = net[..., 3]
    floor = float(w.min()) - error
    if not floor > 0.0:
        return None
    width = float(w.max()) + error - floor
    radius = (_upper(net[..., :3]) + error) / floor
    centers, errors, speeds, dw = [], [], [], []
    for axis in (0, 1):
        der = _difference(net, axis)
        dw.append(float(np.max(abs(der[..., 3]))) + error)
        center = np.mean(der[..., :3], axis=(0, 1)) / floor
        centers.append(center)
        bound = (
            _upper(der[..., :3] - floor * center)
            + error
            + np.linalg.norm(center) * width
            + radius * dw[-1]
        ) / floor
        errors.append(bound)
        speeds.append(np.linalg.norm(center) + bound)
    try:
        sigma = np.linalg.svd(centers, compute_uv=False)[-1] - np.linalg.norm(errors)
    except np.linalg.LinAlgError:
        return None
    if not sigma > 0.0:
        return None

    def second(i, j):
        der = _difference(_difference(net, i), j)
        return (
            _upper(der[..., :3])
            + error
            + (np.max(abs(der[..., 3])) + error) * radius
            + speeds[i] * dw[j]
            + speeds[j] * dw[i]
        ) / floor

    remainder = radius * (max(second(0, 0), second(1, 1)) + second(0, 1))
    lower = sigma * sigma - remainder
    if lower > _HULL_MARGIN_K_EPS * (sigma * sigma + remainder):
        return lower, np.linalg.norm(speeds)
    return None


def project_uv(surface, uv, point, steps=8):
    for _ in range(steps):
        x, du, dv = eval_surface_d1(surface, *uv, rational=True)
        jacobian = np.column_stack((du, dv))
        target = point - x
        descent = target @ jacobian
        free = ~(((uv == 0.0) & (descent < 0.0)) | ((uv == 1.0) & (descent > 0.0)))
        if not free.any():
            return
        try:
            step = np.linalg.lstsq(jacobian[:, free], target, rcond=None)[0]
        except np.linalg.LinAlgError:
            return
        updated = np.clip(uv[free] + step, 0.0, 1.0)
        if np.array_equal(updated, uv[free]):
            return
        uv[free] = updated


def point_preimage(point, patch, atol, charge):
    from mmcore.numeric.intersection.ssx._ssx_bernstein_clip import clip_residual_box
    from mmcore.numeric.intersection.ssx._ssx_kernels import restrict_tensor

    bounds, status = clip_residual_box(
        np.r_[point, 1.0].reshape(1, 1, 4), patch, gap=atol, charge=charge
    )
    if status["denied"] or not status["valid"]:
        return None
    if bounds is None:
        return []
    if not charge(patch.size + 20):
        return None
    box = np.array(bounds[2:])
    centered = patch / np.max(patch[..., 3])
    scale = max(1.0, _upper(centered[..., :3]), np.linalg.norm(point))
    centered[..., :3] -= point * centered[..., 3:]
    error = _HULL_MARGIN_K_EPS * sum(patch.shape[:2]) ** 3 * scale
    data = _convex_distance(restrict_tensor(centered, box), error)
    if data is None:
        return None
    lower, speed = data
    uv = box.mean(axis=1)
    project_uv(patch, uv, point, steps=20)
    u, v = uv
    position, du, dv = eval_surface_d1(patch, u, v, rational=True)
    gap = np.linalg.norm(position - point)
    if not (gap <= atol and np.all((box[:, 0] <= uv) & (uv <= box[:, 1]))):
        return None
    gradient = (np.array((du, dv)) @ (position - point)) * np.ptp(box, axis=1)
    constrained = ((uv == 0.0) & (gradient > 0.0)) | ((uv == 1.0) & (gradient < 0.0))
    if not speed * np.linalg.norm(np.where(constrained, 0.0, gradient)) <= atol * lower:
        return None
    return [
        dict(
            t_range=(0.0, 1.0),
            u=u,
            v=v,
            point=point,
            surface_kind="boundary_min" if np.any((uv == 0.0) | (uv == 1.0)) else "min",
        )
    ]
