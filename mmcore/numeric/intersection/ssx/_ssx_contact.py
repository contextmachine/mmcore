from __future__ import annotations

from itertools import product

import numpy as np

from mmcore.numeric.bern import de_casteljau_split_nd
from mmcore.numeric.intersection.ssx._ssx5_overlap import SSXOverlapRegion
from mmcore.numeric.intersection.ssx._ssx5_singular import (
    _HULL_MARGIN_K_EPS,
    _same_param_product_vec_scalar,
)
from mmcore.numeric.intersection.ssx._ssx_substrate import (
    SSXBranch,
    hemisphere_witness_incremental_fast,
)
from mmcore.numeric.intersection.ssx._ssx_support import (
    _lift,
    collapsed_edges,
    regular_projection,
)

_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
_SIDES = ((1, 0), (0, 1), (1, 1), (0, 0))


def _pullback(surface, i):
    axis, side = _SIDES[i]
    edge = np.take(surface, -side, axis=axis)
    return edge[::-1] if i >= 2 else edge


def _coincidence(first, second, tol):
    a = first / np.max(first[..., 3])
    b = second / np.max(second[..., 3])
    a, b = a.reshape(a.shape[0], -1, 4), b.reshape(b.shape[0], -1, 4)
    residual = _same_param_product_vec_scalar(
        a[..., :3], b[..., 3]
    ) - _same_param_product_vec_scalar(b[..., :3], a[..., 3])
    lower = float(np.min(a[..., 3])) * float(np.min(b[..., 3]))
    if lower <= 0.0:
        return None
    gap = float(np.max(np.linalg.norm(residual, axis=2))) / lower
    return gap if gap <= tol else None


def _exposed(points, edges, sides, origin, atol, margin):
    active, rest = [], []
    for sign, p, omit, side in zip((1.0, -1.0), points, edges, sides):
        mask = np.zeros(p.shape[:2], dtype=bool)
        for axis, end in omit:
            if (side is not None and side[0] != axis) or np.linalg.norm(
                np.take(p, -end, axis=axis)[0] - origin
            ) <= margin:
                np.moveaxis(mask, axis, 0)[-end] = True
        if side is not None:
            axis, end = side
            np.moveaxis(mask, axis, 0)[-end] = True
        if not mask.any() or mask.all():
            return False
        active.append(p[mask] - origin)
        rest.append(sign * (p[~mask] - origin))
    return _separated_support(points, np.vstack(active), np.vstack(rest), atol, margin, any(edges))


def _separated_support(points, shared, rays, atol, margin, collapsed):
    try:
        _, values, basis = np.linalg.svd(shared, full_matrices=False)
    except np.linalg.LinAlgError:
        return False
    rank = int(np.sum(values > margin * np.sqrt(len(shared))))
    if rank > 2 or (collapsed and rank > 1):
        return False
    if rank:
        rays_projected = rays - (rays @ basis[:rank].T) @ basis[:rank]
    else:
        rays_projected = rays
    lengths = np.linalg.norm(rays_projected, axis=1)
    if not np.all(lengths > margin):
        return False
    witness = hemisphere_witness_incremental_fast(rays_projected / lengths[:, None], shuffle=False)
    if witness is None:
        return False
    direction = witness[0]
    clearance = float(np.min(rays @ direction)) - margin
    deviation = float(np.max(abs(shared @ direction))) + margin
    size = max(np.linalg.norm(np.ptp(p.reshape(-1, 3), axis=0)) for p in points)
    return bool(clearance > deviation and 2.0 * deviation * size <= atol * clearance)


def exposed_corner(curve, patch, atol):
    ends = curve[[0, -1]]
    corners = patch[[0, 0, -1, -1], [0, -1, 0, -1]]
    matches = np.argwhere(np.all(ends[:, None] == corners, axis=2))
    if not len(matches):
        return None
    c, p = (net[..., :3] / net[..., 3:] for net in (curve, patch))
    margin = _HULL_MARGIN_K_EPS * max(np.max(abs(c)), np.max(abs(p)))
    if not margin < 0.25 * atol:
        return None
    t, corner = matches[0]
    u, v = divmod(int(corner), 2)
    origin = c[-t]
    mask = np.zeros(p.shape[:2], dtype=bool)
    mask[-u, -v] = True
    for axis, side in collapsed_edges(patch, atol):
        if (u, v)[axis] == side:
            np.moveaxis(mask, axis, 0)[-side] = True
    if mask.all() or np.max(np.linalg.norm(p[mask] - origin, axis=1)) > margin:
        return None
    rays = np.vstack((c[:-1] - origin if t else c[1:] - origin, origin - p[~mask]))
    if _separated_support((c, p), p[mask] - origin, rays, atol, margin, True):
        return dict(t=float(t), u=float(u), v=float(v), point=origin)
    return None


def _paths(first, second, vertices, atol, step, charge):
    out = []
    cost = max(1, (first.size + second.size + 31) // 32)
    pending = [(first, second, 0.0, 1.0)]
    while pending:
        if not charge(cost):
            return None
        a, b, low, high = pending.pop()
        endpoints = []
        for net in (a, b):
            ends = net[[0, -1]]
            endpoints.append(ends[:, :3] / ends[:, 3:])
        xyz = 0.5 * (endpoints[0] + endpoints[1])
        valid = np.linalg.norm(xyz[1] - xyz[0]) <= step
        for net in (a, b):
            centered = net[:, :3] - xyz[0] * net[:, 3:]
            residual = _lift(centered, 0) - _lift(net[:, 3:], 0, 0.0, 1.0) * (xyz[1] - xyz[0])
            if not np.max(np.linalg.norm(residual, axis=1)) <= 0.5 * atol * np.min(net[:, 3]):
                valid = False
        if valid and high - low < 1.0:
            if not out:
                out.append((vertices[0], xyz[0]))
            out.append((vertices[0] * (1.0 - high) + vertices[1] * high, xyz[1]))
            continue
        mid = 0.5 * (low + high)
        if not low < mid < high:
            return None
        al, ar = de_casteljau_split_nd(a, axis=0, t=0.5)
        bl, br = de_casteljau_split_nd(b, axis=0, t=0.5)
        pending.extend(((ar, br, mid, high), (al, bl, low, mid)))
    return SSXBranch(curve=tuple(map(np.asarray, zip(*out))), kind="overlap", overlap=True)


def _coincident_region(a, b, matches, atol, margin, step, budget, charge):
    for start, direction in product(range(4), (1, -1)):
        order = (start + direction * np.arange(5)) % 4
        if not all(matches[i, order[i]] for i in range(4)):
            continue
        uv = _SQUARE[order]
        mapped = b if uv[1, 0] != uv[0, 0] else b.swapaxes(0, 1)
        if np.any(uv[1] < uv[0]):
            mapped = mapped[::-1]
        if np.any(uv[3] < uv[0]):
            mapped = mapped[:, ::-1]
        gap = _coincidence(a, mapped, margin)
        if gap is None:
            continue
        rims, regions = [], []
        result = dict(branches=rims, overlap_regions=regions)
        q = np.column_stack((_SQUARE, uv))
        for i in range(4):
            path = _paths(_pullback(a, i), _pullback(mapped, i), q[i : i + 2], atol, step, charge)
            if path is None:
                return result if budget.exhausted else None
            if not budget.append_output(rims, path, "branch"):
                return result
        loop = np.concatenate([r.curve[0][:-1] for r in rims] + [q[:1]])
        region = SSXOverlapRegion(
            boundary=[[(i, False) for i in range(4)]],
            uv1_loops=[loop[:, :2]],
            uv2_loops=[loop[:, 2:]],
            normal_agreement=direction,
            interior_stuv=np.full(4, 0.5),
            certification=dict(
                boundary_resid_max=gap / atol,
                interior_resid=gap / atol,
                n_samples=len(loop),
                orientation_consistent=True,
            ),
        )
        budget.append_output(regions, region, "overlap_region")
        return result
    return None


def boundary_strata(first, second, atol, step, budget):
    from mmcore.numeric.intersection.ssx._bez_ssx5 import _CoveredFiberPoint

    if not atol > 0.0 or not step > 0.0:
        return None
    corners = []
    for net in (first, second):
        selected = net[(0, -1, -1, 0), (0, 0, -1, -1)]
        corners.append(selected[:, :3] / selected[:, 3:])
    peak = max(float(np.max(abs(p))) for p in corners)
    margin = min(_HULL_MARGIN_K_EPS * peak, 0.25 * atol)
    matches = np.linalg.norm(corners[0][:, None, :] - corners[1], axis=2) <= margin
    if matches.sum() < 2:
        return None

    def charge(units):
        return budget.charge_cells(units, "boundary_support")

    if not charge(max(1, (first.size + second.size) // 4)):
        return None
    surfaces = first, second
    edges = [collapsed_edges(net, atol) for net in surfaces]
    if not all(regular_projection(net, omit) for net, omit in zip(surfaces, edges)):
        return None
    if matches.any(axis=0).all() and matches.any(axis=1).all():
        region = _coincident_region(first, second, matches, atol, margin, step, budget, charge)
        if region is not None or budget.exhausted:
            return region
    points = [net[..., :3] / net[..., 3:] for net in surfaces]
    for i, j in np.argwhere(matches):
        if _SIDES[i] in edges[0]:
            continue
        for sign in (-1, 1):
            if not matches[(i + 1) % 4, (j + sign) % 4]:
                continue
            k = j if sign == 1 else (j - 1) % 4
            if _SIDES[k] in edges[1]:
                continue
            a, b = _pullback(first, i), _pullback(second, k)[::sign]
            if _coincidence(a, b, margin) is None:
                continue
            if not _exposed(points, edges, (_SIDES[i], _SIDES[k]), corners[0][i], atol, margin):
                continue
            q = np.column_stack((_SQUARE[i : i + 2], _SQUARE[[j, (j + sign) % 4]]))
            path = _paths(a, b, q, atol, step, charge)
            if path is None:
                return None
            branches = []
            budget.append_output(branches, path, "branch")
            return dict(branches=branches)
    if not all(len(omit) == 1 for omit in edges):
        return None
    params, free = np.full(4, 0.5), []
    for i, ((axis, side),) in enumerate(edges):
        params[2 * i + axis] = side
        free.append(2 * i + 1 - axis)
    poles = [np.take(p, -side, axis=axis)[0] for p, ((axis, side),) in zip(points, edges)]
    if not np.linalg.norm(poles[0] - poles[1]) <= margin:
        return None
    if not _exposed(points, edges, (None, None), poles[0], atol, margin):
        return None
    hits = []
    budget.append_output(
        hits, _CoveredFiberPoint(params, 0.5 * (poles[0] + poles[1]), tuple(free)), "point"
    )
    return dict(points=hits)
