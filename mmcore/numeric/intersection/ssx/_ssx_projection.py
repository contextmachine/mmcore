from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import comb
from typing import Callable, Optional

import numpy as np

from mmcore.numeric.intersection.ssx._ssx5_singular import (
    _HULL_MARGIN_K_EPS,
    _rational_jacobian_numerator_columns,
    _same_param_product_vec_scalar,
)
from mmcore.numeric.intersection.ssx._ssx_isolines import _surface_speed_bound
from mmcore.numeric.intersection.ssx._ssx_kernels import restrict_tensor

_GRID = np.array(list(product((0.0, 0.5, 1.0), repeat=2)))


@dataclass(frozen=True)
class ProjectedChart:
    field: np.ndarray
    residual: float
    threshold: np.ndarray
    speed: np.ndarray
    allowance: float
    parameters: Callable
    resolution: float
    local: Optional[np.ndarray] = None
    drift: float = 0.0


def _balance(net):
    m, n = net.shape[:2]
    w = net[..., 3]
    ratio = (w[0, 0] / np.array([w[-1, 0], w[0, -1]])) ** (1.0 / np.array([m - 1, n - 1]))
    factors = np.outer(ratio[0] ** np.arange(m), ratio[1] ** np.arange(n))
    controls = net * factors[..., None] / w[0, 0]
    return controls, ratio


def _basis(n, t):
    k = np.arange(n + 1)
    return t**k * (1.0 - t) ** (n - k) * np.array([comb(n, i) for i in range(n + 1)])


def _jets(p, q):
    m, n = np.subtract(p.shape[:2], 1)
    u = _basis(m, q[:, :1])
    v = _basis(n, q[:, 1:])
    h = np.einsum("ki,kj,ijd->kd", u, v, p)
    du = np.einsum("ki,kj,ijd->kd", _basis(m - 1, q[:, :1]), v, np.diff(p, axis=0) * m)
    dv = np.einsum("ki,kj,ijd->kd", u, _basis(n - 1, q[:, 1:]), np.diff(p, axis=1) * n)
    xyz = h[:, :3] / h[:, 3:]
    return xyz, np.stack(
        ((du[:, :3] - xyz * du[:, 3:]) / h[:, 3:], (dv[:, :3] - xyz * dv[:, 3:]) / h[:, 3:]), axis=1
    )


def _fit(a, b, spend, cost, samples, rates, ptol):
    spend(cost)
    target, derivative = _jets(b, _GRID)
    source, partials = _jets(a, _GRID[4:5])
    dual = np.linalg.pinv(partials[0].T)
    ratio = np.diag(dual @ derivative[4].T)
    mid = 0.5 + dual @ (target[4] - source[0])
    if samples is not None:
        spend(len(samples))
        q = samples / (rates + (1.0 - rates) * samples)
        p, t = q[:, :2], q[:, 2:]
        center = t.mean(axis=0)
        delta = t - center
        scale = np.sum(delta**2, axis=0)
        if np.all(scale > _HULL_MARGIN_K_EPS):
            ratio = np.sum((p - p.mean(axis=0)) * delta, axis=0) / scale
            mid = p.mean(axis=0) + (0.5 - center) * ratio
            errors = np.max(abs(p - mid - (t - 0.5) * ratio), axis=0)
            margin = np.maximum(rates, 1.0 / rates) * ptol
            if np.any(errors > margin[:2] + abs(ratio) * margin[2:]):
                return None
    direction = np.cross(*partials[0])
    direction /= np.linalg.norm(direction)
    scale = max(np.max(abs(target)), np.max(abs(source)))
    centered = _GRID - 0.5
    error = np.inf
    for _ in range(12):
        spend(cost)
        params = mid + centered * ratio
        if not np.all((-2.0 <= params) & (params <= 3.0)):
            return None
        basis = np.eye(3)[:, np.argsort(abs(direction))[:2]]
        basis -= np.outer(direction, direction @ basis)
        positions, partials = _jets(a, params)
        delta = positions - target
        projected = delta @ basis
        measure = np.linalg.norm(projected)
        if measure <= _HULL_MARGIN_K_EPS * scale:
            break
        if not measure < 2.0 * error:
            return None
        error = measure
        offset = (partials @ basis).transpose(0, 2, 1)
        angle = -np.einsum("i,kj->ikj", delta @ direction, basis.T @ basis)
        system = np.concatenate((offset, offset * centered[:, None, :], angle), axis=2).reshape(
            -1, 6
        )
        step = np.linalg.lstsq(system, -projected.ravel(), rcond=None)[0]
        mid = mid + step[:2]
        ratio = ratio + step[2:4]
        direction += basis @ step[4:]
        direction /= np.linalg.norm(direction)
    return mid - 0.5 * ratio, ratio


def _crop(net, bounds):
    piece = restrict_tensor(net, np.sort(bounds, axis=0).T)
    for i in range(2):
        if bounds[0, i] > bounds[1, i]:
            piece = np.flip(piece, axis=i)
    return piece


def _difference(net, axis):
    if net.shape[axis] < 2:
        return np.zeros_like(net)
    return (net.shape[axis] - 1) * np.diff(net, axis=axis)


def _bounds(net, span, projection):
    columns = _rational_jacobian_numerator_columns(net)
    floor, peak = np.min(net[..., 3]), np.max(net[..., 3])
    lower, upper = [], []
    for i, col in enumerate(columns):
        values = (span[i] * col) @ projection.T
        lower.append(np.min(values[..., i]) / peak**2)
        upper.append(np.max(abs(values[..., 1 - i])) / floor**2)
    speeds = np.abs(span) * [_surface_speed_bound(net, k) for k in (0, 1)]
    radius = np.max(np.linalg.norm(net[..., :3] / net[..., 3:], axis=-1))
    first = [_difference(net, i) * span[i] for i in (0, 1)]
    dw = [np.max(abs(x[..., 3])) for x in first]
    derivatives = np.zeros(2)
    for i, j in product((0, 1), repeat=2):
        field = _difference(first[i], j) * span[j]
        derivatives[i] += (
            np.max(np.linalg.norm(field[..., :3], axis=-1))
            + np.max(abs(field[..., 3])) * radius
            + speeds[i] * dw[j]
            + speeds[j] * dw[i]
        ) / floor
    return np.array(lower), np.array(upper), speeds, derivatives


def _verify(a, b, ca, cb, span_a, span_b, atol):
    residual = _same_param_product_vec_scalar(
        ca[..., :3], cb[..., 3]
    ) - _same_param_product_vec_scalar(cb[..., :3], ca[..., 3])
    direction = np.linalg.svd(residual.reshape(-1, 3), full_matrices=False)[2][0]
    da = _jets(ca, _GRID[4:5])[1][0]
    db = _jets(cb, _GRID[4:5])[1][0]
    projection = np.linalg.inv(np.column_stack((0.5 * (da + db).T, direction)))[:2]
    magnitude = max(np.max(abs(z[..., :3])) for z in (a, b))
    weight = max(np.max(z[..., 3]) for z in (a, b))
    noise = _HULL_MARGIN_K_EPS * (sum(a.shape[:2]) + sum(b.shape[:2])) * magnitude * weight
    projected = residual @ projection.T
    size = np.max(np.linalg.norm(projection, axis=1))
    if not np.max(abs(projected)) <= noise * size:
        return None
    d1, n1, v1, h1 = _bounds(a, span_a, projection)
    d2, n2, v2, h2 = _bounds(b, span_b, projection)
    floor = min(a[..., 3].min(), b[..., 3].min())
    strength = np.min(np.minimum(d1, d2) - np.maximum(n1, n2)) - noise * size / floor**2
    if not strength > 0.0:
        return None
    w = _same_param_product_vec_scalar(ca[..., 3:], cb[..., 3])[..., 0]
    if not w.min() > 0.0:
        return None
    variation = np.array([np.max(abs(_difference(w, i))) for i in (0, 1)])
    lateral = (np.max(abs(projected)) + noise * size) / w.min()
    radius = lateral / strength
    speeds = np.maximum(v1, v2)
    speed = np.sum(speeds)
    slack = radius * speed * w.max() + noise
    drift = (h1 + h2) * radius
    transverse = np.array([np.max(abs(_difference(projected, k))) for k in (0, 1)])
    degrees = np.subtract(w.shape, 1)
    projection_error = (
        transverse + 2.0 * degrees * noise * size + variation * lateral
    ) / w.min() + drift * size
    threshold = (
        2.0 * degrees * noise
        + variation * slack / w.min()
        + w.max() * (drift + projection_error * speed / strength)
    )
    field = residual @ direction
    peak = np.max(abs(field))
    if not peak > max(slack, atol * w.min()) or slack / peak >= np.sqrt(np.finfo(float).eps):
        return None
    return field / peak, slack / peak, threshold / peak, speeds, radius


def _map(q, bounds, ratio):
    x = bounds[0] * (1.0 - q) + bounds[1] * q
    return ratio * x / ((1.0 - x) + ratio * x)


def _aligned(first, second, atol, ptol, spend, samples):
    a, ka = _balance(first)
    b, kb = _balance(second)
    cost = a.shape[0] * a.shape[1] + b.shape[0] * b.shape[1]
    if min(a[..., 3].min(), b[..., 3].min()) <= 0.0:
        return None
    result = _fit(a, b, spend, cost, samples, np.r_[ka, kb], ptol)
    if result is None:
        return None
    shift, ratio = result
    ends = np.array([-shift / ratio, (1.0 - shift) / ratio])
    ab = np.clip(np.sort(ends, axis=0), 0.0, 1.0)
    aa = np.clip(shift + ratio * ab, 0.0, 1.0)
    if not np.all(np.abs(aa[1] - aa[0]) > 0.0) or not np.all(ab[1] > ab[0]):
        return None
    aa = np.where((ab == ends[0]), 0.0, np.where((ab == ends[1]), 1.0, aa))
    spend(4 * cost)
    ca, cb = _crop(a, aa), _crop(b, ab)
    data = _verify(a, b, ca, cb, aa[1] - aa[0], ab[1] - ab[0], atol)
    if data is None:
        return None
    field, slack, threshold, speed, radius = data
    lipschitz = np.concatenate(
        [abs(bounds[1] - bounds[0]) * np.maximum(k, 1.0 / k) for bounds, k in ((aa, ka), (ab, kb))]
    )
    allowance = 0.25 * min(np.min(ptol / lipschitz), atol / np.max(speed))
    if not radius < allowance:
        return None

    def params(q):
        return np.concatenate((_map(q, aa, ka), _map(q, ab, kb)))

    return field, slack, threshold, speed, allowance - radius, params, ca, radius * np.sum(speed)


def aligned_projection(surfaces, atol, ptol, spend, crossings):
    samples = np.array([hit.stuv for hit in crossings]) if crossings else None
    for reverse, swap in product((False, True), repeat=2):
        a, b = surfaces[::-1] if reverse else surfaces
        if swap:
            b = b.swapaxes(0, 1)
        order = np.arange(4).reshape(2, 2)
        if reverse:
            order = order[::-1]
        if swap:
            order[1] = order[1, ::-1]
        order = order.ravel()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                result = _aligned(
                    a, b, atol, ptol[order], spend, None if samples is None else samples[:, order]
                )
        except (ArithmeticError, np.linalg.LinAlgError):
            continue
        if result is not None:
            field, slack, threshold, speed, allowance, params, chart, drift = result
            undo = np.argsort(order)

            def projected(q):
                return params(q)[undo]

            return ProjectedChart(
                field,
                slack,
                threshold,
                speed,
                allowance,
                projected,
                _HULL_MARGIN_K_EPS,
                chart,
                drift,
            )
    return None
