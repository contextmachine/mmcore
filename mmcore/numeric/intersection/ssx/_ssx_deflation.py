from __future__ import annotations

from itertools import product
from math import comb

import numpy as np

from mmcore.numeric.intersection.ssx._ssx5_singular import (
    _HULL_MARGIN_K_EPS,
    _product_weights,
    _same_param_product_vec_scalar,
)


def _multiply(a, b):
    return _same_param_product_vec_scalar(a[..., None], b)[..., 0]


def _operator(poly, shape):
    m, n = poly.shape
    p, q = shape
    result = np.zeros((m + p - 1, n + q - 1, p, q))
    x, y = _product_weights(m, p), _product_weights(n, q)
    for i, j in np.ndindex(p, q):
        result[i : i + m, j : j + n, i, j] = poly * x[:, i, None] * y[:, j]
    return result.reshape(-1, p * q)


def _lower(poly):
    net = poly
    for axis in (0, 1):
        field = np.moveaxis(net, axis, 0)
        size = len(field)
        for k in range(1, size):
            weights = _product_weights(k, size - k + 1)
            lift = np.zeros((size, k))
            for i, w in enumerate(weights):
                lift[i : i + len(w), i] = w
            x = np.linalg.lstsq(lift, field, rcond=None)[0]
            if np.max(abs(lift @ x - field)) <= _HULL_MARGIN_K_EPS:
                field = x
                break
        net = np.moveaxis(field, 0, axis)
    return net


def _reconstruction_gap(field, g, rest, constant):
    from mmcore.numeric.intersection.ssx._ssx_implicit_graph import _integers

    def binomials(shape):
        m, n = shape
        return np.array(
            [[comb(m - 1, i) * comb(n - 1, j) for j in range(n)] for i in range(m)], dtype=object
        )

    result = np.ones((1, 1), dtype=object)
    denominator = 1
    extra = np.array(field.shape) - 2 * np.array(g.shape) - np.array(rest.shape) + 3
    for net in (g, g, rest, np.ones(extra)):
        values, scale = _integers(net)
        coefs = np.array(values, dtype=object).reshape(net.shape) * binomials(net.shape)
        a, b = result.shape
        convolution = np.zeros((a + len(net) - 1, b + net.shape[1] - 1), dtype=object)
        for i, j in np.ndindex(net.shape):
            convolution[i : i + a, j : j + b] += coefs[i, j] * result
        denominator *= scale
        result = convolution
    num, den = float(constant).as_integer_ratio()
    coeff, scale = _integers(field)
    bins = binomials(field.shape)
    difference = np.array(coeff, dtype=object).reshape(field.shape) * den - num * scale
    error = abs(difference * bins * denominator - result * (scale * den))
    return float(np.max(error / (bins * (denominator * den * scale))))


def _candidate(poly, field, degrees, charge, resolution, level):
    shape = np.array(poly.shape)
    quotient = shape - degrees
    size = int(np.prod(quotient))
    terms, derivatives = [], []
    for axis in (0, 1):
        sub = quotient.copy()
        sub[axis] -= 1
        if not sub[axis]:
            continue
        terms.append(_operator(poly, sub))
        d = (shape[axis] - 1) * np.diff(poly, axis=axis)
        derivatives.append(_operator(d, quotient))
    rows = sum(len(t) for t in terms)
    cols = size + sum(t.shape[1] for t in terms)
    if not terms or rows < cols or not charge(1 + rows * cols * cols // 512):
        return None
    system = np.zeros((rows, cols))
    i, j = 0, size
    for t, d in zip(terms, derivatives):
        system[i : i + len(t), :size] = d
        system[i : i + len(t), j : j + t.shape[1]] = -t
        i += len(t)
        j += t.shape[1]
    _, sv, vectors = np.linalg.svd(system, full_matrices=False)
    if not level and sv[-1] > _HULL_MARGIN_K_EPS * sv[0]:
        return None
    h = vectors[-1, :size].reshape(quotient)
    factor = degrees + 1
    g = np.linalg.lstsq(_operator(h, factor), poly.ravel(), rcond=None)[0].reshape(factor)
    length = float(np.max(abs(g)))
    if not length > 0.0:
        return None
    g /= length
    rest = shape - 2 * degrees
    reconstruction = _operator(_multiply(g, g), rest)
    r = np.linalg.lstsq(reconstruction, poly.ravel(), rcond=None)[0].reshape(rest)
    elevate = _operator(np.ones(np.subtract(field.shape, shape) + 1), shape)
    best = None
    constant = 0.0
    for _ in range(6):
        values = np.einsum("ij,j->i", reconstruction, r.ravel())
        error = field.ravel() - np.einsum("ij,j->i", elevate, values) - constant
        peak = np.max(abs(error))
        if peak <= resolution and (best is None or peak < best[2]):
            best = g.copy(), r.copy(), peak, constant
        if peak <= np.finfo(float).eps:
            break
        jac = np.column_stack((2.0 * _operator(_multiply(g, r), factor), reconstruction))
        if level:
            jac = np.column_stack((jac, np.ones(len(jac))))
        lifted = np.einsum("ij,jk->ik", elevate, jac)
        step = np.linalg.lstsq(lifted, error, rcond=None)[0]
        if level:
            constant += step[-1]
            step = step[:-1]
        g += step[: g.size].reshape(g.shape)
        r += step[g.size :].reshape(rest)
        reconstruction = _operator(_multiply(g, g), rest)
    if best is not None:
        g, r, _, constant = best
        gap = _reconstruction_gap(field, g, r, constant)
        if gap <= resolution:
            return g, r, gap, constant
    return None


def _possible_order(poly):
    from mmcore.numeric._bern_homog import bernstein_basis_fast

    n = len(poly) - 1
    if n < 2:
        return 0
    curve = (poly @ bernstein_basis_fast(poly.shape[1] - 1, 0.5))[:, None]
    system = np.column_stack(
        (_operator(curve, (n - 1, 1)), _operator(n * np.diff(curve, axis=0), (n, 1)))
    )
    sv = np.linalg.svd(system, compute_uv=False)
    return min(n // 2, int(np.count_nonzero(sv <= _HULL_MARGIN_K_EPS * len(sv) * sv[0])))


def factor_field(field, charge, resolution):
    if max(field.shape) > 13 or not charge(field.size):
        return None
    poly = _lower(field)
    degree = np.array(poly.shape) - 1
    if max(degree) > 6:
        return None
    if np.any(degree) and not np.any(degree % 2):
        result = _candidate(poly, field, degree // 2, charge, resolution, True)
        if result is not None:
            return result
    options = product(range(_possible_order(poly) + 1), range(_possible_order(poly.T) + 1))
    for powers in sorted(options, key=sum, reverse=True):
        if not any(powers):
            continue
        result = _candidate(poly, field, np.array(powers), charge, resolution, False)
        if result is not None:
            return result
    return None
