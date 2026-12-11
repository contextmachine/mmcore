"""Outward enclosures used to certify a spatial polynomial against a patch.

An interval is a pair of float64 arrays. Apart from the explicitly inflated
reductions and convolutions, the endpoints are rounded out one float after
each operation. The stored polynomial's float64 coefficients are the exact
coefficients for purposes of the certificate.
"""

from math import comb

import numpy as np
from scipy.signal import convolve2d

_EPS = np.finfo(float).eps
_TINY = np.finfo(float).tiny


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def _add(a, b):
    return down(a[0] + b[0]), up(a[1] + b[1])


def subtract(a, b):
    return down(a[0] - b[1]), up(a[1] - b[0])


def _take(a, key):
    return a[0][key], a[1][key]


def _abs(a):
    return np.maximum(-a[0], a[1])


def multiply(a, b):
    ll, lh = a[0] * b[0], a[0] * b[1]
    hl, hh = a[1] * b[0], a[1] * b[1]
    return down(np.minimum(np.minimum(ll, lh), np.minimum(hl, hh))), up(np.maximum(np.maximum(ll, lh), np.maximum(hl, hh)))


def divide_positive(a, b):
    """Divide by an interval with a strictly positive lower endpoint."""
    lo = np.where(a[0] < 0, a[0] / b[0], a[0] / b[1])
    hi = np.where(a[1] > 0, a[1] / b[0], a[1] / b[1])
    return down(lo), up(hi)


def _sum(a, axis=-1):
    magnitude = np.sum(_abs(a), axis=axis)
    count = a[0].shape[axis]
    # A bound for even a serial binary64 sum, including subnormal operations.
    error = up(up(magnitude * (4 * count * _EPS)) + count * _TINY)
    return down(np.sum(a[0], axis=axis) - error), up(np.sum(a[1], axis=axis) + error)


def _convolve_upper(a, b):
    """Upper bound on a nonnegative direct convolution."""
    count = min(a.size, b.size)
    approx = convolve2d(a, b)
    error = up(up(approx * (8 * count * _EPS)) + 4 * count * _TINY)
    return up(approx + error)


def _convolve(a, b):
    a_mid = 0.5 * (a[0] + a[1])
    b_mid = 0.5 * (b[0] + b[1])
    a_rad = up(np.maximum(a_mid - a[0], a[1] - a_mid))
    b_rad = up(np.maximum(b_mid - b[0], b[1] - b_mid))
    a_abs, b_abs = np.abs(a_mid), np.abs(b_mid)
    count = min(a_abs.size, b_abs.size)
    nominal = convolve2d(a_mid, b_mid)
    rounding = up(up(_convolve_upper(a_abs, b_abs) * (8 * count * _EPS)) + 4 * count * _TINY)
    uncertainty = up(_convolve_upper(a_rad, up(b_abs + b_rad)) + _convolve_upper(a_abs, b_rad))
    radius = up(rounding + uncertainty)
    return down(nominal - radius), up(nominal + radius)


def _binomials(m, n):
    # Convert the exact integer product once and enclose that conversion.
    weights = np.array([[comb(m, i) * comb(n, j) for j in range(n + 1)] for i in range(m + 1)], dtype=float)
    return down(weights), up(weights)


def oriented_normal_net(net):
    """Enclose coefficients of a positive multiple of dS/du × dS/dv."""
    m, n = np.asarray(net[0].shape[:2]) - 1

    def scaled(bounds):
        weights = _binomials(*(np.asarray(bounds[0].shape[:2]) - 1))
        return [multiply(_take(bounds, (..., i)), weights) for i in range(4)]

    h = scaled(net)
    # Omit positive factors m,n. The homogeneous 3x3 minors below are
    # W**3 times the corresponding rational normal components, up to 1/(mn).
    du = scaled(subtract(_take(net, slice(1, None)), _take(net, slice(None, -1))))
    dv = scaled(subtract(_take(net, (slice(None), slice(1, None))), _take(net, (slice(None), slice(None, -1)))))
    components = []
    for i, j in ((1, 2), (2, 0), (0, 1)):
        minor_i = subtract(_convolve(du[j], dv[3]), _convolve(du[3], dv[j]))
        minor_j = subtract(_convolve(du[3], dv[i]), _convolve(du[i], dv[3]))
        minor_w = subtract(_convolve(du[i], dv[j]), _convolve(du[j], dv[i]))
        components.append(_add(_add(_convolve(h[i], minor_i), _convolve(h[j], minor_j)), _convolve(h[3], minor_w)))
    weights = _binomials(3 * m - 1, 3 * n - 1)
    standard = [divide_positive(component, weights) for component in components]
    return tuple(np.stack(items, axis=-1) for items in zip(*standard))


def pullback(net, coefficients):
    """Enclose coefficients of W**d f(A/W,B/W,C/W) and W**d."""
    degree = len(coefficients) - 1
    m, n = np.asarray(net[0].shape[:2]) - 1
    binom = _binomials(m, n)
    homogeneous = [multiply(_take(net, (..., i)), binom) for i in range(4)]
    one = np.ones((1, 1))
    weight_powers = [(one, one)]
    for _ in range(degree):
        weight_powers.append(_convolve(weight_powers[-1], homogeneous[3]))

    # Horner in A, B, C with each term padded to its required degree with W.
    # Scaled Bernstein multiplication is 2-D convolution in the parameter axes.
    def compose(c, axis, order):
        if axis == 3:
            return multiply(weight_powers[order], (c, c)) if c else None
        result = None
        for i in range(order, -1, -1):
            term = compose(c[i], axis + 1, order - i)
            if result is not None:
                result = _convolve(result, homogeneous[axis])
            if term is not None:
                result = term if result is None else _add(result, term)
        return result

    weights = _binomials(degree * m, degree * n)
    numerator = divide_positive(compose(coefficients, 0, degree), weights)
    denominator = divide_positive(weight_powers[degree], weights)
    return numerator, denominator


def _split(a, axis):
    """Midpoint de Casteljau subdivision, batched over the leading dimension."""
    low, high = (np.moveaxis(endpoint, axis, 0) for endpoint in a)
    left_low, left_high = np.empty_like(low), np.empty_like(high)
    right_low, right_high = np.empty_like(low), np.empty_like(high)
    degree = len(low) - 1
    for i in range(degree + 1):
        left_low[i], left_high[i] = low[0], high[0]
        right_low[degree - i], right_high[degree - i] = low[-1], high[-1]
        if i < degree:
            low = down(0.5 * down(low[:-1] + low[1:]))
            high = up(0.5 * up(high[:-1] + high[1:]))
    return tuple(
        np.concatenate([np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)])
        for left, right in ((left_low, right_low), (left_high, right_high))
    )


def _hull(a):
    return np.min(a[0], axis=(1, 2)), np.max(a[1], axis=(1, 2))


class _PolynomialBounds:
    def __init__(self, coefficients):
        self.degree = len(coefficients) - 1
        exponents = np.argwhere(coefficients != 0)
        values = coefficients[tuple(exponents.T)]
        self.value = exponents, (values, values)

        def partial(axes):
            powers = exponents.copy()
            factors = np.ones(len(values), dtype=int)
            for axis in axes:
                factors *= powers[:, axis]
                powers[:, axis] -= 1
            used = factors > 0
            weighted = factors[used] * values[used]
            return powers[used], (down(weighted), up(weighted))

        self.partials = [partial((axis,)) for axis in range(3)]
        self.hessian = [(i, j, partial((i, j))) for i in range(3) for j in range(i + 1)] if self.degree >= 4 else []

    def _powers(self, bounds):
        # Bound odd powers monotonically and even powers by absolute extrema.
        # Multiplying point intervals avoids assuming correctly rounded pow().
        lo, hi = bounds
        abs_hi = np.maximum(-lo, hi)
        abs_lo = np.maximum(0, np.maximum(lo, -hi))
        one = np.ones_like(lo)
        low_powers, high_powers = [one], [one]
        left_lo = left_hi = right_lo = right_hi = one
        abs_min, abs_max = one, one
        for p in range(1, self.degree + 1):
            left_lo, left_hi = multiply((left_lo, left_hi), (lo, lo))
            right_lo, right_hi = multiply((right_lo, right_hi), (hi, hi))
            abs_min = np.maximum(0, down(abs_min * abs_lo))
            abs_max = up(abs_max * abs_hi)
            low_powers.append(left_lo if p % 2 else abs_min)
            high_powers.append(right_hi if p % 2 else abs_max)
        return np.stack(low_powers, axis=-1), np.stack(high_powers, axis=-1)

    def _evaluate(self, powers, term):
        exponents, coefficients = term
        result = coefficients
        for axis in range(3):
            result = multiply(result, _take(powers, (slice(None), axis, exponents[:, axis])))
        return _sum(result)

    def at_center(self, center):
        powers = self._powers((center, center))
        f = self._evaluate(powers, self.value)
        grad = [self._evaluate(powers, term) for term in self.partials]
        return _abs(f), tuple(np.stack(items, axis=-1) for items in zip(*grad))

    def gradient(self, bounds, center, center_gradient):
        powers = self._powers(bounds)
        if not self.hessian:
            components = [self._evaluate(powers, term) for term in self.partials]
            return tuple(np.stack(items, axis=-1) for items in zip(*components))

        # Bound gradient variation by the Hessian on the box. Evaluating the
        # gradient at a point first retains cancellation between large terms.
        upper = np.empty((len(center), 3, 3))
        for i, j, term in self.hessian:
            upper[:, i, j] = upper[:, j, i] = _abs(self._evaluate(powers, term))
        radii = up(np.maximum(center - bounds[0], bounds[1] - center))
        variation = _sum((np.zeros_like(upper), up(upper * radii[:, None, :])))[1]
        return down(center_gradient[0] - variation), up(center_gradient[1] + variation)


def _certify_batch(net, normal_net, numerator, denominator, polynomial, tolerance):
    points = _hull(divide_positive(_take(net, (..., slice(3))), _take(net, (..., slice(3, 4)))))
    center = 0.5 * (points[0] + points[1])
    residual_center, center_gradient = polynomial.at_center(center)
    gradient_center = 0.5 * (center_gradient[0] + center_gradient[1])
    k = np.argmax(np.abs(gradient_center), axis=1)
    rows = np.arange(len(center))
    sign = np.where(gradient_center[rows, k] < 0, -1.0, 1.0)
    radius = up(up(np.maximum(center - points[0], points[1] - center)) + tolerance)

    # Choose the box to include the normal segments and a root across its
    # whole projection. This heuristic only affects subdivision, not acceptance.
    horizontal = np.arange(3)[None, :] != k[:, None]
    drift = np.sum(np.abs(gradient_center) * radius * horizontal, axis=1)
    height = 1.5 * (residual_center + drift) / np.maximum(np.abs(gradient_center[rows, k]), _EPS)
    radius[rows, k] = np.maximum(radius[rows, k], height + 2.0 * tolerance)

    def bracket(selected):
        middle = center[selected]
        widths = radius[selected]
        horizontal_axes = horizontal[selected]
        indices = np.arange(len(middle))
        axes = k[selected]
        pick = indices, axes
        lower, upper = box = down(middle - widths), up(middle + widths)
        grad = polynomial.gradient(box, middle, _take(center_gradient, selected))
        minimum_slope = np.where(sign[selected] > 0, grad[0][pick], -grad[1][pick])
        shortest_height = down(np.minimum(middle[pick] - lower[pick], upper[pick] - middle[pick]))
        horizontal_radius = up(np.maximum(middle - lower, upper - middle)) * horizontal_axes
        horizontal_drift = _sum((np.zeros_like(grad[0]), up(horizontal_radius * _abs(grad))))[1]
        needed = up(residual_center[selected] + horizontal_drift)
        good = (minimum_slope > 0) & (down(minimum_slope * shortest_height) > needed)
        return box, grad, good, minimum_slope, needed

    box, grad, brackets, slope, needed = bracket(slice(None))
    # Near a stationary projected component the linear height estimate can
    # miss a quadratic drift on arbitrarily small cells. Retry using the
    # certified gradient bounds to size the height, then check it afresh.
    retry = ~brackets & (slope > 0) & np.isfinite(needed)
    if retry.any():
        pick = rows[retry], k[retry]
        proposed_height = 1.25 * needed[retry] / slope[retry] + 2.0 * tolerance
        radius[pick] = np.maximum(radius[pick], proposed_height)
        new_box, new_grad, new_brackets, new_slope, _ = bracket(retry)
        brackets[retry] = new_brackets
        slope[retry] = new_slope
        for endpoint, new_endpoint in zip(box + grad, new_box + new_grad):
            endpoint[retry] = new_endpoint

    normal = _hull(normal_net)
    oriented_slope = _sum(multiply(grad, normal))[0]
    normal_upper = _abs(normal)
    normal_length = up(np.sqrt(_sum((np.zeros_like(normal_upper), up(np.square(normal_upper))))[1]))
    minimum_normal_slope = down(oriented_slope / normal_length)

    # Positive Bernstein denominator coefficients give a ratio bound
    # tighter than dividing the numerator hull by the denominator minimum.
    abs_residual = up(_abs(numerator) / denominator[0])
    residual_bound = np.max(abs_residual, axis=(1, 2))
    distance = up(residual_bound / minimum_normal_slope)
    accurate = (minimum_normal_slope > 0) & (distance < tolerance)
    finite = np.isfinite(slope) & np.isfinite(minimum_normal_slope) & np.isfinite(distance)
    finite &= np.all(np.isfinite(box[0]) & np.isfinite(box[1]), axis=1)
    finite &= (net[0][..., 3] > 0).all(axis=(1, 2)) & (denominator[0] > 0).all(axis=(1, 2))
    return np.stack(box, axis=1), distance, slope, brackets & accurate & finite


class CertificateFailure(RuntimeError):
    pass


def certify(net, normal_net, coefficients, tolerance, max_cells):
    polynomial = _PolynomialBounds(coefficients)
    numerator, denominator = pullback(net, coefficients)
    if np.min(denominator[0]) <= 0 or not all(np.isfinite(endpoint).all() for endpoint in numerator + denominator + normal_net):
        raise CertificateFailure("the normalized Bernstein pullback exceeded the enclosure's arithmetic range")
    root = tuple((lo[None], hi[None]) for lo, hi in (net, normal_net, numerator, denominator))
    bytes_per_cell = sum(lo.nbytes + hi.nbytes for lo, hi in root)
    batch_size = max(1, min(32, (4 * 1024**2) // bytes_per_cell))
    pending = [(0, root)]
    boxes = []
    bound = 0.0
    slope = np.inf
    visited = 0
    while pending:
        depth, batch = pending.pop()
        visited += len(batch[0][0])
        if visited > max_cells:
            raise CertificateFailure(f"used {max_cells} proof cells before establishing full parameter coverage")
        spatial, distance, coordinate_slopes, accepted = _certify_batch(*batch, polynomial, tolerance)
        if accepted.any():
            boxes.append(spatial[accepted])
            bound = max(bound, np.max(distance[accepted]))
            slope = min(slope, np.min(coordinate_slopes[accepted]))
        if accepted.all():
            continue
        if depth == 20:
            raise CertificateFailure("a cell still lacked a regular single-sheet tolerance bound after 20 bisections")
        children = [_split(_take(interval, ~accepted), 1 + depth % 2) for interval in batch]
        # Bounded batches keep the certificate's temporary arrays small.
        for start in range(0, len(children[0][0]), batch_size):
            pending.append((depth + 1, tuple(_take(interval, slice(start, start + batch_size)) for interval in children)))
    return np.concatenate(boxes), bound, slope
