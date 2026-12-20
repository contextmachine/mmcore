from fractions import Fraction as Q
import math
from .exact import Unknown, _power, _bracket, _shrink, _integer_net, _sign, algebra


def dot(a, b):
    return sum(i * j for i, j in zip(a, b))


def cross(a, b):
    return [a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2] for i in range(3)]


def nonnegative(values, work):
    n = len(values)
    stack = [values]
    while stack:
        work.take()
        x = stack.pop()
        if min(x) >= 0:
            continue
        if x[0] < 0 or x[-1] < 0:
            return False
        lo = []
        hi = []
        for i in range(n):
            lo.append(x[0] << (n - 1 - i))
            hi.append(x[-1] << (n - 1 - i))
            x = [a + b for a, b in zip(x, x[1:])]
        stack.extend((lo, hi[::-1]))
    return True


def affine(C, S, tolerance, work):
    if S.shape[:2] != (2, 2) or len(C) > 6:
        raise Unknown
    work.take(16 + len(C) ** 2)
    a, b, c, d = _integer_net(S.reshape(4, 4))
    if not (a[3] == b[3] == c[3] == d[3]) or any(i + l != j + k for i, j, k, l in zip(a, b, c, d)):
        raise Unknown
    p = [c[i] - a[i] for i in range(3)]
    q = [b[i] - a[i] for i in range(3)]
    n = cross(p, q)
    det = dot(n, n)
    if det == 0:
        raise Unknown
    curve = _integer_net(C)
    x = [[r[j] * a[3] - a[j] * r[3] for j in range(3)] for r in curve]
    z = [dot(n, u) for u in x]
    if not any(z):
        raise Unknown
    for i in [0, -1]:
        if z[i] ** 2 <= Q(float(tolerance)) ** 2 * det * (a[3] * curve[i][3]) ** 2:
            raise Unknown
    weights = [det * r[3] for r in curve]
    coords = []
    for v in (cross(q, n), cross(n, p)):
        y = [dot(v, b) for b in x]
        magnitudes = [sum(abs(g * h) for g, h in zip(v, r)) for r in x]
        m = max([*weights, *magnitudes])
        pad = max(1, (32 * (len(C) + 4) * m + (1 << 52) - 1) >> 52)
        if not nonnegative([v + pad for v in y], work) or not nonnegative([b - v + pad for b, v in zip(weights, y)], work):
            raise Unknown
        coords.append(_power(y))
    w = _power(weights)
    poly, sequence, boxes, repeated = _bracket(_power(z), work)
    if not boxes:
        raise Unknown
    results = []
    for bounds in boxes:
        bounds = _shrink(poly, sequence, bounds, work, 84)
        t = (bounds[0] + bounds[1]) / 2
        den = algebra._value(w, t)
        uv = [float(algebra._value(a, t) / den) for a in coords]
        params = (float(t), *(min(1.0, max(0.0, q)) for q in uv))
        if results and results[-1][0][0] == params[0]:
            raise Unknown
        mult = 1
        rem = repeated
        while len(rem) > 1 and _sign(rem, poly, sequence, bounds, work) == 0:
            rem = algebra._derivative(rem)
            mult += 1
        results.append((params, mult))
    return results, None, "affine-plane"
