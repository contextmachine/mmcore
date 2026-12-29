from fractions import Fraction as Q
from math import comb, gcd, isqrt, lcm

from mmcore.numeric._work_budget import DownCounter
from mmcore.numeric.intersection import _exact_univariate as algebra


class Exhausted(Exception):
    pass


class Unknown(Exception):
    pass


class Work(DownCounter):
    def take(self, n=1):
        if self.remaining < n:
            raise Exhausted
        self.spend(n)


def _integer_net(P):
    return _integer_rows(P.tolist())


def _integer_rows(rows):
    parts = [[x.as_integer_ratio() for x in v] for v in rows]
    scale = max(b for row in parts for a, b in row)
    data = [[a * (scale // b) for a, b in row] for row in parts]
    common = gcd(*(h for row in data for h in row))
    if common > 1:
        data = [[h // common for h in row] for row in data]
    if max(abs(x).bit_length() for row in data for x in row) > 320:
        raise Unknown
    return data


def collinear_segments(first, second):
    """Test exact collinearity of two Cartesian control-point pairs.

    Positive weights can change traversal speed along a straight segment.
    Forming rounded homogeneous products first could change the line test.
    """
    try:
        p, q, a, b = _integer_rows(first.tolist() + second.tolist())
    except Unknown:
        return False
    direction = [q[i] - p[i] for i in range(3)]
    axis = max(range(3), key=lambda i: abs(direction[i]))
    if not direction[axis]:
        return False
    for point in (a, b):
        x = point[axis] - p[axis]
        for i in range(3):
            if direction[axis] * (point[i] - p[i]) != direction[i] * x:
                return False
    return True


def _power(z):
    n = len(z) - 1
    return algebra._trim([comb(n, i) * sum((-1) ** (i - j) * comb(i, j) * z[j] for j in range(i + 1)) for i in range(n + 1)])


def _add(a, b, sign=1):
    r = list(a) + [0] * max(0, len(b) - len(a))
    for i, x in enumerate(b):
        r[i] += sign * x
    return algebra._trim(r)


def _mul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] += x * y
    return algebra._trim(r)


def _det3(a, b, c):
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def _bilinear(c, S):
    a = _integer_net(S.reshape(4, 4))
    dual = [[(-1) ** (i + j) * _det3(*(r[:j] + r[j + 1 :] for r in a[:i] + a[i + 1 :])) for j in range(4)] for i in range(4)]
    det = sum(x * y for x, y in zip(dual[0], a[0]))
    if det == 0:
        raise Unknown
    controls = [[sum(h * k for h, k in zip(row, p)) * (1 if det > 0 else -1) for p in c] for row in dual]
    z = list(map(_power, controls))
    f = _add(_mul(z[0], z[3]), _mul(z[1], z[2]), -1)
    return z, f, controls


def _ruled(c, S):
    n = len(c) - 1
    if any(n * p[j] != (n - i) * c[0][j] + i * c[-1][j] for i, p in enumerate(c) for j in range(4)):
        raise Unknown
    if all(c[0][3] * c[-1][j] == c[-1][3] * c[0][j] for j in range(3)):
        raise Unknown
    swapped = S.shape[1] != 2
    if swapped:
        S = S.transpose(1, 0, 2)
    if S.shape[1] != 2 or S.shape[0] > 5:
        raise Unknown
    ends = _integer_net(S.reshape(-1, 4))
    sides = [[_power([p[j] for p in ends[k::2]]) for j in range(4)] for k in (0, 1)]
    x = [[[i] for i in c[0]], [[i] for i in c[-1]], *sides]

    def cofactor(i):
        rows = [r for r in range(4) if r != i]
        cols = []
        for j in range(4):
            a, b, d = (x[t] for t in range(4) if t != j)
            col = [0]
            for k, r in enumerate(rows):
                s, t = rows[(k + 1) % 3], rows[(k + 2) % 3]
                minor = _add(_mul(b[s], d[t]), _mul(b[t], d[s]), -1)
                col = _add(col, _mul(a[r], minor), (-1) ** (i + j))
            cols.append(col)
        return cols

    z = cofactor(3)
    f = [0]
    for j in range(4):
        f = _add(f, _mul(z[j], x[j][3]))
    return z, f, cofactor, swapped


def _scale_to_int(g):
    denom = lcm(*(x.denominator for x in g))
    a = [x.numerator * (denom // x.denominator) for x in g]
    return [x // gcd(*a) for x in a]


def _bracket(f, work):
    g = gcd(*f)
    if not g:
        raise Unknown
    p = [v // g for v in f]
    if len(p) == 1:
        return p, [], [], [1]
    if len(p) == 2:
        t = Q(-p[0], p[1])
        return p, [], [(t, t)] if 0 <= t <= 1 else [], [1]
    if len(p) == 3:
        c, b, a = p
        d = b * b - 4 * a * c
        if d < 0:
            return p, [], [], [1]
        q = isqrt(d)
        if q * q == d:
            roots = sorted({Q(-b + q, 2 * a), Q(-b - q, 2 * a)})
            return p, [], [(t, t) for t in roots if 0 <= t <= 1], ([b, 2 * a] if d == 0 else [1])
    square, repeated, sequence, boxes = algebra.isolate_root_intervals(list(map(Q, p)), work.take)
    return _scale_to_int(square), sequence, boxes, _scale_to_int(repeated)


def _int_value(p, t):
    n, d = t.numerator, t.denominator
    accum, den = p[-1], 1
    for a in reversed(p[:-1]):
        den *= d
        accum = accum * n + a * den
    return accum


def _shrink(poly, sequence, box, work, bits):
    a, b = box
    if a == b:
        return box
    if not _int_value(poly, a) or not _int_value(poly, b):
        q = list(map(Q, poly))
        while a != b and (not _int_value(poly, a) or not _int_value(poly, b)):
            a, b = algebra._refine(q, sequence, (a, b), work.take)
        if a == b:
            return a, b
    den = lcm(a.denominator, b.denominator)
    u, v = a.numerator * (den // a.denominator), b.numerator * (den // b.denominator)
    neg = _int_value(poly, a) < 0
    if neg == (_int_value(poly, b) < 0):
        raise Unknown
    while ((v - u) << bits) > den:
        work.take()
        n = u + v
        u, v, den = u * 2, v * 2, den * 2
        y, m = poly[-1], 1
        for c in reversed(poly[:-1]):
            m *= den
            y = y * n + c * m
        if y == 0:
            return (Q(n, den),) * 2
        if (y < 0) == neg:
            u = n
        else:
            v = n
    return Q(u, den), Q(v, den)


def _sign(h, poly, sequence, box, work):
    if not any(h):
        return 0
    if box[0] == box[1]:
        v = _int_value(h, box[0])
        return (v > 0) - (v < 0)
    lo, hi = algebra._range(h, *box)
    if lo > 0 or hi < 0:
        return 1 if lo > 0 else -1
    return algebra._sign_at_root(list(map(Q, poly)), sequence, box, list(map(Q, h)), work.take)[0]


def solve(C, S, work):
    if min(S.shape[:2]) != 2 or len(C) > 6:
        raise Unknown
    work.take(8 + len(C) * len(C) + S.size)
    c = _integer_net(C)
    bilinear = S.shape[:2] == (2, 2)
    if bilinear:
        coeff, f, controls = _bilinear(c, S)
        if not any(f):
            return identity_spans(coeff, controls, work)
    else:
        coeff, f, cofactor, swapped = _ruled(c, S)
    poly, seq, boxes, repeat = _bracket(f, work)
    roots = []
    for box in boxes:
        work.take()
        box = _shrink(poly, seq, box, work, 72)
        values = coeff
        signs = [_sign(y, poly, seq, box, work) for y in values]
        if bilinear:
            if min(signs) < 0:
                continue
        else:
            if not any(signs):
                for i in (0, 1, 2):
                    values = cofactor(i)
                    signs = [_sign(y, poly, seq, box, work) for y in values]
                    if any(signs):
                        break
            if not any(signs[:2]) or not any(signs[2:]):
                raise Unknown
            if signs[0] * signs[1] < 0 or signs[2] * signs[3] < 0:
                continue
        mult = 1
        while len(repeat) >= mult + 1:
            deriv = repeat
            for _ in range(mult - 1):
                deriv = algebra._derivative(deriv)
            if _sign(deriv, poly, seq, box, work) != 0:
                break
            mult += 1
        for bits in (72, 128, 256):
            if bits > 72:
                box = _shrink(poly, seq, box, work, bits)
            w = (box[0] + box[1]) / 2
            vals = [algebra._value(y, w) if sg else Q(0) for y, sg in zip(values, signs)]
            if any(not (sg == 0 or sg * x > 0) for x, sg in zip(vals, signs)):
                continue
            a, b, c0, d = vals
            if bilinear:
                params = w, (c0 + d) / sum(vals), (b + d) / sum(vals)
            else:
                r = d / (c0 + d)
                params = (b / (a + b), r, w) if swapped else (b / (a + b), w, r)
            triple = tuple(map(float, params))
            if any(t in (0.0, 1.0) and h != t for t, h in zip(triple, params)):
                continue
            break
        else:
            raise Unknown
        if any(z[0] == triple for z in roots):
            raise Unknown
        roots.append((triple, mult))
    return sorted(roots), None, ("bilinear" if bilinear else "line-ruled")


def identity_spans(z, ctrl, work):
    def lift(t, signs):
        v = [algebra._value(k, t) if sg else Q(0) for k, sg in zip(z, signs)]
        if any(s * x <= 0 for s, x in zip(signs, v) if s) or sum(v) <= 0:
            raise Unknown
        a, b, c, d = v
        return float(t), float((c + d) / sum(v)), float((b + d) / sum(v))

    if min(min(p) for p in ctrl) >= 0:
        return (
            [],
            [(lift(Q(0), [a[0] for a in ctrl]), lift(Q(1), [a[-1] for a in ctrl]))],
            "bilinear-identity",
        )
    product = [1]
    for p in z:
        if len(p) > 1:
            product = _mul(product, p)
    if len(product) > 13 or max(w.bit_length() for w in product) > 1800:
        raise Unknown
    poly, seq, boxes, _ = _bracket(product, work)
    b = [_shrink(poly, seq, x, work, 96) for x in boxes]
    if not b or b[0] != (0, 0):
        b.insert(0, (Q(0), Q(0)))
    if b[-1] != (1, 1):
        b.append((Q(1), Q(1)))
    if any(float(x[1]) >= float(y[0]) for x, y in zip(b, b[1:])):
        raise Unknown
    inside = []
    for x, y in zip(b, b[1:]):
        mid = (x[1] + y[0]) / 2
        inside.append(all(_int_value(p, mid) >= 0 for p in z))
    endpoints = []
    for w in b:
        signs = [_sign(p, poly, seq, w, work) for p in z]
        endpoints.append(lift(sum(w) / 2, signs) if min(signs) >= 0 else None)
    pairs = []
    points = []
    first = None
    for i, point in enumerate(endpoints):
        left = i > 0 and inside[i - 1]
        right = i < len(inside) and inside[i]
        if point is None:
            if left or right:
                raise Unknown
            continue
        if not (left or right):
            points.append((point, None))
        if right and not left:
            first = point
        if left and not right:
            if first is None or point[0] <= first[0]:
                raise Unknown
            pairs.append((first, point))
            first = None
    return points, pairs, "bilinear-identity"
