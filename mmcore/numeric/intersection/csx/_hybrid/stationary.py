from fractions import Fraction as Q
import math
import numpy as np
from .exact import Unknown


def _basis(n, t):
    return [math.comb(n, i) * t**i * (1 - t) ** (n - i) for i in range(n + 1)]


def _tensor(a, u, v):
    U = _basis(len(a) - 1, u)
    V = _basis(len(a[0]) - 1, v)
    return [sum(r * s * Q(float(a[i, j, k])) for i, r in enumerate(U) for j, s in enumerate(V)) for k in range(4)]


def _exact_frame(a, u, v):
    h = _tensor(a, u, v)
    out = [h]
    for axis, t in enumerate((u, v)):
        n = a.shape[axis] - 1
        if n == 0:
            continue
        left, right = (a[:-1], a[1:]) if axis == 0 else (a[:, :-1], a[:, 1:])
        x, y = _tensor(left, u, v), _tensor(right, u, v)
        out.append([n * ((y[j] - x[j]) * h[3] - h[j] * (y[3] - x[3])) for j in range(3)])
    return out


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _prove(C, S, p, work):
    work.take(2 * (C.size + S.size))
    t, u, v = p
    c, dt = _exact_frame(C[:, None, :], t, Q(0))
    s, du, dv = _exact_frame(S, u, v)
    if not any(dt) or any(c[j] * s[3] != s[j] * c[3] for j in range(3)):
        raise Unknown
    normal = [du[j - 2] * dv[j - 1] - du[j - 1] * dv[j - 2] for j in range(3)]
    if not any(normal) or _dot(dt, normal):
        raise Unknown
    scale = max(map(abs, normal))
    return np.array([*p, *(x / scale for x in normal)], float)


def _jets(a, u, v):
    def val(r):
        if not len(r) or not len(r[0]):
            return np.zeros(4)
        return np.einsum("i,j,ijk->k", _basis(len(r) - 1, u), _basis(len(r[0]) - 1, v), r)

    m, n = len(a) - 1, len(a[0]) - 1
    h = val(a)
    x = h[:3] / h[3]
    du = m * val(np.diff(a, axis=0))
    dv = n * val(np.diff(a, axis=1))
    u1 = (du[:3] - x * du[3]) / h[3]
    v1 = (dv[:3] - x * dv[3]) / h[3]

    def d2(hh, r):
        return (hh[:3] - x * hh[3] - r) / h[3]

    uu = d2(m * (m - 1) * val(np.diff(a, 2, axis=0)), 2 * u1 * du[3])
    uv = d2(m * n * val(np.diff(np.diff(a, axis=0), axis=1)), u1 * dv[3] + v1 * du[3])
    vv = d2(n * (n - 1) * val(np.diff(a, 2, axis=1)), 2 * v1 * dv[3])
    return x, u1, v1, uu, uv, vv


def propose(C, S, box, work):
    p = np.asarray(box).mean(axis=1)
    if not np.all(np.isfinite(p)):
        raise Unknown
    origin = S[0, 0, :3] / S[0, 0, 3]

    def center(a):
        b = a / a[..., 3].max()
        b[..., :3] -= b[..., 3:] * origin
        return b

    c, s = center(C), center(S)
    try:
        for i in range(10):
            work.take(3)
            x, a, _, aa, _, _ = _jets(c[:, None, :], p[0], 0.0)
            y, b, d, bb, bd, dd = _jets(s, p[1], p[2])
            n = np.cross(b, d)
            nu = np.cross(bb, d) + np.cross(b, bd)
            nv = np.cross(bd, d) + np.cross(b, dd)
            k = int(np.abs(n).argmax())
            g = x - y
            J = np.column_stack([a, -b, -d])
            g[k] = n @ a
            J[k, :] = [n @ aa, nu @ a, nv @ a]
            q = p - np.linalg.solve(J, g)
            if not np.all((q > 0) & (q < 1)):
                raise Unknown
            if np.array_equal(q, p):
                break
            p = q
    except np.linalg.LinAlgError as e:
        raise Unknown from e
    return p


def candidate(C, S, p, work):
    for limit in (2**16, 2**30):
        z = [Q(float(x)).limit_denominator(limit) for x in p]
        if all(0.0 < x < 1.0 for x in z):
            try:
                return _prove(C, S, z, work)
            except Unknown:
                pass
    raise Unknown


def within_input_roundoff(C, S, p, work, isoline=None):
    if isoline is None:
        source, fixed = C[:, None, :], Q(0)
    else:
        surface, axis, value = isoline
        source = surface.swapaxes(0, 1) if axis == 0 else surface
        fixed = Q(float(value))
        if not 0 <= fixed <= 1 or source.shape[0] != len(C) or source.shape[1] > 9:
            raise Unknown
    work.take(3 * (source.size + S.size))
    t, u, v = [Q(float(x)) for x in p]
    c, dt, *_ = _exact_frame(source, t, fixed)
    s, du, dv = _exact_frame(S, u, v)
    n = [du[i - 2] * dv[i - 1] - du[i - 1] * dv[i - 2] for i in range(3)]
    if not any(n) or not any(dt) or _dot(dt, n):
        return False

    def width(control, a, b, h):
        U = _basis(len(control) - 1, a)
        V = _basis(len(control[0]) - 1, b)
        return [
            sum(r * z * Q(math.ulp(float(control[i, j, k]))) for i, r in enumerate(U) for j, z in enumerate(V)) / (2 * h[3])
            for k in range(3)
        ]

    wc = width(source, t, fixed, c)
    ws = width(S, u, v, s)
    return all(abs(c[k] / c[3] - s[k] / s[3]) <= wc[k] + ws[k] for k in range(3))
