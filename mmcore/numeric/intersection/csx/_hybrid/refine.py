from fractions import Fraction as Q
from math import comb
import numpy as np
from .exact import Unknown


def _change(n, a, b):
    a = Q(float(a))
    b = Q(float(b))

    def weights(k, x):
        return [comb(k, i) * x**i * (1 - x) ** (k - i) for i in range(k + 1)]

    def row(j):
        values = [Q(0)] * (n + 1)
        for k, r in enumerate(weights(n - j, a)):
            for l, s in enumerate(weights(j, b)):
                values[k + l] += r * s
        return values

    return np.array([row(j) for j in range(n + 1)], dtype=object)


def _net(x):
    return np.array([Q(float(i)) for i in x.ravel()], dtype=object).reshape(x.shape)


def _weight(x):
    q = max(x[..., 3].flat)
    return 2 ** max(0, q.numerator.bit_length() - q.denominator.bit_length())


def region(c, s, box, work, bits=12):
    a = np.asarray(box)
    h = np.minimum(1.0, np.maximum(np.full(3, 2.0**-bits), 4.0 * (a[:, 1] - a[:, 0])))
    p = a.mean(axis=1)
    bounds = np.column_stack([np.maximum(0.0, p - h), np.minimum(1.0, p + h)])
    if not np.all(bounds[:, 0] < bounds[:, 1]):
        raise Unknown
    work.take(4 * len(c) ** 2 + 4 * (s.shape[0] + s.shape[1]) * s.shape[0] * s.shape[1])
    U, T, V = [_change(n - 1, *r) for n, r in zip((len(c), *s.shape[:2]), bounds)]
    curve = U @ _net(c)
    patch = np.moveaxis((T @ np.moveaxis(_net(s), -1, 0)) @ V.T, 0, -1)
    center = curve[0, :3] / curve[0, 3]
    for net in (curve, patch):
        net[..., :3] -= net[..., 3:] * center
        net /= Q(_weight(net))
    payload = np.concatenate((bounds.ravel(), np.asarray(curve, float).ravel(), np.asarray(patch, float).ravel()))
    if not np.isfinite(payload).all():
        raise Unknown
    return payload


def isolate(c, s, target, info, work, cap, limit, **options):
    from .native import REASONS

    start = info
    for bits in (12, 18):
        windows = []
        info = start
        while len(windows) < min(cap, 256) and work.remaining:
            window = region(c, s, info['stop'], work, bits=bits)
            bounds = window[:6].reshape(3, 2)
            if any(np.all((bounds[:, 0] <= w[1:6:2]) & (w[0:6:2] <= bounds[:, 1]))
                   for w in windows):
                break
            windows.append(window)
            points, info = target.test(c, limit=min(work.remaining, limit), cap=cap,
                                       _zoom=np.asarray(windows), **options)
            work.take(info['work'])
            if points is not None:
                return points, info
            if REASONS[info['reason']] != 'unresolved' or info['axis'] != -1:
                return None, info
            if not info['owner']:
                break
    return None, info
