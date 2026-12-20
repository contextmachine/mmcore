from fractions import Fraction
from itertools import product
from math import comb, sqrt

import numpy as np

import bezier_implicit_fixtures as fixtures
from examples.ssx import bez_ssx5_case11, bez_ssx5_case15
from mmcore.numeric.intersection.csx._bez_csx4 import _subdivide_surface


def _carrier_cases():
    arc = [(-60.0, 15.0, 17 / 16), (0.0, -17.0, 15 / 16), (60.0, 15.0, 17 / 16)]
    cylinder = np.array([[[x * w, y * w, z * w, w] for y in (-20.0, 20.0)] for x, z, w in arc])
    cone = np.array([[[w * f * x, w * y, w * (127.5 + f * (z - 127.5)), w] for y, f in ((-42.5, 0.75), (42.5, 1.25))] for x, z, w in arc])
    parabola = np.array([[[x, y, z, 1.0] for y in (-20.0, 20.0)] for x, z in ((-50.0, 10.0), (0.0, -10.0), (50.0, 10.0))])
    common = (-0.002, -0.00101, -0.001, -0.00099, -0.0005, -0.0001, -1e-5)
    regular = (
        ("std", 0.001, 1, (*common, -1e-6, -1e-7, 0.0, 1e-7, 1e-6, 1e-5, 0.0001, 0.0005, 0.00099, 0.001, 0.00101, 0.002, 0.01)),
        ("tight", 1e-5, 1, (-0.0005, -0.0001, -5e-6, 0.0, 5e-6, 0.0001, 0.0005)),
        ("weighted", 0.001, 3, (-0.002, -0.0005, -0.0001, 0.0, 0.0001, 0.0005, 0.002)),
        ("loose", 0.01, 1, (-0.002, -0.0005, 0.0, 0.0005, 0.002, 0.02)),
        ("fine", 0.001, 1, (-1e-9, -1e-11, -1e-13, 1e-13, 1e-11, 1e-9)),
    )
    conical = (
        ("std", 0.001, 1, (*common, -1e-7, -1e-10, 0.0, 1e-10, 1e-7, 1e-5, 0.0001, 0.0005, 0.00099, 0.001, 0.00101, 0.002)),
        ("tight", 1e-5, 1, (-0.0005, -5e-6, 0.0, 5e-6, 0.0005)),
        ("weighted", 0.001, 3, (-0.002, -0.0005, 0.0, 0.0005, 0.002)),
    )
    for name, patch, samples in (("cylinder", cylinder, regular), ("parabola", parabola, regular), ("cone", cone, conical)):
        for version, tol, ratio, gaps in samples:
            for gap in gaps:
                h = gap * 1.25 if name == "cone" else gap
                curve = np.array([[-40.0, 0.0, h, 1.0], [40.0 * ratio, 0.0, h * ratio, ratio]])
                roots = []
                if h >= 0:
                    x = sqrt(250 * h if name == "parabola" else h * (255 - h))
                    roots = [t / (ratio - (ratio - 1) * t) for t in sorted({0.5 - x / 80, 0.5 + x / 80})]
                yield f"{name}_{version}_{gap:g}", (curve, patch, tol, roots)


def _transforms(c, s, roots):
    def rigid(a):
        b = a.copy()
        b[..., :3] = np.stack((a[..., 2], -a[..., 0], a[..., 1]), axis=-1) + a[..., 3:] * [256.0, -128.0, 32.0]
        return b

    yield "reversed", c[::-1], s[::-1, ::-1], sorted(1 - t for t in roots)
    yield "swapped", c, s.transpose(1, 0, 2), roots
    yield "weighted_line", c * np.array([[1.0], [3.0]]), s, [t / (3 - 2 * t) for t in roots]
    yield "rigid", rigid(c), rigid(s), roots
    yield "elevated", np.array([c[0], (c[0] + c[1]) / 2, c[1]]), s, roots
    yield "shifted", c + [8.0, 0.0, 0.0, 0.0], s, [t - 0.1 for t in roots]
    yield "gauge", c * 8, s / 4, roots
    yield "rational_patch", c, s * np.array([[1.0, 2.0], [2.0, 4.0], [4.0, 8.0]])[:, :, None], roots


def contact_cases():
    cases = dict(_carrier_cases())
    for name, h in product(("cylinder", "cone", "parabola"), ("0", "-0.0005", "0.0005")):
        curve, patch, _, roots = cases[f"{name}_std_{h}"]
        for label, c, s, transformed in _transforms(curve, patch, roots):
            cases[f"{name}_{label}_tight_{h}"] = c, s, 1e-5, transformed

    a = 2.0**-19
    for label, scale, tol in (("raw", 1.0, a / 2), ("scaled", 1024.0, a * 512), ("tighter", 1.0, 1e-7)):
        s = np.array([[[i * 0.5, v, k * a / 4, 1.0] for v in (0.0, 1.0)] for i, k in enumerate((1.0, -1.0, 1.0))])
        s[..., :3] *= scale
        for sign, roots in ((-1, []), (0, [0.5]), (1, [0.25, 0.75])):
            c = np.array([[x, 0.5, a / 16 * sign, 1.0] for x in (0.0, 1.0)])
            c[..., :3] *= scale
            cases[f"shallow_{label}_{sign}"] = c, s, tol, roots

    s = np.array([[[u, v, u * v, 1.0] for v in (0.0, 1.0)] for u in (0.0, 1.0)]) * np.array([[1.0, 2.0], [3.0, 1.0]])[..., None]
    for name, k in (("two", 1 / 64), ("near-miss", -(2.0**-26)), ("tangent", 0.0), ("close-pair", 2.0**-26)):
        c = np.array([s.reshape(4, 4).T @ [1.0, 1.0 + x, 1.0 + x, 1.0 + 2 * x + k] for x in (-0.25, 0.25)])
        roots = [] if k < 0 else sorted({0.5 + 2 * sqrt(k), 0.5 - 2 * sqrt(k)})
        for label, tol in (("std", 0.001), ("tight", 1e-5)):
            cases[f"saddle_{label}_{name}"] = c, s, tol, roots

    def hom(v):
        return np.concatenate([v[..., :3], np.ones((*v.shape[:-1], 1))], axis=-1)

    left, _ = _subdivide_surface(bez_ssx5_case11.S1, 1, 0.5)
    for name, c, s in (("case11", left[:, -1], bez_ssx5_case11.S2), ("bez15", bez_ssx5_case15.S1[0], bez_ssx5_case15.S2)):
        for label, tol in (("std", 0.001), ("tight", 1e-5)):
            cases[f"{name}_{label}"] = hom(c), hom(s), tol, []
    return cases


def _point(net, t):
    n = len(net) - 1
    weights = [comb(n, i) * t**i * (1 - t) ** (n - i) for i in range(n + 1)]
    return [sum(Fraction(x) * w for x, w in zip(row, weights)) for row in zip(*net)]


def _value(patch, u, v):
    return np.array(_point([_point(row, v) for row in patch], u), dtype=float)


def rational_targets():
    for net in (
        fixtures.sphere(),
        fixtures.perturbed_sphere(),
        fixtures.warped_bicubic(2019),
        fixtures.warped_bicubic(2027),
        fixtures.cylinder(),
        fixtures.buse_chen(),
    ):
        yield np.ldexp(np.rint(np.ldexp(net, 24)), -24)


def _grid():
    return product((Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)), repeat=2)


def crossing_curves(s, rng):
    i = np.arange(4, dtype=float)[:, None]
    for u, v in _grid():
        q = _value(s, u, v)
        d = np.ldexp(rng.integers(-64, 65, (3, 4)).astype(float), -6)
        d[:, 3] = [q[3] / 2, 0.0, 0.0]
        c = (
            q
            + (8 * i - 9) * d[0] / 32
            + (32 * i * (i - 1) - 48 * i + 27) * d[1] / 256
            + np.array([0.0, 0.0, -1.0, 5.0])[:, None] * d[2] / 64
        )
        yield c, np.array([0.375, float(u), float(v)])


def tangent_curves():
    for s in rational_targets():
        if min(s.shape[:2]) <= 2:
            continue
        for u, v in _grid():
            q = _value(s, u, v)
            du = (len(s) - 1) * _value(np.diff(s, axis=0), u, v)
            dv = (len(s[0]) - 1) * _value(np.diff(s, axis=1), u, v)
            _, a, b = fixtures.surface_frame(s, np.array([float(u), float(v)]))
            direction = np.eye(4)[np.argmax(abs(np.cross(a, b)))]
            c = (
                q
                + np.array([-3.0, -1.0, 1.0, 3.0])[:, None] * (du + dv) / 128
                + np.array([3.0, -1.0, -1.0, 3.0])[:, None] * direction / 512
            )
            yield c, s, np.array([0.5, float(u), float(v)]), direction
