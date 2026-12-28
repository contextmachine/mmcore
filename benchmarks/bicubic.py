"""A local height-difference test for a separated contour of case 1.
No solver output is used to classify a cell. The box was chosen after
inspecting the trace discrepancy. Real arithmetic bounds use binary64
values with conservative numerical slack, not directed interval rounding.
"""

import numpy as np
from scipy.interpolate import BSpline
from .geometry import Surface, norm, dot
from .fixtures import surface_case as read_data

U = np.array([0.71, 0.08])
V = np.array([0.90, 0.26])
center = (U + V) * 0.5


def derivative(p, axis, knot, d):
    q = np.moveaxis(p, axis, 0)
    den = knot[d + 1 : -1] - knot[1 : -d - 1]
    assert np.min(den) > 0.0
    return np.moveaxis((np.diff(q, axis=0) * d) / den[:, None, None], 0, axis)


def estimate(s):
    assert s.deg == (3, 3) and np.all(s.h[:, :, 3] == 1.0)
    assert all(np.min(np.diff(k[3:-3])) > 0 for k in s.knots)
    grad = np.zeros((3, 2))
    hess = np.zeros((3, 2, 2))
    for i in [0, 1]:
        a = derivative(s.h[:, :, :3], i, s.knots[i], 3)
        grad[:, i] = np.max(abs(a), axis=(0, 1))
        if i == 0:
            assert np.max(a[:, :, 0]) < 0 or np.min(a[:, :, 0]) > 0
        for j in [0, 1]:
            k = s.knots[j] if j != i else s.knots[j][1:-1]
            b = derivative(a, j, k, 3 - int(i == j))
            hess[:, i, j] = np.max(abs(b), axis=(0, 1))
    return grad, hess


def height(source):
    a, b = source
    ga, ha = estimate(a)
    gb, hb = estimate(b)
    # First input is a graph in separable coordinates everywhere.
    # X(s) and Y(t) are strictly increasing. Its full XY box contains B.
    assert np.ptp(a.h[:, :, 0], axis=1).max() == 0 and np.ptp(a.h[:, :, 1], axis=0).max() == 0
    fs = [BSpline(a.knots[i], np.array([a.h[:, 0, 0], a.h[0, :, 1]])[i], 3) for i in [0, 1]]
    assert all(np.all((s(0) <= b.h[:, :, i]) & (b.h[:, :, i] <= s(1))) for i, s in enumerate(fs))
    lower = np.array([f.derivative().c[:5].min() for f in fs])
    assert np.min(lower) > 29.999
    # Second input is also a graph over the selected rectangle. Its only
    # nonseparable Y poles belong to a row with support below u=1/3.
    assert U[0] > b.knots[0][4] and np.ptp(b.h[1:, :, 1], axis=0).max() == 0.0
    assert np.all(np.diff(b.h[1:, :, 1], axis=1) < 0)
    assert np.all(np.diff(b.h[:, :, 0], axis=0) < 0)
    # Chain-rule bounds. P maps (u,v) to corresponding (s,t) on A.
    dp = gb[:2] / lower[:, None]
    d2p = (hb[:2] + np.array([ha[i, i, i] * np.outer(dp[i], dp[i]) for i in [0, 1]])) / lower[:, None, None]
    bound = hb[2] + dp.T @ ha[2] @ dp + np.einsum("a,aij->ij", ga[2], d2p)
    bound = bound * 1.00001 + 1.0e-7

    def evaluate(q):
        y = b.f(q)[:, :3]
        p = (y[:, :2] + 25.0) / 50.0
        for j, f in enumerate(fs):
            df = f.derivative()
            for _ in range(9):
                p[:, j] -= (f(p[:, j]) - y[:, j]) / df(p[:, j])
        z = a.f(p)[:, :3]
        assert np.min(p) > 0 and np.max(p) < 1 and norm(y[:, :2] - z[:, :2]).max() < 1.0e-10
        deriv = lambda s, t: np.stack([s.f(t, nu=nu)[:, :3] for nu in ((1, 0), (0, 1))], axis=1)
        A = deriv(a, p)
        B = deriv(b, q)
        xy = np.stack([A[:, 0, 0], A[:, 1, 1]], axis=1)
        G = dot(B[:, :, :2], (A[:, :, 2] / xy)[:, None, :]) - B[:, :, 2]
        return z[:, 2] - y[:, 2], G, y

    return evaluate, bound, gb[:2] + 1e-6


def isolate_loop():
    T = list(map(Surface, read_data("n1")["surfaces"]))
    h, H, J = height(T)
    fc = float(h(center[None, :])[0][0])
    assert fc > 0.7
    answers = []
    edge_max = -np.inf
    max_rad = -np.inf
    xy_low = np.full(2, np.inf)
    xy_high = -xy_low
    xy = center[None, :]
    corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    for depth in range(20):
        r = 0.5 * (V - U) / 2**depth
        if depth < 5:
            xy = (xy[:, None, :] + corners * 0.5 * r).reshape(-1, 2)
            continue
        val, G, y = h(xy)
        if depth == 5:
            xy_low = y[:, :2].min(axis=0) - J @ r
            xy_high = y[:, :2].max(axis=0) + J @ r
        # F is the signed height of A above B. Taylor and derivative bounds
        # exclude a zero or establish (q-center) . grad F < 0 throughout.
        margin = abs(G) @ r + 0.5 * r @ H @ r + 1.0e-8
        edge = (abs(xy - center) + r >= (V - U) * 0.5 - 1.0e-12).any(axis=1)
        w = xy - center
        radial = dot(w, G) + abs(G) @ r + (abs(w) + r) @ (H @ r) + 1.0e-8
        negative = val + margin < 0
        clears = abs(val) > margin
        fixed_sign = clears & ~edge | (negative & edge)
        decreasing = (~edge) & (~clears) & (radial < -0.1)
        todo = ~(fixed_sign | decreasing)
        if (edge & negative).any():
            edge_max = max(edge_max, (val + margin)[edge & negative].max())
        if decreasing.any():
            max_rad = max(max_rad, radial[decreasing].max())
        answers.append(
            dict(
                depth=depth,
                cells=len(xy),
                sign_definite=fixed_sign.sum(),
                decreasing=decreasing.sum(),
                children=4 * todo.sum(),
            )
        )
        if not todo.any():
            break
        xy = (xy[todo, None, :] + corners * 0.5 * r).reshape(-1, 2)
    assert not todo.any() and edge_max < 0 and max_rad < 0
    # By continuity every ray from center to boundary has a zero. All zeros
    # on it have strictly negative outward derivative, hence exactly one.
    out = dict(
        uv=[U, V],
        center=center,
        center_height=fc,
        boundary_upper=edge_max,
        radial_derivative_upper=max_rad,
        projected_box=[xy_low, xy_high],
        hessian_bound=H,
        levels=answers,
    )
    return out
