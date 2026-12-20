from math import comb

import numpy as np
import pytest

from mmcore.numeric._bezier_common import eval_surface, restrict_net_axis_v
from mmcore.numeric._cap_witness import hemisphere_witness_incremental
from mmcore.numeric.bern_sq_dist import surface_surface_distance_squared_net_homog
from mmcore.numeric.intersection._deflate import minors_Tpsi_from_control_nets
from mmcore.numeric.intersection.ssx._ssx5_singular import _product_weights, polynomial_minors
from mmcore.numeric.intersection.ssx._ssx_implicit_graph import _compose
from mmcore.numeric.intersection.ssx._ssx_kernels import (
    chord_bounds,
    evaluate4,
    regular_correct,
    restrict_tensor,
)
from mmcore.numeric.intersection.ssx._ssx_support import parameter_graph, point_preimage


def _basis(n, t):
    return np.array([comb(n, i) * t**i * (1.0 - t) ** (n - i) for i in range(n + 1)])


def _tensor(a, params):
    for t in params:
        a = np.tensordot(_basis(len(a) - 1, t), a, axes=1)
    return a


@pytest.mark.parametrize("degree", [(1, 1, 1, 1), (2, 1, 3, 4), (5, 3, 2, 3)])
def test_tensor_values_gradients_and_restriction(degree):
    rng = np.random.default_rng(42)
    a = rng.normal(size=tuple(n + 1 for n in degree) + (4,))[::-1]
    a.flags.writeable = False
    for q in (np.zeros(4), np.ones(4), *rng.random((8, 4))):
        values = evaluate4(a, q, True)
        np.testing.assert_allclose(values[0], _tensor(a, q), atol=1e-14)
        for axis in range(4):
            derivative = np.diff(a, axis=axis) * degree[axis]
            np.testing.assert_allclose(values[1 + axis], _tensor(derivative, q), atol=2e-14)

    for _ in range(8):
        bounds = np.sort(rng.random((4, 2)), axis=1)
        expected = a
        for axis, (lo, hi) in enumerate(bounds):
            expected = restrict_net_axis_v(expected, axis, lo, hi, 0.0, 1.0)
        np.testing.assert_allclose(restrict_tensor(a, bounds), expected, atol=1e-14)


@pytest.mark.parametrize("rational", [True, False])
def test_squared_distance_matches_direct_evaluation(rational):
    rng = np.random.default_rng(821)
    for n, m, p, q in [(1, 2, 3, 3), (2, 4, 2, 1), (4, 3, 3, 2)]:
        a = rng.normal(size=(n + 1, m + 1, 3))
        b = rng.normal(size=(p + 1, q + 1, 3))
        if rational:
            a = np.concatenate((a, np.exp(a[..., -1:])), axis=2)
            b = np.concatenate((b, np.exp(b[..., -1:])), axis=2)
        else:
            for got, ref in zip(polynomial_minors(a, b), minors_Tpsi_from_control_nets(a, b)):
                np.testing.assert_allclose(got, ref, rtol=2e-13, atol=1e-12)
        net = surface_surface_distance_squared_net_homog(a, b, rational=rational)
        for params in rng.random((12, 4)):
            x, y = _tensor(a, params[:2]), _tensor(b, params[2:])
            h = x[:3] * y[3] - y[:3] * x[3] if rational else x - y
            assert _tensor(net, params) == pytest.approx(h @ h, rel=1e-12, abs=1e-13)


def test_lifted_graph_recovers_actual_parameters_at_nonuniform_weights():
    rng = np.random.default_rng(41)
    surface = rng.normal(size=(5, 3, 4))
    surface[..., 3] = np.exp(surface[..., 3])
    domain = np.array([[0.7, 1.0], [0.2, 0.4]])
    graph = parameter_graph(surface, domain)
    for q in rng.random((31, 2)):
        v = _tensor(graph, q)
        np.testing.assert_allclose(v[:4], _tensor(surface, q), atol=1e-14)
        expected = domain[:, 0] + np.ptp(domain, axis=1) * q
        np.testing.assert_allclose(v[4:] / v[3], expected, atol=1e-14)


def test_quadratic_composition_respects_translation_and_weight():
    rng = np.random.default_rng(701)
    a = rng.normal(size=(4, 3, 4))
    a[..., 3] = np.exp(a[..., 3])
    origin, scale = np.array([34.0, -56.0, 800.0]), 32.0
    field = rng.normal(size=10)
    coefficients = _compose(a, field, (origin, scale))
    for q in rng.random((25, 2)):
        h = _tensor(a, q)
        h[:3] = (h[:3] - origin * h[-1]) / scale
        value = sum(
            c * h[i] * h[j]
            for c, (i, j) in zip(field, [(i, j) for i in range(4) for j in range(i, 4)])
        )
        assert _tensor(coefficients, q) == pytest.approx(value, rel=3e-13, abs=1e-12)


def test_chord_envelope_bounds_the_whole_paired_segment():
    rng = np.random.default_rng(812)
    for shape in [(2, 2), (3, 4), (6, 3)]:
        net = rng.normal(size=shape + (4,))
        net[..., 3] = np.exp(net[..., 3])
        q = rng.random((19, 2))
        q[0] = 0.0
        q[-1] = 1.0
        q[3, 1] = q[4, 1]
        q[6, 0] = q[7, 0]
        xyz = np.asarray([eval_surface(net, *p, rational=True) for p in q])
        bounds = chord_bounds(net, _product_weights(*shape), q, xyz)
        assert np.isfinite(bounds).all()
        for u in np.linspace(0.0, 1.0, 101):
            uv = q[:-1] * (1.0 - u) + q[1:] * u
            p = np.array([eval_surface(net, *z, rational=True) for z in uv])
            error = np.linalg.norm(p - (xyz[:-1] * (1.0 - u) + xyz[1:] * u), axis=1)
            assert np.all(error <= bounds)


def test_bad_work_arrays_cannot_reach_unchecked_native_loops():
    with pytest.raises(ValueError):
        evaluate4(np.ones((2, 2, 2, 2, 5)), np.zeros(4))
    with pytest.raises(ValueError):
        restrict_tensor(np.ones((3, 3, 4)), [(0.0, 1.1)])
    with pytest.raises(ValueError):
        chord_bounds(np.ones((2, 2, 4)), np.ones((1, 1)), np.ones((3, 2)), np.ones((3, 3)))
    a = np.zeros((2, 2, 4))
    assert regular_correct(a, a, 0.5, 0.5, 0.5, 0.5, 10, 1e-14) is None


def test_open_hemisphere_verification_and_infeasible_normal_set():
    tetrahedron = np.r_[np.eye(3), -np.ones((1, 3))]
    assert hemisphere_witness_incremental(tetrahedron, shuffle=False) is None
    rng = np.random.default_rng(19)
    for _ in range(25):
        rays = rng.normal(size=(130, 3))
        rays[:, 2] = 0.05 + abs(rays[:, 2])
        direction, margin = hemisphere_witness_incremental(rays)
        assert margin > 0.0
        assert np.all(rays @ direction > 0.0)


def test_point_projection_refuses_multiple_preimages_and_denied_work():
    point = np.array([0.5, 0.5, 0.0])
    patch = np.array([[[u, v, 0.0, 1.0] for v in (0.6875, 0.1875, 0.6875)] for u in (0.0, 1.0)])
    assert point_preimage(point, patch, 0.001, lambda n: True) is None
    assert point_preimage(point, patch, 0.001, lambda n: False) is None
    plane = np.array([[[u, v, 0.0, 1.0] for v in (0.0, 1.0)] for u in (0.0, 1.0)])
    (hit,) = point_preimage(point, plane, 0.001, lambda n: True)
    np.testing.assert_allclose([hit["u"], hit["v"]], [0.5, 0.5], atol=1e-9)
    assert point_preimage(point + [0.0, 0.0, 0.1], plane, 0.001, lambda n: True) == []


def test_segment_projection_after_clipping_to_the_other_endpoint():
    from mmcore.numeric.intersection.ssx._ssx5_singular import _segment_distance

    p, q = np.zeros(3), np.array([3.0, 0.0, 0.0])
    a, b = np.array([1.0, 0.01, 0.0]), np.array([2.0, 1.01, 0.0])
    for start, end in [(a, b), (b, a), (a, a)]:
        gap, u, v = _segment_distance(p, q, start, end)
        assert gap == pytest.approx(0.01)
        assert u == pytest.approx(1.0 / 3.0)
        np.testing.assert_allclose((1.0 - v) * start + v * end, a)
    parallel = np.array([2.0, 0.01, 0.0])
    gap, _, _ = _segment_distance(p, q, a, parallel)
    assert gap == pytest.approx(0.01)


def test_native_tangent_and_projection_against_the_rational_jacobian():
    from mmcore.numeric._bezier_common import eval_surface_d1
    from mmcore.numeric.intersection.ssx._ssx_kernels import invert_point, regular_tangent

    rng = np.random.default_rng(256)
    for _ in range(32):
        a, b = (rng.normal(size=shape) for shape in ((3, 5, 4), (4, 3, 4)))
        a[..., 3], b[..., 3] = np.exp(a[..., 3]), np.exp(b[..., 3])
        z = rng.uniform(0.1, 0.9, 4)
        tangent, x, y = regular_tangent(a, b, *z)
        p, ds, dt = eval_surface_d1(a, *z[:2], rational=True)
        q, du, dv = eval_surface_d1(b, *z[2:], rational=True)
        np.testing.assert_allclose([x, y], [p, q], atol=1e-12)
        jac = np.column_stack((ds, dt, -du, -dv))
        assert np.linalg.norm(tangent) == pytest.approx(1.0)
        assert np.linalg.norm(jac @ tangent) <= 1e-12 * np.linalg.norm(jac)
        u, v, gap = invert_point(b, q, seed=z[2:] + 0.001)
        assert gap < 1e-10
        np.testing.assert_allclose([u, v], z[2:], atol=1e-9, rtol=0.0)
    assert regular_tangent(a, a, 0.5, 0.5, 0.5, 0.5) is None


def test_regular_graph_never_discards_a_planted_rational_intersection():
    from examples.ssx.ssx5_analytic_audit import distances_to_polylines
    from mmcore.numeric.intersection.ssx._ssx_kernels import regular_graph

    rng = np.random.default_rng(905)
    tol = 0.0002
    accepted = 0
    for _ in range(100):
        operands = []
        for m, n in [(3, 2), (4, 3)]:
            grid = np.stack(
                np.meshgrid(np.linspace(0.0, 1.0, m), np.linspace(0.0, 1.0, n), indexing="ij"),
                axis=2,
            )
            xyz = grid @ rng.normal(size=(2, 3)) + rng.normal(size=(m, n, 3)) * 0.002
            w = rng.uniform(0.98, 1.02, (m, n, 1))
            net = np.concatenate((xyz * w, w), axis=2)
            h = _tensor(net, rng.random(2))
            net[..., :3] -= h[:3] / h[3] * w
            operands.append(net)
        a, b = operands
        cost, result = regular_graph(
            a, b, _product_weights(3, 2), _product_weights(4, 3), tol, 0.05, 4096
        )
        assert 0 < cost <= 4096
        if result is None:
            continue
        accepted += 1
        assert len(result) >= 2
        assert distances_to_polylines(np.zeros((1, 3)), [result[:, 4:]])[0] <= tol
        assert np.all((0.0 <= result[:, :4]) & (result[:, :4] <= 1.0))
        for q in result:
            for net, uv in [(a, q[:2]), (b, q[2:4])]:
                h = _tensor(net, uv)
                assert np.linalg.norm(h[:3] / h[3] - q[4:]) <= tol
    assert accepted > 40
    used, result = regular_graph(a, b, _product_weights(3, 2), _product_weights(4, 3), tol, 0.05, 1)
    assert used <= 1 and result is None


def test_factorization_distinguishes_a_double_root_from_two_regular_levels():
    from mmcore.numeric.intersection.ssx._ssx_deflation import factor_field

    s = np.array([-0.31, 0.69])

    def product(gap):
        t = s - gap
        coeff = np.array([s[0] * t[0], (s[0] * t[1] + s[1] * t[0]) / 2.0, s[1] * t[1]])
        return np.tile(coeff[:, None], (1, 3))

    def attempt(gap):
        net = product(gap)
        return factor_field(net / np.max(abs(net)), lambda n: True, 16.0 * np.finfo(float).eps)

    factor, rest, error, constant = attempt(0.0)
    assert error <= 16.0 * np.finfo(float).eps
    assert abs(_tensor(factor, (0.31, 0.5))) < 1e-12
    assert rest.size == 1
    assert abs(constant) < error + 2.0 * np.finfo(float).eps
    factor, rest, error, constant = attempt(1e-5)
    assert np.sign(rest[0, 0]) != np.sign(constant)
    assert abs(constant) > error + 2.0 * np.finfo(float).eps


@pytest.mark.parametrize("transpose", [False, True])
def test_separated_scalar_strips_preserve_the_entire_free_axis(transpose):
    from mmcore.numeric.intersection.ssx._ssx_contour import _partition

    a, b = 0.48, 0.48051
    field = np.outer([a * b, a * b - (a + b) / 2.0, (1.0 - a) * (1.0 - b)], [1.0, 1.4, 1.96])
    if transpose:
        field = field.T
    spent, contacts = [], []
    vertices, pieces = _partition(field, 1e-12, np.full(2, 1e-11), 1e-5, 13, spent.append, contacts)
    assert not contacts and len(pieces) == 2 and sum(spent) < 64
    ends = np.array(vertices)
    np.testing.assert_allclose(sorted(ends[:, int(transpose)]), [a, a, b, b], atol=1e-10, rtol=0.0)
    np.testing.assert_array_equal(sorted(ends[:, int(not transpose)]), [0.0, 0.0, 1.0, 1.0])
