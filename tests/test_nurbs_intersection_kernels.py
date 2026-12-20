import numpy as np
import pytest

from mmcore.numeric import bern
from mmcore.numeric._bern_homog import closest_grid_parameter, correct_bezier
from mmcore.numeric._bezier_common import eval_curve, eval_surface, eval_surface_d1, newton_ccx, newton_csx
from mmcore.numeric.intersection.csx import _bez_csx4 as csx
from mmcore.numeric.intersection.csx._hybrid import CSXContext
from mmcore.numeric.intersection.ssx._ssx_kernels import (
    regular_trial,
    rim_endpoints,
    separated_on_axes,
    vector_excludes_zero,
)
from mmcore.numeric.intersection.ssx._ssx_substrate import GaussMapBern


def _plane():
    return np.array([[[u, v, 0.0, 1.0] for v in (0.0, 1.0)] for u in (0.0, 1.0)])


@pytest.mark.parametrize('axis', [0, 1, 2, 3, -1])
@pytest.mark.parametrize('t', [0.0, 0.375, 1.0])
def test_four_parameter_subdivision_matches_reference(axis, t, monkeypatch):
    net = np.random.default_rng(2023).normal(size=(3, 5, 2, 3, 4))
    net = net[:, ::-1]
    net.flags.writeable = False
    actual = bern.de_casteljau_split_nd(net, axis, t)
    monkeypatch.setattr(bern, '_USE_CYTHON_SPLIT', False)
    expected = bern.de_casteljau_split_nd(net, axis, t)
    for x, y in zip(actual, expected):
        np.testing.assert_allclose(x, y, atol=2e-15, rtol=2e-15)
        assert not np.shares_memory(x, net)


def test_native_correctors_respect_bounds_and_remeasure_residuals():
    plane = _plane()
    line = np.array([[0.25, 0.75, -1.0, 1.0], [0.5, 1.5, 2.0, 2.0]])
    line.flags.writeable = False
    t, u, v, gap, _ = newton_csx(line, plane, 0.2, 0.4, 0.6, rational=True)
    np.testing.assert_allclose([t, u, v], [1.0 / 3.0, 0.25, 0.75], atol=1e-12, rtol=0.0)
    assert np.linalg.norm(gap) <= 1.0e-12
    t, u, v, gap, _ = newton_csx(
        line, plane, 0.2, 0.4, 0.6, rational=True, bounds=(0.0, 0.25, 0.0, 1.0, 0.0, 1.0)
    )
    assert 0.0 <= t <= 0.25 and 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0
    np.testing.assert_allclose(gap, eval_curve(line, t) - eval_surface(plane, u, v), atol=1e-15)
    edge = np.array([[0.0, 0.75, 0.0, 1.0], [1.0, 0.75, 0.0, 1.0]])
    t, v, gap, _ = newton_ccx(line, edge, 0.15, 0.55, rational=True)
    np.testing.assert_allclose([t, v], [1.0 / 3.0, 0.25], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(gap, eval_curve(line, t) - eval_curve(edge, v), atol=1e-15)


def test_projection_rejects_bad_buffers_and_rank_deficiency():
    plane = _plane()
    point = np.array([0.25, 0.625, 0.5])
    controls = np.broadcast_to(plane[:1, :1], plane.shape).copy()
    for patch in (plane[..., :3].copy(), np.empty((0, 2, 4)), np.ones((34, 3, 4)), controls):
        assert correct_bezier(None, None, patch, point, (0.2, 0.3), None, 1.0e-10, 0.0, 20, 1.0e-12) is None
    assert correct_bezier(None, None, None, point, (), None, 1.0e-10, 0.0, 20, 1.0e-12) is None
    assert closest_grid_parameter(np.ones((4, 5)), point, 16) is None
    assert closest_grid_parameter(np.ones((4, 4)), point, 0) is None
    u, v, d = csx._project_point_on_surface(point, plane, 0.5, 0.5, 0.001, True)
    np.testing.assert_allclose([u, v, d], [0.25, 0.625, 0.5], atol=1e-12, rtol=0.0)


def test_edge_reuse_requires_complete_work_and_compatible_limits(monkeypatch):
    calls = []

    def solve(a, b, **kwargs):
        calls.append(kwargs)
        complete = kwargs['max_cells'] >= 5 and kwargs['max_results'] >= 2
        return dict(
            isolated=[],
            overlaps=[],
            cells_processed=min(5, kwargs['max_cells']),
            budget_exhausted=not complete,
            boundary_topology_complete=complete,
            unresolved_obligations_complete=complete,
        )

    monkeypatch.setattr(csx, 'bez_ccx_v4', solve)
    ctx = CSXContext(cache_size=1)
    curve, edge = _plane()

    def run(cells=10, cap=2, tier=True):
        return csx._edge_intersections(curve, edge, 0.001, True, cells, cap, tier, ctx)

    assert run(cells=1)['budget_exhausted']
    assert not ctx.edge_contacts
    assert run()['cells_processed'] == run(cap=3)['cells_processed'] == 5
    assert len(calls) == 2 and ctx.counters['edge_reuse'] == 1
    assert run(cells=3)['budget_exhausted']
    assert run(cap=1)['budget_exhausted']
    run(tier=False)
    edge[0, 0] += 0.125
    run()
    assert len(calls) == 6 and len(ctx.edge_contacts) == 1


def test_regular_trial_keeps_orientation_and_refuses_a_singular_pair():
    a = _plane()
    b = np.array([[[u, 0.5, v - 0.5, 1.0] for v in (0.0, 1.0)] for u in (0.0, 1.0)])
    start = np.array([0.3, 0.5, 0.3, 0.5])
    target = np.array([0.4, 0.42, 0.4, 0.51])
    args = (
        start,
        target,
        np.array([0.3, 0.5, 0.0]),
        np.array([1.0, 0.0, 1.0, 0.0]) / np.sqrt(2.0),
        np.array([1.0, 0.0, 0.0]),
        1e-3,
        8e-4,
        32,
        1e-14,
        True,
    )
    q, d, x, direction, speed, length, cosine = regular_trial(a, b, *args)
    np.testing.assert_allclose(eval_surface(a, *q[:2]), x, atol=1.0e-14)
    np.testing.assert_allclose(eval_surface(b, *q[2:]), x, atol=1.0e-14)
    assert d[0] > 0.0 and d[2] > 0.0
    np.testing.assert_allclose(direction, [1.0, 0.0, 0.0], atol=1.0e-14)
    np.testing.assert_allclose([speed, length, cosine], [1.0 / np.sqrt(2.0), 0.1, 1.0])
    assert regular_trial(a, a, *args) is None


def test_whole_rim_bound_rejects_an_interior_bulge_and_a_long_chord():
    line = np.array([[0.0, 0.0, 0.0, 1.0], [0.5, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]])
    bulge = line.copy()
    bulge[1, 2] += 0.01
    assert rim_endpoints(line, bulge, 0.001, 2.0) is None
    assert rim_endpoints(line, line, 0.001, 0.5) is None
    np.testing.assert_array_equal(rim_endpoints(line, line, 0.001, 2.0), line[[0, -1], :3])


def test_nonfinite_or_zero_directions_cannot_exclude_a_pair():
    controls = np.ones((2, 3, 3))
    directions = np.array([[[np.nan, 0.0, 1.0]], [[0.0, 0.0, 0.0]]])
    assert not separated_on_axes(
        controls, controls, np.ones((2, 3)), directions, np.ones((2, 3)), 0.001, 128 * np.finfo(float).eps
    ).any()
    assert not vector_excludes_zero(np.array([[np.nan, 0.0], [1.0, 0.0]]), 1.0, 1.0e-12)
    with pytest.raises(ValueError):
        separated_on_axes(controls, controls[:1], np.ones((2, 3)), directions, np.ones((2, 3)), 0.001, 1.0e-12)


def test_rational_gauss_map_agrees_with_the_quotient_rule():
    rng = np.random.default_rng(9001)
    for shape in ((3, 4), (5, 3)):
        w = rng.uniform(0.25, 2.0, shape)
        net = np.concatenate((rng.normal(size=(*shape, 3)) * w[..., None], w[..., None]), axis=2)
        normals = GaussMapBern.from_surf(net, rational=True)._map
        assert np.all(normals[..., 3] > 0.0)
        for u, v in rng.uniform(0.01, 0.99, (8, 2)):
            _, du, dv = eval_surface_d1(net, u, v)
            np.testing.assert_allclose(
                eval_surface(normals, u, v), np.cross(du, dv), atol=1.0e-11, rtol=1.0e-12
            )
