from fractions import Fraction

import numpy as np
import pytest
from scipy.interpolate import BPoly, BSpline

from mmcore.numeric.intersection._root_box_certificate import exact_bernstein_value
from mmcore.numeric.intersection._span_pairs import candidate_pairs
from mmcore.numeric.intersection.csx import nurbs_csx
from mmcore.numeric.intersection.csx._ncsx4 import _OverlapIdentity, _merge_overlaps_by_t
from mmcore.nurbs._nurbs_eval import NURBSCurveTuple, NURBSSurfaceTuple, _tuple_to_nurbs
from mmcore.nurbs._nurbs_knots import decompose_curve
from mmcore.nurbs._nurbs_param_tol import nurbs_surface_param_tolerance
from mmcore.nurbs import _core, _nurbs_knots


@pytest.mark.parametrize("order", [2, 3, 4])
@pytest.mark.parametrize("clamped", [False, True])
def test_native_extraction_matches_numpy_bit_for_bit(order, clamped):
    rng = np.random.default_rng(864)
    for i in range(40):
        sites = np.cumsum(np.exp(rng.uniform(-7., 6., 12))) - 200.
        multiplicities = rng.integers(1, order+1, len(sites))
        if clamped:
            multiplicities[0] = multiplicities[-1] = order
        if i == 0:
            multiplicities[1:-1] = order-1
        knots = np.repeat(sites, multiplicities)
        knots.flags.writeable = False
        count = len(knots) - order
        actual = _core._extraction_matrices(knots, order, count)
        expected = _nurbs_knots._bezier_extraction_numpy(knots, order, count)
        assert actual is not None
        for a, b in zip(actual, expected):
            if b is None:
                assert a is None
            else:
                assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def test_extraction_retains_degree_and_layout_fallbacks():
    for order in (2, 5, 6):
        knots = np.repeat([0., .3, 1.], [order, 1, order])
        values = np.repeat(knots, 2)[::2]
        for a, b in zip(_nurbs_knots._bezier_extraction(values, order, order+1),
                        _nurbs_knots._bezier_extraction_numpy(knots, order, order+1)):
            np.testing.assert_array_equal(a, b)


def _plane():
    knots = np.array([0.0, 0.0, 1.0, 1.0])
    controls = np.array([[[u, v, 0.0] for v in (0.0, 1.0)] for u in (0.0, 1.0)])
    return NURBSSurfaceTuple(2, 2, knots, knots, controls, np.ones((2, 2)))


def _depart_and_return(scale, weights):
    points = np.array([[0.25, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, 1.0], [0.5, 0.5, 0.0], [0.75, 0.5, 0.0]])
    knots = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0]) * scale
    return NURBSCurveTuple(2, knots, points, weights)


@pytest.mark.parametrize('scale', [1.0e-3, 1.0, 1.0e3, 1.0e5])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('native', [False, True])
def test_curve_parameter_scale_cannot_bridge_two_disjoint_overlaps(scale, reverse, native):
    weights = np.array([0.5, 2.0, 1.0, 0.5, 2.0]) if native else np.ones(5)
    curve = _depart_and_return(scale, weights)
    surface = _plane()
    if reverse:
        curve = curve._replace(
            control_points=curve.control_points[::-1].copy(), weights=curve.weights[::-1].copy()
        )
    if native:
        curve, surface = _tuple_to_nurbs(curve), _tuple_to_nurbs(surface)
    roots, spans, status = nurbs_csx(curve, surface, tol=0.001)
    assert status['complete'] and status['boundary_topology_complete'], status
    assert not roots and len(spans) == 2
    np.testing.assert_allclose(
        np.array([o['t_range'] for o in spans]) / scale, [[0.0, 1.0], [3.0, 4.0]], atol=1e-10, rtol=0.0
    )
    expected = np.array([[0.25, 0.5], [0.5, 0.75]])
    if reverse:
        expected = expected[::-1, ::-1]
    np.testing.assert_allclose([o['u_range'] for o in spans], expected, atol=1.0e-10, rtol=0.0)


@pytest.mark.parametrize('degree', [1, 2, 3, 5])
@pytest.mark.parametrize('clamped', [True, False])
def test_rational_curve_extraction_agrees_with_source_span_by_span(degree, clamped):
    rng = np.random.default_rng(705)
    order = degree + 1
    knots = np.r_[np.zeros(order), 0.17, np.full(degree, 0.25), np.full(order, 0.7), 0.86, np.ones(order)]
    if not clamped:
        knots[:degree] = np.arange(-degree, 0)
        knots[-degree:] = np.arange(2, degree + 2)
    n = len(knots) - order
    points = rng.normal(size=(n, 3))[::-1]
    weights = rng.uniform(0.25, 3.0, n)[::-1]
    points.flags.writeable = weights.flags.writeable = False
    source = NURBSCurveTuple(order, knots, points, weights)
    spline = BSpline(knots, np.column_stack((points * weights[:, None], weights)), degree)
    spans = decompose_curve(source)
    breaks = np.unique(knots[degree : n + 1])
    assert len(spans) == len(breaks) - 1
    for span, lo, hi in zip(spans, breaks[:-1], breaks[1:]):
        assert span.interval() == (lo, hi)
        assert len(span.control_points) == order
        t = lo + (hi - lo) * np.array([0.01, 0.125, 0.5, 0.875, 0.99])
        controls = np.column_stack((span.control_points * span.weights[:, None], span.weights))
        np.testing.assert_allclose(BPoly(controls[:, None], (lo, hi))(t), spline(t), rtol=2.0e-13, atol=2.0e-14)
        assert not np.shares_memory(span.control_points, source.control_points)


def test_control_speed_uses_each_knot_interval_once():
    surface = _plane()._replace(
        knot_u=np.array([2.0, 2.0, 12.0, 12.0]), knot_v=np.array([-5.0, -5.0, 95.0, 95.0])
    )
    assert nurbs_surface_param_tolerance(surface, 0.001) == pytest.approx((0.01, 0.1))
    with pytest.raises(ValueError):
        nurbs_surface_param_tolerance(surface._replace(weights=np.zeros((2, 2))), 0.001)


def test_many_disjoint_spans_do_not_revisit_completed_chains():
    curve = _depart_and_return(1.0, np.ones(5))
    identity = _OverlapIdentity(curve, _plane(), 0.001)
    calls = 0
    original = identity.same

    def counted(first, second):
        nonlocal calls
        calls += 1
        return original(first, second)

    identity.same = counted
    records = [
        dict(t_range=(i / 100.0, (i + 0.5) / 100.0), u_range=(0.0, 0.5), v_range=(0.0, 0.0)) for i in range(400)
    ]
    assert _merge_overlaps_by_t(records, identity.ptol[0], identity) == records
    assert calls < 2 * len(records)


def test_sparse_and_dense_candidate_sets_keep_inclusive_padding():
    curve = NURBSCurveTuple(
        2, np.array([0.0, 0.0, 1.0, 1.0]), np.array([[0.25, 0.5, 0.25], [0.5, 0.5, 0.25]]), np.ones(2)
    )
    far = curve._replace(control_points=curve.control_points + [0.0, 0.0, 1.0])
    plane = _plane()
    assert candidate_pairs([far, curve], [plane], 0.125) == [(1, 0)]
    assert candidate_pairs([far] * 1024 + [curve], [plane] * 1024, 0.125) == [(1024, i) for i in range(1024)]
    assert candidate_pairs([curve], [plane], 0.124) == []


@pytest.mark.parametrize('shape', [(4, 3), (3, 5, 4), (2, 3, 4, 3)])
def test_exact_tensor_evaluation_matches_fraction_de_casteljau(shape):
    net = np.random.default_rng(933).normal(size=shape)[::-1]
    net.flat[0] = np.nextafter(0.0, 1.0)
    params = (Fraction(3, 17), Fraction(2, 7), Fraction(79, 83))[: len(shape) - 1]
    work = np.vectorize(Fraction.from_float, otypes=[object])(net)
    for t in params:
        while len(work) > 1:
            work = (1 - t) * work[:-1] + t * work[1:]
        work = work[0]
    assert exact_bernstein_value(net, params) == tuple(work)
