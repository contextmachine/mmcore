from math import comb

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from mmcore.numeric.intersection.csx import nurbs_csx
from mmcore.nurbs._nurbs_eval import NURBSCurveTuple, NURBSSurfaceTuple
from mmcore.nurbs._nurbs_knots import insert_knot_curve


def _plane(split=False, shift=0.0):
    v = np.array([0.0, 0.0, 1.0, 1.0])
    u = np.array([0.0, 0.0, 0.5, 1.0, 1.0]) if split else v
    p = np.array([[[x + shift, y, 0.0] for y in (0.0, 1.0)] for x in u[1:-1]])
    return NURBSSurfaceTuple(2, 2, u, v, p, np.ones(p.shape[:2]))


def _graph(z, cuts=(), ratio=1.0, shift=0.0):
    degree = z.degree()
    coef = [sum(z.coef[j] * comb(i, j) / comb(degree, j) for j in range(i + 1)) for i in range(degree + 1)]
    knots = np.repeat([0.0, 1.0], degree + 1)
    p = np.column_stack((np.linspace(0.125, 0.875, degree + 1) + shift, np.full(degree + 1, 0.63), coef))
    c = NURBSCurveTuple(degree + 1, knots, p, ratio ** np.arange(degree + 1))
    for t in cuts:
        c = insert_knot_curve(c, t, num=1)
    return c


def _points(curve, surface):
    hits, spans, status = nurbs_csx(curve, surface, tol=1e-6)
    assert status['complete'] and status['boundary_topology_complete'], status
    assert not status['budget_exhausted'] and not spans
    return hits or []


_X = Polynomial([-0.5, 1.0])


@pytest.mark.parametrize('ratio, shift', [(1.0, 0.0), (0.25, 1.0e4), (4.0, 1.0e4)])
@pytest.mark.parametrize('cut_curve, cut_surface', [(True, False), (False, True), (True, True)])
def test_internal_cut_does_not_add_a_third_contact(ratio, shift, cut_curve, cut_surface):
    gap = 2.0e-4
    cuts = [1.0 / (1.0 + ratio)] if cut_curve else []
    curve = _graph(4.0 * (_X**2 - gap**2), cuts, ratio, shift)
    hits = _points(curve, _plane(cut_surface, shift))
    np.testing.assert_allclose(
        [p['u'] for p in hits], [0.5 - 0.75 * gap, 0.5 + 0.75 * gap], atol=1e-9, rtol=0.0
    )


@pytest.mark.parametrize('split', [False, True])
def test_true_middle_crossing_at_a_knot_survives(split):
    hits = _points(_graph(3.0 * _X * (_X**2 - 2.0**-14), [0.5]), _plane(split))
    assert [p['t'] for p in hits] == pytest.approx([0.5 - 2.0**-7, 0.5, 0.5 + 2.0**-7])


@pytest.mark.parametrize('gap', [0.0, 5.0e-7])
def test_simultaneous_knots_keep_one_tangency(gap):
    (hit,) = _points(_graph(_X**2 + gap, [0.5]), _plane(True))
    assert (hit['t'], hit['u'], hit['v']) == pytest.approx((0.5, 0.5, 0.63))


def test_two_crossings_and_an_independent_contact_separated_by_a_ridge():
    z = 0.125 * (_X**2 - 0.01) * (_X**2 + 0.0004)
    assert z(0.45) < -1e-6 and z(0.55) < -1e-6
    hits = _points(_graph(z, [0.5]), _plane(True))
    assert [p['t'] for p in hits] == pytest.approx([0.4, 0.5, 0.6])
    assert hits[1]['certification'] == 'tolerance'
    assert hits[1]['d_min'] == pytest.approx(5.0e-7)


@pytest.mark.parametrize(
    'cuts', [[0.49992, 0.50008], [0.4997, 0.5003], [0.4997, 0.5, 0.5003], [0.4997, 0.4999, 0.5001, 0.5003]]
)
def test_a_short_inserted_span_does_not_turn_crossings_into_an_overlap(cuts):
    gap = 2.0e-4
    hits = _points(_graph(4.0 * (_X**2 - gap**2), cuts), _plane())
    assert [p['t'] for p in hits] == pytest.approx([0.5 - gap, 0.5 + gap], abs=1.0e-10)


def test_tangent_at_exact_dyadic_midpoint_has_multiplicity_two():
    curve = _graph(4.0 * _X**2, [0.5 - 2.0**-13, 0.5 + 2.0**-13])
    (hit,) = _points(curve, _plane())
    assert hit['t'] == 0.5
    assert hit['local_root_certificate']['root_multiplicity'] == 2


def test_tolerance_minimum_on_an_inserted_span_is_one_point():
    curve = _graph(4.0 * _X**2 + 2.0e-7, [0.4997, 0.5003])
    (hit,) = _points(curve, _plane())
    assert hit['t'] == pytest.approx(0.5, abs=1.0e-8)
    assert hit['certification'] == 'tolerance'
    assert hit['d_min'] == pytest.approx(2.0e-7, abs=1.0e-12)


def test_real_internal_curve_segment_stays_an_overlap():
    knots = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 3.0])
    points = np.array([[0.1, 0.3, -0.5], [0.3, 0.3, 5e-7], [0.7, 0.3, 5e-7], [0.9, 0.3, 0.5]])
    c = NURBSCurveTuple(2, knots, points, np.ones(4))
    _, spans, status = nurbs_csx(c, _plane(), tol=1e-6)
    assert status['complete']
    (span,) = spans
    assert span['t_range'] == pytest.approx((1.0, 2.0))


def test_knot_recheck_cannot_overdraw_the_shared_budget():
    curve = _graph(4.0 * (_X**2 - 4.0e-8), [0.4997, 0.5003])
    plane = _plane()
    _, _, full = nurbs_csx(curve, plane, tol=1e-6)
    assert full['complete']
    limit = full['cells_processed'] - 1
    _, _, limited = nurbs_csx(curve, plane, tol=1e-6, max_cells=limit)
    assert limited['cells_processed'] <= limit
    assert not limited['complete'] and limited['budget_exhausted']
    with pytest.raises(RuntimeError):
        nurbs_csx(curve, plane, tol=1e-6, max_cells=limit, return_status=False)


@pytest.mark.parametrize('on_surface', [False, True])
def test_one_transverse_root_close_to_a_knot_has_no_extra_contact(on_surface):
    curve = _graph(.002 * Polynomial([-.4996, 1.]), [] if on_surface else [.5])
    hit, = _points(curve, _plane(on_surface))
    assert hit['t'] == pytest.approx(.4996, abs=1.e-10)
    assert hit.get('certification') != 'tolerance'


def test_one_root_does_not_absorb_a_separate_minimum_at_a_knot():
    graph = .01 * Polynomial([-.2, 1.]) * _X**2 + 5.e-7
    assert graph(.35) > 1.e-6
    roots = _points(_graph(graph, [.5]), _plane())
    assert len(roots) == 2
    assert roots[0]['t'] < .2
    assert roots[1]['t'] == pytest.approx(.5)
    assert roots[1]['certification'] == 'tolerance'
    assert roots[1]['d_min'] == pytest.approx(5.e-7)
