"""Continuous CAD coverage, including holes invisible to sampled membership."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

from benchmarks.fixtures import inputs
from mmcore.numeric.intersection.csx import _ncsx4 as csx
from mmcore.nurbs._nurbs_eval import NURBSCurveTuple, NURBSSurfaceTuple, _tuple_to_nurbs


def _example(name, index=0):
    data = inputs()["examples"][name][index]

    def unpack(cls, fields):
        return cls(**{k: np.asarray(v, float) if isinstance(v, list) else v for k, v in fields.items()})

    return unpack(NURBSCurveTuple, data["c"]), unpack(NURBSSurfaceTuple, data["s"])


def _parts(overlap):
    return [overlap["local_overlap_certificate"], *overlap.get("joined_local_certificates", ())]


def _evaluate_sources(curve, surface):
    # Independent spline basis, original knots and controls, no Bezier extraction.
    def hom(obj):
        w = obj.weights[..., None]
        return np.concatenate((obj.control_points * w, w), axis=-1)

    def cart(h):
        return h[:, :3] / h[:, 3:]

    c = BSpline(curve.knot, hom(curve), curve.order - 1, extrapolate=False)
    m, n = surface.weights.shape
    u = BSpline(surface.knot_u, np.eye(m), surface.order_u - 1, extrapolate=False)
    v = BSpline(surface.knot_v, np.eye(n), surface.order_v - 1, extrapolate=False)
    grid = hom(surface)

    def at(tuv):
        t, a, b = np.asarray(tuv).T
        return cart(c(t)), cart(np.einsum("ni,nj,ijk->nk", u(a), v(b), grid))

    return at


def _check_path(curve, surface, overlaps, tol):
    at = _evaluate_sources(curve, surface)
    f = np.linspace(0.0, 1.0, 257)
    basis = np.stack(((1 - f) ** 3, 3 * f * (1 - f) ** 2, 3 * f * f * (1 - f), f**3), axis=1)
    for overlap in overlaps:
        p, q = at(csx._overlap_ends(overlap))
        assert np.max(np.linalg.norm(p - q, axis=1)) <= tol
        for part in _parts(overlap):
            local = part["local_result"]
            low, high = np.asarray(part["parameter_bounds"]).T
            uv = np.asarray(local["uv_controls"])
            assert uv.shape == (4, 2) and np.all((0 <= uv) & (uv <= 1))
            np.testing.assert_array_equal(uv[[0, -1]].T, [local["u_range"], local["v_range"]])
            t = np.linspace(*local["t_range"], len(f))
            x = np.column_stack((t, basis @ uv))
            p, q = at(low + x * (high - low))
            assert local["certification"] == "tolerance"
            assert np.max(np.linalg.norm(p - q, axis=1)) <= local["residual_bound"] + 1e-12
            assert local["residual_bound"] <= tol
            hits = local["boundary_contacts"]
            params = np.array([[hit[k] for k in "tuv"] for hit in hits])
            p, q = at(low + params * (high - low))
            np.testing.assert_allclose(p, [hit["point"] for hit in hits], rtol=0.0, atol=1e-11)
            assert np.max(np.linalg.norm(p - q, axis=1)) <= tol


@pytest.mark.parametrize("tol", [1.0e-2, 1.0e-3])
def test_full_coverage_preserves_double_seam_and_contact_proposals(tol):
    curve, surface = _example("overlap5")
    points, intervals, status = csx.nurbs_csx(curve, surface, tol)
    assert points is None and status["complete"] and not status["parameter_fibers"]
    assert status["cells_processed"] <= status["max_cells"]
    first, last = intervals
    assert first["t_range"] == (0.0, 65.51258758)
    assert last["t_range"] == (65.51258758, 135.18851873)
    (u0, u1), (v0, v1) = surface.interval()
    assert (first["u_range"][1], first["v_range"][1]) == (u1, v0)
    assert (last["u_range"][0], last["v_range"][0]) == (u0, v1)
    assert [len(_parts(o)) for o in intervals] == [15, 14]
    _check_path(curve, surface, intervals, tol)

    # An explicit budget selects the general solver on the identical data.
    hits, baseline, checked = csx.nurbs_csx(curve, surface, tol, max_cells=status["max_cells"])
    assert hits is None and checked["complete"] and len(baseline) == len(intervals)
    for old, new in zip(baseline, intervals):
        np.testing.assert_allclose(csx._overlap_ends(old), csx._overlap_ends(new), rtol=0.0, atol=1e-10)
        assert len(_parts(old)) == len(_parts(new))
        for a, b in zip(_parts(old), _parts(new)):
            assert a["parameter_bounds"] == b["parameter_bounds"]
            contacts = [part["local_result"]["boundary_contacts"] for part in (a, b)]
            assert sorted(p.get("certification", "exact") for p in contacts[0]) == sorted(
                p.get("certification", "exact") for p in contacts[1]
            )


def test_orientation_and_independent_weights():
    c, s = _example("overlap5")
    rot = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))[0]
    c = c._replace(
        knot=-c.knot[::-1].copy(), control_points=c.control_points[::-1] @ rot, weights=8 * c.weights[::-1]
    )
    s = s._replace(
        knot_u=s.knot_v,
        knot_v=s.knot_u,
        control_points=s.control_points.transpose(1, 0, 2) @ rot,
        weights=s.weights.T.copy(),
    )
    hits, spans = csx.nurbs_csx(c, s, 1e-2, return_status=False)
    assert hits is None
    assert [o["t_range"] for o in spans] == [(-135.18851873, -65.51258758), (-65.51258758, 0.0)]
    _check_path(c, s, spans, 1e-2)


@pytest.mark.parametrize("scale", [1.0e-3, 1.0e3])
def test_change_of_units_and_knot_domains(scale):
    c, s = _example("overlap5")
    c = c._replace(knot=1024.0 * (c.knot + 1024.0), control_points=scale * c.control_points)
    s = s._replace(
        knot_u=s.knot_u * 4 + 65536.0, knot_v=s.knot_v * 16 + 2048.0, control_points=scale * s.control_points
    )
    hits, spans, status = csx.nurbs_csx(c, s, tol=scale * 1.0e-3)
    assert status["complete"] and hits is None
    seam = 1024.0 * (65.51258758 + 1024.0)
    assert [o["t_range"] for o in spans] == [(c.interval()[0], seam), (seam, c.interval()[1])]
    assert all(p["local_result"]["residual_bound"] < scale * 1.0e-3 for o in spans for p in _parts(o))


@pytest.mark.parametrize("tol", [9.5e-4, 5.0e-4])
def test_partial_coverage_survives_tightening_across_the_seam(tol):
    c, s = _example("overlap5")
    hits, spans, status = csx.nurbs_csx(c, s, tol)
    assert status["complete"] and not status["parameter_fibers"]
    assert 0 < status["cells_processed"] < status["max_cells"]
    # Independent reference, 72-digit Cox-de Boor evaluation on the original
    # spline controls, solving C(t)-S(u,v)=0 in each indicated knot span.
    roots = [
        49.135349762811875,
        57.318887084790384,
        57.32436089933450,
        65.51258758,
        74.22174458866788,
        74.22456476796352,
        82.92777597909930,
        82.93959615481759,
        91.64044368412220,
    ]
    if tol == 9.5e-4:
        expected = [(0.0, 65.51258758), (65.51258758, 82.93372876), (91.64440961, 135.18851873)]
        roots = roots[-2:]
    else:
        expected = [(0.0, 49.13050049), (91.64440961, 135.18851873)]
        # One point at the double seam. The cut between the two nearby
        # crossings has a strictly positive gap of about 3.93e-10.
        assert sum(hit["t"] == 65.51258758 for hit in hits) == 1
        assert not any(hit["t"] == 74.22314717 for hit in hits)
    assert [o["t_range"] for o in spans] == expected
    np.testing.assert_allclose([p["t"] for p in hits], roots, rtol=0.0, atol=1e-7)
    assert all("uv_controls" in o["local_overlap_certificate"]["local_result"] for o in (spans[0], spans[-1]))
    a, b = _evaluate_sources(c, s)([[hit[k] for k in "tuv"] for hit in hits])
    assert np.max(np.linalg.norm(a - b, axis=1)) < 1e-10
    np.testing.assert_allclose(a, [hit["point"] for hit in hits], rtol=0.0, atol=1e-10)


def test_tight_seam_is_invariant_under_rotation_and_homogeneous_gauge():
    c, s = _example("overlap5")
    rot = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    c = c._replace(control_points=c.control_points @ rot, weights=8 * c.weights)
    s = s._replace(control_points=s.control_points @ rot, weights=s.weights / 8)
    hits, spans, status = csx.nurbs_csx(c, s, 5e-4)
    assert status["complete"] and len(hits) == 9 and len(spans) == 2
    ts = [hit["t"] for hit in hits]
    assert ts.count(65.51258758) == 1
    assert ts[4] < 74.22314717 < ts[5]


def test_seam_identity_requires_exact_closure_in_both_axes():
    curve, surface = _example("overlap5")
    (u0, u1), (v0, v1) = surface.interval()

    def hit(u, v):
        return dict(t=65.51258758, u=u, v=v)

    middle = hit(0.5 * u1, v1)
    points = [hit(u0, v0), middle, hit(u1, v1), hit(u0, v1), hit(u1, v0)]
    assert csx._dedup_csx_isolated(points, curve, surface, 1e-3) == [points[0], middle]
    changed = surface.control_points.copy()
    changed[-1, 1, 2] += 1e-14
    open_u = surface._replace(control_points=changed)
    assert csx._dedup_csx_isolated(points, curve, open_u, 1e-3) == [points[0], middle, points[2]]


def _saddle():
    # Two rational quadratic spans following z = .1*x*y with a small
    # offset. Geometric weight progressions reparameterize all three axes.
    p = [(0.1, 0.3, 0.00301)]
    for i in range(2):
        u, v = 0.1 + 0.4 * i, 0.3 + 0.1 * i
        p.append((u + 0.2, v + 0.05, 0.1 * (u * v + 0.2 * v + 0.05 * u) + 1e-5))
        p.append((u + 0.4, v + 0.1, 0.1 * (u + 0.4) * (v + 0.1) + 1e-5))
    c = NURBSCurveTuple(3, np.repeat([1.0, 1.5, 3.0], [3, 2, 3]), np.array(p), 1.1 ** np.arange(5))
    net = np.array([[[i, j, 0.1 * i * j] for j in range(2)] for i in range(2)])
    s = NURBSSurfaceTuple(
        2, 2, np.repeat([-3.0, 2.0], 2), np.repeat([4.0, 5.0], 2), net, np.outer([1.0, 1.03], [1.0, 1.04])
    )
    return c, s


def test_multispan_rational_saddle():
    c, s = _saddle()
    hits, spans, status = csx.nurbs_csx(c, s, 1.0e-3)
    assert hits is None and status["complete"]
    assert len(spans) == 1 and spans[0]["t_range"] == c.interval()
    assert len(_parts(spans[0])) == 2
    _check_path(c, s, spans, 1.0e-3)


def test_local_hole_cannot_be_hidden_by_a_rounded_global_knot():
    c, s = _saddle()
    _, spans, _ = csx.nurbs_csx(c, s, 1.0e-3)
    tiles = []
    for cert in _parts(spans[0]):
        lo, hi = np.array(cert["parameter_bounds"]).T
        item = {
            key: tuple(a + (b - a) * np.array(cert["local_result"][key]))
            for a, b, key in zip(lo, hi, ("t_range", "u_range", "v_range"))
        }
        tiles.append(dict(item, local_overlap_certificate=cert))
    identity = csx._OverlapIdentity(c, s, 1.0e-3)
    segments = csx.decompose_curve(c)
    assert csx._valid_coverage(identity, segments, tiles, [])
    short = np.nextafter(1.0, 0.0)
    assert 1.0 + 0.5 * short == 1.5
    tiles[0]["local_overlap_certificate"]["local_result"]["t_range"] = (0.0, short)
    assert not csx._valid_coverage(identity, segments, tiles, [])


def _piece(points, net, bounds=((0.0, 1.0),) * 3):
    c = np.asarray(points, float)
    s = np.asarray(net, float)
    return csx.native.overlap_piece(
        csx.to_homogeneous_1d(c, np.ones(len(c))), csx.to_homogeneous_2d(s, np.ones(s.shape[:2])), bounds, 1e-3
    )[1]


def test_subgrid_gap_prevents_whole_span_certificate():
    # Quadratic peak exactly halfway between samples 32 and 33. The
    # endpoints, interpolation sites and all 65 diagnostic samples pass.
    center = 0.5 + 1.0 / 128

    def gap(t):
        return 1e-3 + 1e-8 - 0.002 * (t - center) ** 2

    assert np.max(gap(np.linspace(0.0, 1.0, 65))) < 1e-3 < gap(center)
    c = [[0.1, 0.5, gap(0.0)], [0.5, 0.5, gap(0.0) + 0.002 * center], [0.9, 0.5, gap(1.0)]]
    plane = [[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)]
    assert _piece(c, plane) is None


def test_fold_and_tolerance_fiber_are_undecided():
    # x = (2u-1)^2 has two lifts at x = 1/4.
    folded = [[[x, y, 0.0] for y in (0.0, 1.0)] for x in (1.0, -1.0, 1.0)]
    assert _piece([[0.25, 0.1, 1e-5], [0.25, 0.9, 1e-5]], folded) is None
    narrow = [[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, 1e-5)]
    assert _piece([[5e-6, 0.1, 1e-5], [5e-6, 0.9, 1e-5]], narrow) is None


def test_nearby_second_preimage_is_not_snapped_to_the_corner():
    # x = u * (u-d). The curve end at (0,0,0) has two exact UV lifts in
    # the proposed vertex chart, so the injectivity test must decline.
    d = 2.0**-30
    surface = np.array([[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, -0.5 * d, 1.0 - d)])
    c = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    hit = dict(t=0.0, u=d, v=0.0, point=c[0])
    assert csx._knot_contacts.shared_vertex(hit, c, surface, False)["u"] == d


def test_a_true_knot_root_cannot_be_excluded():
    c = np.array([[0.25, 0.75, 0.0], [0.35, 0.85, 0.0]])
    s = np.array([[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)])
    status = csx._new_status(64, 10)
    assert not csx._knot_contacts._excludes_endpoint(c, s, 0.0, False, 1e-3, status)
    assert 0 < status["cells_processed"] <= status["max_cells"]


def test_round_trip_cannot_collapse_a_surface_parameter():
    plane = [[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)]
    c = [[0.25, 0.1, 1e-5], [0.25, 0.9, 1e-5]]
    assert _piece(c, plane)["u_range"] == (0.25, 0.25)
    large = float(2**53)
    assert _piece(c, plane, ((0.0, 1.0), (large, large + 2.0), (0.0, 1.0))) is None


@pytest.mark.parametrize(
    "options",
    [
        {"max_cells": 1},
        {"max_results": 0},
        {"max_depth": 0},
        {"tolerance_tier": False},
    ],
)
def test_explicit_controls_stay_on_bounded_path(monkeypatch, options):
    c, s = _saddle()
    monkeypatch.setattr(csx, "_covered_curve", lambda *args: pytest.fail("unexpected coverage call"))
    _, _, status = csx.nurbs_csx(c, s, 1e-3, **options)
    if "max_cells" in options or "max_results" in options:
        assert not status["complete"] and status["budget_exhausted"]
    assert status["cells_processed"] <= status["max_cells"]


@pytest.mark.parametrize(
    "name,index,scale", [("overlap2", 0, 1.0), ("overlap6", 0, 0.001), ("overlap6", 1, 0.001)]
)
@pytest.mark.parametrize("native", [False, True])
def test_linear_edge_chain_keeps_paired_coordinates_and_stops_at_exit(name, index, scale, native):
    c, s = _example(name, index)
    args = (_tuple_to_nurbs(c), _tuple_to_nurbs(s)) if native else (c, s)
    hits, spans, status = csx.nurbs_csx(*args, tol=0.001)
    assert status["complete"] and not status["parameter_fibers"] and hits is None
    assert status["results_processed"] == (3 if index else 4)
    assert status["cells_processed"] <= status["max_cells"]
    (span,) = spans
    end = (693.05762191, 256.50009777, 0.0) if index else (775.93324653, 256.50009777, 82.87562462)
    expected = scale * np.array([[259.71657438, 0.0, 259.71657438], end])
    np.testing.assert_allclose(csx._overlap_ends(span), expected, rtol=0.0, atol=1e-12)
    first, second = _parts(span)
    at = _evaluate_sources(c, s)
    for part, edge in zip((first, second), ((2, 1), (1, 1))):
        local = part["local_result"]
        assert local["patch_edge"] == edge and local["certification"] == "exact"
        assert len(local["boundary_contacts"]) == 2 and len(local["overlap_endpoints"]) == 2
        low, high = np.asarray(part["parameter_bounds"]).T
        params = np.linspace(*np.array(csx._overlap_ends(local)), 257)
        p, q = at(low + params * (high - low))
        assert np.max(np.linalg.norm(p - q, axis=1)) <= local["residual_bound"] + 1e-12
        np.testing.assert_allclose(p[[0, -1]], [h["point"] for h in local["boundary_contacts"]], atol=1e-12)
    # In one direction the curve leaves the plane at a knot. In the
    # reciprocal query it runs off the patch partway through a span.
    if index:
        assert 0.0 < second["local_result"]["t_range"][1] < 1.0
    else:
        t = 0.5 * (c.interval()[1] + span["t_range"][1])
        p, _ = at([[t, 0.0, 0.0]])
        assert p[0, 2] == pytest.approx(33.718711625)
    # The explicitly budgeted solver uses the original product search.
    points, baseline, checked = csx.nurbs_csx(*args, tol=0.001, max_cells=status["max_cells"])
    assert checked["complete"] and points is None and len(baseline) == 1
    np.testing.assert_allclose(csx._overlap_ends(span), csx._overlap_ends(baseline[0]), rtol=0.0, atol=1e-11)


@pytest.mark.parametrize("index", [0, 1])
def test_reversed_edge_chain_after_rigid_motion_and_axis_swap(index):
    c, s = _example("overlap6", index)
    matrix = np.linalg.qr(np.random.default_rng(1089).normal(size=(3, 3)))[0]
    c = c._replace(
        knot=-c.knot[::-1].copy(), control_points=c.control_points[::-1] @ matrix, weights=c.weights[::-1] * 8
    )
    s = s._replace(
        knot_u=s.knot_v,
        knot_v=s.knot_u,
        weights=s.weights.T * 2,
        control_points=s.control_points.transpose(1, 0, 2) @ matrix,
    )
    hits, spans = csx.nurbs_csx(c, s, tol=1e-5, return_status=False)
    assert hits is None
    (span,) = spans
    assert span["t_range"] == pytest.approx((-0.69305762191 if index else -0.77593324653, -0.25971657438))
    assert span["v_range"] == pytest.approx((0.25650009777, 0.0))
    assert all("patch_edge" in p["local_result"] for p in _parts(span))
    a, b = _evaluate_sources(c, s)(csx._overlap_ends(span))
    np.testing.assert_allclose(a, b, atol=1.0e-11, rtol=0.0)


def _polyline(points, weights=None):
    n = len(points)
    return NURBSCurveTuple(
        2,
        np.r_[0.0, np.arange(n), float(n - 1)],
        np.asarray(points, float),
        np.ones(n) if weights is None else np.asarray(weights, float),
    )


def _patch(net, weights=None):
    m, n = np.shape(net)[:2]
    return NURBSSurfaceTuple(
        m,
        n,
        np.repeat([0.0, 1.0], m),
        np.repeat([0.0, 1.0], n),
        np.asarray(net, float),
        np.ones((m, n)) if weights is None else np.asarray(weights, float),
    )


_UNIT = [[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)]


def test_clipped_rational_segments_on_both_sides():
    curve = _polyline([[-1.0, 0.0, 0.0], [0.6, 0.0, 0.0], [2.0, 0.0, 0.0]], [1.0, 1.3, 0.7])
    surface = _patch(_UNIT)
    points, spans, status = csx.nurbs_csx(curve, surface)
    assert status["complete"] and points is None
    (span,) = spans
    assert span["t_range"] == pytest.approx((1 / (1 + 0.6 * 1.3), 1.0 + 0.4 * 1.3 / (0.4 * 1.3 + 0.7)))
    assert span["u_range"] == (0.0, 1.0) and span["v_range"] == (0.0, 0.0)
    a, b = _evaluate_sources(curve, surface)(csx._overlap_ends(span))
    np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-14)


@pytest.mark.parametrize("order", [2, 3, 4])
def test_weighted_straight_edge_of_ruled_patch(order):
    # Shape changes in the transverse direction. The variable weight
    # changes the surface parameter at the same Cartesian position.
    net = [[[x, y, 0.25 * y * y + 0.1 * x * y] for y in np.linspace(0.0, 1.0, order)] for x in (0.0, 1.0)]
    s = _patch(net, [[2.0] * order, [1.0] * order])
    c = _polyline(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, -1.0]],
        [1.0, 1.0, 1.8, 1.0, 1.0],
    )
    hits, spans, status = csx.nurbs_csx(c, s)
    assert status["complete"] and hits is None
    (span,) = spans
    first, last = _parts(span)
    assert span["t_range"] == (1.0, 3.0)
    assert first["local_result"]["u_range"][1] == pytest.approx(4.0 / 7.0)
    assert last["local_result"]["u_range"][0] == pytest.approx(4.0 / 7.0)
    assert first["local_result"]["patch_edge"] == (2, 0)


def test_edge_run_does_not_consume_a_separate_crossing():
    c = _polyline([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.8, 0.3, 1.0], [0.4, 0.6, -1.0]])
    hits, spans, status = csx.nurbs_csx(c, _patch(_UNIT))
    assert status["complete"] and len(hits) == len(spans) == 1
    assert spans[0]["t_range"] == (0.0, 1.0)
    assert tuple(hits[0][k] for k in "tuv") == pytest.approx((2.5, 0.6, 0.45))


def test_unowned_endpoint_stays_a_point():
    c = _polyline([[0.0, 0.0, 1.0], [0.2, 0.0, 0.0], [0.3, 0.3, 1.0]])
    hits, spans, status = csx.nurbs_csx(c, _patch(_UNIT))
    assert status["complete"] and spans is None
    assert len(hits) == 1 and hits[0]["t"] == 1.0


def test_inset_line_keeps_its_interior_parameter():
    c = _polyline([[x, 1e-8, 0.0] for x in (0.0, 0.5, 1.0)])
    hits, spans, status = csx.nurbs_csx(c, _patch(_UNIT), tol=1.0e-3)
    assert status["complete"] and hits is None
    assert spans[0]["v_range"] == pytest.approx((1e-8, 1e-8), abs=1.0e-13)


def test_linear_edge_proof_declines_two_lifts_and_parameter_fibers():
    c = np.array([[0.0, 0.2, 0.0, 1.0], [0.0, 0.8, 0.0, 1.0]])
    for coords in ((0.0, 1.0, 0.0), (0.0, 1.0e-5), (0.0, 0.0)):
        s = np.array([[[x, y, 0.0, 1.0] for y in (0.0, 1.0)] for x in coords])
        assert csx.native.edge_piece(c, s, ((0.0, 1.0),) * 3, 1.0e-3, (1.0e-4,) * 3)[1] is None


def test_edge_interval_that_rounds_to_one_knot_keeps_the_mapping_diagnostic():
    curve = _polyline([[-1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [2.0, 0.0, 0.0]])
    curve = curve._replace(knot=1.0e16 + 2.0 * curve.knot)
    points, intervals, status = csx.nurbs_csx(curve, _patch(_UNIT), tol=1.0e-3)
    assert not status["complete"] and not status["budget_exhausted"]
    assert points is None and intervals is None
    assert len(status["unrepresentable_parameters"]) == 2
    with pytest.raises(RuntimeError, match="global parameter representation"):
        csx.nurbs_csx(curve, _patch(_UNIT), tol=1.0e-3, return_status=False)


def test_nonuniform_bilinear_weights_preserve_edge_parameter_after_clipping():
    c = _polyline(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.55, 0.0], [0.6, 0.81, 1.0]],
        [1.0, 4.0, 1.0, 4.0, 1.0],
    )
    s = _patch(_UNIT, [[1.0, 1.0], [4.0, 1.0]])
    points, spans, status = csx.nurbs_csx(c, s, tol=1.0e-3)
    assert status["complete"] and points is None
    (span,) = spans
    assert span["t_range"] == (1.0, 3.0)
    assert span["v_range"] == pytest.approx((0.0, 4.0 * 0.55 / (4.0 * 0.55 + 0.45)), abs=1.0e-14, rel=0.0)
    assert [part["local_result"]["patch_edge"] for part in _parts(span)] == [(2, 0), (1, 1)]
    p, q = _evaluate_sources(c, s)(csx._overlap_ends(span))
    np.testing.assert_allclose(p, q, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    "name,index,points,interval,pieces",
    [
        ("overlap3", 0, 5, (3.62808532796024, 20.65300965), 1),
        ("overlap3", 1, 0, (5.923756842871704, 20.11190103), 21),
        ("overlap3", 2, 14, None, 0),
        ("overlap4", 0, 0, (91.83300275, 206.24102425), 2),
    ],
)
@pytest.mark.parametrize("native", [False, True])
def test_clipped_runs_and_regular_crossings(monkeypatch, name, index, points, interval, pieces, native):
    c, s = _example(name, index)
    args = (_tuple_to_nurbs(c), _tuple_to_nurbs(s)) if native else (c, s)

    # Count the fallback without using machine-dependent timing thresholds.
    def unexpected(*args, **kwargs):
        pytest.fail("A known, resolved pair fell through to the product solver")

    monkeypatch.setattr(csx, "bez_csx_v4", unexpected)
    hits, spans, status = csx.nurbs_csx(*args, tol=0.001)
    assert status["complete"] and not status["parameter_fibers"]
    assert 0 < status["cells_processed"] <= status["max_cells"]
    assert len(hits or []) == points
    if hits:
        params = [[p[k] for k in "tuv"] for p in hits]
        assert np.all(np.diff(np.asarray(params)[:, 0]) > 0.0)
        a, b = _evaluate_sources(c, s)(params)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=2.0e-12)
        np.testing.assert_allclose(a, [p["point"] for p in hits], rtol=0.0, atol=2.0e-12)
    if interval is None:
        assert spans is None
        return
    (span,) = spans
    assert span["t_range"] == pytest.approx(interval, abs=1.0e-11, rel=0.0)
    assert len(_parts(span)) == pieces
    _check_path(c, s, spans, 0.001)
    if name == "overlap4":
        assert span["u_range"] == (0.0, 0.0)
        assert span["v_range"] == pytest.approx((95.18061972127082, 213.75919236571457), abs=1.0e-10, rel=0.0)
        assert max(p["local_result"]["residual_bound"] for p in _parts(span)) < 9e-9
    elif index == 0:
        assert span["u_range"] == (1.0, 1.0)
        assert hits[0]["t"] > span["t_range"][1]


@pytest.mark.parametrize("tol,intervals", [(0.01, 1), (0.000916, 1), (0.000915, 2)])
def test_true_tolerance_break_and_short_continuation_are_independent(tol, intervals):
    curve, surface = _example("overlap3", 1)
    hits, spans, status = csx.nurbs_csx(curve, surface, tol)
    assert status["complete"] and hits is None and len(spans) == intervals
    # The lower bound at 7.77 exceeds 0.00091538. This is separate
    # from the small transition from the u=22 cut to a curve knot.
    assert any(q["t_range"][0] < 7.77 < q["t_range"][1] for q in spans) == (intervals == 1)
    parts = _parts(spans[-1])
    index = next(i for i, p in enumerate(parts) if p["parameter_bounds"][1] == (22.0, 23.0))
    connector = parts[index]
    assert 0 < index < len(parts) - 1
    before, after = parts[index - 1], parts[index + 1]
    assert before["parameter_bounds"][0] == connector["parameter_bounds"][0]
    assert before["local_result"]["t_range"][1] == connector["local_result"]["t_range"][0]
    assert 0.999 < connector["local_result"]["t_range"][0] < 1.0
    assert connector["local_result"]["t_range"][1] == 1.0
    assert connector["parameter_bounds"][0][1] == after["parameter_bounds"][0][0]
    assert connector["local_result"]["residual_bound"] < 2e-9
    _check_path(curve, surface, spans, tol)


def test_shallow_crossings_within_the_overlap_remain_available_as_contacts():
    curve, surface = _example("overlap3", 1)
    _, spans, status = csx.nurbs_csx(curve, surface, tol=0.001)
    assert status["complete"]
    # Independent reference from the planar curve and the extruded
    # generator. Eliminate u on each span with the polynomial resultant
    # and keep only roots inside the original (t,u,v) domain and arc.
    expected = [
        8.856167340016768,
        8.858881800656764,
        11.107552856888146,
        11.109271202859938,
        13.35837651182374,
        13.360217993553286,
        15.60890236460014,
        15.611417959322402,
        17.860558157153598,
        17.861484044565664,
    ]
    interior = []
    for part in _parts(spans[0]):
        lo, hi = part["parameter_bounds"][0]
        local = part["local_result"]
        for contact in local["boundary_contacts"]:
            t = contact["t"]
            if local["t_range"][0] < t < local["t_range"][1]:
                interior.append(lo + (hi - lo) * t)
    np.testing.assert_allclose(sorted(interior), expected, atol=1e-7, rtol=0.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_tighter_band_keeps_the_six_crossings_outside_the_five_overlaps(reverse):
    c, s = _example("overlap3", 1)
    if reverse:
        c = c._replace(knot=-c.knot[::-1], control_points=c.control_points[::-1], weights=c.weights[::-1])
        s = s._replace(
            order_u=s.order_v,
            order_v=s.order_u,
            knot_u=s.knot_v,
            knot_v=s.knot_u,
            control_points=s.control_points.transpose(1, 0, 2),
            weights=s.weights.T,
        )
    points, intervals, status = csx.nurbs_csx(c, s, tol=0.0005)
    assert status["complete"] and len(intervals) == 5
    expected = [8.8561673400, 11.1075528569, 11.1092712029, 13.3602179936, 17.8605581572, 20.1119856104]
    np.testing.assert_allclose(sorted(abs(p["t"]) for p in points), expected, atol=1e-7, rtol=0.0)
    assert all(p.get("certification") != "tolerance" for p in points)
    x, y = _evaluate_sources(c, s)([[p[k] for k in "tuv"] for p in points])
    assert np.max(np.linalg.norm(x - y, axis=1)) < 1.0e-10


def test_shared_minimum_requires_a_positive_gap_and_a_single_surface_lift():
    window = ((1.0, 1.0), (0.4999, 0.5001), (0.4999, 0.5001))
    line = np.array([[0.0, 0.5, 0.0], [0.5, 0.5, 0.0]])
    plane = np.array(_UNIT)
    assert not csx.native.shared_minimum(line, plane, False, 0, window, 0.001)
    line[:, 2] = 1.0e-5
    assert csx.native.shared_minimum(line, plane, False, 0, window, 0.001)
    # x = .5 + (u-.5)^2 - d^2 has two equally close feet.
    d = 2.0e-5
    folded = np.array([[[x - d * d, y, 0.0] for y in (0.0, 1.0)] for x in (0.75, 0.25, 0.75)])
    assert not csx.native.shared_minimum(line, folded, False, 0, window, 0.001)


@pytest.mark.parametrize("name,index", [("overlap3", 0), ("overlap3", 1), ("overlap3", 2), ("overlap4", 0)])
def test_mixed_results_follow_reversal_rotation_and_knot_scaling(name, index):
    c, s = _example(name, index)
    roots, spans, original = csx.nurbs_csx(c, s, 0.001)
    rotation = np.linalg.qr(np.random.default_rng(945).normal(size=(3, 3)))[0]
    cr = c._replace(
        knot=-8 * c.knot[::-1], weights=c.weights[::-1] * 4, control_points=c.control_points[::-1] @ rotation
    )
    sr = s._replace(
        order_u=s.order_v,
        order_v=s.order_u,
        knot_u=s.knot_v * 8,
        knot_v=s.knot_u * 8,
        weights=s.weights.T * 2,
        control_points=s.control_points.transpose(1, 0, 2) @ rotation,
    )
    hits, ranges, check = csx.nurbs_csx(cr, sr, 0.001)
    assert check["complete"] and original["complete"]

    def restore(t, u, v):
        return (-t / 8, v / 8, u / 8)

    np.testing.assert_allclose(
        [restore(p["t"], p["u"], p["v"]) for p in reversed(hits or [])],
        [(p["t"], p["u"], p["v"]) for p in roots or []],
        rtol=0.0,
        atol=1.0e-11,
    )
    assert len(spans or []) == len(ranges or [])
    for r, q in zip(spans or [], reversed(ranges or [])):
        np.testing.assert_allclose(
            csx._overlap_ends(r), [restore(*p) for p in reversed(csx._overlap_ends(q))], rtol=0.0, atol=1.0e-11
        )
        assert len(_parts(q)) == len(_parts(r))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("weights", [1.0, 1.25])
@pytest.mark.parametrize(
    "z,roots",
    [
        ((1e-7, 1e-7, 0.1000001), []),
        ((1e-7, 1e-7, -0.0999999), [0.001]),
        ((2e-5, -0.00148, 0.09702), [0.01, 0.02]),
    ],
)
def test_tangent_departure_does_not_consume_distinct_crossings(reverse, weights, z, roots):
    # The first piece follows a plane. The second may turn away or
    # cross it once or twice. A geometric weight progression changes
    # only the speed. Reverse it to exercise the other attachment end.
    p = np.array([[0.1 + 0.2 * i, 0.5, h] for i, h in enumerate((z[0], z[0], *z))])
    w = weights ** np.arange(5)
    c = NURBSCurveTuple(3, np.repeat([0.0, 1.0, 2.0], [3, 2, 3]), p, w)
    ts = [1.0 + x / (weights + (1.0 - weights) * x) for x in roots]
    if reverse:
        c = c._replace(control_points=p[::-1].copy(), weights=w[::-1].copy())
        ts = [2.0 - x for x in reversed(ts)]
    hits, spans, status = csx.nurbs_csx(c, _patch(_UNIT), tol=1.0e-4)
    assert status["complete"] and len(spans) == 1
    assert spans[0]["t_range"] == ((1.0, 2.0) if reverse else (0.0, 1.0))
    np.testing.assert_allclose([p["t"] for p in hits or []], ts, rtol=0.0, atol=1.0e-10)
