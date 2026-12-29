"""Continuous CAD coverage, including holes invisible to sampled membership."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

from benchmarks.fixtures import inputs
from mmcore.numeric.intersection.csx import _ncsx4 as csx
from mmcore.nurbs._nurbs_eval import NURBSCurveTuple, NURBSSurfaceTuple


def _example5():
    data = inputs()["examples"]["overlap5"][0]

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
    curve, surface = _example5()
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
    c, s = _example5()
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
    c, s = _example5()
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
    c, s = _example5()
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
    c, s = _example5()
    rot = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    c = c._replace(control_points=c.control_points @ rot, weights=8 * c.weights)
    s = s._replace(control_points=s.control_points @ rot, weights=s.weights / 8)
    hits, spans, status = csx.nurbs_csx(c, s, 5e-4)
    assert status["complete"] and len(hits) == 9 and len(spans) == 2
    ts = [hit["t"] for hit in hits]
    assert ts.count(65.51258758) == 1
    assert ts[4] < 74.22314717 < ts[5]


def test_seam_identity_requires_exact_closure_in_both_axes():
    curve, surface = _example5()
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
