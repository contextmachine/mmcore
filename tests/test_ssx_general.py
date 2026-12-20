from math import comb

import numpy as np
import pytest

from examples.ssx.bez_ssx5_baseline import make_cases
from examples.ssx.bez_ssx5_case14 import S1, S2
from mmcore.numeric._bezier_common import eval_surface
from mmcore.numeric.bern import de_casteljau_split_nd
from mmcore.numeric.intersection.ssx import _bez_ssx5 as ssx, nurbs_ssx
from mmcore.nurbs._nurbs_eval import NURBSSurfaceTuple, _tuple_to_nurbs, evaluate_nurbs_surface


def _patch(net, limits=((0.0, 1.0), (0.0, 1.0)), split_axis=None):
    nu, nv = net.shape[:2]
    knots = [np.repeat(domain, order) for domain, order in zip(limits, (nu, nv))]
    if split_axis is not None:
        left, right = de_casteljau_split_nd(net, t=0.41, axis=split_axis)
        order = net.shape[split_axis]
        knots[split_axis] = np.insert(knots[split_axis], order, [0.41] * (order - 1))
        rest = np.take(right, np.arange(1, order), axis=split_axis)
        net = np.concatenate((left, rest), axis=split_axis)
    return NURBSSurfaceTuple(nu, nv, *knots, net[..., :3] / net[..., 3:], net[..., 3].copy())


def _complete(result):
    assert result["complete"] and not result["status"]["reasons"], result["status"]
    work = result["status"]["work"]
    assert sum(work["cell_counts"].values()) == work["cells_processed"] <= work["max_cells"]
    assert work["csx_calls"] <= work["max_csx_calls"]
    assert work["output_items"] <= work["max_output_items"]
    assert work["postprocess_work"] <= work["max_postprocess_work"]


def _paired(a, b, branch, tol, fractions=(0.0, 0.25, 0.5, 0.75, 1.0)):
    q, x = map(np.asarray, branch.curve)
    assert len(x) == len(q) >= 2
    for frac in fractions:
        params = (1.0 - frac) * q[:-1] + frac * q[1:]
        path = (1.0 - frac) * x[:-1] + frac * x[1:]
        if 0.0 < frac < 1.0 and not isinstance(a, np.ndarray):
            bounds = np.vstack((a.interval(), b.interval()))
            closed = []
            for source in (a, b):
                for axis in (0, 1):
                    controls = np.moveaxis(source.control_points, axis, 0)
                    weights = np.moveaxis(source.weights, axis, 0)
                    closed.append(
                        np.array_equal(controls[0], controls[-1])
                        and np.array_equal(weights[0], weights[-1])
                    )
            jumps = np.logical_and(
                np.abs(np.diff(q, axis=0)) > 0.5 * np.ptp(bounds, axis=1), closed
            )
            for i, j in zip(*np.nonzero(jumps)):
                np.testing.assert_allclose(sorted(q[i : i + 2, j]), bounds[j], atol=1e-10, rtol=0.0)
                assert np.linalg.norm(x[i] - x[i + 1]) <= tol
                params[i, j] = q[i, j]
        for point, uv in zip(path, params):
            pair = []
            for source, yz in zip((a, b), (uv[:2], uv[2:])):
                if isinstance(source, np.ndarray):
                    assert np.all((0.0 <= yz) & (yz <= 1.0))
                    y = eval_surface(source, *yz, rational=source.shape[2] == 4)
                else:
                    bounds = np.array(source.interval())
                    assert np.all((bounds[:, 0] <= yz) & (yz <= bounds[:, 1]))
                    y = evaluate_nurbs_surface(source, *yz, d_order=0)["S"]
                assert np.linalg.norm(point - y) <= tol
                pair.append(y)
            assert np.linalg.norm(pair[0] - pair[1]) <= tol


def _lift(net, axis):
    p = np.moveaxis(net, axis, 0)
    out = np.zeros((len(p) + 1, *p.shape[1:]))
    t = np.arange(1, len(p) + 1)[:, None, None] / len(p)
    out[:-1] += t[::-1] * p
    out[1:] += t * p
    return np.moveaxis(out, 0, axis)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("tol", [1e-3, 1e-5])
def test_changed_degree_orientation_and_projective_scale(swap, tol):
    a = np.ldexp(_lift(S1, 1).swapaxes(0, 1)[::-1], 500)
    b = np.ldexp(_lift(S2, 0)[::-1], -500)
    if swap:
        a, b = b, a
    result = ssx.bez_ssx(a, b, atol=tol, max_cells=16000)
    _complete(result)
    assert not result["points"] and not result["overlap_regions"]
    assert result["status"]["work"]["csx_calls"] >= 8
    (branch,) = result["branches"]
    assert not branch.closed
    q, x = branch.curve
    if tol == 1e-3:
        assert branch.kind == "tangential"
        ends = np.array([S1[0, 0, :3], S2[0, 0, :3]])
        assert min(np.linalg.norm(x[[0, -1]] - z, axis=1).max() for z in (ends, ends[::-1])) < tol
        assert sorted((g.surface, g.kind) for g in result["singularities"]) == [
            (1, "cusp_curve"),
            (2, "cusp_curve"),
        ]
    else:
        assert branch.kind == "transversal" and not result["singularities"]
        assert result["status"]["work"]["cell_counts"]["implicit_graph"] > 0
        assert abs(x[:, 2].max() - 28.88546928) < 1e-4
        assert np.isclose(
            np.linalg.norm(np.diff(x, axis=0), axis=1).sum(), 59.99642, rtol=0.0, atol=3e-4
        )
        assert np.all(np.diff(q[:, 0 if swap else 2]) > 0.0)
    _paired(a, b, branch, tol)


@pytest.mark.parametrize("use_core", [False, True])
def test_nurbs_contacts_keep_the_actual_domains_and_step_limit(use_core):
    pair = [_patch(net, ((2.0, 5.0), (7.0, 10.0))) for net in (S1, S2)]
    actual = [_tuple_to_nurbs(x) for x in pair] if use_core else pair
    result = nurbs_ssx(*actual, atol=0.001, max_xyz_step=0.8, max_cells=8000)
    _complete(result)
    (branch,) = result["branches"]
    assert not result["points"] and branch.kind == "tangential"
    assert np.max(np.linalg.norm(np.diff(branch.curve[1], axis=0), axis=1)) <= 0.8
    _paired(*pair, branch, 0.001)


def test_single_deflation_contact_uses_the_original_parameter_frame():
    local = ssx.BoundaryPoint(np.array([0.5, 0.9, 0.1, 1.0]), np.array([1.0, 2.0, 3.0]), (2, 0))
    original = ssx.BoundaryPoint(np.array([0.25, 0.9, 0.1, 1e-8]), local.xyz, (2, 0))
    rows = [np.zeros((2, 2, 2, 2)) for _ in range(4)]
    for originals, expected in [(None, local), ([original], original)]:
        f, points = ssx._deflate_tangent_cell(
            S1, S2, *rows, ((0.0, 1.0),) * 4, [local], 0.001, originals=originals
        )
        assert not f and len(points) == 1
        np.testing.assert_array_equal(points[0].stuv, expected.stuv)
        np.testing.assert_array_equal(points[0].xyz, expected.xyz)


def _curved_pair(roots=(), weighted=False, height_scale=0.0002, degree=5):
    def make(x0, x1, order, ratio, offset):
        n = order - 1
        i = np.arange(order)
        x, y = np.linspace(x0, x1, order), np.linspace(x0, x1, 3)
        xx = x0 * x0 + 2 * x0 * (x - x0) + (x1 - x0) ** 2 * i * (i - 1) / (n * (n - 1))
        yy = np.array([x0 * x0, x0 * x1, x1 * x1])
        z = 0.45 * xx[:, None] - 0.2 * yy[None, :] + 0.25 * x[:, None] * y[None, :] + offset
        grid = np.stack(
            [
                np.broadcast_to(x[:, None], z.shape),
                np.broadcast_to(y[None, :], z.shape),
                z,
                np.ones_like(z),
            ],
            axis=-1,
        )
        return grid * (ratio**i)[:, None, None] if weighted else grid

    if roots:
        power = np.polynomial.polynomial.polyfromroots(roots)
        n = len(roots)
        height = np.array(
            [sum(power[k] * comb(i, k) / comb(n, k) for k in range(i + 1)) for i in range(n + 1)]
        )[:, None]
    else:
        n = degree
        height = np.tile([-0.25, 0.25, 0.75], (n + 1, 1))
        height[-1] -= 0.5
        height *= height_scale
    return make(-0.5, 1.5, 3, 0.75, 0.0), make(0.0, 1.0, n + 1, 1.2, height)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_regular_graph_bounds_actual_locus_and_both_charts(weighted, reverse):
    from examples.ssx.ssx5_analytic_audit import distances_to_polylines

    a, b = _curved_pair(weighted=weighted, height_scale=4.0, degree=2)
    if reverse:
        a, b = b[::-1].swapaxes(0, 1), a[:, ::-1]
    tol = 0.001
    result = ssx.bez_ssx(a, b, atol=tol, max_xyz_step=0.05)
    _complete(result)
    assert result["status"]["work"]["csx_calls"] == 0
    assert result["status"]["work"]["cell_counts"]["regular_graph"] > 0
    (branch,) = result["branches"]
    assert branch.kind == "transversal" and not branch.closed
    assert not result["points"] and not result["singularities"]
    _, points = branch.curve
    assert np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) <= 0.05
    x = np.linspace(0.0, 1.0, 1025)
    y = 0.25 + 0.5 * x * x
    exact = np.column_stack((x, y, 0.45 * x * x - 0.2 * y * y + 0.25 * x * y))
    assert np.max(distances_to_polylines(exact, [points])) <= tol
    assert np.max(distances_to_polylines(points, [exact])) <= tol
    _paired(a, b, branch, tol)


@pytest.mark.parametrize("roots", [(0.48, 0.48001), (0.17, 0.29, 0.58, 0.85)])
@pytest.mark.parametrize("variant", ["polynomial", "swapped", "multi_span"])
def test_distinct_crossings_survive_tracing_and_knot_stitching(roots, variant):
    a, b = _curved_pair(roots, weighted=variant != "polynomial")
    tol = 0.0005
    if variant == "multi_span":
        a, b = _patch(a, split_axis=1), _patch(b, split_axis=0)
        result = nurbs_ssx(a, b, atol=tol, max_cells=60000)
    else:
        if variant == "swapped":
            a, b = b, a
        result = ssx.bez_ssx(a, b, atol=tol, max_cells=60000)
    _complete(result)
    assert not result["points"] and not result["singularities"]
    branches = sorted(result["branches"], key=lambda p: p.curve[1][0, 0])
    assert len(branches) == len(roots)
    for x, branch in zip(roots, branches):
        assert branch.kind == "transversal" and not branch.closed
        path = branch.curve[1]
        np.testing.assert_allclose(path[:, 0], x, atol=1e-7, rtol=0.0)
        np.testing.assert_allclose(sorted(path[[0, -1], 1]), [0.0, 1.0], atol=1e-7, rtol=0.0)
        _paired(a, b, branch, tol, (0.0, 0.5, 1.0))


@pytest.mark.parametrize("swap", [False, True])
def test_implicit_direction_on_a_rational_quintic(swap):
    a, b = _curved_pair(weighted=True)
    if swap:
        a, b = b, a
    result = ssx.bez_ssx(a, b, atol=1e-5, max_cells=20000)
    _complete(result)
    assert result["status"]["work"]["cell_counts"]["implicit_graph"] > 0
    (branch,) = result["branches"]
    assert not branch.closed and not result["points"] and not result["singularities"]
    x = branch.curve[1]
    np.testing.assert_allclose(x[:, 1], 0.25 + 0.5 * x[:, 0] ** 5, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(sorted(x[[0, -1], 0]), [0.0, 1.0], atol=1e-8, rtol=0.0)
    _paired(a, b, branch, 1e-5)


def test_implicit_direction_does_not_reset_the_ledger():
    a, b = _curved_pair((0.48, 0.48001))
    result = ssx.bez_ssx(a, b, atol=0.0005, max_cells=20000)
    _complete(result)
    work = result["status"]["work"]
    assert work["cell_counts"]["implicit_graph"] > 0
    limit = work["cells_processed"] - 1
    limited = ssx.bez_ssx(a, b, atol=0.0005, max_cells=limit)
    assert not limited["complete"] and "work_budget" in limited["status"]["reasons"]
    assert limited["status"]["work"]["cells_processed"] <= limit


@pytest.mark.parametrize("offset", [0.3, 0.01, 0.005])
def test_contour_preserves_an_isolated_touch_next_to_a_repeated_component(offset):
    from test_bez_ssx5_singular import _line_plus_touch

    a, b = _line_plus_touch(0.5 - offset)
    result = ssx.bez_ssx(a, b, atol=0.001, rational=False, max_cells=24000)
    _complete(result)
    assert result["status"]["work"]["cell_counts"]["implicit_contour"] > 0
    (branch,) = result["branches"]
    assert branch.kind == "tangential" and not branch.closed
    assert not result["points"]
    (touch,) = result["singularities"]
    assert touch.kind == "tangent_point"
    np.testing.assert_allclose(touch.xyz, [0.7, 0.5 - offset, 0.0], atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(branch.curve[1][:, 1], 0.5, atol=1e-8, rtol=0.0)
    _paired(a, b, branch, 0.001)


@pytest.mark.parametrize("case", ["loop", "shifted", "small", "mixed", "boundary", "cusp"])
def test_singular_components_complete_without_dropping_another_locus(case):
    import test_bez_ssx5_singular as fixtures
    from test_ssx5_tangent_regular_remainder import _line_and_circles

    a, b = {
        "loop": fixtures._closed_tangent_loop,
        "shifted": fixtures._offlattice_tangent_ring,
        "small": lambda: fixtures._touch_plus_loop(0.001),
        "mixed": lambda: _line_and_circles([(0.3125, 0.1875, 0.125), (0.75, 0.8125, 0.09375)]),
        "boundary": fixtures._skew_ruled_touch_near_overlap,
        "cusp": fixtures._cusp_edge_on_split_plane,
    }[case]()
    result = ssx.bez_ssx(a, b, atol=0.001, rational=False, max_cells=45000)
    _complete(result)
    assert not result["points"]
    kinds = sorted((b.kind, b.closed) for b in result["branches"])
    singular = [g.kind for g in result["singularities"]]
    if case == "mixed":
        assert kinds == [("tangential", False), ("transversal", True), ("transversal", True)]
        assert not singular
    elif case in ("loop", "shifted"):
        assert kinds == [("tangential", True)] and not singular
    elif case == "small":
        assert kinds == [("transversal", True)] and singular == ["tangent_point"]
    elif case == "boundary":
        assert kinds == [("overlap", False)] and singular == ["tangent_point"]
        np.testing.assert_allclose(result["singularities"][0].xyz, [0.5, 0.003, 0.0], atol=1e-8)
    else:
        assert singular == ["cusp_curve"] and len(kinds) == 1
    for branch in result["branches"]:
        _paired(a, b, branch, 0.001, (0.0, 0.5, 1.0))


def test_terminal_arc_is_not_a_duplicate_of_its_neighbor():
    pair = make_cases()[9]
    result = ssx.bez_ssx(pair.S1, pair.S2, atol=0.001, rational=False)
    _complete(result)
    assert len(result["branches"]) == 2 and not result["points"]
    branch = min(result["branches"], key=lambda b: b.curve[0][:, 0].min())
    q, x = branch.curve
    assert q[:, 0].min() == 0.0
    endpoint = int(np.argmax(q[:, 3]))
    assert q[endpoint, 3] == 1.0
    np.testing.assert_allclose(
        x[endpoint], [39.66180486, -64.58301224, 2.55052199], atol=1e-6, rtol=0.0
    )
    for br in result["branches"]:
        _paired(pair.S1, pair.S2, br, 0.001)


def test_case19_closes_through_the_short_patch():
    from examples.ssx._case_19_data import surf1, surf2

    result = nurbs_ssx(surf1, surf2, atol=0.001)
    _complete(result)
    (branch,) = result["branches"]
    assert branch.closed and not result["points"]
    q, x = branch.curve
    assert np.linalg.norm(x[-1] - x[0]) <= 0.001
    assert abs(np.linalg.norm(np.diff(x, axis=0), axis=1).sum() - 35.618) < 0.02
    ends = np.array(
        [[-121.95348844, 24.96574331, 0.85383029], [-121.95352101, 24.9648564, 0.85379015]]
    )
    for p in ends:
        assert np.min(np.linalg.norm(x - p, axis=1)) < 1e-6
    _paired(surf1, surf2, branch, 0.001, (0.0, 0.5, 1.0))


def test_coincident_nurbs_keep_one_whole_parameter_region():
    from examples.ssx.case_18 import s1, s2

    result = nurbs_ssx(s1, s2, atol=0.001, max_cells=10000)
    _complete(result)
    (region,) = result["overlap_regions"]
    assert not result["points"]
    assert len(region.boundary) == 1 and len(region.uv1_loops) == 1
    assert len(region.uv2_loops) == 1
    for loop in (region.uv1_loops[0], region.uv2_loops[0]):
        np.testing.assert_allclose(loop[0], loop[-1], atol=1e-10)
        areas = loop[:, 0] * np.roll(loop[:, 1], -1) - loop[:, 1] * np.roll(loop[:, 0], -1)
        assert abs(0.5 * abs(areas.sum()) - 40.23201613 * 32.0) < 1e-6
    assert {i for i, _ in region.boundary[0]} == set(range(len(result["branches"])))
    for branch in result["branches"]:
        assert branch.kind == "overlap"
        _paired(s1, s2, branch, 0.001, (0.0, 0.5, 1.0))


@pytest.mark.parametrize("other", ["s3", "s2_offset"])
def test_covered_endpoint_fibers_are_absorbed_across_nurbs_patches(other):
    from examples.ssx import case_18

    s1, s3 = case_18.s1, getattr(case_18, other)

    result = nurbs_ssx(s1, s3, atol=0.001, max_cells=25000)
    _complete(result)
    (branch,) = result["branches"]
    assert branch.kind == "tangential" and not branch.closed and not result["points"]
    assert sorted(g.surface for g in result["singularities"]) == [1, 2]
    for g in result["singularities"]:
        axis = 2 * (g.surface - 1)
        parameter = g.samples[:, axis]
        domain = (s1, s3)[g.surface - 1].interval()[0]
        np.testing.assert_allclose([parameter.min(), parameter.max()], domain)
        assert np.max(np.diff(np.sort(parameter))) <= (domain[1] - domain[0]) / 4.0
        for sample in g.samples:
            for surface, uv in ((s1, sample[:2]), (s3, sample[2:])):
                point = evaluate_nurbs_surface(surface, *uv, d_order=0)["S"]
                assert np.linalg.norm(g.xyz - point) <= 0.001
    _paired(s1, s3, branch, 0.001)


def test_periodic_circle_closes_across_roundoff_but_a_real_slit_stays_open():
    from test_nssx5 import big_plane, cylinder
    from mmcore.numeric.intersection.ssx._nssx5 import _axis_closed

    patch = cylinder()
    cp = patch.control_points.copy()
    cp[-1, :, 1] = -2.45e-16
    periodic = patch._replace(control_points=cp)
    assert _axis_closed(periodic, 0)
    result = nurbs_ssx(periodic, big_plane(0.4), atol=0.001)
    _complete(result)
    (branch,) = result["branches"]
    assert branch.closed
    assert abs(np.linalg.norm(np.diff(branch.curve[1], axis=0), axis=1).sum() - 2 * np.pi) < 0.002
    cp[-1, :, 1] = -1.0e-11
    assert not _axis_closed(periodic, 0)


def test_tangent_corner_is_a_linked_junction_in_the_nurbs_adapter():
    from test_nssx5 import _load_case

    pair = _load_case(8)
    result = nurbs_ssx(*pair, atol=0.001)
    _complete(result)
    assert len(result["branches"]) == 2
    (junction,) = result["singularities"]
    assert junction.kind == "tangent_point"
    assert {i for i, _ in junction.branch_links} == {0, 1}
    for i, vertex in junction.branch_links:
        branch = result["branches"][i]
        assert np.linalg.norm(junction.xyz - branch.curve[1][vertex]) <= 0.001
        _paired(*pair, branch, 0.001)


def test_whole_chord_accuracy_for_a_freeform_section():
    from examples.ssx._case16_data import surf0, surf11

    result = nurbs_ssx(surf0, surf11, atol=0.001)
    _complete(result)
    (branch,) = result["branches"]
    _paired(surf0, surf11, branch, 0.001)


def test_reversed_charts_validate_the_prefix_on_the_original_sources():
    from test_nssx5 import _load_case

    pair = []
    for source, flip in zip(_load_case(11), (False, True)):
        reversed_u = source.knot_u[0] + source.knot_u[-1] - source.knot_u[::-1]
        reversed_v = source.knot_v[0] + source.knot_v[-1] - source.knot_v[::-1]
        if flip:
            source = source._replace(
                knot_u=reversed_u,
                knot_v=reversed_v,
                control_points=source.control_points[::-1, ::-1],
                weights=source.weights[::-1, ::-1],
            )
        else:
            source = NURBSSurfaceTuple(
                source.order_v,
                source.order_u,
                reversed_v,
                source.knot_u,
                source.control_points[:, ::-1].swapaxes(0, 1),
                source.weights[:, ::-1].T,
            )
        pair.append(source)
    result = nurbs_ssx(*pair[::-1], atol=0.001)
    _complete(result)
    (branch,) = result["branches"]
    assert branch.closed and not result["points"]
    assert abs(np.linalg.norm(np.diff(branch.curve[1], axis=0), axis=1).sum() - 1261.46) < 0.1


@pytest.mark.parametrize("split", [False, True])
def test_close_closed_levels_do_not_cross_after_knot_insertion(split):
    from examples.ssx.ssx5_analytic_audit import Component, _nurbs, _split_axis, graph_pair

    radii = (0.249995, 0.250005)
    a, b = graph_pair([Component("circle", (0.5, 0.5, r)) for r in radii])
    if split:
        a, b = _split_axis(_split_axis(_nurbs(a), 0), 1), _nurbs(b)
        result = nurbs_ssx(a, b, atol=0.001, max_cells=60000)
    else:
        result = ssx.bez_ssx(a, b, atol=0.001, rational=False, max_cells=6000)
    _complete(result)
    assert not result["points"] and not result["singularities"]
    branches = sorted(result["branches"], key=lambda p: np.linalg.norm(p.curve[1][0, :2] - 0.5))
    assert len(branches) == 2
    for branch, radius in zip(branches, radii):
        assert branch.closed and branch.kind == "transversal"
        path = branch.curve[1][:, :2] - 0.5
        np.testing.assert_allclose(np.linalg.norm(path, axis=1), radius, atol=1e-8, rtol=0.0)
        delta = np.diff(path, axis=0)
        length2 = np.sum(delta**2, axis=1)
        active = length2 > 0.0
        t = -np.sum(path[:-1][active] * delta[active], axis=1) / length2[active]
        nearest = path[:-1][active] + np.clip(t, 0.0, 1.0)[:, None] * delta[active]
        if radius > 0.25:
            assert np.min(np.linalg.norm(nearest, axis=1)) > 0.25
        else:
            assert np.max(np.linalg.norm(path, axis=1)) < 0.25
        _paired(a, b, branch, 0.001, (0.0, 0.5, 1.0))


def test_positive_minimum_is_not_a_repeated_level():
    from test_bez_ssx5_singular import _closed_tangent_loop

    a, b = _closed_tangent_loop()
    a[..., 2] += 1e-9
    result = ssx.bez_ssx(a, b, atol=0.001, rational=False, max_cells=8000)
    _complete(result)
    assert not result["points"] and not result["branches"] and not result["singularities"]


def _warped_points(x, y):
    return np.stack(
        (
            x + 0.08 * x * y * (1 - y),
            y - 0.1 * x * (1 - x) * y,
            0.2 * x * x
            - 0.13 * x * y
            - 0.22 * y * y
            + 0.11 * x**3
            + 0.08 * y**3
            + 0.23 * x**3 * y**2,
        ),
        axis=-1,
    )


def _warped_pair(roots, perturb=0.0):
    def make(n, larger):
        t = np.linspace(0.0, 1.0, n + 1)
        x = 1.5 * t - 0.25 if larger else t
        u, v = np.meshgrid(x, x, indexing="ij")
        values = _warped_points(u, v)
        if not larger:
            values[..., 2] += np.polynomial.polynomial.polyval(
                u, np.polynomial.polynomial.polyfromroots(roots)
            )
            values[..., 0] += perturb * u * (u - 0.5) * (u - 1.0)
        basis = np.array(
            [[comb(n, k) * a**k * (1.0 - a) ** (n - k) for k in range(n + 1)] for a in t]
        )
        inverse = np.linalg.inv(basis)
        net = np.einsum("ij,kl,jld->ikd", inverse, inverse, values)
        i = np.arange(n + 1)
        a, b = (0.93, 1.2) if larger else (1.14, 0.86)
        weights = np.outer(a**i, b**i)[..., None]
        return np.concatenate((net * weights, weights), axis=2)

    return make(3, True), make(max(3, len(roots)), False)


@pytest.mark.parametrize("roots", [(0.48, 0.49), (0.17, 0.29, 0.58, 0.85)])
@pytest.mark.parametrize("knots", [False, True])
def test_warped_rational_charts_keep_all_crossing_arcs(roots, knots):
    from examples.ssx.ssx5_analytic_audit import distances_to_polylines

    a, b = _warped_pair(roots)
    tol = 0.0005
    if knots:
        a, b = _patch(a, split_axis=1), _patch(b, split_axis=0)
        result = nurbs_ssx(a, b, atol=tol, max_cells=60000)
    else:
        a, b = b.swapaxes(0, 1)[::-1], a[:, ::-1]
        result = ssx.bez_ssx(a, b, atol=tol, max_cells=60000)
    _complete(result)
    assert len(result["branches"]) == len(roots)
    assert not result["points"] and not result["singularities"]
    assert result["status"]["work"]["cell_counts"]["implicit_contour"] > 0
    t = np.linspace(0.0, 1.0, 1025)
    branches = sorted(result["branches"], key=lambda x: x.curve[1][:, 0].min())
    for x, branch in zip(roots, branches):
        assert branch.kind == "transversal" and not branch.closed
        exact = _warped_points(np.full_like(t, x), t)
        points = branch.curve[1]
        assert distances_to_polylines(exact, [points]).max() <= tol
        assert distances_to_polylines(points, [exact]).max() <= tol
        _paired(a, b, branch, tol, (0.0, 0.5, 1.0))


def test_projection_rejects_a_mismatch_between_alignment_samples():
    from mmcore.numeric.intersection.ssx._ssx_projection import aligned_projection

    inputs = _warped_pair((0.48, 0.49))
    distorted = _warped_pair((0.48, 0.49), perturb=0.04)

    def parameter(t, rate):
        return t / (rate + (1.0 - rate) * t)

    def values(net, t):
        return eval_surface(net, parameter(t, 1.14), parameter(0.5, 0.86), rational=True)

    for t in (0.0, 0.5, 1.0):
        np.testing.assert_allclose(values(inputs[1], t), values(distorted[1], t), atol=1e-12)
    assert np.linalg.norm(values(inputs[1], 0.25) - values(distorted[1], 0.25)) > 0.001

    def check(pair):
        return aligned_projection(pair, 0.001, np.full(4, 0.001), lambda n: True, [])

    assert check(inputs) is not None
    assert check(distorted) is None
