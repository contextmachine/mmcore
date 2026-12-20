from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from csx_hybrid_fixtures import contact_cases, crossing_curves, rational_targets, tangent_curves
from mmcore.implicit.bezier import build_implicit
from mmcore.numeric._bezier_common import eval_curve, eval_surface
from mmcore.numeric.intersection.csx import bez_csx
from mmcore.numeric.intersection.csx import _bez_csx4 as module
from mmcore.numeric.intersection.csx._hybrid import CSXContext
from mmcore.numeric.intersection.csx._hybrid.native import Target
from mmcore.numeric.intersection.ssx import _bez_ssx5 as ssx

cases = contact_cases()


def _parameters(result):
    return np.array([[r[k] for k in "tuv"] for r in result["isolated"]]).reshape(-1, 3)


def _check_points(result, c, s, tol):
    assert not result["budget_exhausted"] and result["boundary_topology_complete"]
    assert not result["parameter_fibers"]
    for p in result["isolated"]:
        t, u, v = (p[k] for k in "tuv")
        assert 0.0 <= min(t, u, v) <= max(t, u, v) <= 1.0
        a = eval_curve(c, t, rational=True)
        b = eval_surface(s, u, v, rational=True)
        for delta in (a - b, a - p["point"], b - p["point"]):
            assert np.linalg.norm(delta) <= tol


@pytest.mark.parametrize("key", list(cases))
def test_analytic_and_recorded(key):
    c, s, tol, expected = cases[key]
    result = bez_csx(c, s, atol=tol)
    _check_points(result, c, s, tol)
    assert result["cells_processed"] <= 100_000
    np.testing.assert_allclose(_parameters(result)[:, 0], expected, rtol=0.0, atol=1e-9)
    if key in ("shallow_raw_-1", "shallow_scaled_-1"):
        (span,) = result["overlaps"]
        assert span["t_range"] == (0.0, 1.0)
        assert span["certification"] == "tolerance"
    else:
        assert result["overlaps"] == []


@pytest.mark.parametrize("field", ["none", "quadric"])
def test_double_contact_and_close_roots(field):
    for key in ("saddle_std_tangent", "saddle_std_close-pair", "cone_rational_patch_tight_0"):
        c, s, tol, roots = cases[key]
        result = bez_csx(c, s, atol=tol, field=field)
        assert not result["overlaps"]
        assert list(_parameters(result)[:, 0]) == roots
        if len(roots) == 1:
            assert result["isolated"][0]["eliminant_multiplicity"] == 2


def test_clipped_chart_and_singleton():
    s = np.array([[[x, y, x * y, 1.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)])

    def run(u):
        return bez_csx(np.array([[x, 0.5, 0.5 * x, 1.0] for x in u]), s)

    a = run([-0.25, 0.25, -0.25])
    assert len(a["isolated"]) == 1 and not a["overlaps"] and a["isolated"][0]["t"] == 0.5
    (b,) = run([2.0, -1.0])["overlaps"]
    assert b["u_range"] == (1.0, 0.0) and b["t_range"] == pytest.approx((1 / 3, 2 / 3))
    low, high = run([0.125, -0.25, 0.125])["overlaps"]
    assert low["t_range"][0] == 0.0 and high["t_range"][1] == 1.0
    assert low["u_range"] == (0.125, 0.0) and high["u_range"] == (0.0, 0.125)


def test_signed_plane_is_only_an_exclusion_test():
    c, s, tol, roots = cases["shallow_raw_1"]
    model = build_implicit(s, tol)
    assert model.report.degree == 1 and np.all(model(c[:, :3]) < 0)
    assert list(_parameters(bez_csx(c, s, atol=tol, field=model))[:, 0]) == roots


def test_repeated_nonuniform_queries():
    rng = np.random.default_rng(4130)
    for s in rational_targets():
        model = build_implicit(s, 5e-6, max_degree=8)
        context = CSXContext(model)
        for c, expected in crossing_curves(s, rng):
            result = bez_csx(c, s, atol=1e-5, _context=context)
            _check_points(result, c, s, 1e-5)
            assert context.last["route"] == "interval"
            assert np.linalg.norm(_parameters(result) - expected, axis=1).min() < 1e-8
        assert context.counters["reuse"] == 8


def test_regular_double_root_and_perturbed_pairs():
    context = CSXContext()
    for c, s, expected, direction in tangent_curves():
        result = bez_csx(c, s, atol=1e-6, max_cells=3000, _context=context)
        _check_points(result, c, s, 1e-6)
        assert context.last["route"] == "stationary"
        assert not result["overlaps"]
        assert result["isolated"][0]["classification"] == "tangent"
        np.testing.assert_allclose(_parameters(result), [expected], atol=1e-12, rtol=0.0)
        for amplitude in (1e-7, 1e-11, 1e-15):
            counts = []
            for sign in (-1, 1):
                shifted = c + sign * amplitude * c[:, 3:] * direction
                result = bez_csx(shifted, s, atol=1e-6)
                _check_points(result, shifted, s, 1e-6)
                assert not result["overlaps"]
                ts = _parameters(result)[:, 0]
                counts.append(len(ts))
                if len(ts):
                    assert 0.48 < ts[0] < 0.5 < ts[1] < 0.52
            assert sorted(counts) == [0, 2]
    assert context.counters["route_stationary"] == 45


@pytest.mark.parametrize("exp", [-900, -100, 0, 100, 900])
def test_gauge(exp):
    c, s, tol, _ = cases["cylinder_tight_0"]
    result = bez_csx(np.ldexp(c, exp), np.ldexp(s, -exp), atol=tol)
    (point,) = result["isolated"]
    assert point["t"] == 0.5


def test_mutations_cache_bound_and_invalid_controls():
    context = CSXContext(cache_size=1)
    c, s, tol, _ = cases["cylinder_std_0.0005"]
    s = s.copy()
    assert len(bez_csx(c, s, atol=tol, _context=context)["isolated"]) == 2
    s[..., 2] += s[..., 3]
    assert not bez_csx(c, s, atol=tol, _context=context)["isolated"]
    assert context.counters["preparations"] == 2 and len(context.targets) == 1
    s[..., 3] = -1.0
    with pytest.raises(ValueError):
        bez_csx(c, s)
    with pytest.raises(ValueError):
        Target(np.empty((4, 4, 3)), tol)


def test_limits_and_source():
    c, s, tol, _ = cases["saddle_std_close-pair"]
    for budget in (0, 1, 20, 99, 300, 512, 1024):
        a = bez_csx(c, s, max_cells=budget, atol=tol)
        assert a["cells_processed"] <= budget
        if budget == 0:
            assert a["budget_exhausted"]
    assert len(bez_csx(c, s, max_results=1, atol=tol)["isolated"]) <= 1
    context = CSXContext()
    no = bez_csx(c, s, source_residual=(np.ones((2, 2, 2, 3)), 0.0), max_cells=512, _context=context)
    assert not no["isolated"] and context.last["fallback"] == "delegated"


def test_failed_probe_debits_parent_before_fallback(monkeypatch):
    context = CSXContext()
    c, s, tol, _ = cases["shallow_raw_-1"]
    pp = module._bez_csx_pp
    usage = []

    def measured(*args, **kwargs):
        result = pp(*args, **kwargs)
        usage.append((kwargs["max_cells"], result["cells_processed"]))
        return result

    monkeypatch.setattr(module, "_bez_csx_pp", measured)
    result = bez_csx(c, s, atol=tol, max_cells=5000, _context=context)
    ((allowed, used),) = usage
    assert 0 < allowed < 5000
    assert result["cells_processed"] == 5000 - allowed + used <= 5000


def test_pinched_ssx_jobs_keep_hybrid_queries_and_shared_caps(monkeypatch):
    from examples.ssx.bez_ssx5_case14 import S1, S2

    original = ssx.bez_csx
    contexts = set()

    def track(*args, **kwargs):
        contexts.add(kwargs["_context"])
        return original(*args, **kwargs)

    monkeypatch.setattr(ssx, "bez_csx", track)
    assert not ssx.bez_ssx(S1, S2, max_cells=0)["complete"] and not contexts
    limited = ssx.bez_ssx(S1, S2, max_cells=5000, boundary_csx_max_cells=40, max_csx_calls=2)
    assert not limited["complete"] and limited["status"]["work"]["csx_calls"] == 2
    (small,) = contexts
    assert small.probe_limit > 0 and not small.targets
    contexts.clear()
    result = ssx.bez_ssx(S1, S2, max_cells=5000)
    assert result["complete"] and len(result["branches"]) == 1
    (pinched,) = contexts
    assert pinched.probe_limit > 0 and pinched.counters["reuse"] > 0
    assert pinched.counters["calls"] == result["status"]["work"]["csx_calls"]
    contexts.clear()
    a = np.array([[[x, y, 0.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)])
    b = np.array([[[x, y, x * y - 0.5] for y in (0.0, 1.0)] for x in (0.0, 1.0)])
    result = ssx.bez_ssx(a, b, rational=False, max_xyz_step=0.1)
    assert result["complete"] and len(result["branches"]) == 1
    (active,) = contexts
    assert active.probe_limit > 0 and active.counters["reuse"] > 0


def test_native_readonly_strided_and_unaligned_inputs():
    c, s, tol, _ = cases["cylinder_std_0.0005"]
    data = np.ndarray(s.shape, dtype=np.float64, buffer=bytearray(s.nbytes + 1), offset=1)
    data[...] = s
    data.flags.writeable = False
    expected = _parameters(bez_csx(c, s, atol=tol))
    found = _parameters(bez_csx(c[::-1], data, atol=tol))
    expected[:, 0] = 1.0 - expected[:, 0]
    np.testing.assert_allclose(found, expected[::-1], atol=1e-12, rtol=0.0)


def test_native_target_shared_by_readers():
    close_pair, s, tol, _ = cases["cylinder_std_0.0005"]
    crossing = np.array([[0.0, 0.0, -1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    miss = cases["cylinder_std_-0.0005"][0]
    target = Target(s, tol)
    curves = [crossing, close_pair, miss]
    expected = [target.test(c) for c in curves]
    assert expected[0][0].shape == (1, 9)
    assert expected[2][0].shape == (0, 9)
    with ThreadPoolExecutor(4) as pool:
        for i, (actual, info) in enumerate(pool.map(target.test, curves * 32)):
            answer, stats = expected[i % len(curves)]
            if answer is None:
                assert actual is None
            else:
                np.testing.assert_array_equal(actual, answer)
            assert info == stats


def test_replay_ssx_cut_and_boundary_queries():
    from examples.csx.benchmark_bezier_csx import load_queries, run_batch

    counts = []
    for queries in load_queries().values():
        context = CSXContext()
        times, error = run_batch(queries, context)
        assert error <= 1e-7
        counts.append(len(times))
    assert counts == [13, 78, 48, 20, 15, 61, 69]


@pytest.mark.parametrize(
    "key",
    [
        "cylinder_std_-0.0005",
        "cylinder_tight_0",
        "cylinder_std_0.0005",
        "saddle_std_close-pair",
        "cone_rational_patch_tight_0",
    ],
)
def test_nurbs_mapping_for_both_representations(key):
    from mmcore.nurbs._nurbs_eval import NURBSCurveTuple, NURBSSurfaceTuple, _tuple_to_nurbs
    from mmcore.numeric.intersection.csx import nurbs_csx

    c, s, tol, roots = cases[key]
    curve = NURBSCurveTuple(len(c), np.repeat([2.0, 4.0], len(c)), c[:, :3] / c[:, 3:], c[:, 3].copy())
    patch = NURBSSurfaceTuple(
        *s.shape[:2],
        np.repeat([10.0, 20.0], len(s)),
        np.repeat([30.0, 50.0], len(s[0])),
        s[..., :3] / s[..., 3:],
        s[..., 3].copy(),
    )
    for a, b in ((curve, patch), (_tuple_to_nurbs(curve), _tuple_to_nurbs(patch))):
        points, overlaps, status = nurbs_csx(a, b, tol=tol)
        assert status["complete"] and not overlaps
        np.testing.assert_allclose([p["t"] for p in points or ()], 2.0 + 2.0 * np.array(roots), atol=1e-10, rtol=0.0)
        for p in points or ():
            q = eval_surface(s, (p["u"] - 10.0) / 10.0, (p["v"] - 30.0) / 20.0, rational=True)
            assert np.linalg.norm(q - p["point"]) <= tol


def test_rebound_polynomial_on_another_patch():
    c, s, tol, roots = cases["cylinder_std_0.0005"]
    plane = np.array([[[x, y, 4.0, 1.0] for x in (-1.0, 1.0)] for y in (-1.0, 1.0)])
    model = build_implicit(plane, 1e-6)
    result = bez_csx(c, s, atol=tol, field=model)
    _check_points(result, c, s, tol)
    np.testing.assert_allclose(_parameters(result)[:, 0], roots, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("options", [{"max_depth": 20}, {"max_cells": 10}, {"tolerance_tier": False}])
def test_solver_controls_skip_native_preparation(monkeypatch, options):
    c = np.array([[0.25, 0.75, -1.0], [0.25, 0.75, 1.0]])
    s = np.array([[[u, v, 0.0] for v in (0.0, 1.0)] for u in (0.0, 1.0)])
    context = CSXContext()

    def forbid(*args, **kwargs):
        pytest.fail("Native preparation ran with explicit search controls")

    monkeypatch.setattr(context, "_target", forbid)
    result = bez_csx(c, s, rational=False, _context=context, **options)
    assert result["cells_processed"] <= options.get("max_cells", 100_000)
    assert context.last["route"] == "pp"


def test_invalid_shapes_and_retry_buffers():
    c, s, tol, _ = cases["cylinder_std_0"]
    target = Target(s, tol)
    with pytest.raises(ValueError):
        target.test(c, _zoom=np.zeros(4))
    with pytest.raises(ValueError):
        target.test(c, _anchor=np.zeros(3))
    with pytest.raises(ValueError):
        target.test(c[:, :3])
    with pytest.raises(ValueError):
        target.test(c * np.nan)
    with pytest.raises(ValueError):
        bez_csx(c, s, field="invalid")
    for cells in (0, 1, 2):
        found, stats = target.test(c, limit=cells)
        assert found is None and stats["work"] <= cells


@pytest.mark.parametrize("axis", [0, 1])
def test_cut_stationary_contact_uses_parent_rounding_envelope(axis):
    heights = (0.25, 0.25 - 1 / 3, 0.25 - 1 / 3, 0.25)
    source = np.array([[[i / 2, j / 3, h + g, 1.0] for j, g in enumerate(heights)] for i, h in enumerate((0.25, -0.25, 0.25))])
    if axis:
        source = source.swapaxes(0, 1)
    target = np.array([[[x, y, 0.0, 1.0] for y in (0.0, 1.0)] for x in (0.0, 1.0)])
    for offset in (0.0, 1e-15, 0.0005):
        parent = source.copy()
        parent[..., 2] += offset
        curve = ssx._extract_isoline(parent, axis, 0.5)
        assert not bez_csx(curve, target)["isolated"]
        result = bez_csx(curve, target, _isoline=(parent, axis, 0.5))
        _check_points(result, curve, target, 1e-3)
        assert not result["overlaps"]
        if offset:
            assert not result["isolated"]
        else:
            (point,) = result["isolated"]
            assert point["certification"] == "tolerance" and point["t"] == 0.5


def test_disjoint_recenterings_preserve_global_roots_and_the_result_cap():
    from mmcore.numeric.intersection.csx._hybrid import exact, refine

    c = np.array([[0., .5, .1875, 1.], [.5, .5, -.3125, 1.], [1., .5, .1875, 1.]])
    s = np.array([[[u, v, 0., 1.] for v in (0., 1.)] for u in (0., 1.)])
    target = Target(s, .001)
    work = exact.Work(5000)
    ranges = [np.repeat(np.array([[t], [t], [.5]]), 2, axis=1) for t in (.25, .75)]
    windows = np.stack([refine.region(c, s, q, work) for q in ranges])
    hits, stats = target.test(c, cad=False, limit=500, _zoom=windows)
    assert stats['reason'] == 0 and stats['work'] <= 500
    np.testing.assert_allclose(hits[:, :3], [[.25, .25, .5], [.75, .75, .5]], atol=1e-12)
    stopped, info = target.test(c, cad=False, cap=1, limit=500, _zoom=windows)
    assert stopped is None and info['reason'] != 0 and info['work'] <= 500
    duplicate, info = target.test(c, cad=False, _zoom=windows[[0, 0]])
    assert duplicate is None and info['reason'] != 0
    with pytest.raises(ValueError):
        target.test(c, _zoom=windows[:, :-1])
