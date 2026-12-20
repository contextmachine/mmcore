import numpy as np
import pytest

from mmcore.nurbs._nurbs_eval import BSplineSurfaceTuple, NURBSSurfaceTuple, evaluate_nurbs_surface
from mmcore.nurbs._nurbs_knots import decompose_surface


@pytest.mark.parametrize("clamped", [True, False])
@pytest.mark.parametrize("direction", ["u", "v", "uv"])
def test_nonuniform_extraction_matches_source_in_native_domains(direction, clamped):
    rng = np.random.default_rng(271)
    ku = np.array([2.0] * 4 + [2.4, 3.0, 3.0, 4.5] + [6.0] * 4)
    kv = np.array([-4.0] * 3 + [-0.25, 0.6, 0.6] + [1.0] * 3)
    if not clamped:
        ku = np.arange(len(ku), dtype=float)
        kv = np.arange(len(kv), dtype=float)
    points = rng.normal(size=(8, 6, 3))
    weights = np.exp(rng.uniform(-2.0, 2.0, (8, 6)))
    surface = NURBSSurfaceTuple(4, 3, ku, kv, points, weights)
    parts = decompose_surface(surface, direction)
    spans_u = np.unique(ku[3:-3])
    spans_v = np.unique(kv[2:-2])
    expected_u = list(zip(spans_u, spans_u[1:])) if "u" in direction else [surface.interval()[0]]
    expected_v = list(zip(spans_v, spans_v[1:])) if "v" in direction else [surface.interval()[1]]
    assert len(parts) == len(expected_u) * len(expected_v)
    for piece, bounds in zip(parts, [(u, v) for u in expected_u for v in expected_v]):
        np.testing.assert_array_equal(piece.interval(), bounds)
        assert np.all(piece.weights > 0.0)
        low, high = np.asarray(bounds).T
        for uv in rng.uniform(low, high, size=(6, 2)):
            x = evaluate_nurbs_surface(surface, *uv, d_order=0)["S"]
            y = evaluate_nurbs_surface(piece, *uv, d_order=0)["S"]
            np.testing.assert_allclose(x, y, atol=1e-13, rtol=0.0)


def test_discontinuous_knot_keeps_both_limits_and_the_source_type():
    points = np.array([[[s, t, 0.0] for t in (0.0, 1.0)] for s in (0.0, 1.0, 3.0, 4.0)])
    source = BSplineSurfaceTuple(
        2, 2, np.repeat([0.0, 0.5, 1.0], 2), np.repeat([0.0, 1.0], 2), points
    )
    first, second = decompose_surface(source)
    assert isinstance(first, BSplineSurfaceTuple) and isinstance(second, BSplineSurfaceTuple)
    np.testing.assert_array_equal(first.control_points, points[:2])
    np.testing.assert_array_equal(second.control_points, points[2:])
    first.control_points[:] = -1.0
    assert points[0, 0, 0] == 0.0
