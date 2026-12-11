"""Independent geometric checks for the cached Bézier implicit evaluator."""

import numpy as np
import pytest
from scipy.optimize import brentq, least_squares
from scipy.spatial.transform import Rotation

from bezier_implicit_fixtures import (
    TOLERANCES,
    WARPED_BICUBIC_SEEDS,
    buse_chen,
    buse_chen_identity_ranks,
    cylinder,
    elevate,
    evaluate_curve,
    evaluate_surface,
    normal_hull_margin,
    paraboloid,
    perturbed_sphere,
    plane,
    ruled,
    sphere,
    surface_frame,
    transform,
    warped_bicubic,
)
from mmcore.implicit.bezier import BezierImplicit, DegeneratePatchError, ImplicitizationError, build_implicit


def _grid(n):
    t = np.linspace(0.0, 1.0, n)
    return np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1).reshape(-1, 2)


def _unit(values):
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    assert np.all(norm > 0.0)
    return values / norm


def _oriented_samples(net, uv):
    points, du, dv = surface_frame(net, uv)
    return points, _unit(np.cross(du, dv))


def _coordinate_roundoff(points):
    return 256 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(points))))


def _bisect_sampled_roots(model, points, directions, radius):
    """Find roots using only public field queries and independent source normals."""
    lo = np.full((len(points), 1), -radius)
    hi = np.full((len(points), 1), radius)
    assert np.all(model(points + lo * directions) <= 0.0)
    assert np.all(model(points + hi * directions) >= 0.0)
    for _ in range(28):
        mid = (lo + hi) / 2.0
        positive = model(points + mid * directions)[:, None] >= 0.0
        hi = np.where(positive, mid, hi)
        lo = np.where(positive, lo, mid)
    return points + ((lo + hi) / 2.0) * directions


def _check_geometry(model, net, uv):
    points, normals = _oriented_samples(net, uv)
    report = model.report
    assert isinstance(model, BezierImplicit)
    assert report.tolerance_met
    assert 0.0 <= report.error_bound <= report.normal_segment_radius <= report.abs_tol
    assert np.isfinite(report.box_slope_lower_bound) and report.box_slope_lower_bound > 0.0
    assert report.build_seconds > 0.0
    assert report.degree >= 1
    assert report.coefficient_count >= 2
    assert report.region_count >= 1
    assert model.cached_nbytes > 0
    assert all((report.method, report.region, report.sheet, report.justification, report.normalization, report.sign_convention))

    assert model.validity_mask(points).all()
    numeric_slack = _coordinate_roundoff(points)
    radius = report.error_bound + numeric_slack
    roots = _bisect_sampled_roots(model, points, normals, radius)
    assert np.max(np.linalg.norm(roots - points, axis=-1)) <= radius + numeric_slack
    assert model.validity_mask(roots).all()
    gradients = model.gradient(roots)
    assert np.all(np.sum(gradients * normals, axis=-1) > 0.0)
    assert np.all(np.linalg.norm(gradients, axis=-1) >= (1 - 1e-12) * report.box_slope_lower_bound)

    # The certified region contains both ends of each certified fiber.
    certified_offset = report.normal_segment_radius * normals
    assert model.validity_mask(points + certified_offset).all()
    assert model.validity_mask(points - certified_offset).all()
    assert np.all(model(points + certified_offset) > 0.0)
    assert np.all(model(points - certified_offset) < 0.0)

    # Empirically search the local continuation for a second sign change,
    # including near edges where some probes may extend beyond the mask.
    near = 2.0 * report.abs_tol + numeric_slack
    far = max(near, 0.005 * np.linalg.norm(np.ptp(points, axis=0)))
    offsets = np.geomspace(near, far, 10)
    offset_vectors = offsets[:, None, None] * normals
    assert np.all(model(points + offset_vectors) > 0.0)
    assert np.all(model(points - offset_vectors) < 0.0)
    return points, normals, roots


def _analytic_residual(name, points):
    x, y, z = points.T
    if name == "plane":
        return (z - x / 4.0 + y / 2.0 - 0.2) / np.sqrt(1 + 1 / 16 + 1 / 4)
    if name == "ruled":
        return z - x * y - y**2 / 3.0 + y / 5.0
    if name == "paraboloid":
        return z - x**2 - y**2
    if name == "cylinder":
        return np.hypot(x, y) - 1.0
    return np.linalg.norm(points, axis=-1) - 1.0


def _analytic_lipschitz(name, points, roots):
    # The plane, cylinder and sphere residuals here are unit-Lipschitz. For the
    # two graph residuals, bound the analytic gradient along each displacement.
    x_max, y_max, _ = np.maximum(np.max(np.abs(points), axis=0), np.max(np.abs(roots), axis=0))
    if name == "ruled":
        return np.sqrt(y_max**2 + (x_max + 2.0 * y_max / 3.0 + 1.0 / 5.0) ** 2 + 1.0)
    if name == "paraboloid":
        return np.sqrt(4.0 * (x_max**2 + y_max**2) + 1.0)
    return 1.0


def _check_perturbed_sphere_from_spatial_rays(model, net, max_displacement):
    # Select spatial rays using an independent spherical reference. First find
    # the implicit zeros, then minimize distance to the source parametrization.
    seeds = np.random.default_rng(9074).uniform(0.06, 0.94, size=(36, 2))
    directions = evaluate_surface(sphere(), seeds)
    radii = np.linspace(1.0 - 1.5 * max_displacement, 1.0 + 1.5 * max_displacement, 23)
    radial_probes = radii[None, :, None] * directions[:, None, :]
    inside = model(radial_probes) < 0.0
    changes = inside[:, 1:] != inside[:, :-1]
    assert np.all(np.sum(changes, axis=1) == 1)

    for seed, direction, bracket in zip(seeds, directions, np.argmax(changes, axis=1)):
        root_radius = brentq(lambda radius: model(radius * direction), radii[bracket], radii[bracket + 1], xtol=1e-14)
        zero = root_radius * direction
        assert model.validity_mask(zero)

        def distance_vector(uv):
            return evaluate_surface(net, uv) - zero

        def derivatives(uv):
            _, du, dv = surface_frame(net, uv)
            return np.column_stack((du, dv))

        closest = least_squares(distance_vector, seed, jac=derivatives, bounds=(0, 1), gtol=1e-12)
        assert closest.success
        assert np.linalg.norm(closest.fun) <= model.report.error_bound + _coordinate_roundoff(zero)


@pytest.mark.parametrize("fixture", [plane, ruled, paraboloid, cylinder, sphere])
def test_analytic_patches(fixture):
    name = fixture.__name__
    net = fixture()
    model = build_implicit(net, TOLERANCES[name])
    points, normals, roots = _check_geometry(model, net, _grid(25))
    slack = _coordinate_roundoff(points)
    assert np.max(np.abs(_analytic_residual(name, points))) <= slack
    # Independently check the recovered zero set against the carrier equation.
    residual_bound = _analytic_lipschitz(name, points, roots) * (model.report.error_bound + 2 * slack)
    assert np.max(np.abs(_analytic_residual(name, roots))) <= residual_bound
    if name == "plane":
        # Compare the advertised box-local Euclidean conversion with measured
        # distances to the plane field's roots along true plane normals.
        probe = points + 0.6 * model.report.normal_segment_radius * normals
        assert model.validity_mask(probe).all()
        bound = np.abs(model(probe)) / model.report.box_slope_lower_bound
        assert np.all(np.linalg.norm(probe - roots, axis=-1) <= bound + slack)


def test_perturbed_non_graph_sphere():
    original = sphere()
    net = perturbed_sphere()
    tolerance = TOLERANCES["perturbed_sphere"]
    np.testing.assert_array_equal(net[..., 3], original[..., 3])
    control_delta = (net[..., :3] - original[..., :3]) / original[..., 3:]
    max_displacement = np.max(np.linalg.norm(control_delta, axis=-1))
    assert max_displacement > 100 * tolerance
    assert min(normal_hull_margin(original), normal_hull_margin(net)) > 0.08

    uv = _grid(27)
    points_original = evaluate_surface(original, uv)
    points_perturbed = evaluate_surface(net, uv)
    # With unchanged positive weights, the pointwise displacement is a convex
    # combination of the Euclidean control displacements.
    assert np.max(np.linalg.norm(points_perturbed - points_original, axis=-1)) <= max_displacement + 1e-14
    sphere_gap = np.abs(np.linalg.norm(points_perturbed, axis=-1) - 1.0)
    assert np.max(sphere_gap) > 25 * tolerance

    model = build_implicit(net, tolerance)
    _, _, roots = _check_geometry(model, net, uv)
    assert np.max(np.abs(np.linalg.norm(roots, axis=-1) - 1.0)) > 20 * tolerance
    _check_perturbed_sphere_from_spatial_rays(model, net, max_displacement)

    # Exercise both evaluation routes on the high-degree representation,
    # including cancellation around the zero set.
    batch = points_perturbed[::43]
    batch_gradients = model.gradient(batch)
    gradient_scale = np.max(np.linalg.norm(batch_gradients, axis=1))
    slack = _coordinate_roundoff(batch) * gradient_scale
    np.testing.assert_allclose(model(batch), [model(point) for point in batch], rtol=0.0, atol=slack)
    np.testing.assert_allclose(batch_gradients, [model.gradient(point) for point in batch], rtol=1e-12, atol=slack)


def test_buse_chen_chart_with_base_points():
    # Exact coefficient-identity ranks for degrees four and five are computed
    # independently of the field builder and avoid ill-scaled chart SVDs.
    assert buse_chen_identity_ranks() == (35, 55)
    net = buse_chen()
    assert net.shape == (4, 4, 4) and np.all(net[..., 3] > 0.0)
    model = build_implicit(net, TOLERANCES["buse_chen"])
    # u=0 meets a second branch of the exact algebraic carrier. A regular
    # signed approximation has to handle the supplied chart through that edge.
    _check_geometry(model, net, _grid(27))

    # There is another preimage of this edge on the unrestricted carrier.
    # Approach the intersection through that preimage, and test that the
    # evaluator signs this branch instead of vanishing on it.
    edge_v = 0.6
    t = 1.0 + edge_v / 10.0
    alternate_v = 10.0 * (t / (t - 1.0) - 1.0)
    edge_point = evaluate_surface(net, [0.0, edge_v])
    np.testing.assert_allclose(evaluate_surface(net, [0.0, alternate_v]), edge_point, atol=1e-11, rtol=0.0)
    alternate_samples = evaluate_surface(net, [[-4e-5, alternate_v], [4e-5, alternate_v]])
    assert model(alternate_samples[0]) < 0.0 < model(alternate_samples[1])


@pytest.mark.parametrize("seed", WARPED_BICUBIC_SEEDS)
def test_warped_positive_weight_bicubics(seed):
    net = warped_bicubic(seed=seed)
    assert net.shape == (4, 4, 4)
    assert np.all(net[..., 3] > 0.0) and np.ptp(net[..., 3]) > 0.1
    model = build_implicit(net, TOLERANCES["warped_bicubic"])
    _check_geometry(model, net, _grid(25))


@pytest.mark.parametrize("change", ["weights", "rigid", "scale", "reverse_u", "reverse_v", "transpose", "elevate"])
def test_equivalent_representations(change):
    net = sphere()
    uv = np.array([[0.16, 0.19], [0.35, 0.63], [0.5, 0.5], [0.88, 0.39], [0.76, 0.81]])
    reference, reference_normals = _oriented_samples(net, uv)
    tolerance = TOLERANCES["sphere"]
    direction = 1.0
    if change == "weights":
        net = net * 2.0**180
    elif change == "rigid":
        angle = 0.81
        rot = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
        shift = np.array([53.0, -89.0, 211.0])
        net[..., :3] = net[..., :3] @ rot.T + shift * net[..., 3:]
        reference = reference @ rot.T + shift
        reference_normals = reference_normals @ rot.T
    elif change == "scale":
        scale = 23.0
        net[..., :3] *= scale
        reference *= scale
        tolerance *= scale
    elif change == "reverse_u":
        net = net[::-1]
        uv[:, 0] = 1.0 - uv[:, 0]
        direction = -1.0
    elif change == "reverse_v":
        net = net[:, ::-1]
        uv[:, 1] = 1.0 - uv[:, 1]
        direction = -1.0
    elif change == "transpose":
        net = net.transpose(1, 0, 2)
        uv = uv[:, ::-1]
        direction = -1.0
    elif change == "elevate":
        net = elevate(elevate(net, axis=0), axis=1)

    model = build_implicit(net, tolerance)
    points, normals, roots = _check_geometry(model, net, uv)
    numeric_slack = _coordinate_roundoff(reference)
    np.testing.assert_allclose(points, reference, rtol=0.0, atol=numeric_slack)
    np.testing.assert_allclose(normals, direction * reference_normals, atol=1e-12)
    assert np.max(np.linalg.norm(roots - reference, axis=-1)) <= tolerance + numeric_slack
    assert np.all(direction * model(reference + 2.0 * tolerance * reference_normals) > 0.0)
    assert np.all(direction * model(reference - 2.0 * tolerance * reference_normals) < 0.0)


def test_equivalent_representation_of_perturbed_non_graph_patch():
    net = perturbed_sphere()
    uv = _grid(17)
    points, normals = _oriented_samples(net, uv)
    rotation = Rotation.from_rotvec([0.31, -0.82, 0.67]).as_matrix()
    shift = np.array([4.3, -9.1, 21.3])
    scale = 2.75
    tolerance = scale * TOLERANCES["perturbed_sphere"]

    # One reversal and one interchange preserve the parameter orientation.
    reparametrized = elevate(elevate(net[::-1].transpose(1, 0, 2), axis=0), axis=1)
    transformed = 2.0**-190 * transform(reparametrized, rotation, shift, scale)
    transformed_uv = np.column_stack((uv[:, 1], 1.0 - uv[:, 0]))
    model = build_implicit(transformed, tolerance)
    transformed_points, transformed_normals, roots = _check_geometry(model, transformed, transformed_uv)

    expected_points = scale * points @ rotation.T + shift
    slack = _coordinate_roundoff(expected_points)
    np.testing.assert_allclose(transformed_points, expected_points, atol=slack, rtol=0.0)
    np.testing.assert_allclose(transformed_normals, normals @ rotation.T, atol=1e-12)
    assert np.max(np.linalg.norm(roots - expected_points, axis=-1)) <= tolerance + slack


def test_patch_boundaries_and_continuation():
    net = sphere()
    model = build_implicit(net, TOLERANCES["sphere"])
    t = np.linspace(0.0, 1.0, 701)
    uv = np.column_stack((t, np.full_like(t, 0.5)))
    points, normals, _ = _check_geometry(model, net, uv)
    assert model.report.region_count > 1

    # Check that queries and gradients agree across the covered path, including
    # proof-cell boundaries. No assumption about coefficient normalization.
    off_surface = points + 2 * model.report.abs_tol * normals
    h = 2e-6
    offset = np.array([0.0, h, 0.0])
    central = (model(off_surface + offset) - model(off_surface - offset)) / (2 * h)
    reference = model.gradient(off_surface)[:, 1]
    np.testing.assert_allclose(central, reference, rtol=5e-7, atol=5e-8 * np.max(np.abs(reference)))

    # The sphere's opposite meridian is outside the patch but still on its
    # algebraic continuation. The global field remains usable outside the mask.
    point = np.array([-1.0, 0.0, 0.0])
    assert not model.validity_mask(point)
    assert np.isfinite(model(point))
    outward = point.copy()
    tol = 2 * model.report.abs_tol
    displacement = brentq(lambda delta: model(point + delta * outward), -tol, tol)
    assert abs(displacement) <= tol


def test_near_coincident_and_tangent_bezier_probes():
    net = paraboloid()
    tolerance = 5e-7
    model = build_implicit(net, tolerance)
    a, b, v = 0.15, 0.85, 0.41
    t = np.linspace(0.0, 1.0, 101)
    on_surface = np.array([[a, v, a * a + v * v], [(a + b) / 2, v, a * b + v * v], [b, v, b * b + v * v]])
    near = evaluate_curve(on_surface + np.array([0.0, 0.0, 0.65 * tolerance]), t)
    assert model.validity_mask(near).all()
    assert np.all(model(near) > 0.0)
    base = evaluate_curve(on_surface, t)
    assert np.max(np.linalg.norm(near - base, axis=-1)) < tolerance

    xmid = (a + b) / 2
    zmid = xmid * xmid + v * v
    tangent = np.array([[a, v, zmid + 2 * xmid * (a - xmid)], [xmid, v, zmid], [b, v, zmid + 2 * xmid * (b - xmid)]])
    samples = evaluate_curve(tangent, t)
    outside_tangent_band = (samples[:, 0] - xmid) ** 2 > 4 * tolerance
    assert model.validity_mask(samples[len(t) // 2])
    assert np.all(model(samples[outside_tangent_band]) < 0.0)
    # The nominal tangency is geometrically near the represented zero even
    # when approximation moves the exact double root.
    middle = tangent[1]
    gap = brentq(lambda offset: model(middle + [0.0, 0.0, offset]), -4 * tolerance, 4 * tolerance)
    assert abs(gap) <= tolerance
    grad = model.gradient(middle)
    assert abs(np.dot(_unit(grad), _unit(tangent[-1] - tangent[0]))) < 1e-4


def test_query_shapes_and_model_owns_its_cache():
    net = plane()
    untouched = net.copy()
    model = build_implicit(net, TOLERANCES["plane"])
    np.testing.assert_array_equal(net, untouched)
    points = evaluate_surface(net, _grid(3)).reshape(3, 3, 3)
    points[..., 2] += 3 * model.report.abs_tol
    expected = model(points)
    expected_grad = model.gradient(points)
    assert expected.shape == (3, 3)
    assert expected_grad.shape == points.shape
    assert model.validity_mask(points).shape == (3, 3)
    for idx in np.ndindex(3, 3):
        np.testing.assert_allclose(model.evaluate(points[idx]), expected[idx], atol=1e-14)
        np.testing.assert_allclose(model.gradient(points[idx]), expected_grad[idx], atol=1e-14)
        assert model.validity_mask(points[idx]) == model.validity_mask(points)[idx]
    net[:] = np.nan
    np.testing.assert_array_equal(model(points), expected)
    np.testing.assert_array_equal(model.gradient(points), expected_grad)
    with pytest.raises(AttributeError):
        model.report.abs_tol = 1.0
    empty = np.empty((2, 0, 3))
    assert model(empty).shape == (2, 0)
    assert model.gradient(empty).shape == (2, 0, 3)
    assert model.validity_mask(empty).shape == (2, 0)
    bad_points = np.array([[0.0, np.inf, 0.0], [np.nan, 0.0, 0.0]])
    assert np.isnan(model(bad_points)).all()
    assert np.isnan(model.gradient(bad_points)).all()
    assert not model.validity_mask(bad_points).any()
    for method in (model.evaluate, model.gradient, model.validity_mask):
        with pytest.raises((TypeError, ValueError)):
            method(np.ones((4, 2)))


@pytest.mark.parametrize("tolerance", [np.nan, np.inf, -np.inf, 0.0, -1.0])
def test_invalid_tolerance(tolerance):
    with pytest.raises((TypeError, ValueError)):
        build_implicit(plane(), tolerance)


@pytest.mark.parametrize("invalid", ["shape", "empty", "dtype", "not_array", "nonfinite", "zero_weight", "negative_weight"])
def test_invalid_control_net(invalid):
    net = plane()
    if invalid == "shape":
        net = net[..., :3]
    elif invalid == "empty":
        net = net[:0]
    elif invalid == "dtype":
        net = net.astype(np.int64)
    elif invalid == "not_array":
        net = net.tolist()
    elif invalid == "nonfinite":
        net[0, 0, 0] = np.nan
    elif invalid == "zero_weight":
        net[0, 0, 3] = 0.0
    elif invalid == "negative_weight":
        net[0, 0, 3] = -1.0
    with pytest.raises((TypeError, ValueError)):
        build_implicit(net, 1e-5)


@pytest.mark.parametrize("degenerate", ["point", "line", "nonlinear_curve", "degree_zero"])
def test_collapsed_geometry_has_typed_error(degenerate):
    net = paraboloid()
    if degenerate == "point":
        net[...] = [1.0, 2.0, 3.0, 1.0]
    elif degenerate == "line":
        net[..., 0] = net[..., 1] + net[..., 2]
        net[..., 1] = 0.0
        net[..., 2] = 0.0
    elif degenerate == "nonlinear_curve":
        net[...] = net[:, :1]
    elif degenerate == "degree_zero":
        net = net[:, :1]
    with pytest.raises(DegeneratePatchError, match=r"(?i)degenerat|collaps|curve|point|rank|degree"):
        build_implicit(net, 1e-6)


def test_fold_has_typed_failure():
    # S(u,v) = (u, (2*v-1)^2, 0). The two parameter branches demand
    # opposite orientations for the same regular spatial sheet.
    net = np.ones((2, 3, 4))
    net[..., 0] = np.arange(2)[:, None]
    net[..., 1] = np.array([1.0, -1.0, 1.0])
    net[..., 2] = 0.0
    with pytest.raises(ImplicitizationError) as error:
        build_implicit(net, 1e-5)
    assert str(error.value).strip()


@pytest.mark.parametrize("limits", [{"max_degree": 1}, {"max_degree": 2, "max_cells": 1}])
def test_exhausted_construction_budget_reports_incomplete(limits):
    with pytest.raises(ImplicitizationError, match=r"(?i)full patch|degree|proof cells"):
        build_implicit(sphere(), TOLERANCES["sphere"], **limits)
