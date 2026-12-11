"""Build a cached, signed implicit polynomial for one rational Bézier patch."""

from numbers import Integral, Real
from time import perf_counter

import numpy as np

from ._bezier_certificate import CertificateFailure, certify, divide_positive, down, multiply, oriented_normal_net, subtract, up
from ._bezier_evaluator import BezierImplicit, ImplicitBuildReport
from ._bezier_fit import candidates, sample_patch

__all__ = ["build_implicit", "BezierImplicit", "ImplicitBuildReport", "ImplicitizationError", "DegeneratePatchError"]

_MAX_DEGREE = 14
_MAX_INPUT_DEGREE = 16
_MAX_CELLS = 32768


class ImplicitizationError(RuntimeError):
    """Full-patch construction or certification failed."""


class DegeneratePatchError(ImplicitizationError):
    """The input is a curve or point, or its surface dimension is unresolved."""


def _validate(control_net, abs_tol, max_degree, max_cells):
    if not isinstance(control_net, np.ndarray) or not np.issubdtype(control_net.dtype, np.floating):
        raise TypeError("control_net must be a floating-point NumPy array")
    if control_net.ndim != 3 or control_net.shape[-1] != 4 or 0 in control_net.shape:
        raise ValueError("control_net must have shape (N, M, 4) with nonempty parameter axes")
    if not np.isfinite(control_net).all():
        raise ValueError("control_net must contain only finite numbers")
    if np.any(control_net[..., 3] <= 0):
        raise ValueError("homogeneous control points must have strictly positive weights")
    if not isinstance(abs_tol, Real) or isinstance(abs_tol, (bool, np.bool_)):
        raise TypeError("abs_tol must be a real scalar")
    if abs_tol <= 0 or abs_tol == np.inf:
        raise ValueError("abs_tol must be finite and strictly positive")
    try:
        tol = float(abs_tol)
    except OverflowError as err:
        raise ImplicitizationError("abs_tol is outside the working binary64 range") from err
    if np.isnan(tol):
        raise ValueError("abs_tol must be finite and strictly positive")
    if not np.isfinite(tol) or tol == 0:
        raise ImplicitizationError("abs_tol is outside the working binary64 range")
    for value, name, maximum in ((max_degree, "max_degree", _MAX_DEGREE), (max_cells, "max_cells", _MAX_CELLS)):
        if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    if min(control_net.shape[:2]) == 1:
        raise DegeneratePatchError("the patch has a degree-zero parameter axis and describes a curve or point")
    if max(control_net.shape[:2]) - 1 > _MAX_INPUT_DEGREE:
        raise ImplicitizationError(f"input degrees above {_MAX_INPUT_DEGREE} exceed the construction budget")
    return float(down(tol)) if tol > abs_tol else tol


def _normalized(control_net):
    net = np.asarray(control_net, dtype=np.float64)
    if not np.isfinite(net).all() or np.any(net[..., 3] <= 0):
        raise ImplicitizationError("homogeneous coefficients fall outside the working binary64 range")
    homogeneous = np.where(net > control_net, down(net), net), np.where(net < control_net, up(net), net)
    raw_weight = net[..., 3:]
    weight_scale = np.ldexp(1.0, np.frexp(raw_weight.max())[1] - 1)
    weights = raw_weight / weight_scale
    control_points = net[..., :3] / raw_weight
    if not np.isfinite(control_points).all() or np.any(weights <= 0):
        raise ImplicitizationError("dehomogenization or weight normalization exceeded the working arithmetic range")
    control_lo = control_points.min(axis=(0, 1))
    control_hi = control_points.max(axis=(0, 1))
    if np.array_equal(control_lo, control_hi):
        raise DegeneratePatchError("the control points collapse to one point")

    # Estimate a useful coordinate frame on the actual patch. Positive weights
    # can still give a very loose Euclidean control hull on a long curved patch.
    initial_origin = 0.5 * control_lo + 0.5 * control_hi
    initial_scale = np.max(np.abs(control_points - initial_origin))
    initial = np.concatenate(((control_points - initial_origin) / initial_scale * weights, weights), axis=-1)
    samples, _, _ = sample_patch(initial, np.linspace(0.0, 1.0, 11))
    low, high = samples.min(axis=0), samples.max(axis=0)
    center = 0.5 * (low + high)
    origin = initial_origin + initial_scale * center
    span = initial_scale * np.max(np.maximum(center - low, high - center))
    if not np.isfinite(span) or span <= 0 or not np.isfinite(origin).all():
        raise DegeneratePatchError("the sampled patch extent is numerically unresolved")
    fraction, exponent = np.frexp(span)
    scale = np.ldexp(1.0, exponent - (fraction == 0.5))
    if not np.isfinite(scale) or scale <= 0:
        raise ImplicitizationError("the spatial normalization exceeded the working arithmetic range")

    xyz = divide_positive(tuple(h[..., :3] for h in homogeneous), tuple(h[..., 3:] for h in homogeneous))
    weight_bounds = divide_positive(tuple(h[..., 3:] for h in homogeneous), (weight_scale, weight_scale))
    spatial = divide_positive(subtract(xyz, (origin, origin)), (scale, scale))
    enclosed_xyz = multiply(spatial, weight_bounds)
    enclosure = tuple(np.concatenate((p, w), axis=-1) for p, w in zip(enclosed_xyz, weight_bounds))
    working = np.concatenate(((control_points - origin) / scale * weights, weights), axis=-1)
    if not np.isfinite(working).all() or not all(np.isfinite(endpoint).all() for endpoint in enclosure):
        raise ImplicitizationError("normalized control point bounds are outside the working arithmetic range")
    if np.min(enclosure[0][..., 3]) <= 0:
        raise ImplicitizationError("strictly positive normalized weights could not be enclosed in working precision")
    return working, enclosure, origin, float(scale)


def build_implicit(control_net, abs_tol, *, max_degree=12, max_cells=8192):
    """Construct an immutable signed evaluator on a rational Bézier patch.

    Input coordinates are (w*x, w*y, w*z, w), with w strictly positive.
    The tolerance is an absolute Euclidean distance in the input units.
    Malformed inputs raise ValueError or TypeError. Uncertified constructions
    raise ImplicitizationError (including DegeneratePatchError for collapse).
    max_cells limits subdivision cells visited per polynomial candidate.
    """
    started = perf_counter()
    tol = _validate(control_net, abs_tol, max_degree, max_cells)
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        return _build(control_net, tol, max_degree, max_cells, started)


def _build(control_net, tol, max_degree, max_cells, started):
    net, enclosure, origin, scale = _normalized(control_net)
    normalized_tol = min(float(down(tol / scale)), 0.0625)
    if not np.isfinite(normalized_tol) or normalized_tol <= 0:
        raise ImplicitizationError("the tolerance cannot be expressed in normalized working coordinates")
    normal_segment_radius = float(down(normalized_tol * scale))
    grid = max(21, max(control_net.shape[:2]) + 3)
    probe_points, probe_normals, jacobian = sample_patch(net, np.linspace(0.0, 1.0, grid + 6))
    if not np.isfinite(jacobian).all():
        raise ImplicitizationError("normalized tangents exceeded the working arithmetic range")
    if np.max(jacobian) <= 64 * np.finfo(float).eps:
        raise DegeneratePatchError("the sampled surface tangents have numerical rank below two")
    fit_points, fit_normals, _ = sample_patch(net, 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, grid)))
    normal_net = oriented_normal_net(enclosure)
    failures = []
    for degree in range(1, max_degree + 1):
        try:
            proposals = candidates(degree, fit_points, fit_normals, probe_points, probe_normals, normalized_tol)
            for method, coefficients in proposals:
                try:
                    boxes, distance, slope = certify(enclosure, normal_net, coefficients, normalized_tol, max_cells)
                except CertificateFailure as err:
                    failures.append(f"degree {degree}: {err}")
                    continue
                achieved = float(up(distance * scale))
                if achieved < normal_segment_radius and achieved <= tol:
                    report = ImplicitBuildReport(
                        method=method,
                        degree=degree,
                        coefficient_count=int(np.count_nonzero(coefficients)),
                        region_count=len(boxes),
                        abs_tol=tol,
                        error_bound=achieved,
                        build_seconds=perf_counter() - started,
                        region="Union of closed, normalized spatial boxes, each with a certified single zero graph.",
                        sheet="The continuous zero reached along the oriented unit normal from each point of the input parameter square.",
                        normalization="Power-basis polynomial in (point - origin) / scale, "
                        "with median sampled normal derivative 1 in normalized coordinates.",
                        sign_convention="Increasing along the input parameter orientation dS/du × dS/dv on the matched normal segments.",
                        justification="Outward-rounded Bernstein pullback residual divided by a positive "
                        "lower bound on the normal derivative. "
                        "Each box has a strict coordinate derivative and whole-face signs bracketing its unique local graph.",
                        limitations=(
                            "The bound covers the normal-matched portion of the zero sheet. "
                            "The sheet can continue through the boxes and beyond them.",
                            "The certificate concerns the real polynomial defined by the stored coefficients. "
                            "Query arithmetic uses binary64.",
                        ),
                        normal_segment_radius=normal_segment_radius,
                        box_slope_lower_bound=float(max(0.0, down(slope / scale))),
                    )
                    return BezierImplicit(coefficients, origin, scale, boxes, report)
                failures.append(f"degree {degree}: the model-unit bound did not fit within the outward-rounded proof band")
        except (FloatingPointError, np.linalg.LinAlgError) as err:
            failures.append(f"degree {degree}: the candidate linear solve failed ({err})")
    detail = "; ".join(failures[-4:]) if failures else "no candidate passed sampled residual and orientation screening"
    raise ImplicitizationError(f"could not certify a signed evaluator over the full patch through degree {max_degree}: {detail}")
