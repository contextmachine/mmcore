"""Numerical candidates for rational Bézier implicitization."""

from itertools import product
from math import comb

import numpy as np
from scipy.linalg import lstsq, svd


def _basis(degree, t):
    indices = np.arange(degree + 1)
    weights = np.array([comb(degree, i) for i in indices], dtype=float)
    return weights * t[:, None] ** indices * (1.0 - t[:, None]) ** (degree - indices)


def sample_patch(net, nodes):
    """Evaluate the rational patch and oriented normal on a tensor grid."""
    m, n = np.array(net.shape[:2]) - 1
    u, v = _basis(m, nodes), _basis(n, nodes)
    h = np.einsum("ui,vj,ijc->uvc", u, v, net, optimize=True)
    hu = m * np.einsum("ui,vj,ijc->uvc", _basis(m - 1, nodes), v, np.diff(net, axis=0), optimize=True)
    hv = n * np.einsum("ui,vj,ijc->uvc", u, _basis(n - 1, nodes), np.diff(net, axis=1), optimize=True)
    xyz = h[..., :3] / h[..., 3:]
    du = (hu[..., :3] - xyz * hu[..., 3:]) / h[..., 3:]
    dv = (hv[..., :3] - xyz * hv[..., 3:]) / h[..., 3:]
    normals = np.cross(du, dv)
    magnitude = np.linalg.norm(normals, axis=-1)
    unit_normals = np.zeros_like(normals)
    np.divide(normals, magnitude[..., None], out=unit_normals, where=magnitude[..., None] > 0)
    return xyz.reshape(-1, 3), unit_normals.reshape(-1, 3), magnitude


def _space(degree):
    return np.array([index for index in product(range(degree + 1), repeat=3) if sum(index) <= degree])


def _matrices(xyz, normals, powers):
    degree = powers.max()
    tables = xyz[:, :, None] ** np.arange(degree + 1)

    def vandermonde(exponents):
        i, j, k = exponents.T
        return tables[:, 0, i] * tables[:, 1, j] * tables[:, 2, k]

    values = vandermonde(powers)
    derivative = np.zeros_like(values)
    for axis in range(3):
        lower = powers.copy()
        lower[:, axis] = np.maximum(0, lower[:, axis] - 1)
        derivative += normals[:, axis, None] * powers[:, axis] * vandermonde(lower)
    return values, derivative


def candidates(degree, xyz, normals, probe_xyz, probe_normals, tolerance):
    """Yield plausible signed polynomials. Sampling only screens candidates."""
    powers = _space(degree)
    values, dnormal = _matrices(xyz, normals, powers)
    probe_values, probe_dnormal = _matrices(probe_xyz, probe_normals, powers)
    if not all(np.isfinite(matrix).all() for matrix in (values, dnormal, probe_values, probe_dnormal)):
        raise FloatingPointError("the sampled power-basis matrices exceeded the working arithmetic range")

    def orient_and_pack(vector):
        speeds = probe_dnormal @ vector
        central_speed = np.median(speeds)
        if not np.isfinite(central_speed) or abs(central_speed) <= 64 * np.finfo(float).eps:
            return None
        speeds = speeds / central_speed
        vector = vector / central_speed
        residuals = np.abs(probe_values @ vector)
        if not np.isfinite(speeds).all() or not np.isfinite(residuals).all() or np.min(speeds) <= 0.02:
            return None
        if np.max(residuals / speeds) > 0.6 * tolerance:
            return None
        coefficients = np.zeros((degree + 1,) * 3)
        coefficients[tuple(powers.T)] = vector
        return coefficients

    # A true low-degree carrier usually appears as the smallest singular vector.
    # A small singular value alone cannot select a regular or correctly signed sheet.
    if degree <= 5:
        _, _, vh = svd(values, full_matrices=False, check_finite=False)
        coefficients = orient_and_pack(vh[-1])
        if coefficients is not None:
            yield "polynomial nullspace candidate", coefficients

    # Fit small values on the surface and an oriented derivative near 1.
    # Fitting the slopes on both sides can reduce oscillation away from it.
    # The weights guide the search; the certificate works in physical units.
    identity = np.eye(len(powers))
    scale = np.sqrt(len(values))
    normalized_values = values / scale

    def fit(derivatives, fraction, ridge_factor):
        derivative_weight = max(fraction * tolerance, 1e-12)
        ridge = max(derivative_weight * ridge_factor, 4e-15)
        weighted = derivatives * (derivative_weight / scale)
        matrix = np.vstack((normalized_values, weighted, ridge * identity))
        target = np.concatenate((np.zeros(len(values)), np.full(len(derivatives), derivative_weight / scale), np.zeros(len(powers))))
        vector, _, _, _ = lstsq(matrix, target, lapack_driver="gelsy")
        return orient_and_pack(vector)

    if degree >= 4:
        _, outside = _matrices(xyz + 0.03 * normals, normals, powers)
        _, inside = _matrices(xyz - 0.03 * normals, normals, powers)
        band = np.vstack((dnormal, outside, inside))
        if not np.isfinite(band).all():
            raise FloatingPointError("the off-surface derivative matrices exceeded the working arithmetic range")
        for fraction, ridge_factor in ((1.0, 0.003), (0.25, 0.001)):
            coefficients = fit(band, fraction, ridge_factor)
            if coefficients is not None:
                yield "normal-constrained polynomial fit with offset samples", coefficients

    for fraction in (0.25, 0.025):
        coefficients = fit(dnormal, fraction, 0.003)
        if coefficients is not None:
            yield "normal-constrained polynomial fit", coefficients
