"""Independent geometry and algebra for the rational Bézier evaluator tests."""

from functools import reduce
from itertools import permutations
from math import comb

import numpy as np
from scipy.signal import convolve2d
from scipy.spatial import ConvexHull


TOLERANCES = {
    "plane": 1e-8,
    "ruled": 1e-8,
    "paraboloid": 1e-8,
    "cylinder": 1e-8,
    "sphere": 1e-8,
    "perturbed_sphere": 5e-6,
    "buse_chen": 5e-6,
    "warped_bicubic": 5e-6,
}
PERTURBED_SPHERE_SEED = 9473
PERTURBED_SPHERE_DISPLACEMENT = 0.004
WARPED_BICUBIC_SEEDS = (2019, 2027)
NO_GLOBAL_GRAPH_UV = np.array([
    [0.01, 0.03], [0.50, 0.03], [0.99, 0.03],
    [0.01, 0.97], [0.50, 0.97], [0.99, 0.97],
])


def _bernstein(degree, parameters):
    powers = np.arange(degree + 1)
    binomials = np.array([comb(degree, i) for i in powers])
    return binomials * parameters[..., None] ** powers * (1.0 - parameters[..., None]) ** (degree - powers)


def evaluate_curve(control_points, parameters):
    """Evaluate a Euclidean polynomial Bézier curve for downstream probes."""
    basis = _bernstein(len(control_points) - 1, np.asarray(parameters, dtype=float))
    return basis @ control_points


def evaluate_surface(control_net, uv):
    """Evaluate by direct Bernstein summation in the original coordinates."""
    uv = np.asarray(uv, dtype=float)
    bu = _bernstein(control_net.shape[0] - 1, uv[..., 0])
    bv = _bernstein(control_net.shape[1] - 1, uv[..., 1])
    h = np.einsum("...i,...j,ijc->...c", bu, bv, control_net)
    return h[..., :3] / h[..., 3:]


def surface_frame(control_net, uv):
    """Return points and first derivatives using independent Bernstein sums."""
    uv = np.asarray(uv, dtype=float)
    n, m = np.array(control_net.shape[:2]) - 1
    u, v = uv[..., 0], uv[..., 1]
    bu, bv = _bernstein(n, u), _bernstein(m, v)
    h = np.einsum("...i,...j,ijc->...c", bu, bv, control_net)
    hu = n * np.einsum("...i,...j,ijc->...c", _bernstein(n - 1, u), bv, np.diff(control_net, axis=0))
    hv = m * np.einsum("...i,...j,ijc->...c", bu, _bernstein(m - 1, v), np.diff(control_net, axis=1))
    p = h[..., :3] / h[..., 3:]
    return p, (hu[..., :3] - p * hu[..., 3:]) / h[..., 3:], (hv[..., :3] - p * hv[..., 3:]) / h[..., 3:]


def elevate(control_net, axis):
    """Elevate one tensor axis by a degree in homogeneous coordinates."""
    rows = np.moveaxis(control_net, axis, 0)
    count = len(rows)
    alpha = np.arange(1, count)[:, None, None] / count
    interior = alpha * rows[:-1] + (1.0 - alpha) * rows[1:]
    return np.moveaxis(np.concatenate((rows[:1], interior, rows[-1:])), 0, axis)


def transform(control_net, rotation, translation, scale=1.0):
    """Apply a spatial similarity directly to homogeneous coordinates."""
    transformed = control_net.copy()
    transformed[..., :3] = scale * (control_net[..., :3] @ np.asarray(rotation).T) + control_net[..., 3:] * translation
    return transformed


def _to_bernstein(power):
    """Convert ascending tensor power coefficients to tensor Bernstein coefficients."""
    matrices = []
    for size in power.shape[:2]:
        degree = size - 1
        matrices.append(np.array([[comb(i, j) / comb(degree, j) for j in range(size)] for i in range(size)]))
    return np.einsum("ia,jb,ab...->ij...", *matrices, power)


def _homogeneous(points, weights):
    return np.concatenate((points * weights[..., None], weights[..., None]), axis=-1)


def plane():
    u, v = np.meshgrid([0.0, 1.0], [0.0, 1.0], indexing="ij")
    points = np.stack((u, v, u / 4 - v / 2 + 0.2), axis=-1)
    return _homogeneous(points, np.array([[1.0, 1.3], [0.85, 1.5]]))


def ruled():
    """z = xy + y²/3 − y/5, affine along u at each fixed v."""
    power = np.zeros((2, 3, 4))
    power[1, 0, 0] = power[0, 1, 1] = power[0, 0, 3] = power[1, 1, 2] = 1.0
    power[0, 1, 2] = -1 / 5
    power[0, 2, 2] = 1 / 3
    return _to_bernstein(power)


def paraboloid():
    power = np.zeros((3, 3, 4))
    power[1, 0, 0] = power[0, 1, 1] = power[2, 0, 2] = power[0, 2, 2] = power[0, 0, 3] = 1.0
    return _to_bernstein(power)


def cylinder():
    """Unit cylinder with z = v and circle chart s = u − 1/2."""
    power = np.zeros((3, 2, 4))
    power[:, 0, 0] = [0.75, 1.0, -1.0]  # 1 - s**2
    power[:, 0, 1] = [-1.0, 2.0, 0.0]  # 2*s
    power[:, 0, 3] = power[:, 1, 2] = [1.25, -1.0, 1.0]  # 1 + s**2
    return _to_bernstein(power)


def sphere():
    """Unit sphere over more than 180 degrees of longitude, elevated to (3, 3)."""
    s = np.array([-1.5, 3.0, 0.0])
    t = np.array([-0.25, 0.5, 0.0])
    s_squared = np.convolve(s[:2], s[:2])
    t_squared = np.convolve(t[:2], t[:2])
    one = np.array([1.0, 0.0, 0.0])
    power = np.stack((
        np.outer(one - s_squared, one - t_squared),
        np.outer(2 * s, one - t_squared),
        np.outer(one + s_squared, 2 * t),
        np.outer(one + s_squared, one + t_squared),
    ), axis=-1)
    return elevate(elevate(_to_bernstein(power), 0), 1)


def perturbed_sphere():
    control_net = sphere()
    rng = np.random.Generator(np.random.PCG64(PERTURBED_SPHERE_SEED))
    displacement = rng.uniform(-PERTURBED_SPHERE_DISPLACEMENT, PERTURBED_SPHERE_DISPLACEMENT, size=(4, 4, 3))
    control_net[..., :3] += control_net[..., 3:] * displacement
    return control_net


def normal_hull_margin(control_net, uv=NO_GLOBAL_GRAPH_UV):
    """Signed distance from the origin to the closest supporting plane of the normals."""
    _, du, dv = surface_frame(control_net, uv)
    normals = np.cross(du, dv)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    equations = ConvexHull(normals).equations
    return float(np.min(-equations[:, 3] / np.linalg.norm(equations[:, :3], axis=1)))


def warped_bicubic(seed=WARPED_BICUBIC_SEEDS[0]):
    rng = np.random.Generator(np.random.PCG64(seed))
    u, v = np.meshgrid(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 4), indexing="ij")
    a, b = u - 0.5, v - 0.5
    points = np.stack((
        u + 0.19 * a * b,
        v - 0.16 * a * b,
        0.32 * (a * a - 0.75 * b * b + 0.35 * a * b) + 0.3 * a * b * (a - b),
    ), axis=-1)
    points += rng.uniform(-0.035, 0.035, size=points.shape)
    return _homogeneous(points, rng.uniform(0.75, 1.25, size=(4, 4)))


def _st_polynomial(terms):
    result = np.zeros((3, 3), dtype=np.int64)
    for (i, j), value in terms.items():
        result[i, j] = value
    return result


def _buse_chen_minors():
    a = _st_polynomial
    rows = (
        (a({(1, 0): 1}), a({}), a({(0, 2): 1, (1, 0): 1})),
        (a({(0, 0): 1}), a({(0, 1): 1, (0, 0): -1}), a({(1, 2): 1, (2, 0): 1})),
        (a({(1, 0): 1, (0, 0): 1}), a({(0, 1): 1}), a({(0, 1): 1, (1, 0): 1})),
        (a({}), a({(0, 0): 1}), a({(2, 1): 1, (0, 0): 1})),
    )
    minors = []
    for omitted in range(4):
        minor_rows = rows[:omitted] + rows[omitted + 1:]
        determinant = np.zeros((7, 7), dtype=np.int64)
        for perm in permutations(range(3)):
            inversions = sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3))
            factors = [row[column] for row, column in zip(minor_rows, perm)]
            determinant += (-1) ** inversions * reduce(convolve2d, factors)
        assert not np.any(determinant[4:, :]) and not np.any(determinant[:, 4:])
        minors.append((-1) ** (omitted + 1) * determinant[:4, :4])
    return np.stack(minors, axis=-1)


def buse_chen():
    """Signed minors of Example 5.7 in the positive-weight chart from the brief."""
    power_st = _buse_chen_minors()
    shift_t = np.array([[comb(j, k) / 10**k for j in range(4)] for k in range(4)])
    power_uv = np.einsum("kj,ijc->ikc", shift_t, power_st) / (10 ** np.arange(4))[:, None, None]
    return _to_bernstein(power_uv)


def _integer_rank(columns):
    """Exact rank by fraction-free Gaussian elimination on Python integers."""
    rows = np.stack(columns, axis=-1).tolist()
    width = len(columns)
    rank = 0
    last_pivot = 1
    for column in range(width):
        pivot_index = next((i for i in range(rank, len(rows)) if rows[i][column]), None)
        if pivot_index is None:
            continue
        rows[rank], rows[pivot_index] = rows[pivot_index], rows[rank]
        pivot_row = rows[rank]
        pivot = pivot_row[column]
        for row in rows[rank + 1:]:
            entry = row[column]
            for j in range(column + 1, width):
                row[j], remainder = divmod(pivot * row[j] - entry * pivot_row[j], last_pivot)
                assert remainder == 0
            row[column] = 0
        rank += 1
        last_pivot = pivot
    return rank


def buse_chen_identity_ranks():
    """Exact degree-4 and degree-5 identity ranks in the integer chart."""
    # The affine parameter change and conversion to Bernstein are invertible
    # on the coefficient rows. The integer chart avoids numerical rank tests.
    polynomials = np.moveaxis(_buse_chen_minors(), -1, 0)
    ranks = []
    for degree in (4, 5):
        columns = []
        for i in range(degree + 1):
            for j in range(degree - i + 1):
                for k in range(degree - i - j + 1):
                    exponents = (i, j, k, degree - i - j - k)
                    factors = [poly for poly, count in zip(polynomials, exponents) for _ in range(count)]
                    columns.append(reduce(convolve2d, factors).ravel())
        ranks.append(_integer_rank(columns))
    return tuple(ranks)
