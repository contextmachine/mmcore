"""Cached spatial queries for rational Bézier implicitization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional, Union

import numpy as np


@dataclass(frozen=True)
class ImplicitBuildReport:
    """Construction certificate and the scope of its geometric claim.

    ``normal_segment_radius`` is measured in model units on either side of
    the source sheet. ``box_slope_lower_bound`` is a lower bound on the
    magnitude of the certified coordinate derivative in each box, measured
    per model unit.
    """

    __slots__ = (
        "method", "degree", "coefficient_count", "region_count", "abs_tol", "error_bound",
        "build_seconds", "region", "sheet", "normalization", "sign_convention", "justification", "limitations",
        "normal_segment_radius", "box_slope_lower_bound",
    )

    method: str
    degree: int
    coefficient_count: int
    region_count: int
    abs_tol: float
    error_bound: float
    build_seconds: float
    region: str
    sheet: str
    normalization: str
    sign_convention: str
    justification: str
    limitations: tuple[str, ...]
    normal_segment_radius: float
    box_slope_lower_bound: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "limitations", tuple(self.limitations))

    @property
    def tolerance_met(self) -> bool:
        """Whether the certified geometric bound meets the request."""
        return self.error_bound <= self.abs_tol


def _immutable(array: np.ndarray) -> np.ndarray:
    # A bytes backing store also prevents WRITEABLE from being re-enabled.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


class _Quadratic(NamedTuple):
    """Pack constant, linear, and degree-two terms for direct evaluation."""

    constant: float
    linear: np.ndarray
    quadratic: Optional[np.ndarray]
    derivative: Optional[np.ndarray]

    @classmethod
    def from_coefficients(cls, coefficients: np.ndarray, degree: int) -> _Quadratic:
        constant = float(coefficients[0, 0, 0])
        linear = _immutable(np.array([coefficients[1, 0, 0], coefficients[0, 1, 0], coefficients[0, 0, 1]]))
        if degree == 1:
            return cls(constant, linear, None, None)

        quadratic = np.array([
            [coefficients[2, 0, 0], coefficients[1, 1, 0], coefficients[1, 0, 1]],
            [0.0, coefficients[0, 2, 0], coefficients[0, 1, 1]],
            [0.0, 0.0, coefficients[0, 0, 2]],
        ])
        return cls(constant, linear, _immutable(quadratic), _immutable(quadratic + quadratic.T))

    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        if self.quadratic is None:
            return coords @ self.linear + self.constant
        return np.einsum("ni,ni->n", coords, coords @ self.quadratic + self.linear) + self.constant

    def gradient(self, coords: np.ndarray) -> np.ndarray:
        if self.derivative is None:
            return np.broadcast_to(self.linear, coords.shape)
        return coords @ self.derivative + self.linear

    @property
    def cached_nbytes(self) -> int:
        size = np.dtype(float).itemsize + self.linear.nbytes
        if self.quadratic is not None:
            size += self.quadratic.nbytes + self.derivative.nbytes
        return size


class _Monomials(NamedTuple):
    degree: int
    exponents: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_weights(cls, weights: np.ndarray, degree: int) -> _Monomials:
        exponents = np.nonzero(np.any(weights != 0.0, axis=-1))
        return cls(degree, _immutable(np.stack(exponents)), _immutable(weights[exponents].T))

    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        result = np.empty((len(coords), self.weights.shape[0]))
        # Bound the temporary matrices for large queries.
        chunk_size = max(1, 262144 // max(1, self.exponents.shape[1]))
        x, y, z = self.exponents
        for start in range(0, len(coords), chunk_size):
            block = coords[start:start + chunk_size]
            powers = np.empty((3, self.degree + 1, len(block)))
            powers[:, 0] = 1.0
            powers[:, 1:] = block.T[:, None, :]
            np.cumprod(powers, axis=1, out=powers)
            terms = powers[0, x] * powers[1, y]
            terms *= powers[2, z]
            result[start:start + len(block)] = (self.weights @ terms).T
        return result

    @property
    def cached_nbytes(self) -> int:
        return self.exponents.nbytes + self.weights.nbytes


class _PackedPolynomial(NamedTuple):
    values: _Monomials
    derivatives: _Monomials

    @classmethod
    def from_coefficients(cls, coefficients: np.ndarray, degree: int) -> _PackedPolynomial:
        derivatives = np.zeros((*coefficients.shape, 3))
        for axis in range(3):
            source = np.moveaxis(coefficients, axis, 0)
            target = np.moveaxis(derivatives[..., axis], axis, 0)
            exponents = np.arange(1, source.shape[0])[:, None, None]
            target[:-1] = source[1:] * exponents
        return cls(_Monomials.from_weights(coefficients[..., None], degree), _Monomials.from_weights(derivatives, degree - 1))

    def evaluate(self, coords: np.ndarray) -> np.ndarray:
        return self.values.evaluate(coords)[:, 0]

    def gradient(self, coords: np.ndarray) -> np.ndarray:
        return self.derivatives.evaluate(coords)

    @property
    def cached_nbytes(self) -> int:
        return self.values.cached_nbytes + self.derivatives.cached_nbytes


def _bin_coordinates(coords: np.ndarray, lower: np.ndarray, inverse_step: np.ndarray, side: int) -> np.ndarray:
    # Monotone in each coordinate, including on an inclusive bin boundary.
    return np.minimum(((coords - lower) * inverse_step).astype(np.intp), side - 1)


class _BoxGrid(NamedTuple):
    """Immutable candidate lists for closed box containment."""

    lower: np.ndarray
    upper: np.ndarray
    inverse_step: np.ndarray
    side: int
    offsets: np.ndarray
    box_ids: np.ndarray
    largest_bucket: int

    @classmethod
    def build(cls, boxes: np.ndarray) -> Optional[_BoxGrid]:
        box_count = len(boxes)
        if box_count < 256:
            return None
        side = 8 if box_count < 1024 else 16
        lower = boxes[:, 0].min(axis=0)
        upper = boxes[:, 1].max(axis=0)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            span = upper - lower
            inverse_step = side / np.where(span == 0.0, 1.0, span)
        if not (np.isfinite(inverse_step) & (inverse_step > 0.0)).all():
            return None

        start, stop = _bin_coordinates(boxes, lower, inverse_step, side).transpose(1, 0, 2)
        bin_extent = stop - start + 1
        sizes = np.prod(bin_extent, axis=1)
        # Bound work and storage for highly overlapping boxes.
        if sizes.sum() > 262_144:
            return None

        # Enumerate each box's cells in tensor order and pack them by cell index.
        box_ids = np.repeat(np.arange(box_count), sizes)
        local = np.arange(len(box_ids)) - (np.cumsum(sizes) - sizes)[box_ids]
        xy, dz = np.divmod(local, bin_extent[box_ids, 2])
        dx, dy = np.divmod(xy, bin_extent[box_ids, 1])
        x, y, z = start[box_ids].T
        buckets = ((x + dx) * side + y + dy) * side + z + dz
        counts = np.bincount(buckets, minlength=side ** 3)
        offsets = np.empty(len(counts) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        box_ids = box_ids[np.argsort(buckets, kind="stable")].astype(np.int32)
        return cls(
            _immutable(lower), _immutable(upper), _immutable(inverse_step), side,
            _immutable(offsets), _immutable(box_ids), int(counts.max()),
        )

    def _bucket(self, coords: np.ndarray) -> Union[np.ndarray, np.intp]:
        ix, iy, iz = _bin_coordinates(coords, self.lower, self.inverse_step, self.side).T
        return (ix * self.side + iy) * self.side + iz

    def contains_one(self, point: np.ndarray, boxes: np.ndarray) -> np.bool_:
        if not ((self.lower <= point) & (point <= self.upper)).all():
            return np.bool_(False)
        bucket = self._bucket(point)
        candidates = self.box_ids[self.offsets[bucket]:self.offsets[bucket + 1]]
        lower, upper = boxes
        return ((lower[:, candidates] <= point[:, None]) & (point[:, None] <= upper[:, candidates])).all(axis=0).any()

    def contains(self, coords: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        valid = np.zeros(len(coords), dtype=bool)
        lower, upper = boxes
        chunk_size = max(1, 65536 // max(32, self.largest_bucket))
        for start in range(0, len(coords), chunk_size):
            block = coords[start:start + chunk_size]
            inside = np.flatnonzero(((self.lower <= block) & (block <= self.upper)).all(axis=1))
            buckets = self._bucket(block[inside])
            starts = self.offsets[buckets]
            counts = self.offsets[buckets + 1] - starts
            # Expand the packed lists for this batch and retain only exact box hits.
            point_ids = np.repeat(np.arange(len(inside)), counts)
            packed_starts = np.cumsum(counts) - counts
            candidates = self.box_ids[np.arange(len(point_ids)) + (starts - packed_starts)[point_ids]]
            probes = block[inside[point_ids]].T
            matches = ((lower[:, candidates] <= probes) & (probes <= upper[:, candidates])).all(axis=0)
            valid[start + inside[point_ids[matches]]] = True
        return valid

    @property
    def cached_nbytes(self) -> int:
        return self.lower.nbytes + self.upper.nbytes + self.inverse_step.nbytes + self.offsets.nbytes + self.box_ids.nbytes


@dataclass(frozen=True, init=False, repr=False, eq=False)
class BezierImplicit:
    """An immutable signed field built by :func:`mmcore.implicit.bezier.build_implicit`.

    Spatial queries accept arrays with shape ``(..., 3)`` in model coordinates.
    The polynomial continues outside the validity mask. Queries with nonfinite
    coordinates yield NaN values and gradients, and are outside the mask.
    """

    __slots__ = ("_polynomial", "_origin", "_scale", "_boxes", "_box_grid", "report")

    _polynomial: Union[_Quadratic, _PackedPolynomial]
    _origin: np.ndarray
    _scale: float
    _boxes: np.ndarray
    _box_grid: Optional[_BoxGrid]
    report: ImplicitBuildReport

    def __init__(
        self, coefficients: np.ndarray, origin: np.ndarray, scale: float, boxes: np.ndarray, report: ImplicitBuildReport,
    ) -> None:
        coefficients = np.asarray(coefficients, dtype=float)
        if report.degree <= 2:
            polynomial = _Quadratic.from_coefficients(coefficients, report.degree)
        else:
            polynomial = _PackedPolynomial.from_coefficients(coefficients, report.degree)
        object.__setattr__(self, "_polynomial", polynomial)
        object.__setattr__(self, "_origin", _immutable(np.asarray(origin, dtype=float)))
        object.__setattr__(self, "_scale", float(scale))
        boxes = np.asarray(boxes, dtype=float)
        # Keep each coordinate of the bounds contiguous across all boxes.
        object.__setattr__(self, "_boxes", _immutable(boxes.transpose(1, 2, 0)))
        object.__setattr__(self, "_box_grid", _BoxGrid.build(boxes))
        object.__setattr__(self, "report", report)

    def _power_coefficients(self) -> np.ndarray:
        polynomial = self._polynomial
        coefficients = np.zeros((self.report.degree + 1,) * 3)
        if isinstance(polynomial, _PackedPolynomial):
            coefficients[tuple(polynomial.values.exponents)] = polynomial.values.weights[0]
        else:
            coefficients[0, 0, 0] = polynomial.constant
            axes = np.eye(3, dtype=int)
            for i, x in enumerate(axes):
                coefficients[tuple(x)] = polynomial.linear[i]
                if polynomial.quadratic is not None:
                    for j in range(i, 3):
                        coefficients[tuple(x + axes[j])] = polynomial.quadratic[i, j]
        return coefficients

    def _normalized_points(self, points: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
        points = np.asarray(points)
        if not points.ndim or points.shape[-1] != 3:
            raise ValueError("points must have shape (..., 3)")
        if np.iscomplexobj(points):
            raise TypeError("points must contain real coordinates")
        with np.errstate(over="ignore", invalid="ignore"):
            coords = (points.astype(float, copy=False) - self._origin) / self._scale
        return coords.reshape(-1, 3), points.shape[:-1]

    def evaluate(self, points: np.ndarray) -> Union[np.ndarray, np.float64]:
        """Return signed polynomial values with shape ``points.shape[:-1]``."""
        coords, shape = self._normalized_points(points)
        with np.errstate(over="ignore", invalid="ignore"):
            values = self._polynomial.evaluate(coords)
        values[~np.isfinite(coords).all(axis=1)] = np.nan
        return values.reshape(shape) if shape else values[0]

    __call__ = evaluate

    def gradient(self, points: np.ndarray) -> np.ndarray:
        """Return analytic derivatives with respect to the model coordinates."""
        coords, shape = self._normalized_points(points)
        with np.errstate(over="ignore", invalid="ignore"):
            derivatives = self._polynomial.gradient(coords) / self._scale
        derivatives[~np.isfinite(coords).all(axis=1)] = np.nan
        return derivatives.reshape((*shape, 3))

    def validity_mask(self, points: np.ndarray) -> Union[np.ndarray, np.bool_]:
        """Test whether points are in at least one certified spatial box.

        These boxes delimit where construction checks transversality and local
        uniqueness. See :attr:`report` for the sheet covered by the error bound.
        """
        coords, shape = self._normalized_points(points)
        if self._box_grid is not None:
            if not shape:
                return self._box_grid.contains_one(coords[0], self._boxes)
            return self._box_grid.contains(coords, self._boxes).reshape(shape)
        lower, upper = self._boxes
        box_count = lower.shape[-1]
        if box_count == 1:
            valid = ((lower[:, 0] <= coords) & (coords <= upper[:, 0])).all(axis=1)
        else:
            valid = np.empty(len(coords), dtype=bool)
            chunk_size = max(1, 65536 // box_count)
            for start in range(0, len(coords), chunk_size):
                block = coords[start:start + chunk_size, :, None]
                inside = ((lower <= block) & (block <= upper)).all(axis=1)
                valid[start:start + len(block)] = inside.any(axis=1)
        return valid.reshape(shape) if shape else valid[0]

    @property
    def cached_nbytes(self) -> int:
        """Size in bytes of the cached numeric representation and region data."""
        grid_bytes = self._box_grid.cached_nbytes if self._box_grid is not None else 0
        return self._polynomial.cached_nbytes + self._origin.nbytes + self._boxes.nbytes + np.dtype(float).itemsize + grid_bytes
