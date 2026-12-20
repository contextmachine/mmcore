"""Numerical necessary boxes for a surface residual in Bernstein form.

Clipping narrows a copy of the residual net. It does not assign roots to
cells, prove that roots exist, or decide whether a CAD contact is absent.
Callers must validate their geometric coverage on both restricted sources.
"""
from __future__ import annotations

import numpy as np

from mmcore.numeric.intersection.ssx._ssx_kernels import contract_residual, restrict_tensor
from mmcore.numeric.intersection.ssx._ssx5_singular import (
    _HULL_MARGIN_K_EPS,
    psi_vector_net,
)

_UNIT_BOX = ((0.0, 1.0),) * 4


def residual_coordinate_scale(first, second):
    """Scalar operand scale for forming the homogeneous XYZ residual.

    Preserve this value from the original surfaces when clipping a child.
    A child's small z coefficients do not bound cancellation inherited from
    forming and restricting the original surface pair.
    """
    first, second = np.asarray(first), np.asarray(second)
    return float(
        np.max(np.abs(first[..., :3])) * np.max(np.abs(second[..., 3]))
        + np.max(np.abs(second[..., :3])) * np.max(np.abs(first[..., 3]))
    )


def clip_residual_box(first, second, *, source_scale=None, max_passes=12,
                      resolution=None, charge=None, jacobian=None, projection=None, gap=0.):
    """Return a necessary local STUV box and bounded-work diagnostics.

    Inputs are homogeneous surface nets. For each residual component and
    axis, the graph (parameter, residual) lies in the convex hull of the
    coefficient points (k/degree, coefficient). Intersecting that hull with
    zero gives a necessary axis interval. Restriction propagates the new
    interval to the other axes before another pass.

    ``source_scale`` may carry ``residual_coordinate_scale`` from the original
    surfaces. The roundoff margin is scalar across XYZ and never decreases
    during restriction. ``max_passes`` and ``resolution`` only stop this
    optional contraction early; a coarse return is still a necessary box.

    ``charge(n)`` must approve setup before residual allocation and each
    axis operation before it executes. Denial returns the box accumulated
    so far. ``None`` denotes an empty residual hull, not a CAD absence
    decision. Callers using this for point/trace coverage should fall back
    on empty, invalid, or denied results.
    """
    stats = dict(passes=0, axes=0, work=0, empty=False, denied=False, valid=True)
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (first.ndim != 3 or second.ndim != 3
            or first.shape[-1] != 4 or second.shape[-1] != 4
            or not all(first.shape) or not all(second.shape)
            or not np.isfinite(first).all() or not np.isfinite(second).all()):
        stats['valid'] = False
        return _UNIT_BOX, stats
    scale = residual_coordinate_scale(first, second)
    if source_scale is not None:
        if not np.isfinite(source_scale) or source_scale < 0.0:
            stats['valid'] = False
            return _UNIT_BOX, stats
        scale = max(scale, float(source_scale))
    if not np.isfinite(scale):
        stats['valid'] = False
        return _UNIT_BOX, stats
    if max_passes <= 0:
        return _UNIT_BOX, stats
    tolerance = (None if resolution is None else
                 np.broadcast_to(np.asarray(resolution, dtype=float), (4,)))
    if tolerance is not None and (not np.isfinite(tolerance).all()
                                  or np.any(tolerance < 0.0)):
        stats['valid'] = False
        return _UNIT_BOX, stats

    coefficient_count = (int(np.prod(first.shape[:2]))
                         * int(np.prod(second.shape[:2])) * 3)
    work_unit = max(1, (coefficient_count + 127) // 128)
    if charge is not None and not charge(work_unit):
        stats['denied'] = True
        return _UNIT_BOX, stats
    stats['work'] += work_unit
    net = psi_vector_net(first, second)
    if jacobian is not None:
        try:
            pivot = int(np.argmax(np.abs(np.linalg.svd(jacobian)[-1][-1])))
            inverse = np.linalg.inv(np.delete(jacobian, pivot, axis=1))
            projection = inverse
        except np.linalg.LinAlgError:
            pass
    if projection is not None:
        rows = np.sum(np.abs(projection), axis=1, keepdims=True)
        if np.all(np.isfinite(rows) & (rows > 0.)):
            net = net @ (projection / rows).T
            scale *= 1. + 16. * np.finfo(float).eps
    if not np.isfinite(net).all():
        stats['valid'] = False
        return _UNIT_BOX, stats
    margin = _HULL_MARGIN_K_EPS * scale
    if gap:
        margin += abs(float(gap)) * np.max(abs(first[..., 3])) * np.max(abs(second[..., 3]))
    box = contract_residual(np.ascontiguousarray(net), margin, max_passes,
                            tolerance, charge, work_unit, stats)
    return box, stats


def restrict_source_pair(first, second, local_box):
    """Restrict both homogeneous sources using a shared local STUV box."""
    if local_box is None:
        return None
    return restrict_tensor(first, local_box[:2]), restrict_tensor(second, local_box[2:])
