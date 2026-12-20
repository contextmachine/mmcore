"""Cheap, tolerance-padded control-hull exclusions for NURBS patch pairs.

PCA/OBB directions and GJK only propose separating axes. An exclusion
always comes from projections of both complete Cartesian control nets.
Positive rational weights, validated by the NURBS entry point, put each
surface inside its control hull. Ambiguous arithmetic retains the pair.
"""
from dataclasses import dataclass

import numpy as np

from mmcore.numeric.algorithms import cygjk
from mmcore.numeric.intersection.ssx._ssx_kernels import separated_on_axes

# Source checkouts with an older native extension still get the axis filter.
# A rebuilt extension adds the optional, independently checked GJK proposal.
_gjk_axis = getattr(cygjk, 'gjk_separating_axis', None)
_ROUNDOFF = 128. * np.finfo(float).eps
_PROJECTION_ENTRIES = 262144
_GJK_MAX_CONTROL_PRODUCT = 65536  # bound the native driver's quadratic cache


@dataclass
class _PatchBounds:
    offsets: np.ndarray
    origins: np.ndarray
    axes: np.ndarray
    coordinate_scale: np.ndarray
    lookup: np.ndarray


def _prepare_patches(patches, indices):
    """Cache only participating patches; decomposition preserves degree."""
    indices = np.unique(indices)
    points = np.stack([np.asarray(patches[i].control_points, dtype=float)
                       .reshape(-1, 3) for i in indices])
    # Half first avoids overflow in min+max. The origin need not be exact:
    # the same stored origin is used for every control point in a patch.
    origins = .5*points.min(axis=1) + .5*points.max(axis=1)
    offsets = points - origins[:, None, :]
    scale = np.max(np.abs(offsets), axis=(1, 2))
    finite = np.isfinite(offsets).all(axis=(1, 2)) & np.isfinite(scale)
    axes = np.zeros((len(indices), 3, 3))
    if np.any(finite):
        scaled = offsets[finite] / np.maximum(scale[finite, None, None],
                                              np.finfo(float).tiny)
        scaled -= scaled.mean(axis=1, keepdims=True)
        covariance = np.einsum('nki,nkj->nij', scaled, scaled)
        try:
            _, vectors = np.linalg.eigh(covariance)
            axes[finite] = vectors.transpose(0, 2, 1)
        except np.linalg.LinAlgError:
            # Failed fitting provides no axes, not an exclusion.
            pass
    lookup = np.full(len(patches), -1, dtype=np.intp)
    lookup[indices] = np.arange(len(indices))
    return _PatchBounds(offsets, origins, axes,
                        np.max(np.abs(points), axis=1), lookup)


def _separated_on_axes(first, second, delta, axes, coordinate_scale, atol):
    """Check complete support intervals, including projection roundoff.

    The local offsets and origin difference avoid subtracting two large
    projected world coordinates. The error cushion also includes their
    subtractions at the original coordinate scale. Axis-fitting accuracy
    is immaterial: every finite nonzero direction is a valid test axis.
    """
    return separated_on_axes(first, second, delta, axes, coordinate_scale, atol, _ROUNDOFF)


def _filter_hull_pairs(patches1, patches2, pairs, atol, *, stats=None,
                       use_gjk=True):
    """Retain possibly contacting AABB candidates in their original order.

    Both hulls have an ``atol`` cushion. A PCA frame is cached once per
    participating patch. Its six face directions and nine cross directions
    supply inexpensive OBB-style axes, but projections use the actual
    controls rather than the looser fitted boxes. GJK may propose one more
    axis; neither its Boolean verdict nor an unconverged distance is used.
    """
    if stats is not None:
        stats.update(input_pairs=len(pairs), axis_rejected=0, gjk_rejected=0,
                     gjk_calls=0, candidate_pairs=len(pairs), cached_patches=(0, 0))
    if len(pairs) == 0 or not np.isfinite(atol) or atol < 0.:
        return list(pairs)
    indices = np.asarray(pairs, dtype=np.intp)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        first = _prepare_patches(patches1, indices[:, 0])
        second = _prepare_patches(patches2, indices[:, 1])
        ai = first.lookup[indices[:, 0]]
        bi = second.lookup[indices[:, 1]]
        if stats is not None:
            stats['cached_patches'] = (len(first.origins), len(second.origins))
        # Keep projection temporaries bounded for high-degree control nets.
        count = max(first.offsets.shape[1], second.offsets.shape[1])
        batch_size = max(1, min(1024, _PROJECTION_ENTRIES // (15*count)))
        keep = np.ones(len(pairs), dtype=bool)
        for begin in range(0, len(pairs), batch_size):
            end = min(begin+batch_size, len(pairs))
            a, b = ai[begin:end], bi[begin:end]
            fa, fb = first.axes[a], second.axes[b]
            cross = np.cross(fa[:, :, None, :], fb[:, None, :, :]).reshape(-1, 9, 3)
            axes = np.concatenate((fa, fb, cross), axis=1)
            delta = second.origins[b]-first.origins[a]
            scale = np.maximum(first.coordinate_scale[a], second.coordinate_scale[b])
            keep[begin:end] = ~_separated_on_axes(
                first.offsets[a], second.offsets[b], delta, axes, scale, atol)
        if stats is not None:
            stats['axis_rejected'] = int(np.count_nonzero(~keep))

        product = first.offsets.shape[1]*second.offsets.shape[1]
        if use_gjk and _gjk_axis is not None and product <= _GJK_MAX_CONTROL_PRODUCT:
            survivors = np.flatnonzero(keep)
            for start in range(0, len(survivors), batch_size):
                ids = survivors[start:start + batch_size]
                a, b = ai[ids], bi[ids]
                delta = second.origins[b] - first.origins[a]
                pa, pb = first.offsets[a], second.offsets[b] + delta[:, None, :]
                valid = np.isfinite(pa).all(axis=(1, 2)) & np.isfinite(pb).all(axis=(1, 2))
                proposed = []
                for index in np.flatnonzero(valid):
                    direction = _gjk_axis(pa[index], pb[index], tol=1e-12, max_iter=25)
                    if direction is not None and np.shape(direction) == (3,):
                        proposed.append((index, direction))
                if stats is not None:
                    stats['gjk_calls'] += int(np.count_nonzero(valid))
                if not proposed:
                    continue
                rows, directions = zip(*proposed)
                rows = np.asarray(rows)
                a, b = a[rows], b[rows]
                scale = np.maximum(first.coordinate_scale[a], second.coordinate_scale[b])
                separated = _separated_on_axes(
                    pa[rows], second.offsets[b], delta[rows],
                    np.asarray(directions, dtype=float)[:, None, :], scale, atol)
                keep[ids[rows[separated]]] = False
                if stats is not None:
                    stats['gjk_rejected'] += int(np.count_nonzero(separated))
    if stats is not None:
        stats['candidate_pairs'] = int(np.count_nonzero(keep))
    return [pair for pair, retained in zip(pairs, keep) if retained]


def _filter_patch_pairs(patches1, patches2, pairs, atol, *, stats=None,
                        use_gjk=True, refine=True):
    """Filter whole patch owners, with bounded refinement of loose hulls.

    Refinement subdivides bounds only. The surviving original patch pair,
    its domain, requested accuracy, and narrow-phase allowance stay intact.
    """
    kept = _filter_hull_pairs(patches1, patches2, pairs, atol,
                              stats=stats, use_gjk=use_gjk)
    if refine and kept and np.isfinite(atol) and atol >= 0.:
        from mmcore.numeric.intersection.ssx._ssx_hull_refine import _refine_patch_pairs

        def filter_children(first, second, candidates, clearance):
            return _filter_hull_pairs(first, second, candidates, clearance,
                                      use_gjk=use_gjk)

        kept = _refine_patch_pairs(patches1, patches2, kept, atol,
                                   filter_hulls=filter_children, stats=stats)
        if stats is not None:
            stats['candidate_pairs'] = len(kept)
    return kept
