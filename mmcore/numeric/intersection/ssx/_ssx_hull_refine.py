"""Bounded, private child hulls for excluding original NURBS patch pairs.

Subdivision only tightens enclosures.  Surviving pairs still identify the
original patches, so neither the narrow-phase domains nor its tolerance change.
"""
from dataclasses import dataclass

import numpy as np


_PAIR_BATCH_SIZE = 1024
_MAX_CHILD_PAIRS = 65536
_MAX_SPLIT_WORK = 262144
_ROUNDOFF = 128. * np.finfo(float).eps


@dataclass(frozen=True)
class _HullPatch:
    control_points: np.ndarray
    weights: np.ndarray


def _split_hulls(patches):
    points = np.stack([np.asarray(p.control_points, dtype=float) for p in patches])
    weights = np.stack([np.asarray(p.weights, dtype=float) for p in patches])
    result = [None] * len(patches)
    if (points.ndim != 4 or points.shape[-1] != 3 or weights.shape != points.shape[:3]
            or not weights.size or max(weights.shape[1:]) < 2):
        return result
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        valid = (np.isfinite(points).all(axis=(1, 2, 3)) & np.isfinite(weights).all(axis=(1, 2))
                 & (weights > 0.).all(axis=(1, 2)))
        weights = weights / weights.max(axis=(1, 2), keepdims=True)
        valid &= (weights >= np.finfo(float).tiny).all(axis=(1, 2))
        scale = np.maximum(1., np.max(np.abs(points), axis=(1, 2, 3), keepdims=True))
        scaled = points / scale
        curvature = np.zeros((len(patches), 2))
        length = np.full_like(curvature, -1.)
        for axis in (0, 1):
            degree = weights.shape[1+axis] - 1
            if degree:
                first = np.diff(scaled, axis=1+axis)
                length[:, axis] = np.linalg.norm(first, axis=-1).max(axis=(1, 2))
            if degree >= 2:
                second = np.diff(first, axis=1+axis)
                curvature[:, axis] = (degree * (degree-1)
                                      * np.linalg.norm(second, axis=-1).max(axis=(1, 2)))
        axes = np.where(np.any(curvature > 0., axis=1),
                        np.argmax(curvature, axis=1), np.argmax(length, axis=1))
        for axis in (0, 1):
            selected = np.flatnonzero(valid & (axes == axis))
            if not len(selected) or points.shape[1+axis]*weights[0].size > _MAX_SPLIT_WORK:
                continue
            w = weights[selected, ..., None]
            homogeneous = np.concatenate((points[selected] * w, w), axis=-1)
            work = np.moveaxis(homogeneous, 1+axis, 0)
            left, right = [work[0]], [work[-1]]
            while len(work) > 1:
                work = .5 * work[:-1] + .5 * work[1:]
                left.append(work[0])
                right.append(work[-1])
            net = np.moveaxis(np.stack((left, right[::-1])), 1, 2+axis)
            child_weights = net[..., -1]
            child_points = net[..., :3] / child_weights[..., None]
            ok = ((child_weights >= np.finfo(float).tiny).all(axis=(0, 2, 3))
                  & np.isfinite(child_points).all(axis=(0, 2, 3, 4)))
            for pos in np.flatnonzero(ok):
                result[selected[pos]] = tuple(_HullPatch(x[pos], v[pos])
                                              for x, v in zip(child_points, child_weights))
    return result


def _split_hull(patch):
    return _split_hulls([patch])[0]


def _refine_patch_pairs(patches1, patches2, pairs, atol, *, filter_hulls,
                        stats=None, max_depth=2):
    """Return an ordered subset of original pairs, using at most two levels.

    ``filter_hulls`` must conservatively retain possible contacts at its
    supplied tolerance.  Failed construction leaves that node unsplit;
    exhausted comparison capacity retains every affected original parent.
    """
    original = list(pairs)
    depth_limit = min(2, max(0, int(max_depth)))
    if stats is not None:
        stats.update(refinement_input_pairs=len(original), refinement_rejected=0,
                     refinement_depth=0, refinement_child_pairs=0,
                     refinement_cached_children=0, refinement_fallback_pairs=0)
    if not original or depth_limit == 0 or not np.isfinite(atol) or atol < 0.:
        return original

    nodes, lookups = [], []
    coordinate_scale, max_degree = 1., 0
    for side, patches in enumerate((patches1, patches2)):
        ids = dict.fromkeys(pair[side] for pair in original)
        lookup = {index: i for i, index in enumerate(ids)}
        side_nodes = [patches[index] for index in ids]
        for patch in side_nodes:
            points = np.asarray(patch.control_points, dtype=float)
            if not np.isfinite(points).all():
                return original
            coordinate_scale = max(coordinate_scale, float(np.max(np.abs(points))))
            max_degree = max(max_degree, max(points.shape[:2]) - 1)
        nodes.append(side_nodes)
        lookups.append(lookup)
    active = [(lookups[0][a], lookups[1][b], owner)
              for owner, (a, b) in enumerate(original)]
    caches = [{}, {}]
    protected = set()
    cached_children = comparisons = completed_depth = 0

    def children(side, index, position):
        nonlocal cached_children
        if index not in caches[side]:
            patch = nodes[side][index]
            count = min(_PAIR_BATCH_SIZE, max(1, _MAX_SPLIT_WORK // patch.weights.size))
            candidates = active[position:min(position+count, _MAX_CHILD_PAIRS)]
            ids = dict.fromkeys(item[side] for item in candidates
                                if item[side] not in caches[side]
                                and nodes[side][item[side]].weights.shape == patch.weights.shape)
            ids[index] = None
            for key, split in zip(ids, _split_hulls([nodes[side][i] for i in ids])):
                if split is None:
                    caches[side][key] = (key,)
                else:
                    start = len(nodes[side])
                    nodes[side].extend(split)
                    caches[side][key] = (start, start + 1)
                    cached_children += 2
        return caches[side][index]

    for depth in range(1, depth_limit + 1):
        # This cushion is used only for hull exclusions.  The caller sends
        # original patches and its original atol to the actual SSX solver.
        error = (_ROUNDOFF * (max_degree + 3) * depth) * coordinate_scale
        child_atol = float(atol) + error
        if not np.isfinite(child_atol):
            protected.update(owner for _, _, owner in active)
            break
        pending, next_active = [], []
        level_comparisons = 0

        def flush():
            if not pending:
                return
            candidate_pairs = [(a, b) for a, b, _ in pending]
            try:
                kept = set(filter_hulls(nodes[0], nodes[1], candidate_pairs, child_atol))
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                protected.update(owner for _, _, owner in pending)
            else:
                next_active.extend(item for item in pending if item[:2] in kept)
            pending.clear()

        for position, (a, b, owner) in enumerate(active):
            if owner in protected:
                continue
            ca, cb = children(0, a, position), children(1, b, position)
            count = len(ca) * len(cb)
            if level_comparisons + count > _MAX_CHILD_PAIRS:
                protected.update(item[2] for item in active[position:])
                break
            pending.extend((aa, bb, owner) for aa in ca for bb in cb)
            level_comparisons += count
            if len(pending) >= _PAIR_BATCH_SIZE:
                flush()
        flush()
        comparisons += level_comparisons
        completed_depth = depth
        active = [item for item in next_active if item[2] not in protected]
        if not active:
            break
    retained = protected | {owner for _, _, owner in active}
    result = [pair for owner, pair in enumerate(original) if owner in retained]
    if stats is not None:
        stats.update(refinement_rejected=len(original) - len(result),
                     refinement_depth=completed_depth,
                     refinement_child_pairs=comparisons,
                     refinement_cached_children=cached_children,
                     refinement_fallback_pairs=len(protected))
    return result
