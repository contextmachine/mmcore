import numpy as np

from mmcore.numeric.bvh.lbvh import AABB, build_bvh, bvh_intersect


def candidate_pairs(first, second, atol):
    def boxes(patches):
        if isinstance(patches, np.ndarray):
            controls = patches.reshape(len(patches), -1, patches.shape[-1])
        else:
            controls = np.stack([p.control_points.reshape(-1, p.control_points.shape[-1])
                                 for p in patches])
        return controls.min(axis=1) - atol, controls.max(axis=1) + atol

    def tree(patches):
        return build_bvh([AABB(low, high) for low, high in zip(*boxes(patches))])

    if not len(first) or not len(second):
        return []
    if len(first)*len(second) > 2**20:
        pairs = bvh_intersect(tree(first), tree(second), exact=False)
        return sorted((int(a.object), int(b.object)) for a, b in pairs)
    a, b = boxes(first)
    c, d = boxes(second)
    mask = np.ones((len(a), len(c)), dtype=bool)
    for axis in range(a.shape[1]):
        mask &= ~(a[:, None, axis] > d[:, axis])
        mask &= ~(b[:, None, axis] < c[:, axis])
    i, j = np.nonzero(mask)
    return list(zip(i.tolist(), j.tolist()))


def axis_closed(surf, axis: int, atol=np.inf) -> bool:
    """Recognize a structural C0 seam from clamped boundary controls.

    Equal end control rows are actual boundary curves only for a clamped
    knot axis. A narrow open patch must not acquire a periodic parameter
    domain from a fixed world-space closeness threshold.
    """
    order = surf.order_u if axis == 0 else surf.order_v
    knots = np.asarray(surf.knot_u if axis == 0 else surf.knot_v)
    low, high = surf.interval()[axis]
    if not (np.all(knots[:order] == low) and np.all(knots[-order:] == high)):
        return False
    cp = np.moveaxis(np.asarray(surf.control_points), axis, 0)
    weights = np.moveaxis(np.asarray(surf.weights), axis, 0)
    if not np.array_equal(weights[0], weights[-1]):
        return False
    difference = np.abs(cp[0] - cp[-1])
    if not difference.any():
        return True
    motion = np.ptp(cp, axis=0)
    return bool(np.all(difference <= 8. * np.finfo(float).eps * motion)
                and np.max(np.linalg.norm(difference, axis=1)) <= atol)
