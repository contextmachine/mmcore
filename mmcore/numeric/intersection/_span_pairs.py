import numpy as np

from mmcore.numeric.bvh.lbvh import AABB, build_bvh, bvh_intersect


def candidate_pairs(first, second, atol):
    def boxes(patches):
        controls = np.stack([p.control_points.reshape(-1, p.control_points.shape[-1])
                             for p in patches])
        return controls.min(axis=1) - atol, controls.max(axis=1) + atol

    def tree(patches):
        return build_bvh([AABB(low, high) for low, high in zip(*boxes(patches))])

    if not first or not second:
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
