from __future__ import annotations

import numpy as np

from mmcore.numeric._bezier_common import eval_surface
from mmcore.numeric._work_budget import REASON_TRACE_UNVERIFIED
from mmcore.numeric.intersection.ssx._ssx5_singular import _product_weights
from mmcore.numeric.intersection.ssx._ssx_kernels import chord_bounds, regular_correct


def _midpoint(first, second, q0, q1, strict):
    from mmcore.numeric.intersection.ssx._bez_ssx5 import _ssx_correct_fixed

    mid = 0.5 * (q0 + q1)
    delta = q1 - q0
    size = float(delta @ delta)
    if not size > 0.0 or np.array_equal(mid, q0) or np.array_equal(mid, q1):
        return None
    corrected = regular_correct(first, second, *mid, 16, strict)
    if corrected is None:
        axis = int(np.argmax(abs(delta)))
        q, _, _ = _ssx_correct_fixed(first, second, mid, axis, mid[axis], rational=True)
    else:
        q = np.array(corrected[:4])
    if not (np.all((0.0 <= q) & (q <= 1.0)) and 0.0 < (q - q0) @ delta < size):
        return None
    a = eval_surface(first, *q[:2], rational=True)
    b = eval_surface(second, *q[2:], rational=True)
    if not np.linalg.norm(a - b) <= strict:
        return None
    return q, 0.5 * (a + b)


def _refine(first, second, parameters, xyz, atol, step, budget):
    from mmcore.numeric.intersection.ssx._bez_ssx5 import _strict_ssx_root_tol

    q = np.asarray(parameters, dtype=float)
    x = np.ascontiguousarray(xyz, dtype=float)
    if len(q) < 2:
        return q, x, None
    aa = _product_weights(*first.shape[:2])
    bb = _product_weights(*second.shape[:2])
    index = None
    strict = None
    units = (first.size + second.size + 127) // 128
    for _ in range(np.finfo(float).nmant):
        if not budget.charge_postprocess(units * (len(q) - 1)):
            return q, x, index
        error = chord_bounds(first, aa, q[:, :2], x) + chord_bounds(second, bb, q[:, 2:], x)
        need = ~(error <= atol)
        if step is not None:
            need |= np.linalg.norm(np.diff(x, axis=0), axis=1) > step
        split = np.flatnonzero(need)
        if not len(split):
            return q, x, index
        if not budget.charge_postprocess(2 * len(split)):
            return q, x, index
        if strict is None:
            strict = min(0.25 * atol, _strict_ssx_root_tol(first, second))
        interior = []
        for j in split:
            point = _midpoint(first, second, q[j], q[j + 1], strict)
            if point is None:
                budget.mark_incomplete(REASON_TRACE_UNVERIFIED)
                return q, x, index
            interior.append(point)
        positions = np.arange(len(q))
        positions[1:] += np.cumsum(need)
        inserted = positions[split] + 1
        new_q = np.empty((len(q) + len(split), 4))
        new_x = np.empty((len(x) + len(split), 3))
        new_q[positions], new_x[positions] = q, x
        new_q[inserted], new_x[inserted] = zip(*interior)
        q, x = new_q, new_x
        index = positions if index is None else positions[index]
    budget.mark_incomplete(REASON_TRACE_UNVERIFIED)
    return q, x, index


def refine_chords(first, second, branches, singularities, atol, step, budget):
    remap = {}
    for i, branch in enumerate(branches):
        if branch.kind != "transversal" or budget.exhausted:
            continue
        q, x, indices = _refine(first, second, *branch.curve, atol, step, budget)
        if indices is not None:
            branch.curve = q, x
            remap[i] = indices
    if remap:
        for record in singularities:
            record.branch_links = [
                (i, int(remap[i][j]) if i in remap else j) for i, j in record.branch_links
            ]
