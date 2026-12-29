from bisect import bisect_left
from fractions import Fraction
from itertools import product
from math import floor, isfinite

import numpy as np

from mmcore.nurbs._nurbs_eval import evaluate_nurbs_curve, evaluate_nurbs_surface, to_homogeneous_1d
from mmcore.numeric._bezier_common import bernstein_product_1d, eval_curve, eval_surface
from mmcore.numeric.intersection._adapter_status import (
    consume_bezier_status,
    mark_incomplete,
    remaining_allowances,
)
from mmcore.numeric.intersection._parameter_mapping import affine_parameters, map_isolated
from mmcore.numeric.intersection._span_pairs import axis_closed
from mmcore.numeric.intersection._root_box_certificate import (
    exact_residual_value,
    jacobian_is_injective,
    residual_roundoff_bound,
    unique_root_box,
)
from mmcore.numeric.intersection.csx._hybrid import native
from mmcore.numeric.intersection.csx._bez_csx4 import (
    _affine_residual_bounds,
    _csx_residual_source_scale,
    _residual_vec_net,
    bez_csx,
)


def _excludes_endpoint(curve, patch, t, rational, tol, status):
    """Prove a positive gap even when the path's first coefficient is inconclusive."""
    if (status is None or t not in (0., 1.) or max(patch.shape[:2]) > 9
            or min(patch.shape[:2]) < 2):
        return False
    allowance = min(128, status['max_cells'] - status['cells_processed'])
    if allowance < 2:
        return False
    # A constant curve reduces the equation search to the whole UV patch
    # at this knot. An empty interval search suffices. No representative
    # or positive lower bound inferred from rounded samples is used.
    point = curve[0] if t == 0. else curve[-1]
    c = native.homogeneous(np.stack((point, point)), 2, rational)
    s = native.homogeneous(patch, 3, rational)
    try:
        target = native.Target(s, tol, 'none')
    except ArithmeticError:
        return False
    found, info = target.test(c, cad=False, limit=allowance - 1, cap=1)
    status['cells_processed'] += 1 + info['work']
    return found is not None and not len(found)


def _path_in_tolerance(curve, patch, start, end, rational, tol, off_surface=(0,), *, descending=False,
                       bracket_status=None):
    bounds = _affine_residual_bounds(curve, patch, start, end, rational)
    if bounds is None:
        return False
    residual, error, curve_w, surface_w, weight_error = bounds
    if not (np.all(curve_w > 0.0) and np.all(surface_w > 0.0)):
        return False
    weights = bernstein_product_1d(curve_w, surface_w)
    lower_w = weights - weight_error
    limit = np.longdouble(tol) * lower_w
    if not (np.all(np.isfinite(limit)) and np.all(limit > 0.0)):
        return False
    upper = np.hypot.reduce(residual + error, axis=1)
    if not np.all(upper <= limit):
        return False
    for i in off_surface:
        if not np.any(residual[i] > error[i]):
            if i != 0 or not _excludes_endpoint(curve, patch, start[0], rational, tol, bracket_status):
                return False
    if descending:
        start_gap = np.hypot.reduce(np.maximum(0.0, residual[0] - error[0])) / (weights[0] + weight_error)
        return len(upper) > 1 and upper[1] / lower_w[1] < start_gap
    return True


def shared_vertex(hit, curve, patch, rational):
    """Recover an exact fixed-t corner from a rounded boundary solve.

    The curve end and patch corner must agree as source controls. Require
    an injective UV chart containing both parameters before changing them.
    """
    t = hit['t']
    if t not in (0., 1.) or hit.get('certification') == 'tolerance':
        return hit
    u, v = hit['u'], hit['v']
    a, b = round(u), round(v)
    if ((u, v) == (a, b) or a not in (0, 1) or b not in (0, 1)
            or max(abs(a - u), abs(b - v)) > np.sqrt(np.finfo(float).eps)):
        return hit
    end = curve[:1] if t == 0. else curve[-1:]
    if not np.array_equal(end[0], patch[-a, -b]) and (
        not rational or any(exact_residual_value(end, patch, (0., a, b), True))
    ):
        return hit
    # Hold the already fixed curve parameter constant. A local chart
    # suffices even where the entire patch has no injective projection.
    net = _residual_vec_net(end, patch, rational)[0]
    scale = _csx_residual_source_scale(end, patch, rational)
    box = unique_root_box(net, (a, b), (.125, .125), source_scale=scale)
    if box is None or not all(lo <= x <= hi for (lo, hi), x in zip(box, (u, v))):
        return hit
    return dict(hit, u=float(a), v=float(b))


def resolve_endpoint_identity(point, curve, surface, rational):
    if point.get('certification') == 'tolerance':
        return
    record = point['_local_parameter_payload']
    local = record['local_parameters']
    if local[0] not in (0.0, 1.0):
        return
    bounds = record['parameter_bounds']
    target = list(local)
    for axis, key in ((1, 'u'), (2, 'v')):
        lo, hi = bounds[axis]
        if point[key] == lo:
            target[axis] = 0.0
        elif point[key] == hi:
            target[axis] = 1.0
    if tuple(target) == local:
        return
    endpoint = curve[:1] if local[0] == 0.0 else curve[-1:]
    if any(exact_residual_value(endpoint, surface, target, rational)):
        return
    net = _residual_vec_net(endpoint, surface, rational)
    scale = _csx_residual_source_scale(endpoint, surface, rational)
    error = residual_roundoff_bound(net, source_scale=scale)
    if jacobian_is_injective(net, (1, 2), error):
        point['_exact_global_parameters'] = affine_parameters(target, bounds)[1]


def _on_chart(point, box, knots):
    """Transfer local coordinates only across actual continuous shared faces."""
    data = point['_local_parameter_payload']
    local = list(data['local_parameters'])
    for i, (source, target) in enumerate(zip(data['parameter_bounds'], box)):
        if source == target:
            continue
        if local[i] not in (0.0, 1.0):
            return None
        value = source[int(local[i])]
        vector, order = knots[i]
        if value not in target or np.count_nonzero(vector == value) >= order:
            return None
        local[i] = float(target.index(value))
    return tuple(local)


def _same_cut_minimum(a, b, axis, sources, knots, rational, tol, ptol, status):
    first, second = (p['_local_parameter_payload']['parameter_bounds'] for p in (a, b))
    if first == second or any(abs(a[k] - b[k]) > 0.25 * r for k, r in zip('tuv', ptol)):
        return False
    for box in (first, second):
        x, y = _on_chart(a, box, knots), _on_chart(b, box, knots)
        if x is None or y is None:
            continue
        window = []
        for i, (lo, hi) in enumerate(box):
            delta = 0.0 if i == axis else 0.125 * ptol[i] / (hi - lo)
            window.append((max(0.0, min(x[i], y[i]) - delta), min(1.0, max(x[i], y[i]) + delta)))
        if status['max_cells'] - status['cells_processed'] < 6:
            return False
        status['cells_processed'] += 6
        if native.shared_minimum(*sources[box], rational, axis, window, tol):
            return True
    return False


def _joined_cut_path(a, b, sources, knots, rational, tol, status):
    """Prove a single leg of a path between successive knot witnesses."""
    boxes = [p['_local_parameter_payload']['parameter_bounds'] for p in (a, b)]
    # Up to eight incident cells meet at a simultaneous t/u/v cut.
    for box in product(*(dict.fromkeys(pair) for pair in zip(*boxes))):
        if box not in sources:
            continue
        x, y = _on_chart(a, box, knots), _on_chart(b, box, knots)
        if x is None or y is None:
            continue
        if status['cells_processed'] >= status['max_cells']:
            return False
        status['cells_processed'] += 1
        if _path_in_tolerance(*sources[box], x, y, rational, tol, off_surface=()):
            return True
    return False


def _bracketed_cuts(entries, proved, sources, knots, rational, tol, ptol, status):
    """Two crossings can bracket several cuts with no common product box."""
    ordered = sorted(entries, key=lambda p: p['t'])
    roots = [i for i, p in enumerate(ordered) if p.get('certification') != 'tolerance']
    removed = set()

    def crosses_cut(point, a, b):
        key = proved.get(id(point))
        return key is not None and min(a[key], b[key]) < point[key] < max(a[key], b[key])

    # Prefer an actual equation root over a constrained minimum if they
    # agree at parameter resolution and the whole path stays in the band.
    times = [ordered[i]['t'] for i in roots]
    for point in ordered:
        if id(point) not in proved:
            continue
        i = bisect_left(times, point['t'])
        for index in roots[max(0, i - 1) : i + 1]:
            root = ordered[index]
            if all(abs(point[k] - root[k]) <= d for k, d in zip('tuv', ptol)) and _joined_cut_path(
                point, root, sources, knots, rational, tol, status
            ):
                removed.add(id(point))
                break

    for start, end in zip(roots, roots[1:]):
        if end - start < 3:
            continue
        chain = ordered[start : end + 1]
        # Every intermediate node must be a proved positive-distance
        # minimum at a knot crossed by the two actual roots.
        if not all(crosses_cut(p, chain[0], chain[-1]) for p in chain[1:-1]):
            continue
        if all(
            a['t'] < b['t'] and _joined_cut_path(a, b, sources, knots, rational, tol, status)
            for a, b in zip(chain, chain[1:])
        ):
            removed.update(id(p) for p in chain[1:-1])
    return [p for p in entries if id(p) not in removed]


def coalesce_cut_minima(entries, curve, surface, sources, rational, tol, ptol, status):
    """Keep the closest representative of each proved shared minimum.

    Only positive-distance proposals participate. Root records and distinct
    surface lifts never become duplicates through a distance comparison.
    """
    if not all(isfinite(d) and d > 0.0 for d in ptol):
        return entries
    knots = (
        (np.asarray(curve.knot), curve.order),
        (np.asarray(surface.knot_u), surface.order_u),
        (np.asarray(surface.knot_v), surface.order_v),
    )
    groups, proved = {}, {}
    candidates = [p for p in entries if p.get('certification') == 'tolerance' and p.get('d_min', 0.0) > 0.0]
    removed = set()
    for point in sorted(candidates, key=lambda p: p['d_min']):
        local = point['_local_parameter_payload']['local_parameters']
        faces = [
            (i, point[k])
            for i, k in enumerate('tuv')
            if local[i] in (0.0, 1.0) and knots[i][0][knots[i][1] - 1] < point[k] < knots[i][0][-knots[i][1]]
        ]
        keys = []
        for axis, value in faces:
            free = [point[k] / ptol[i] for i, k in enumerate('tuv') if i != axis]
            if not all(map(isfinite, free)):
                continue
            x, y = map(floor, free)
            keys.append((axis, value, x, y))
            for dx, dy in product((-1, 0, 1), repeat=2):
                owner = groups.get((axis, value, x + dx, y + dy))
                if owner is not None and _same_cut_minimum(
                    owner, point, axis, sources, knots, rational, tol, ptol, status
                ):
                    removed.add(id(point))
                    proved[id(owner)] = 'tuv'[axis]
                    break
            if id(point) in removed:
                break
        if id(point) not in removed:
            for key in keys:
                groups.setdefault(key, point)
    remaining = [p for p in entries if id(p) not in removed]
    if proved:
        return _bracketed_cuts(remaining, proved, sources, knots, rational, tol, ptol, status)
    return remaining


def _redundant_cut_contact(contact, left, right, sources, knots, rational, tol, status):
    records = [item['_local_parameter_payload'] for item in (contact, left, right)]
    shared = []
    cut = False
    for axis, key in enumerate(('t', 'u', 'v')):
        intervals = [record['parameter_bounds'][axis] for record in records]
        lo = max(a for a, _ in intervals)
        hi = min(b for _, b in intervals)
        if lo > hi:
            return False
        if any(bounds != intervals[0] for bounds in intervals[1:]):
            vector, order = knots[axis]
            if (
                lo != hi
                or intervals[1] == intervals[2]
                or np.count_nonzero(vector == lo) >= order
                or not min(left[key], right[key]) < lo < max(left[key], right[key])
            ):
                return False
            cut |= contact[key] == lo
        shared.append(min(hi, max(lo, contact[key])))
    if not cut:
        return False

    for index, record in enumerate(records):
        box = record['parameter_bounds']
        local = tuple((x - low) / (high - low) for x, (low, high) in zip(shared, box))
        a, b = local, record['local_parameters']
        if index == 0:
            if a == b:
                continue
            a, b = b, a
        curve, surface = sources[box]
        if not _path_in_tolerance(curve, surface, a, b, rational, tol, bracket_status=status):
            return False
    return True


def _descends_to_root(contact, root, sources, knots, surface, rational, tol):
    if contact['t'] == root['t']:
        return False
    target = root['_local_parameter_payload']
    current = contact['_local_parameter_payload']
    box = target['parameter_bounds']
    at_cut = False
    anchor = []
    for axis, key in enumerate(('t', 'u', 'v')):
        lo, hi = box[axis]
        value = contact[key]
        old = current['parameter_bounds'][axis]
        vector, order = knots[axis]
        low, high = vector[order - 1], vector[-order]
        if value in (low, high) and axis and axis_closed(surface, axis - 1, tol):
            if not lo <= value <= hi:
                value = high if value == low else low
            at_cut = True
        elif value in (lo, hi) and low < value < high:
            if np.count_nonzero(vector == value) >= order:
                return False
            at_cut = True
        elif old != box[axis]:
            return False
        if not lo <= value <= hi:
            return False
        anchor.append((value - lo) / (hi - lo))
    return at_cut and _path_in_tolerance(
        *sources[box], anchor, target['local_parameters'], rational, tol, descending=True
    )


def remove_redundant_cut_contacts(entries, curve, surface, sources, rational, tol, status=None):
    roots = sorted((p for p in entries if p.get('certification') != 'tolerance'), key=lambda p: p['t'])
    if not roots or len(roots) == len(entries):
        return entries
    times = [point['t'] for point in roots]
    knots = (
        (np.asarray(curve.knot), curve.order),
        (np.asarray(surface.knot_u), surface.order_u),
        (np.asarray(surface.knot_v), surface.order_v),
    )
    keep = []
    for point in entries:
        if point.get('certification') == 'tolerance' and point.get('d_min', 0.0) > 0.0:
            i = bisect_left(times, point['t'])
            if (
                0 < i < len(roots)
                and point['t'] < times[i]
                and _redundant_cut_contact(point, roots[i - 1], roots[i], sources, knots, rational, tol, status)
            ):
                continue
            if any(
                _descends_to_root(point, root, sources, knots, surface, rational, tol)
                for root in roots[max(0, i - 1) : i + 1]
            ):
                continue
        keep.append(point)
    return keep


def _continues_across_knots(segments):
    controls = [to_homogeneous_1d(seg.control_points, seg.weights) for seg in segments]
    widths = [b - a for a, b in (seg.interval() for seg in segments)]
    scale = np.max(np.abs(controls), axis=(0, 1))
    order = len(controls[0])
    error = np.finfo(float).eps * (order * order + 2 * order) * scale
    for a, b, wa, wb in zip(controls, controls[1:], widths, widths[1:]):
        if not (wa > 0.0 and wb > 0.0 and np.array_equal(a[-1], b[0])):
            return False
        if wa < wb:
            a, b, wa, wb = b[::-1], a[::-1], wb, wa
        ratio = wb / wa
        margin = error
        for expected in b[1:]:
            a = (1.0 + ratio) * a[1:] - ratio * a[:-1]
            margin = (1.0 + 2.0 * ratio) * margin + error
            if not np.all(np.isfinite(margin) & (np.abs(a[-1] - expected) <= margin)):
                return False
    return True


def _recheck_controls(curve, box, rational):
    knots = np.asarray(curve.knot)
    order = curve.order
    first = int(np.searchsorted(knots, box[0], side='right')) - order
    local_knots = [Fraction(float(t)) for t in knots[first : first + 2 * order]]
    points = curve.control_points[first : first + order]
    controls = [[Fraction(float(x)) for x in p] for p in points]
    if rational:
        for i, weight in enumerate(curve.weights[first : first + order]):
            w = Fraction(float(weight))
            controls[i] = [x * w for x in controls[i]] + [w]
    lo, hi = local_knots[order - 1 : order + 1]
    result = []
    for column in range(order):
        work = controls
        for level in range(1, order):
            x = hi if column >= order - level else lo
            rows = []
            for j in range(order - level):
                a, b = local_knots[level + j], local_knots[order + j]
                alpha = (x - a) / (b - a)
                rows.append([(1 - alpha) * p + alpha * q for p, q in zip(work[j], work[j + 1])])
            work = rows
        result.append(work[0])
    return np.asarray(result, dtype=float)


def _interior_minimum(paths, sources, rational, tol, status, return_status):
    from scipy.optimize import minimize_scalar

    best = None
    outer = []
    error = 0.0
    for box, begin, end in paths:
        c, s = sources[box]
        x, y = np.array(begin), np.array(end)

        def evaluate(t):
            t, u, v = (1.0 - t) * x + t * y
            point = eval_curve(c, t, rational)
            distance = float(np.linalg.norm(point - eval_surface(s, u, v, rational)))
            return distance, dict(t=t, u=u, v=v, point=point, certification='tolerance', d_min=distance)

        count = np.finfo(float).nmant
        if status['max_cells'] - status['cells_processed'] < count + 3:
            status['boundary_topology_complete'] = False
            mark_incomplete(status, 'nurbs_csx', return_status, 'no remaining allowance for a knot contact')
            return None
        fit = minimize_scalar(
            lambda t: evaluate(t)[0],
            bounds=(0.0, 1.0),
            method='bounded',
            options={'maxiter': count, 'xatol': np.finfo(float).eps},
        )
        status['cells_processed'] += fit.nfev + 3
        if not fit.success:
            return None
        start, finish, interior = evaluate(0.0), evaluate(1.0), evaluate(fit.x)
        outer.extend((start[0], finish[0]))
        scale = max(np.max(np.abs(start[1]['point'])), np.max(np.abs(finish[1]['point'])))
        error = max(error, 8.0 * (len(c) + sum(s.shape[:2])) * np.finfo(float).eps * scale)
        for gap, hit in (start, interior, finish):
            if best is None or gap < best[0]:
                best = (gap, hit, box)
    gap, hit, box = best
    if not (gap <= tol and gap + error < min(outer[0], outer[-1])):
        return None
    c, s = sources[box]
    mapped = map_isolated(
        hit,
        ('t', 'u', 'v'),
        box,
        ((c, (0,)), (s, (1, 2))),
        rational,
        tol,
        status,
        'nurbs_csx internal contact',
        return_status,
    )
    return [mapped] if mapped is not None else None


def _resolve_internal_span(
    overlap, curve, segments, indices, points, sources, rational, tol, status, return_status, max_depth
):
    parts = [overlap['local_overlap_certificate'], *overlap.get('joined_local_certificates', ())]
    boxes = [p['parameter_bounds'] for p in parts]
    first, last = indices[boxes[0][0]], indices[boxes[-1][0]]
    if first == 0 or last + 1 >= len(segments) or last - first + 1 != len(parts):
        return None
    patch = boxes[0][1:]
    paths = []
    for i, (part, box) in enumerate(zip(parts, boxes), first):
        hit = part['local_result']
        if (
            indices[box[0]] != i
            or box[1:] != patch
            or hit.get('certification') != 'tolerance'
            or tuple(hit['t_range']) != (0.0, 1.0)
        ):
            return None
        begin, end = tuple(zip(hit['t_range'], hit['u_range'], hit['v_range']))
        if not all(0.0 < x < 1.0 for x in (*begin[1:], *end[1:])):
            return None
        paths.append((box, begin, end))
    if not _continues_across_knots(segments[first - 1 : last + 2]):
        return None
    for i, (box, begin, end) in enumerate(paths):
        anchors = tuple(j for j, k in ((0, 0), (-1, len(paths) - 1)) if i == k)
        if not _path_in_tolerance(*sources[box], begin, end, rational, tol, off_surface=anchors):
            return None

    recovered = []
    for box in boxes:
        allowance, cap = remaining_allowances(status)
        extraction_cost = curve.order**3
        if allowance <= extraction_cost or cap <= 0:
            status['boundary_topology_complete'] = False
            mark_incomplete(status, 'nurbs_csx', return_status, 'no remaining allowance for an internal span')
            return None
        status['cells_processed'] += extraction_cost
        allowance -= extraction_cost
        c, s = _recheck_controls(curve, box[0], rational), sources[box][1]
        result = bez_csx(
            c,
            s,
            atol=tol,
            rational=rational,
            tolerance_tier=False,
            max_depth=max_depth,
            max_cells=allowance,
            max_results=cap,
        )
        result, partial = consume_bezier_status(
            result,
            status,
            return_status=return_status,
            cell_allowance=allowance,
            result_allowance=cap,
            list_keys=('isolated', 'overlaps', 'parameter_fibers'),
            incomplete_message='Incomplete NURBS knot contact search. Pass return_status=True for partial results.',
        )
        if partial or result['overlaps'] or result.get('parameter_fibers'):
            return None
        for hit in result['isolated']:
            mapped = map_isolated(
                hit,
                ('t', 'u', 'v'),
                box,
                ((c, (0,)), (s, (1, 2))),
                rational,
                tol,
                status,
                'nurbs_csx internal span',
                return_status,
            )
            if mapped is None:
                return None
            recovered.append(mapped)
    if recovered:
        return recovered
    for index, edge in ((first - 1, paths[0][1]), (last + 1, paths[-1][2])):
        box = (segments[index].interval(), *patch)
        start = (1.0 - edge[0], *edge[1:])
        if not any(_path_in_tolerance(*sources[box], start, p, rational, tol) for p in points.get(box, ())):
            return _interior_minimum(paths, sources, rational, tol, status, return_status)
    return []


def resolve_internal_spans(
    isolated, overlaps, curve, surface, segments, sources, rational, tol, status, return_status, max_depth
):
    indices = {seg.interval(): i for i, seg in enumerate(segments)}
    roots = {}
    for point in isolated:
        if point.get('certification') != 'tolerance':
            payload = point['_local_parameter_payload']
            roots.setdefault(payload['parameter_bounds'], []).append(payload['local_parameters'])

    def on_sources(hit):
        a = evaluate_nurbs_curve(curve, hit['t'], d_order=0)['C']
        b = evaluate_nurbs_surface(surface, hit['u'], hit['v'], d_order=0)['S']
        return all(np.linalg.norm(d) <= tol for d in (a - b, hit['point'] - a, hit['point'] - b))

    retained = []
    for overlap in overlaps:
        if not status['complete']:
            retained.append(overlap)
            continue
        recovered = _resolve_internal_span(
            overlap, curve, segments, indices, roots, sources, rational, tol, status, return_status, max_depth
        )
        if recovered is None or not all(map(on_sources, recovered)):
            retained.append(overlap)
        else:
            isolated.extend(recovered)
    return isolated, retained
