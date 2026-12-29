from __future__ import annotations

from bisect import bisect_left
from collections import deque

import numpy as np

from mmcore.nurbs._core import NURBSCurve, NURBSSurface
from mmcore.nurbs._nurbs_eval import (
    NURBSCurveTuple, NURBSSurfaceTuple,
    to_homogeneous_1d, to_homogeneous_2d,
    _nurbs_to_tuple, evaluate_nurbs_surface,
)
from mmcore.nurbs._nurbs_knots import _surface_blocks, decompose_curve, decompose_surface
from mmcore.nurbs._nurbs_param_tol import (
    _nurbs_curve_param_tol_conservative, nurbs_surface_param_tolerance,
)
from mmcore.numeric.intersection._span_pairs import axis_closed, candidate_pairs as _candidate_pairs

from mmcore.numeric.intersection.csx._bez_csx4 import bez_csx as bez_csx_v4
from mmcore.numeric.intersection.csx import _knot_contacts
from mmcore.numeric.intersection.csx._hybrid import CSXContext, exact, native
from mmcore.numeric.intersection._sq_dist_classify import BoundaryZero
from mmcore.numeric.intersection._parameter_mapping import (
    map_isolated, map_overlap, reject_parameter_aliases, strip_mapping_metadata,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_rational_curve(curve: NURBSCurveTuple) -> bool:
    return not np.all(curve.weights == 1.0)


def _is_rational_surface(surface: NURBSSurfaceTuple) -> bool:
    return not np.all(surface.weights == 1.0)


class _PatchGrid:
    """Keep the extracted arrays together until a caller needs a patch object."""

    def __init__(self, surface):
        self.surface = surface
        self.ku, self.kv, grid, weights = _surface_blocks(surface)
        self.controls = grid.reshape(-1, *grid.shape[2:])
        self.weights = weights.reshape(-1, *weights.shape[2:])
        self._objects = {}

    def __getitem__(self, index):
        if index not in self._objects:
            i, j = divmod(index, len(self.kv))
            self._objects[index] = self.surface._replace(
                knot_u=self.ku[i], knot_v=self.kv[j],
                control_points=np.ascontiguousarray(self.controls[index]),
                weights=np.ascontiguousarray(self.weights[index]))
        return self._objects[index]

    def interval(self, index):
        i, j = divmod(index, len(self.kv))
        u, v = self.ku[i], self.kv[j]
        return (float(u[0]), float(u[-1])), (float(v[0]), float(v[-1]))


def _map_local_to_global_csx(t_loc, u_loc, v_loc, t0, t1, u0, u1, v0, v1):
    """Map local Bezier [0,1] params to global NURBS params."""
    t_glob = t0 + (t1 - t0) * t_loc
    u_glob = u0 + (u1 - u0) * u_loc
    v_glob = v0 + (v1 - v0) * v_loc
    return t_glob, u_glob, v_glob


_BEZIER_LIMIT_KWARGS = ('max_depth', 'tolerance_tier')
_DEFAULT_MAX_CELLS = 100_000
_DEFAULT_MAX_RESULTS = 4_096


def _bezier_limit_kwargs(kwargs):
    """Forward only the bounded-solver controls understood by bez_csx v4."""
    return {name: kwargs[name] for name in _BEZIER_LIMIT_KWARGS
            if name in kwargs}


# Shared aggregate-status ledger (ledger L52): the implementation lives in
# `_adapter_status`; these wrappers keep the adapter's historical private
# names, its extra `parameter_fibers` ledger field, and its message texts.
from mmcore.numeric.intersection._adapter_status import (
    consume_bezier_status as _shared_consume_bezier_status,
    mark_incomplete as _mark_incomplete,
    new_status as _shared_new_status,
    reject_unknown_kwargs as _reject_unknown_kwargs,
    remaining_allowances as _remaining_allowances,
)


def _new_status(max_cells, max_results):
    return _shared_new_status(
        max_cells, max_results, extra_list_fields=('parameter_fibers',))


def _map_parameter_fiber(fiber, seg_interval, patch_interval):
    """Map a Bezier CSX parameter fiber into global NURBS parameters."""
    mapped = dict(fiber)
    t0, t1 = seg_interval
    (u0, u1), (v0, v1) = patch_interval

    if 't_range' in mapped:
        lo, hi = mapped['t_range']
        mapped['t_range'] = (t0 + (t1 - t0) * lo,
                             t0 + (t1 - t0) * hi)
    if 'u_range' in mapped:
        lo, hi = mapped['u_range']
        mapped['u_range'] = (u0 + (u1 - u0) * lo,
                             u0 + (u1 - u0) * hi)
    if 'v_range' in mapped:
        lo, hi = mapped['v_range']
        mapped['v_range'] = (v0 + (v1 - v0) * lo,
                             v0 + (v1 - v0) * hi)
    if 't' in mapped:
        mapped['t'] = t0 + (t1 - t0) * mapped['t']
    if 'u' in mapped:
        mapped['u'] = u0 + (u1 - u0) * mapped['u']
    if 'v' in mapped:
        mapped['v'] = v0 + (v1 - v0) * mapped['v']
    return mapped


def _consume_bezier_status(
    result, status, seg_interval, patch_interval, return_status,
    cell_allowance, result_allowance,
):
    """Aggregate one span result; CSX additionally maps parameter fibers
    into global NURBS parameters and refuses the legacy two-value return
    when a positive-dimensional fiber is present."""
    result, incomplete = _shared_consume_bezier_status(
        result, status,
        incomplete_message=(
            f"nurbs_csx spans {seg_interval} x {patch_interval}: "
            "incomplete Bezier CSX result (budget exhausted or boundary "
            "topology incomplete); pass return_status=True to receive "
            "explicit partial status"),
        return_status=return_status,
        cell_allowance=cell_allowance,
        result_allowance=result_allowance,
        list_keys=('isolated', 'overlaps', 'parameter_fibers'),
    )

    fibers = result['parameter_fibers']
    if fibers:
        status['parameter_fibers'].extend(
            _map_parameter_fiber(fiber, seg_interval, patch_interval)
            for fiber in fibers
        )
        if not return_status:
            raise RuntimeError(
                f"nurbs_csx spans {seg_interval} x {patch_interval}: "
                "positive-dimensional parameter fiber cannot be represented "
                "by the legacy two-value return; pass return_status=True"
            )
    return result, incomplete


# ---------------------------------------------------------------------------
# Overlap merging
# ---------------------------------------------------------------------------

_OVERLAP_KEYS = ('t_range', 'u_range', 'v_range')


def _overlap_ends(overlap):
    return (tuple(float(overlap[k][0]) for k in _OVERLAP_KEYS),
            tuple(float(overlap[k][1]) for k in _OVERLAP_KEYS))


def _interior_knots(knots, order):
    knots = np.asarray(knots, dtype=np.float64)
    # Knot vectors are ordered. Repeats do not affect a lower-bound search.
    return knots[order:len(knots) - order]


class _OverlapIdentity:
    def __init__(self, curve, surface, tol):
        self.surface = surface
        self.tol = float(tol)
        ptol_u, ptol_v = nurbs_surface_param_tolerance(surface, tol)
        ptol_t = _nurbs_curve_param_tol_conservative(
            curve.control_points, curve.weights, curve.knot, curve.order - 1, tol)
        self.ptol = (float(ptol_t), float(ptol_u), float(ptol_v))
        self.knots = (_interior_knots(curve.knot, curve.order),
                      _interior_knots(surface.knot_u, surface.order_u),
                      _interior_knots(surface.knot_v, surface.order_v))
        self.bounds = surface.interval()

    def same(self, a, b):
        return all(abs(x - y) <= p for x, y, p in zip(a, b, self.ptol))

    def on_decomposition_boundary(self, point):
        for x, knots, p in zip(point, self.knots, self.ptol):
            pos = bisect_left(knots, x)
            if ((pos and x - knots[pos-1] <= p)
                    or (pos < len(knots) and knots[pos] - x <= p)):
                return True
        return False

    def twin(self, a, b):
        if abs(a[0] - b[0]) > self.ptol[0] or self.same(a, b):
            return False
        for free in (1, 2):
            fixed = 3 - free
            if abs(a[fixed] - b[fixed]) > self.ptol[fixed]:
                continue
            if not (self._seam(free, a[free], b[free]) or self._pole(fixed, a[fixed])):
                continue
            gap = self._point(a) - self._point(b)
            if float(np.linalg.norm(gap)) <= self.tol:
                return True
        return False

    def _point(self, parameters):
        return np.asarray(evaluate_nurbs_surface(
            self.surface, parameters[1], parameters[2], d_order=0)['S'],
            dtype=np.float64)

    def _seam(self, axis, x, y):
        low, high = self.bounds[axis - 1]
        p = self.ptol[axis]
        return ((abs(x - low) <= p and abs(y - high) <= p)
                or (abs(x - high) <= p and abs(y - low) <= p))

    def _pole(self, axis, x):
        cp = np.asarray(self.surface.control_points, dtype=np.float64)
        for index, value in zip((0, -1), self.bounds[axis - 1]):
            if abs(x - value) > self.ptol[axis]:
                continue
            line = cp[:, index] if axis == 2 else cp[index, :]
            if np.all(np.linalg.norm(line - line[0], axis=-1) <= self.tol):
                return True
        return False


def _merge_overlaps_by_t(overlaps, ptol_t, identity=None):
    if identity is None:
        def same(a, b):
            return a == b
        joinable = same
    else:
        same = identity.same

        def joinable(a, b):
            return identity.same(a, b) and identity.on_decomposition_boundary(a)
    chains, active, seen = [], [], deque()
    for overlap in sorted(overlaps or (), key=lambda o: o['t_range'][0]):
        current = dict(overlap)
        start, end = _overlap_ends(current)
        while seen and start[0] - seen[0][0][0] > ptol_t:
            seen.popleft()
        current_exact = current.get('_exact_global_ranges')
        if any(same(start, a) and same(end, b)
               and (identity is not None or exact == current_exact)
               for a, b, exact in seen):
            continue
        seen.append((start, end, current_exact))
        active = [c for c in active if start[0] - c['t_range'][1] <= ptol_t]
        for chain in active:
            if not joinable(_overlap_ends(chain)[1], start):
                continue
            prior_exact = chain.get('_exact_global_ranges')
            if (identity is None and prior_exact is not None
                    and current_exact is not None
                    and not all(a[1] == b[0] for a, b in zip(prior_exact, current_exact))):
                continue
            for key in _OVERLAP_KEYS:
                chain[key] = (chain[key][0], current[key][1])
            if prior_exact is not None and current_exact is not None:
                chain['_exact_global_ranges'] = tuple(
                    (a[0], b[1]) for a, b in zip(prior_exact, current_exact))
            if 'local_overlap_certificate' in current:
                chain.setdefault('joined_local_certificates', []).append(
                    current['local_overlap_certificate'])
            break
        else:
            chains.append(current)
            active.append(current)
    return chains


def _nearby_parameters(sorted_t, t, radius):
    pos = bisect_left(sorted_t, t)
    for i in range(pos - 1, -1, -1):
        if t - sorted_t[i] > radius:
            break
        yield i
    for i in range(pos, len(sorted_t)):
        if sorted_t[i] - t > radius:
            break
        yield i


def _unify_twin_parameters(overlaps, identity):
    entries = [(overlap, side, point) for overlap in overlaps
               for side, point in enumerate(_overlap_ends(overlap))]
    order = sorted(range(len(entries)), key=lambda i: entries[i][2][0])
    times = [entries[i][2][0] for i in order]
    groups, owners = [], []
    for i, entry in enumerate(entries):
        point = entry[2]
        group_id = len(groups)
        for pos in _nearby_parameters(times, point[0], identity.ptol[0]):
            j = order[pos]
            if j < i and owners[j] < group_id and identity.twin(point, entries[j][2]):
                group_id = owners[j]
        if group_id == len(groups):
            groups.append([])
        groups[group_id].append(entry)
        owners.append(group_id)
    for group in groups:
        if len(group) < 2:
            continue
        t = float(np.mean([point[0] for _o, _i, point in group]))
        for overlap, index, _point in group:
            t_range = list(overlap['t_range'])
            t_range[index] = t
            overlap['t_range'] = tuple(t_range)


# ---------------------------------------------------------------------------
# Parametric deduplication
# ---------------------------------------------------------------------------

def _exactly_closed(surface, axis):
    cp = np.moveaxis(surface.control_points, axis, 0)
    return np.array_equal(cp[0], cp[-1]) and axis_closed(surface, axis, 0.)


def _seam_key(u, v, surface, closed):
    """Canonical lookup key at exact clamped seams, including a double seam."""
    uv = [u, v]
    for axis, (low, high) in enumerate(surface.interval()):
        if uv[axis] != high or low == high:
            continue
        if axis not in closed:
            closed[axis] = _exactly_closed(surface, axis)
        if closed[axis]:
            uv[axis] = low
    return tuple(uv)


def _is_seam_duplicate(u1, u2, v1, v2, surface, ptol_u, ptol_v):
    closed = {}
    return ((u1, v1) != (u2, v2)
            and _seam_key(u1, v1, surface, closed) == _seam_key(u2, v2, surface, closed))


def _dedup_csx_isolated(entries, curve, surface, tol):
    """Retain distinct parameter roots, including within modeling tolerance.

    Without a common isolating certificate, only identical paired parameters
    or exact clamped seam endpoints authorize destructive deduplication.
    """
    if len(entries) <= 1:
        return entries

    # Other sheets can be interleaved at exactly the same t.
    ordered = sorted(entries, key=lambda e: e['t'])
    if all(a['t'] != b['t'] for a, b in zip(ordered, ordered[1:])):
        return ordered
    closed, seen, deduped = {}, set(), []
    for entry in ordered:
        key = (entry['t'], *_seam_key(entry['u'], entry['v'], surface, closed))
        if key not in seen:
            seen.add(key)
            deduped.append(entry)
    return deduped


def _valid_coverage(identity, segments, tiles, corners):
    """Require one continuous lift per span before merging across knots."""
    closed = {}

    def connected(a, b):
        if a[0] != b[0]:
            return False
        # A path may cross both periodic seams at the same vertex. Require
        # structural closure in *each* wrapped direction. Keep the two UV
        # representatives in separate records when merging below.
        for axis in (1, 2):
            if abs(a[axis] - b[axis]) <= identity.ptol[axis]:
                continue
            lo, hi = identity.bounds[axis - 1]
            if {a[axis], b[axis]} != {lo, hi}:
                return False
            if axis not in closed:
                closed[axis] = _exactly_closed(identity.surface, axis - 1)
            if not closed[axis]:
                return False
        return True

    tiles.sort(key=lambda tile: tile['t_range'][0])
    ends = {}
    prior = None
    index, cursor = 0, 0.
    for tile in tiles:
        # Compare *local* t as well. A small hole or a second covering can
        # disappear when two different parameters round to the same knot.
        cert = tile['local_overlap_certificate']
        left, right = cert['local_result']['t_range']
        if (index >= len(segments) or left != cursor or not left < right <= 1.
                or cert['parameter_bounds'][0] != segments[index].interval()):
            return False
        if right == 1.:
            index, cursor = index + 1, 0.
        else:
            cursor = right

        start, end = _overlap_ends(tile)
        if prior is not None and not connected(prior, start):
            return False
        prior = end
        if corners:
            for point in (start, end):
                ends.setdefault(point[0], []).append(point)
    if index != len(segments):
        return False
    for point in corners:
        if not any(connected(point, end) for end in ends.get(point[0], ())):
            return False
    return True


def _edge_record(local, curve_points, surface_points):
    """Retain the exact endpoint records only for a proved line identity."""
    fixed, side = local['patch_edge']
    index = -1 if side else 0
    edge = surface_points[index] if fixed == 1 else surface_points[:, index]
    if not exact.collinear_segments(curve_points, edge):
        return
    local['certification'] = 'exact'
    for point in local['boundary_contacts']:
        point.pop('certification')
        point.pop('d_min')
        t, u, v = point['t'], point['u'], point['v']
        if t in (0., 1.):
            root = BoundaryZero(0, int(t), u, v)
        else:
            # The line continues beyond a vertex of the straight edge.
            root = BoundaryZero(3 - fixed, int(v if fixed == 1 else u), t, float(side))
        local['boundary_zeros'].append((root.axis, root.side))
        local['overlap_endpoints'].append(root)


def _edge_chain(segments, patches, candidates, tol, status, sources, rational, identity):
    """Resolve straight edge runs and incident endpoints, including clipped runs.

    An endpoint is retired only if the neighboring span actually reports
    a matching arc on that same patch. Anything else, including a separate
    isolated crossing, leaves the entire query to the normal solver.
    """
    targets, controls, owners = {}, {}, {}
    tiles, requests = [], []
    previous = -1
    # The native enclosure accounts for one binary64 rounding in w*x.
    # Form that product at the same precision for float32 input as well.
    for i, j in candidates:
        if i != previous:
            seg = segments[i]
            c = to_homogeneous_1d(np.asarray(seg.control_points, dtype=float), np.asarray(seg.weights, dtype=float))
            t_bounds = seg.interval()
            previous = i
        if j not in targets:
            patch = patches[j]
            homogeneous = to_homogeneous_2d(np.asarray(patch.control_points, dtype=float),
                                             np.asarray(patch.weights, dtype=float))
            targets[j] = homogeneous, patch.interval()
        s, uv_bounds = targets[j]
        bounds = (t_bounds, *uv_bounds)
        work, item = native.edge_piece(c, s, bounds, tol, identity.ptol)
        status['cells_processed'] += work
        if item is None:
            return None
        if not item:
            continue
        if isinstance(item, tuple):
            requests.append((j, item))
            continue
        local = item['local_overlap_certificate']['local_result']
        status['cells_processed'] += 1
        _edge_record(local, seg.control_points, patches[j].control_points)
        for index, t in enumerate(local['t_range']):
            if t in (0., 1.):
                owners[j, t_bounds[int(t)]] = (local['u_range'][index], local['v_range'][index])
        tiles.append(item)
        controls[bounds] = ((c, s) if rational else (seg.control_points, patches[j].control_points))

    for j, (t, u0, u1, v0, v1) in requests:
        uv = owners.get((j, t))
        if uv is None or not (u0 <= uv[0] <= u1 and v0 <= uv[1] <= v1):
            return None
    if not tiles:
        return None
    sources.update(controls)
    status['results_processed'] = len(tiles) + len(requests)
    return tiles


def _connected_tiles(tiles, attachments, identity, curve_bounds, pending_spans):
    """Validate a clipped overlap chain before consuming any endpoint contacts."""
    tiles.sort(key=lambda q: q['t_range'][0])
    ends = {}
    prior = first = None
    was_short = False
    for tile in tiles:
        start, end = _overlap_ends(tile)
        cert = tile['local_overlap_certificate']
        local = cert['local_result']
        short = local.pop('_connector', False)
        bounds = cert['parameter_bounds'][0]
        left, right = local['t_range']
        if prior is not None:
            p, q, box, sub = prior
            if (
                start[0] == p[0]
                and end[0] == q[0]
                and box == bounds
                and sub == (left, right)
                and identity.same(p, start)
                and identity.same(q, end)
            ):
                # The same knot edge is seen from both incident patches.
                continue
            if box == bounds and bounds in pending_spans and 0.0 < sub[1] < left < 1.0:
                # The intervening patch still goes through the bounded
                # search. Its neighbors must be independently substantial.
                if short or was_short or start[0] - q[0] <= identity.ptol[0]:
                    return False
            else:
                if (
                    q[0] != start[0]
                    or not identity.same(q, start)
                    or not identity.on_decomposition_boundary(start)
                ):
                    return False
                # Compare before knot rounding as well.
                if box == bounds:
                    if sub[1] != left:
                        return False
                elif box[1] != bounds[0] or sub[1] != 1.0 or left != 0.0:
                    return False
        else:
            first = start
        if short and (prior is None or was_short):
            return False
        was_short = short
        prior = start, end, bounds, (left, right)
        ends[start[0]] = start
        ends[end[0]] = end
    if not first or was_short:
        return False
    # A run created entirely by knot insertion can be a single touch.
    # Require at least one pin on an original operand boundary.
    if not any(
        t in curve_bounds or u in identity.bounds[0] or v in identity.bounds[1]
        for t, u, v in (first, prior[1])
    ):
        return False
    for p in attachments:
        owner = ends.get(p[0])
        if owner is None or any(abs(x - y) > 0.5 * r for x, y, r in zip(p, owner, identity.ptol)):
            return False
    return True


def _span_partition(
    curve, surface, segments, patches, candidates, tol, status, sources, rational, identity, isolated
):
    """Try a complete partition of mixed regular crossings and clipped overlaps."""
    if not hasattr(native, 'span_piece') or len(candidates) >= status['max_results']:
        return None
    if identity is None:
        identity = _OverlapIdentity(curve, surface, tol)
    charts, controls = {}, {}
    tiles, attached, roots, pending = [], [], [], []
    previous = -1
    for i, j in candidates:
        if i != previous:
            seg = segments[i]
            t_bounds = seg.interval()
            c = (
                to_homogeneous_1d(np.asarray(seg.control_points, float), np.asarray(seg.weights, float))
                if rational
                else native.homogeneous(seg.control_points, 2, False)
            )
            previous = i
        if j not in charts:
            cp = patches.controls[j]
            s = (
                to_homogeneous_2d(np.asarray(cp, float), np.asarray(patches.weights[j], float))
                if rational
                else native.homogeneous(cp, 3, False)
            )
            charts[j] = s, patches.interval(j)
        s, uv = charts[j]
        bounds = (t_bounds, *uv)
        work, item = native.span_piece(c, s, bounds, tol, identity.ptol)
        status['cells_processed'] += work
        if item is None:
            if not tiles or roots:
                return None
            pending.append((i, j))
            continue
        if not item:
            continue
        if isinstance(item, tuple):
            attached.append(item)
            continue
        controls[bounds] = (c, s) if rational else (seg.control_points, patches.controls[j])
        if 'point' in item:
            roots.append(item)
        else:
            tiles.append(item)
    if pending and roots:
        # A further root might alias a represented parameter. In that
        # case keep the general solver's exact mapping provenance.
        return None
    if tiles or attached:
        unresolved = {segments[i].interval() for i, _ in pending}
        if not _connected_tiles(tiles, attached, identity, curve.interval(), unresolved):
            return None
        if any(
            tiles[0]['t_range'][0] - identity.ptol[0] <= p['t'] <= tiles[-1]['t_range'][1] + identity.ptol[0]
            for p in roots
        ):
            return None
    if len({(p['t'], p['u'], p['v']) for p in roots}) != len(roots):
        return None
    sources.update(controls)
    isolated.extend(roots)
    status['results_processed'] = len(roots) + len(tiles) + len(attached)
    return pending, tiles, identity


def _covered_curve(curve, surface, segments, patches, candidates, tol, status, sources, rational, isolated):
    """Certify connected runs of whole spans from either curve end.

    Each candidate in a run must have a proven disposition. A hole, a
    second lift, or an unowned corner sends the affected spans through
    the normal bounded solver. Do not start a run at an internal knot,
    where an inserted short span can masquerade as an overlap.
    """
    count = len(segments)
    if (count < 2 or count > status['max_results'] or len(candidates) < 2
            or not 0. < tol < np.inf
            or max(curve.order, surface.order_u, surface.order_v) > 4
            or not (np.all(np.asarray(curve.weights) > 0.) and np.all(np.asarray(surface.weights) > 0.))):
        return candidates, [], None

    # A full-multiplicity break need not identify the two sides of a knot.
    for vector, order in ((curve.knot, curve.order), (surface.knot_u, surface.order_u),
                          (surface.knot_v, surface.order_v)):
        interior = np.asarray(vector)[order:-order]
        if order < 2 or np.any(interior[order - 1:] == interior[:1 - order]):
            return candidates, [], None

    identity = None
    if (curve.order == 2 and min(surface.order_u, surface.order_v) == 2
            and len(candidates) <= status['max_results'] and hasattr(native, 'edge_piece')):
        identity = _OverlapIdentity(curve, surface, tol)
        edges = _edge_chain(segments, patches, candidates, tol, status, sources, rational, identity)
        if edges is not None:
            return [], edges, identity

    # A single connected UV run cannot account for seam twins. Closed
    # surfaces keep the seam-aware scan below.
    if not any(_exactly_closed(surface, axis) for axis in (0, 1)):
        completed = _span_partition(curve, surface, segments, patches, candidates, tol, status, sources,
                                    rational, identity, isolated)
        if completed is not None:
            return completed

    by_span = [[] for _ in segments]
    for i, j in candidates:
        by_span[i].append(j)
    targets = {}
    accepted = []

    def probe_span(i):
        seg = segments[i]
        c = to_homogeneous_1d(seg.control_points, seg.weights)
        t_bounds = seg.interval()
        arcs, vertices, controls = [], [], {}
        for j in by_span[i]:
            if j not in targets:
                patch = patches[j]
                targets[j] = to_homogeneous_2d(patch.control_points, patch.weights), patch.interval()
            s, uv_bounds = targets[j]
            bounds = (t_bounds, *uv_bounds)
            work, item = native.overlap_piece(c, s, bounds, tol)
            status['cells_processed'] += work
            if item is None:
                return None
            if not item:
                continue
            if isinstance(item, tuple):
                vertices.append(item)
            else:
                arcs.append(item)
                controls[bounds] = ((c, s) if rational else
                                    (seg.control_points, patches[j].control_points))
        return (arcs, vertices, controls) if arcs else None

    def scan(indices):
        nonlocal identity
        tiles, corners, controls = [], [], {}
        size = 0
        for i in indices:
            if not by_span[i]:
                break
            result = probe_span(i)
            if result is None:
                break
            arcs, vertices, nets = result
            tiles.extend(arcs)
            corners.extend(vertices)
            controls.update(nets)
            if len(tiles) + len(corners) + status['results_processed'] >= status['max_results']:
                return 0
            size += 1
        if size < 2:
            return 0
        if identity is None:
            identity = _OverlapIdentity(curve, surface, tol)
        start = min(indices[0], indices[size - 1])
        if not _valid_coverage(identity, segments[start:start + size], tiles, corners):
            return 0
        accepted.extend(tiles)
        status['results_processed'] += len(tiles) + len(corners)
        sources.update(controls)
        return size

    left = scan(range(count))
    if left == count:
        return [], accepted, identity
    # The first undecided span belongs to the general solver.
    right = count
    if count - left > 2:
        right -= scan(range(count - 1, left, -1))
    remaining = [(i, j) for i, j in candidates if left <= i < right]
    return remaining, accepted, identity


# ---------------------------------------------------------------------------
# nurbs_csx: NURBS curve × NURBS surface intersection
# ---------------------------------------------------------------------------

def nurbs_csx(
    curve: NURBSCurveTuple,
    surface: NURBSSurfaceTuple,
    tol: float = 1e-3,
    *,
    return_status: bool = True,
    **kwargs,
):
    """Find all intersections between a NURBS curve and a NURBS surface.


    Parameters
    ----------
    curve : NURBSCurve or NURBSCurveTuple
    surface : NURBSSurface or NURBSSurfaceTuple
    tol : float
        Geometric tolerance.
    tolerance_tier : bool, optional
        Forwarded to the Bezier solver; False requests exact zero-set
        search and explicit unresolved status when it cannot be certified.
        In modeling mode a local overlap certificate can include a cubic
        UV path for a covered span. Its `uv_controls` are local
        Bernstein control pairs over `t_range`. `residual_bound` bounds
        the path's distance on the extracted span and patch in model units.
        For a straight edge, `patch_edge` gives the fixed axis (1 for
        u, 2 for v) and its local value. The distance bound applies to
        paired Cartesian chord fractions on the two straight segments.

    Returns
    -------
    isolated : list[dict] or None
        Each entry: {'t': float, 'u': float, 'v': float, 'point': ndarray}
    overlaps : list[dict] or None
        Each entry: {'t_range': (t0,t1), 'u_range': (u0,u1), 'v_range': (v0,v1)}
    status : dict
        Third value, returned by default: aggregate bounded-solver
        diagnostics and globally mapped ``parameter_fibers``; read
        ``status['complete']`` before trusting the output as the whole
        truth (ledger L41 — the former raise-on-incomplete default turned
        collapsed-edge geometry into a crash for legacy-shaped callers).
        Pass ``return_status=False`` for the legacy two-value shape, which
        raises ``RuntimeError`` on partial or positive-dimensional
        sub-results instead (fail-fast opt-in).
    """
    _reject_unknown_kwargs(
        "nurbs_csx", kwargs, ("max_cells", "max_results") + _BEZIER_LIMIT_KWARGS)
    if isinstance(curve, NURBSCurve):
        curve = _nurbs_to_tuple(curve)
    if isinstance(surface, NURBSSurface):
        surface = _nurbs_to_tuple(surface)

    rational = _is_rational_curve(curve) or _is_rational_surface(surface)

    # Decompose into Bezier segments/patches
    curve_segs = decompose_curve(curve)
    if len(curve_segs) > 1:
        surf_patches = _PatchGrid(surface)
        candidates = _candidate_pairs(curve_segs, surf_patches.controls, tol)
    else:
        surf_patches = decompose_surface(surface)
        candidates = _candidate_pairs(curve_segs, surf_patches, tol)

    raw_isolated = []
    raw_overlaps = []
    sources = {}
    # Candidate-scaled default allowance — a flat total that a handful of
    # ordinary span x patch pairs can exhaust is a mispriced exchange rate
    # (ledger L41 / review finding 2); explicit ``max_cells`` stays absolute.
    aggregate_max_cells = kwargs.get('max_cells')
    if aggregate_max_cells is None:
        aggregate_max_cells = _DEFAULT_MAX_CELLS * max(1, len(candidates))
    aggregate_max_cells = max(0, int(aggregate_max_cells))
    aggregate_max_results = max(
        0, int(kwargs.get('max_results', _DEFAULT_MAX_RESULTS)))
    status = _new_status(aggregate_max_cells, aggregate_max_results)
    default_cad = (kwargs.get('tolerance_tier', True) and kwargs.get('max_depth') is None
                   and 'max_cells' not in kwargs and 'max_results' not in kwargs
                   and hasattr(native, 'overlap_piece'))
    identity = None
    if default_cad:
        candidates, raw_overlaps, identity = _covered_curve(
            curve, surface, curve_segs, surf_patches, candidates, tol, status, sources, rational, raw_isolated)
    bezier_kwargs = _bezier_limit_kwargs(kwargs)
    bezier_kwargs["_context"] = CSXContext(retry_interior=default_cad)

    for i, j in candidates:
        seg = curve_segs[i]
        patch = surf_patches[j]

        if rational:
            pts_c = to_homogeneous_1d(seg.control_points, seg.weights)
            pts_s = to_homogeneous_2d(patch.control_points, patch.weights)
        else:
            pts_c = seg.control_points
            pts_s = patch.control_points

        seg_interval = seg.interval()
        patch_interval = patch.interval()  # ((u0, u1), (v0, v1))
        context = f"nurbs_csx spans {seg_interval} x {patch_interval}"
        remaining_cells, remaining_results = _remaining_allowances(status)
        if remaining_cells <= 0 or remaining_results <= 0:
            _mark_incomplete(
                status, context, return_status,
                "aggregate CSX cell/result budget exhausted")
            break
        call_kwargs = dict(bezier_kwargs)
        call_kwargs['max_cells'] = remaining_cells
        call_kwargs['max_results'] = remaining_results
        result = bez_csx_v4(
            pts_c, pts_s, atol=tol, rational=rational, **call_kwargs,
        )

        result, stop_after_span = _consume_bezier_status(
            result, status, seg_interval, patch_interval, return_status,
            remaining_cells, remaining_results,
        )

        for iso in result['isolated']:
            if kwargs.get('tolerance_tier', True):
                iso = _knot_contacts.shared_vertex(iso, pts_c, pts_s, rational)
            mapped = map_isolated(
                iso, ('t', 'u', 'v'), (seg_interval, *patch_interval),
                ((pts_c, (0,)), (pts_s, (1, 2))), rational, tol,
                status, context, return_status,
            )
            if mapped is not None:
                if kwargs.get('tolerance_tier', True):
                    _knot_contacts.resolve_endpoint_identity(mapped, pts_c, pts_s, rational)
                sources[(seg_interval, *patch_interval)] = (pts_c, pts_s)
                raw_isolated.append(mapped)

        for ovl in result['overlaps']:
            mapped = map_overlap(
                ovl, ('t', 'u', 'v'), (seg_interval, *patch_interval),
                ((pts_c, (0,)), (pts_s, (1, 2))), rational, tol,
                status, context, return_status, extent_keys=('t',))
            if mapped is not None:
                sources[(seg_interval, *patch_interval)] = (pts_c, pts_s)
                raw_overlaps.append(mapped)
        if stop_after_span and min(_remaining_allowances(status)) <= 0:
            break

    merged_overlaps = []
    if raw_overlaps:
        identity = identity or _OverlapIdentity(curve, surface, tol)
        merged_overlaps = _merge_overlaps_by_t(raw_overlaps, identity.ptol[0], identity)
        _unify_twin_parameters(merged_overlaps, identity)

        if raw_isolated:
            ends = sorted(end for tile in raw_overlaps for end in _overlap_ends(tile))
            times = [end[0] for end in ends]

            def on_endpoint(iso):
                point = (iso['t'], iso['u'], iso['v'])
                return any(identity.same(point, ends[i]) or identity.twin(point, ends[i])
                           for i in _nearby_parameters(times, point[0], identity.ptol[0]))

            raw_isolated = [iso for iso in raw_isolated if not on_endpoint(iso)]

        if status['complete'] and len(curve_segs) >= 3 and kwargs.get('tolerance_tier', True):
            raw_isolated, merged_overlaps = _knot_contacts.resolve_internal_spans(
                raw_isolated, merged_overlaps, curve, surface, curve_segs, sources,
                rational, tol, status, return_status, kwargs.get('max_depth'))
    raw_isolated = reject_parameter_aliases(
        raw_isolated, ('t', 'u', 'v'), status, 'nurbs_csx assembly', return_status)
    if (status['complete'] and len(raw_isolated) >= 2
            and kwargs.get('tolerance_tier', True)):
        raw_isolated = _knot_contacts.remove_redundant_cut_contacts(
            raw_isolated, curve, surface, sources, rational, tol, status)
        if (hasattr(native, 'shared_minimum')
                and sum(p.get('certification') == 'tolerance' for p in raw_isolated) > 1):
            identity = identity or _OverlapIdentity(curve, surface, tol)
            raw_isolated = _knot_contacts.coalesce_cut_minima(
                raw_isolated, curve, surface, sources, rational, tol, identity.ptol, status)
    deduped_isolated = _dedup_csx_isolated(raw_isolated, curve, surface, tol)

    # Remove the _micro tag from results
    for iso in strip_mapping_metadata(deduped_isolated):
        iso.pop('_micro', None)
    for overlap in merged_overlaps:
        overlap.pop('_exact_global_ranges', None)

    isolated = deduped_isolated if deduped_isolated else None
    overlaps = merged_overlaps if merged_overlaps else None

    if return_status:
        return isolated, overlaps, status
    return isolated, overlaps
