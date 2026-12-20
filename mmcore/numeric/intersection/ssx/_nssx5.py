"""NURBS surface-surface intersection over the v5 sq-dist Bezier SSX.

Adapter in the `_nccx4.py` / `_ncsx4.py` style (spec:
docs/superpowers/specs/2026-07-19-nurbs-ssx5-design.md): decompose both
NURBS surfaces into Bezier patches, run ``bez_ssx`` per candidate
patch pair under shared aggregate work ledgers, remap every output into
the surfaces' global knot domains, then assemble one NURBS-level result:
stitched branches (wrap-aware across C0-periodic seams), deduplicated
points and singularities, unified overlap regions, aggregated schema-v2
status.

Contract (native layer — no return-shaping flags, no curve fitting):

    nurbs_ssx(surf1, surf2, atol=1e-3, **expert_knobs) -> dict

with the same ``bez_ssx`` result schema: ``branches`` (SSXBranch with
``curve=(stuv (N,4), xyz (N,3))`` polylines; ``curve_xyz/st/uv`` stay
None), ``points``, ``singularities``, ``overlap_regions``,
``complete``, ``status={'reasons','work'}``.
``stuv=(s,t,u,v)``: (s,t) in surf1.interval(), (u,v) in surf2.interval().

Known representation consequence (spec delta 3): an SSI curve lying
exactly on a decomposition knot line is reported by the adjacent pairs'
boundary CSX as a curve-on-surface overlap and therefore carries
``kind='overlap'`` even when the surfaces cross transversally there.

Two further contract notes. Unified overlap regions guarantee loop
ORDERING (outer first) but not winding direction on the multi-tile path
(see ``_assemble_regions``). And ``complete`` may be True even though a
pair reported ``unresolved_multiplicity`` mid-search: the reason is
retired — mirroring the engine's own L28 rule — only when a certified
unified region explains every such pair's whole parameter rect in both
planes (see ``_retire_multiplicity_if_region_explained``).

Work-limit stops retain the geometry found so far, returned with
``complete=False`` and typed ``status['reasons']``; exceptions are for
caller errors only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from mmcore.nurbs import _core as nurbs
from mmcore.nurbs._nurbs_eval import (
    NURBSSurfaceTuple, _nurbs_to_tuple, to_homogeneous_2d,
    evaluate_nurbs_surface,
)
from mmcore.nurbs._nurbs_knots import decompose_surface
from mmcore.nurbs._nurbs_param_tol import nurbs_surface_param_tolerance
from mmcore.numeric.bvh.lbvh import AABB, build_bvh, bvh_intersect
from mmcore.numeric._work_budget import (
    SoftWorkBudget,
    REASON_WORK_BUDGET,
    REASON_POSTPROCESS_CAP,
    REASON_MULTIPLICITY,
    REASON_PARAMETER_FIBER,
)
from mmcore.numeric.intersection.ssx._bez_ssx5 import (
    bez_ssx, SSXSingularity, _dist_point_polyline, _CoveredFiberPoint,
)
from mmcore.numeric.intersection.ssx._ssx_substrate import SSXBranch, SSXPoint
from mmcore.numeric.intersection.ssx._ssx_broad_phase import _filter_patch_pairs
from mmcore.numeric.intersection.ssx._ssx5_overlap import (
    SSXOverlapRegion, _point_in_polygon, _dist_point_polyline_2d,
)

# ---------------------------------------------------------------------------
# Knobs (bez_ssx defaults; aggregate ledgers scale with candidate count)
# ---------------------------------------------------------------------------

_BEZ_DEFAULT_MAX_CELLS = 250_000
_BEZ_DEFAULT_MAX_CSX_CALLS = 10_000
_BEZ_DEFAULT_MAX_OUTPUT_ITEMS = 1_024

_AGGREGATE_KWARGS = ('max_cells', 'max_csx_calls', 'max_output_items',
                     'max_postprocess_work')
_FORWARD_KWARGS = ('max_depth', 'max_xyz_step', 'csx_max_cells',
                   'boundary_csx_max_cells', 'csx_max_results',
                   'csx_max_depth')
_ALLOWED_KWARGS = _AGGREGATE_KWARGS + _FORWARD_KWARGS


def _reject_unknown_kwargs(context, kwargs, allowed):
    """Fail fast on unknown kwargs (local: this adapter's tolerance is
    ``atol``, mirroring bez_ssx — the shared adapter helper's message
    would wrongly point at 'tol')."""
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise TypeError(
            f"{context}: unexpected keyword argument(s) {unknown}; "
            f"accepted: {sorted(allowed)}. The geometric tolerance is "
            "'atol' (this adapter mirrors the bez_ssx contract).")


# ---------------------------------------------------------------------------
# Input & domain helpers
# ---------------------------------------------------------------------------

def _as_surface_tuple(surf) -> NURBSSurfaceTuple:
    if isinstance(surf, NURBSSurfaceTuple):
        return surf
    if isinstance(surf, nurbs.NURBSSurface):
        return _nurbs_to_tuple(surf)
    raise TypeError(
        "nurbs_ssx: arguments must be NURBSSurfaceTuple or "
        f"mmcore.nurbs._core.NURBSSurface, not {type(surf).__name__}")


def _is_rational(surf: NURBSSurfaceTuple) -> bool:
    # Modeling tolerance must not change the surface being evaluated.
    return not bool(np.all(np.asarray(surf.weights) == 1.0))


def _axis_closed(surf: NURBSSurfaceTuple, axis: int, atol=np.inf) -> bool:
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


@dataclass
class _DomainCtx:
    """Global stuv-domain metadata: bounds, spans, per-axis parametric
    tolerance, and C0-periodicity flags. Axis order: s, t (surf1), u, v
    (surf2)."""
    lows: NDArray[np.float64]
    highs: NDArray[np.float64]
    spans: NDArray[np.float64]
    ptol: NDArray[np.float64]
    closed: tuple


def _domain_ctx(s1: NURBSSurfaceTuple, s2: NURBSSurfaceTuple,
                atol: float) -> _DomainCtx:
    (a0, a1), (b0, b1) = s1.interval()
    (c0, c1), (d0, d1) = s2.interval()
    p_s, p_t = nurbs_surface_param_tolerance(s1, atol)
    p_u, p_v = nurbs_surface_param_tolerance(s2, atol)
    lows = np.array([a0, b0, c0, d0], dtype=np.float64)
    highs = np.array([a1, b1, c1, d1], dtype=np.float64)
    ptol = np.maximum(
        np.array([p_s, p_t, p_u, p_v], dtype=np.float64), 1e-12)
    closed = (_axis_closed(s1, 0, atol), _axis_closed(s1, 1, atol),
              _axis_closed(s2, 0, atol), _axis_closed(s2, 1, atol))
    return _DomainCtx(lows=lows, highs=highs, spans=highs - lows,
                      ptol=ptol, closed=closed)


def _axis_diff(a: float, b: float, axis: int, ctx: _DomainCtx) -> float:
    """|a-b| per stuv axis, modulo the domain span on C0-closed axes."""
    d = abs(float(a) - float(b))
    if ctx.closed[axis] and ctx.spans[axis] > 0.0:
        d = min(d, abs(float(ctx.spans[axis]) - d))
    return d


def _axis_diff_nowrap(a: float, b: float) -> float:
    return abs(float(a) - float(b))


def _match_stuv(p, q, xyz_p, xyz_q, ctx: _DomainCtx, atol: float) -> bool:
    """Matching/unification predicate (tolerance ladder): per-axis
    4·ptol AND xyz <= 2·atol. Wrap-aware."""
    d = np.asarray(xyz_p, dtype=np.float64) - np.asarray(
        xyz_q, dtype=np.float64)
    if float(np.linalg.norm(d)) > 2.0 * atol:
        return False
    return all(_axis_diff(p[i], q[i], i, ctx) <= 4.0 * float(ctx.ptol[i])
               for i in range(4))


def _dup_stuv(p, q, xyz_p, xyz_q, ctx: _DomainCtx, atol: float) -> bool:
    """Destructive-dedup predicate: per-axis 1·ptol AND xyz <= atol.
    Wrap-aware. Every destructive test carries the xyz guard."""
    d = np.asarray(xyz_p, dtype=np.float64) - np.asarray(
        xyz_q, dtype=np.float64)
    if float(np.linalg.norm(d)) > atol:
        return False
    return all(_axis_diff(p[i], q[i], i, ctx) <= float(ctx.ptol[i])
               for i in range(4))


def _joint_plain_dup(p, q, xyz_p, xyz_q, ctx: _DomainCtx,
                     atol: float) -> bool:
    """Destructive predicate WITHOUT wrap: used at stitch joints to decide
    vertex collapse. A wrap-only match keeps both seam preimages (the
    periodic vertex-pair contract)."""
    d = np.asarray(xyz_p, dtype=np.float64) - np.asarray(
        xyz_q, dtype=np.float64)
    if float(np.linalg.norm(d)) > atol:
        return False
    return all(_axis_diff_nowrap(p[i], q[i]) <= float(ctx.ptol[i])
               for i in range(4))


# ---------------------------------------------------------------------------
# Remapping local Bezier [0,1] params -> global knot-domain params
# ---------------------------------------------------------------------------

def _pair_rect(p1: NURBSSurfaceTuple, p2: NURBSSurfaceTuple):
    (s0, s1), (t0, t1) = p1.interval()
    (u0, u1), (v0, v1) = p2.interval()
    return (float(s0), float(s1), float(t0), float(t1),
            float(u0), float(u1), float(v0), float(v1))


def _remap4(stuv_local, rect):
    """Affine per-axis map of (4,) or (N,4) local stuv into global params."""
    x = np.array(stuv_local, dtype=np.float64, copy=True)
    s0, s1, t0, t1, u0, u1, v0, v1 = rect
    low = np.array([s0, t0, u0, v0], dtype=np.float64)
    scale = np.array([s1 - s0, t1 - t0, u1 - u0, v1 - v0],
                     dtype=np.float64)
    return low + x * scale


# ---------------------------------------------------------------------------
# Aggregate status (schema v2 across pairs)
# ---------------------------------------------------------------------------

@dataclass
class _AggregateStatus:
    """Shared ledgers + status folding across per-pair bez_ssx calls.

    Invariant (same as SoftWorkBudget): ``complete == (not reasons)`` —
    every truncation or partiality records a REASON_* string.
    The wrapper's own assembly work charges ``post`` (a SoftWorkBudget
    used only for its postprocess pool).
    Not `_adapter_status` (it emits the older CCX/CSX status shape, not
    schema v2) and not a plain SoftWorkBudget (whose counters are
    check-then-charge, not fold-what-pairs-report).
    """
    max_cells: int
    max_csx_calls: int
    max_output_items: int
    post: SoftWorkBudget
    cells_processed: int = 0
    csx_calls: int = 0
    output_items: int = 0
    reasons: list = field(default_factory=list)
    cell_counts: dict = field(default_factory=dict)
    # Did the CALLER set this ledger, or is it the candidate-scaled default?
    # An explicit value is an absolute aggregate promise and is redistributed
    # across the remaining pairs; a default is a per-pair fairness share.
    explicit_cells: bool = False
    explicit_csx: bool = False
    explicit_output: bool = False

    def _add(self, reason: str) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)

    @property
    def remaining_cells(self) -> int:
        return max(0, self.max_cells - self.cells_processed)

    @property
    def remaining_csx_calls(self) -> int:
        return max(0, self.max_csx_calls - self.csx_calls)

    @property
    def remaining_output_items(self) -> int:
        return max(0, self.max_output_items - self.output_items)

    def consume(self, result: dict) -> None:
        """Fold one bez_ssx result's status into the aggregate."""
        status = result.get('status', {}) or {}
        work = status.get('work', {}) or {}
        self.cells_processed += max(0, int(work.get('cells_processed', 0)))
        self.csx_calls += max(0, int(work.get('csx_calls', 0)))
        self.output_items += max(0, int(work.get('output_items', 0)))
        for key, val in dict(work.get('cell_counts', {}) or {}).items():
            self.cell_counts[key] = self.cell_counts.get(key, 0) + int(val)
        for reason in status.get('reasons', []) or []:
            self._add(reason)

    def mark(self, reason: str) -> None:
        self._add(reason)

    def retire(self, reason: str) -> None:
        """Remove a structural reason RESOLVED by later assembly (the
        engine's own ``retire_reason`` pattern — e.g. L28 multiplicity
        sites explained by a certified unified overlap region)."""
        if reason in self.reasons:
            self.reasons.remove(reason)

    def charge_postprocess(self, amount: int = 1) -> bool:
        ok = self.post.charge_postprocess(amount)
        if not ok:
            self._add(REASON_POSTPROCESS_CAP)
        return ok

    @property
    def postprocess_exhausted(self) -> bool:
        return self.post.postprocess_exhausted

    def result_fields(self) -> dict:
        return {
            'complete': not self.reasons,
            'status': {
                'reasons': sorted(self.reasons),
                'work': {
                    'cells_processed': int(self.cells_processed),
                    'csx_calls': int(self.csx_calls),
                    'max_cells': int(self.max_cells),
                    'max_csx_calls': int(self.max_csx_calls),
                    'output_items': int(self.output_items),
                    'max_output_items': int(self.max_output_items),
                    'postprocess_work': int(self.post.postprocess_work),
                    'max_postprocess_work': int(
                        self.post.max_postprocess_work),
                    'cell_counts': dict(self.cell_counts),
                },
            },
        }


def _make_aggregate(kwargs: dict, n_candidates: int) -> _AggregateStatus:
    """Candidate-scaled aggregate ledgers (the `_ncsx4` L41 rule);
    explicit values are absolute aggregate promises."""
    n = max(1, int(n_candidates))
    agg_cells = kwargs.get('max_cells')
    if agg_cells is None:
        agg_cells = _BEZ_DEFAULT_MAX_CELLS * n
    agg_csx = kwargs.get('max_csx_calls')
    if agg_csx is None:
        agg_csx = _BEZ_DEFAULT_MAX_CSX_CALLS * n
    agg_out = kwargs.get('max_output_items')
    if agg_out is None:
        agg_out = _BEZ_DEFAULT_MAX_OUTPUT_ITEMS * n
    agg_cells = max(0, int(agg_cells))
    agg_csx = max(0, int(agg_csx))
    agg_out = max(0, int(agg_out))
    post = SoftWorkBudget(
        max_cells=agg_cells, max_csx_calls=0, max_output_items=0,
        max_postprocess_work=kwargs.get('max_postprocess_work'))
    return _AggregateStatus(
        max_cells=agg_cells, max_csx_calls=agg_csx,
        max_output_items=agg_out, post=post,
        explicit_cells=kwargs.get('max_cells') is not None,
        explicit_csx=kwargs.get('max_csx_calls') is not None,
        explicit_output=kwargs.get('max_output_items') is not None)


def _per_pair_allowance(agg, remaining_candidates):
    """Per-pair grant from the aggregate ledgers.

    P2 (2026-07-25): the per-pair values used to be
    ``min(_BEZ_DEFAULT_MAX_*, remaining)`` — the module default acting as a
    hard ceiling on every call.  With one candidate pair that made the
    public knobs unreachable: an explicit ``max_cells=2_000_000`` still
    handed the engine 250k, which then reported ``work_budget`` and invited
    the caller to raise a knob that could not move.

    An EXPLICIT aggregate is an absolute promise (`_make_aggregate`; ledger
    L41), and the house reading of that promise is the reference adapters':
    `_ncsx4` and `_nccx4` both hand each call the ENTIRE remainder
    (``call_kwargs['max_cells'] = remaining_cells``).  Do the same here.

    An even fair-share slice was tried first and REVERTED (review
    2026-07-26): work is not spread evenly over BVH candidates, so slicing
    starves the hot pair.  Measured on harness case 1 with 43 candidates,
    ``max_cells=250_000`` went from ``complete=True, reasons=[]`` to
    ``work_budget`` with 61% of the caller's explicit aggregate unspent —
    reintroducing, on the explicit path, exactly the misbilled
    knob-unreachability this change exists to remove.

    The DEFAULT path keeps the module default as its per-pair share, which
    is bit-identical to the pre-P2 expression.  Note this is a real
    discontinuity: passing ``max_cells=default*n`` is not the same call as
    omitting it, because the former is a promise the caller may concentrate
    on one pair.  That is the documented meaning of "absolute", not an
    accident of the arithmetic.
    """
    def share(remaining, default, explicit):
        return remaining if explicit else min(default, remaining)

    return (
        share(agg.remaining_cells, _BEZ_DEFAULT_MAX_CELLS,
              agg.explicit_cells),
        share(agg.remaining_csx_calls, _BEZ_DEFAULT_MAX_CSX_CALLS,
              agg.explicit_csx),
        share(agg.remaining_output_items, _BEZ_DEFAULT_MAX_OUTPUT_ITEMS,
              agg.explicit_output),
    )


# ---------------------------------------------------------------------------
# Per-pair collection (remap + routing)
# ---------------------------------------------------------------------------

@dataclass
class _Frag:
    """A remapped branch fragment awaiting assembly."""
    stuv: NDArray[np.float64]     # (N,4) global
    xyz: NDArray[np.float64]      # (N,3)
    kind: str
    overlap: bool
    owner: tuple = None


@dataclass
class _Tile:
    """One per-pair overlap region awaiting unification (Task 5).

    ``loops``: list of loops, each a list of ``(rim_id, reversed)`` where
    ``rim_id`` indexes the shared ``raw.rim_frags`` list.
    """
    pair: tuple
    rect: tuple
    loops: list
    agreement: int
    interior_stuv: NDArray[np.float64]
    certification: dict


@dataclass
class _RawResults:
    frags: list = field(default_factory=list)        # list[_Frag] (non-rim)
    rim_frags: list = field(default_factory=list)    # list[_Frag]
    tiles: list = field(default_factory=list)        # list[_Tile]
    points: list = field(default_factory=list)       # list[SSXPoint], global
    singularities: list = field(default_factory=list)
    # global rects of pairs whose status carried unresolved_multiplicity
    # (sound SUPERSET of the pair's unexposed ambiguity sites) — input to
    # the wrapper-level L28 retirement in _assemble_regions.
    mult_rects: list = field(default_factory=list)
    fiber_points: list = field(default_factory=list)
    unresolved_fiber: bool = False
    junctions: list = field(default_factory=list)


def _collect_pair(raw: _RawResults, result: dict, rect, pair) -> None:
    """Remap one bez_ssx result into global params and route entities."""
    rim_local = set()
    for region in result.get('overlap_regions', []) or []:
        for loop in region.boundary:
            for idx, _rev in loop:
                rim_local.add(int(idx))

    branches = result.get('branches', []) or []
    rim_map = {}
    for idx in sorted(rim_local):
        b = branches[idx]
        stuv_g = _remap4(np.asarray(b.curve[0], dtype=np.float64), rect)
        xyz = np.array(b.curve[1], dtype=np.float64, copy=True)
        rim_map[idx] = len(raw.rim_frags)
        raw.rim_frags.append(
            _Frag(stuv=stuv_g, xyz=xyz, kind='overlap', overlap=True))

    for idx, b in enumerate(branches):
        if idx in rim_local:
            continue
        stuv_g = _remap4(np.asarray(b.curve[0], dtype=np.float64), rect)
        xyz = np.array(b.curve[1], dtype=np.float64, copy=True)
        raw.frags.append(_Frag(stuv=stuv_g, xyz=xyz,
                               kind=str(b.kind), overlap=bool(b.overlap), owner=pair))

    for region in result.get('overlap_regions', []) or []:
        loops = [[(rim_map[int(idx)], bool(rev)) for idx, rev in loop]
                 for loop in region.boundary]
        interior = (None if region.interior_stuv is None
                    else _remap4(np.asarray(region.interior_stuv,
                                            dtype=np.float64), rect))
        raw.tiles.append(_Tile(
            pair=pair, rect=rect, loops=loops,
            agreement=int(region.normal_agreement),
            interior_stuv=interior,
            certification=dict(region.certification)))

    points = result.get('points', []) or []
    if REASON_PARAMETER_FIBER in result.get('status', {}).get('reasons', []):
        if not points or not all(isinstance(p, _CoveredFiberPoint) for p in points):
            raw.unresolved_fiber = True
    for p in points:
        mapped = SSXPoint(stuv=_remap4(np.asarray(p.stuv, dtype=np.float64), rect),
                          xyz=np.array(p.xyz, dtype=np.float64, copy=True))
        if isinstance(p, _CoveredFiberPoint):
            raw.fiber_points.append((mapped, p.free_axes))
        else:
            raw.points.append(mapped)

    for s in result.get('singularities', []) or []:
        raw.singularities.append(SSXSingularity(
            kind=str(s.kind),
            stuv=_remap4(np.asarray(s.stuv, dtype=np.float64), rect),
            xyz=np.array(s.xyz, dtype=np.float64, copy=True),
            stuv_mate=(None if s.stuv_mate is None else _remap4(
                np.asarray(s.stuv_mate, dtype=np.float64), rect)),
            branch_links=[],   # recomputed globally in Task 4
            samples=(None if s.samples is None else _remap4(
                np.asarray(s.samples, dtype=np.float64), rect)),
            surface=s.surface))
        if s.kind == "tangent_point" and len({k for k, _ in s.branch_links}) > 1:
            raw.junctions.append(raw.singularities[-1])

# ---------------------------------------------------------------------------
# Assembly stage stubs (Tasks 3-5 replace these)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Branch assembly: containment dedup -> endpoint graph -> chains
# ---------------------------------------------------------------------------

def _arc_len(xyz) -> float:
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())


def _bbox_overlap(xyz_a, xyz_b, pad: float) -> bool:
    a = np.asarray(xyz_a, dtype=np.float64)
    b = np.asarray(xyz_b, dtype=np.float64)
    return bool(np.all(a.min(axis=0) - pad <= b.max(axis=0))
                and np.all(b.min(axis=0) - pad <= a.max(axis=0)))


def _seam_segment_mask(stuv, xyz, ctx, atol):
    """Periodic vertex pairs are separate preimages, not linear shortcuts."""
    s, x = np.asarray(stuv), np.asarray(xyz)
    mask = np.ones(max(0, len(s) - 1), dtype=bool)
    for i in range(len(mask)):
        wraps = any(ctx.closed[a] and ctx.spans[a] > 0.
                    and abs(s[i + 1, a] - s[i, a]) > .5*ctx.spans[a]
                    for a in range(4))
        if wraps and _match_stuv(s[i], s[i + 1], x[i], x[i + 1], ctx, atol):
            mask[i] = False
    return mask


def _containment_dedup(frags, atol, agg, ctx=None):
    """Coalesce paths within both parameter and world-space tolerances.

    Each comparison uses one paired correspondence along the polylines.
    Longest-first; deterministic tie-break by index. Without domain
    tolerances, only identical paired sample arrays can be coalesced.
    On postprocess exhaustion the remaining fragments are kept
    unexamined (honest: dupes possible, reason already recorded)."""
    from mmcore.numeric.intersection.ssx._ssx_polyline import polyline_contained
    if len(frags) <= 1:
        return list(frags)
    if ctx is None:
        kept = []
        for fragment in frags:
            duplicate = False
            for previous in kept:
                if not agg.charge_postprocess(max(1, len(fragment.xyz))):
                    break
                if fragment.kind != previous.kind or fragment.overlap != previous.overlap:
                    continue
                for direction in (1, -1):
                    if (np.array_equal(fragment.stuv, previous.stuv[::direction])
                            and np.array_equal(fragment.xyz, previous.xyz[::direction])):
                        duplicate = True
                        break
                if duplicate:
                    break
            if not duplicate:
                kept.append(fragment)
        return kept
    order = sorted(range(len(frags)),
                   key=lambda k: (-_arc_len(frags[k].xyz), k))
    lo = np.full((len(frags), 3), np.inf)
    hi = np.full((len(frags), 3), -np.inf)
    for i, index in enumerate(order):
        if len(frags[index].xyz):
            lo[i] = np.min(frags[index].xyz, axis=0)
            hi[i] = np.max(frags[index].xyz, axis=0)
    lower = np.nextafter(lo - 2.*atol, -np.inf)
    upper = np.nextafter(hi + 2.*atol, np.inf)
    active = np.zeros(len(frags), dtype=bool)
    kept_idx = []
    for i, k in enumerate(order):
        f = frags[k]
        dup = False
        if len(f.xyz) >= 1 and not agg.postprocess_exhausted:
            possible = (active[:i] & (upper[:i] >= hi[i]).all(axis=1)
                        & (lower[:i] <= lo[i]).all(axis=1))
            for m in np.flatnonzero(possible):
                g = frags[order[m]]
                if f.owner is not None and f.owner == g.owner:
                    continue
                if not agg.charge_postprocess(max(1, len(f.xyz) + len(g.xyz))):
                    break
                contained = polyline_contained(
                    f.stuv, f.xyz, g.stuv, g.xyz, ctx.ptol, 2.0*atol,
                    charge=agg.charge_postprocess,
                    source_mask=_seam_segment_mask(f.stuv, f.xyz, ctx, atol),
                    keeper_mask=_seam_segment_mask(g.stuv, g.xyz, ctx, atol))
                if contained is None:
                    break
                if contained:
                    dup = True
                    break
        if not dup:
            active[i] = len(f.xyz) >= 2
            kept_idx.append(k)
    kept_idx.sort()
    return [frags[k] for k in kept_idx]


def _separate_joints(members, ends, frags, ctx, atol, agg):
    owners = {}
    for i in members:
        index = ends[i][0]
        if frags[index].owner is None or frags[index].kind != 'transversal':
            return None
        owners.setdefault(frags[index].owner, []).append(i)
    if len(owners) != 2:
        return None
    left, right = owners.values()
    if len(left) != len(right) or not agg.charge_postprocess(len(members)**2):
        return None
    chosen = {}
    for i in members:
        _, _, q, x = ends[i]
        distances = []
        for j in members:
            if i == j:
                continue
            _, _, u, y = ends[j]
            parameter = max(_axis_diff(q[k], u[k], k, ctx) / ctx.spans[k] for k in range(4))
            distances.append((float(np.linalg.norm(x-y)), parameter, j))
        distances.sort()
        gap, uv_gap, partner = distances[0]
        _, _, u, y = ends[partner]
        if (frags[ends[i][0]].owner == frags[ends[partner][0]].owner
                or not _match_stuv(q, u, x, y, ctx, atol)):
            return None
        margin = 64. * np.finfo(float).eps
        if (2. * gap + margin * max(abs(x).max(), abs(y).max()) >= distances[1][0]
                or 2. * uv_gap + margin >= min(d[1] for d in distances[1:])):
            return None
        chosen[i] = partner
    if not all(chosen[chosen[i]] == i for i in members):
        return None
    return [(i, chosen[i]) for i in left]


def _build_chains(frags, ctx, atol, agg, kind_barrier=True, junctions=()):
    """Endpoint-graph chain assembly.

    Returns list of ``(chain, closed)`` where ``chain`` is an ordered
    list of ``(frag_index, flip)``.

    On postprocess-cap exhaustion mid-pairing, already-made unions keep
    their edges while untested pairs stay unmatched — stitching may then
    be incomplete or (at a junction) wrong; the recorded
    REASON_POSTPROCESS_CAP marks the result partial, mirroring
    ``_containment_dedup``'s honesty rule.
    """
    n = len(frags)
    ends = []
    for fi, f in enumerate(frags):
        if len(f.stuv) < 2:
            continue
        ends.append((fi, 0, f.stuv[0], f.xyz[0]))
        ends.append((fi, 1, f.stuv[-1], f.xyz[-1]))

    parent = list(range(len(ends)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    count = len(ends)
    index_cost = count * count.bit_length()
    indexed = index_cost < count * (count - 1) // 2
    stop = False
    if indexed:
        if not agg.charge_postprocess(index_cost):
            stop = True
        else:
            positions = np.asarray([end[3] for end in ends])
            axis = int(np.argmax(np.ptp(positions, axis=0)))
            coords = positions[:, axis]
            sorted_indices = np.argsort(coords, kind='stable')
            ordered = coords[sorted_indices]
            pad = 2. * atol + 8. * np.finfo(float).eps * np.max(np.abs(coords))
            low = np.searchsorted(ordered, np.nextafter(coords - pad, -np.inf))
            high = np.searchsorted(ordered, np.nextafter(coords + pad, np.inf), side='right')
    for a in range(count):
        if stop:
            break
        if indexed:
            nearby = sorted_indices[low[a]:high[a]]
            candidates = np.sort(nearby[nearby > a])
        else:
            candidates = range(a + 1, count)
        for b in candidates:
            fa, fb = ends[a][0], ends[b][0]
            if kind_barrier and frags[fa].kind != frags[fb].kind:
                continue
            if (fa != fb and frags[fa].owner is not None and frags[fa].owner == frags[fb].owner
                    and not any(ctx.closed[k] and abs(ends[a][2][k] - ends[b][2][k]) > .5*ctx.spans[k]
                                for k in range(4))):
                continue
            if not agg.charge_postprocess(1):
                stop = True
                break
            if _match_stuv(ends[a][2], ends[b][2],
                           ends[a][3], ends[b][3], ctx, atol):
                union(a, b)

    clusters = {}
    for e in range(len(ends)):
        clusters.setdefault(find(e), []).append(e)

    # edge per two-member cluster: (fi, end_i) <-> (fj, end_j)
    edge_of = {}       # (fi, end) -> (fj, end_j)
    self_loops = set()
    pairs = []
    for members in clusters.values():
        if len(members) == 2:
            pairs.append(members)
        elif len(members) > 2 and kind_barrier:
            pairs.extend(_separate_joints(members, ends, frags, ctx, atol, agg) or ())
    for members in pairs:
        (fi, ei) = ends[members[0]][0], ends[members[0]][1]
        (fj, ej) = ends[members[1]][0], ends[members[1]][1]
        if fi == fj:
            self_loops.add(fi)
            continue
        if junctions:
            if not agg.charge_postprocess(len(junctions)):
                continue
            _, _, q, x = ends[members[0]]
            if any(_match_stuv(q, j.stuv, x, j.xyz, ctx, atol) for j in junctions):
                continue
        edge_of[(fi, ei)] = (fj, ej)
        edge_of[(fj, ej)] = (fi, ei)

    visited = [False] * n
    chains = []

    def _walk(start_fi, start_end):
        """Walk from a fragment oriented so ``start_end`` is its FREE end."""
        chain = [(start_fi, start_end == 1)]
        visited[start_fi] = True
        cur_fi, cur_out = start_fi, 1 - start_end
        while True:
            nxt = edge_of.get((cur_fi, cur_out))
            if nxt is None:
                return chain, False
            nfi, nend = nxt
            if visited[nfi]:
                return chain, nfi == start_fi
            chain.append((nfi, nend == 1))
            visited[nfi] = True
            cur_fi, cur_out = nfi, 1 - nend

    # single-fragment closed loops first
    for fi in sorted(self_loops):
        if len(frags[fi].stuv) >= 2 and not visited[fi]:
            visited[fi] = True
            chains.append(([(fi, False)], True))

    # open chains: start at fragments with a free end
    for fi in range(n):
        if visited[fi] or len(frags[fi].stuv) < 2:
            continue
        for end in (0, 1):
            if (fi, end) not in edge_of:
                chain, closed = _walk(fi, end)
                chains.append((chain, closed))
                break

    # remaining unvisited fragments participate in multi-fragment cycles
    for fi in range(n):
        if visited[fi] or len(frags[fi].stuv) < 2:
            continue
        chain, _ = _walk(fi, 0)
        chains.append((chain, True))

    # degenerate (<2 vertex) fragments pass through untouched
    for fi in range(n):
        if not visited[fi] and len(frags[fi].stuv) < 2:
            visited[fi] = True
            chains.append(([(fi, False)], False))
    return chains


def _concat_chain(frags, chain, closed, ctx, atol):
    """Concatenate an oriented chain into one (stuv, xyz) polyline.

    Joint rule: a plain (non-wrap) destructive duplicate collapses to one
    vertex; a wrap-only or gap joint keeps both vertices (the periodic
    vertex-pair contract / honest small gap <= 2*atol).
    Closed chains end with an explicit copy of the first vertex (or the
    wrapped seam preimage pair when the closure crosses a seam).
    """
    stuv_parts, xyz_parts = [], []
    for fi, flip in chain:
        S = frags[fi].stuv[::-1] if flip else frags[fi].stuv
        X = frags[fi].xyz[::-1] if flip else frags[fi].xyz
        if stuv_parts and len(S) and _joint_plain_dup(
                stuv_parts[-1][-1], S[0], xyz_parts[-1][-1], X[0],
                ctx, atol):
            S, X = S[1:], X[1:]
        if len(S):
            stuv_parts.append(np.asarray(S, dtype=np.float64))
            xyz_parts.append(np.asarray(X, dtype=np.float64))
    if not stuv_parts:
        return (np.zeros((0, 4), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64))
    stuv = np.concatenate(stuv_parts, axis=0)
    xyz = np.concatenate(xyz_parts, axis=0)
    if closed and len(stuv) >= 2 and not _joint_plain_dup(
            stuv[-1], stuv[0], xyz[-1], xyz[0], ctx, atol):
        stuv = np.concatenate([stuv, stuv[:1]], axis=0)
        xyz = np.concatenate([xyz, xyz[:1]], axis=0)
    return stuv, xyz


def _assemble_branches(frags, ctx, atol, agg, junctions=()):
    """Containment dedup -> chain assembly -> SSXBranch list."""
    frags = _containment_dedup(frags, atol, agg, ctx=ctx)
    chains = _build_chains(frags, ctx, atol, agg, kind_barrier=True, junctions=junctions)
    out = []
    for chain, closed in sorted(
            chains, key=lambda c: min(fi for fi, _ in c[0])):
        stuv, xyz = _concat_chain(frags, chain, closed, ctx, atol)
        if len(stuv) == 0:
            continue
        kind = frags[chain[0][0]].kind
        overlap = any(frags[fi].overlap for fi, _ in chain)
        out.append(SSXBranch(curve=(stuv, xyz), closed=bool(closed),
                             overlap=overlap, kind=kind))
    return out


# ---------------------------------------------------------------------------
# Points: wrap-aware dedup + global on-branch filter
# ---------------------------------------------------------------------------

def _attach_fibers(raw, surfaces, branches, ctx, atol, agg):
    from mmcore.numeric._bezier_common import geometry_collapsed

    if not raw.fiber_points:
        return
    collapsed = {}
    def _global_edge(point, free):
        fixed = free ^ 1
        side = 0 if point.stuv[fixed] == ctx.lows[fixed] else 1
        coordinate = ctx.highs[fixed] if side else ctx.lows[fixed]
        key = fixed, side
        if key not in collapsed:
            patch = surfaces[fixed // 2]
            axis = fixed % 2
            knots = patch.knot_v if axis else patch.knot_u
            order = patch.order_v if axis else patch.order_u
            clamped = np.all(np.asarray(knots[-order:] if side else knots[:order]) == coordinate)
            points = np.take(patch.control_points, -side, axis=axis)
            collapsed[key] = (clamped and agg.charge_postprocess(len(points))
                              and geometry_collapsed(points))
        return collapsed[key] and point.stuv[fixed] == coordinate

    for point, free in raw.fiber_points:
        matched = False
        if all(_global_edge(point, a) for a in free):
            for branch in branches:
                if not agg.charge_postprocess(2):
                    break
                q, x = branch.curve
                if any(all(q[k, a ^ 1] == point.stuv[a ^ 1] for a in free)
                       and np.linalg.norm(point.xyz - x[k]) <= atol
                       and all(_axis_diff(q[k, a], point.stuv[a], a, ctx) <= ctx.ptol[a]
                               for a in range(4) if a not in free) for k in (0, -1)):
                    matched = True
                    break
        if not matched:
            raw.points.append(point)
            raw.unresolved_fiber = True
    if not raw.unresolved_fiber and not agg.postprocess_exhausted:
        agg.retire(REASON_PARAMETER_FIBER)


def _assemble_points(points, branches, ctx, atol, agg):
    """Wrap-aware destructive dedup, then the global on-branch filter
    (4*atol — the Bezier-level constant). If the postprocess cap fires
    mid-dedup, the unexamined remainder passes through undropped (honest:
    duplicates possible, REASON_POSTPROCESS_CAP already recorded).
    Membership is by object identity — SSXPoint holds ndarrays, so
    equality-based membership would raise."""
    kept = []
    for p in points:
        dup = False
        for q in kept:
            if not agg.charge_postprocess(1):
                break
            if _dup_stuv(p.stuv, q.stuv, p.xyz, q.xyz, ctx, atol):
                dup = True
                break
        if not dup:
            kept.append(p)

    if agg.postprocess_exhausted:
        kept_ids = {id(p) for p in kept}
        pool = kept + [p for p in points if id(p) not in kept_ids]
    else:
        pool = kept

    from mmcore.numeric.intersection.ssx._ssx_polyline import point_matches_polyline
    out = []
    for p in pool:
        on_branch = False
        pxyz = np.asarray(p.xyz, dtype=np.float64)
        parameters = [np.asarray(p.stuv, dtype=np.float64)]
        for axis in range(4):
            if not ctx.closed[axis] or ctx.spans[axis] <= 0.:
                continue
            coordinate = float(p.stuv[axis])
            if coordinate - ctx.lows[axis] <= 4.0*ctx.ptol[axis]:
                shift = ctx.spans[axis]
            elif ctx.highs[axis] - coordinate <= 4.0*ctx.ptol[axis]:
                shift = -ctx.spans[axis]
            else:
                continue
            alternate = []
            for candidate in parameters:
                candidate = candidate.copy()
                candidate[axis] += shift
                alternate.append(candidate)
            parameters.extend(alternate)
        for b in branches:
            xyz = np.asarray(b.curve[1], dtype=np.float64)
            if len(xyz) < 2:
                continue
            if not _bbox_overlap(pxyz[None, :], xyz, 4.0 * atol):
                continue
            if not agg.charge_postprocess(max(1, len(xyz)*len(parameters))):
                break
            stuv = np.asarray(b.curve[0], dtype=np.float64)
            mask = _seam_segment_mask(stuv, xyz, ctx, atol)
            if any(point_matches_polyline(
                    candidate, pxyz, stuv, xyz, 4.0*ctx.ptol, 4.0*atol,
                    segment_mask=mask) for candidate in parameters):
                on_branch = True
                break
        if not on_branch:
            out.append(p)
    return out


# ---------------------------------------------------------------------------
# Singularities: cross-pair dedup + branch_links recompute (L11/L12)
# ---------------------------------------------------------------------------

def _clouds_near_identical(a, b, s1, atol, agg):
    """cusp_curve near-duplicate: every sample of the smaller cloud lies
    within 2*atol (xyz, via surf1 evaluation) of some sample of the
    larger."""
    if a is None or b is None:
        return a is None and b is None
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    if len(small) == 0 or len(large) == 0:
        return len(small) == len(large)
    if not agg.charge_postprocess(len(small) + len(large)):
        return False
    def _xyz(cloud):
        return np.array([
            np.asarray(evaluate_nurbs_surface(
                s1, float(x[0]), float(x[1]), d_order=0)['S'],
                dtype=np.float64)
            for x in cloud])
    xs, xl = _xyz(small), _xyz(large)
    for p in xs:
        if float(np.min(np.linalg.norm(xl - p[None, :], axis=1))) \
                > 2.0 * atol:
            return False
    return True


def _recompute_branch_links(target_xyz, branches, atol, agg):
    """L11 vertex contract via L12 point-to-SEGMENT distance (mirrors the
    inline linker in _bez_ssx5's C1 pass): a branch links when its
    polyline passes within 4*atol; the link anchors at the nearer
    endpoint of the nearest segment."""
    links = []
    cost = sum(max(1, len(np.asarray(b.curve[1])) - 1) for b in branches)
    if not agg.charge_postprocess(max(1, cost)):
        return links
    target = np.asarray(target_xyz, dtype=np.float64)
    for bi, b in enumerate(branches):
        xyz = np.asarray(b.curve[1], dtype=np.float64)
        if len(xyz) < 2:
            continue
        if _dist_point_polyline(target, xyz) > 4.0 * atol:
            continue
        a, bseg = xyz[:-1], xyz[1:]
        ab = bseg - a
        den = np.einsum("ij,ij->i", ab, ab)
        den = np.where(den < 1e-30, 1e-30, den)
        tt = np.clip(
            np.einsum("ij,ij->i", target[None, :] - a, ab) / den,
            0.0, 1.0)
        dseg = np.linalg.norm(a + tt[:, None] * ab - target[None, :],
                              axis=1)
        kseg = int(dseg.argmin())
        k = (kseg if np.linalg.norm(xyz[kseg] - target)
             <= np.linalg.norm(xyz[kseg + 1] - target) else kseg + 1)
        links.append((bi, k))
    return links


def _mate_matches(a, b, ctx):
    """Mate-preimage match for self_intersection dedup: parametric-only
    (the mate shares the primary's xyz by construction, so xyz would not
    discriminate)."""
    if a is None or b is None:
        return a is None and b is None
    return all(_axis_diff(a[i], b[i], i, ctx) <= 4.0 * float(ctx.ptol[i])
               for i in range(4))


def _assemble_singularities(sings, branches, ctx, atol, agg, s1=None):
    """Cross-pair singularity dedup (per kind) + L11
    branch_links recompute against the final branch list."""
    kept = []
    for s in sings:
        dup = False
        for q in kept:
            if q.kind != s.kind or q.surface != s.surface:
                continue
            if not agg.charge_postprocess(1):
                break
            if s.kind == 'cusp_curve':
                if s1 is not None and _clouds_near_identical(
                        s.samples, q.samples, s1, atol, agg):
                    if s.samples is not None:
                        q.samples = np.unique(np.vstack((q.samples, s.samples)), axis=0)
                    dup = True
            else:
                if not _match_stuv(s.stuv, q.stuv, s.xyz, q.xyz,
                                   ctx, atol):
                    continue
                if (s.kind == 'self_intersection'
                        and not _mate_matches(s.stuv_mate, q.stuv_mate,
                                              ctx)):
                    continue
                dup = True
            if dup:
                break
        if not dup:
            kept.append(s)

    for s in kept:
        if s.kind == 'cusp_curve':
            continue
        s.branch_links = _recompute_branch_links(
            s.xyz, branches, atol, agg)
    return kept


# ---------------------------------------------------------------------------
# Overlap-region unification (spec: seam-rim dissolution + rim chaining,
# certification merged conservatively — no re-verification)
# ---------------------------------------------------------------------------

def _vertex_seam_tags(vertex_stuv, cuts_per_axis, ctx):
    """Set of (axis, cut) decomposition-seam bands this vertex lies in
    (within 4*ptol_axis of the cut coordinate)."""
    tags = set()
    for axis, cuts in enumerate(cuts_per_axis):
        tol = 4.0 * float(ctx.ptol[axis])
        for cut in cuts:
            if abs(float(vertex_stuv[axis]) - cut) <= tol:
                tags.add((axis, float(cut)))
    return frozenset(tags)


def _segment_seam_tags(v0, v1, cuts_per_axis, ctx):
    """Set of (axis, cut) decomposition-seam bands a SEGMENT lies in:
    BOTH endpoints within 4*ptol_axis of the cut coordinate."""
    tags = set()
    for axis, cuts in enumerate(cuts_per_axis):
        tol = 4.0 * float(ctx.ptol[axis])
        for cut in cuts:
            if (abs(float(v0[axis]) - cut) <= tol
                    and abs(float(v1[axis]) - cut) <= tol):
                tags.add((axis, float(cut)))
    return frozenset(tags)


def _split_rim_at_cut_bands(frag, cuts_per_axis, ctx):
    """Split one rim polyline into parts of CONSTANT segment seam-tag set.

    A per-pair rim loop may be a single polyline around the whole tile
    (several edges); dissolution is per shared edge, so each part must
    lie either fully on one set of seams or fully off them. Membership
    is per SEGMENT (both endpoints in the cut band): a vertex-based
    split is orientation-asymmetric at tile corners — the lone corner
    vertex touching a perpendicular cut splits a corner-at-start rim
    into a stub + remainder but leaves its corner-at-end partner whole,
    desynchronizing partner extents and blocking dissolution. Adjacent
    parts share their boundary vertex. Returns a list of _Frag parts
    (>= 1)."""
    stuv = frag.stuv
    n = len(stuv)
    if n < 2:
        return [frag]
    seg_tags = [_segment_seam_tags(stuv[k], stuv[k + 1], cuts_per_axis,
                                   ctx)
                for k in range(n - 1)]
    spans = []
    start = 0
    for k in range(1, n - 1):
        if seg_tags[k] != seg_tags[k - 1]:
            spans.append((start, k))
            start = k
    spans.append((start, n - 1))
    if len(spans) == 1:
        return [frag]
    return [_Frag(stuv=stuv[a:b + 1].copy(),
                  xyz=frag.xyz[a:b + 1].copy(),
                  kind='overlap', overlap=True)
            for a, b in spans]


def _part_seam_tags(frag, cuts_per_axis, ctx):
    """Seam membership of a rim part: the INTERSECTION of its vertices'
    tag sets (empty => off-seam, a true rim of the union)."""
    common = None
    for v in frag.stuv:
        t = _vertex_seam_tags(v, cuts_per_axis, ctx)
        common = t if common is None else (common & t)
        if not common:
            return frozenset()
    return common if common is not None else frozenset()


def _rims_are_partners(fa, fb, ctx, atol):
    """Same-locus test between seam rims of ADJACENT tiles: endpoints
    match crosswise (opposite raw orientation) OR parallel, and
    midpoints coincide (matching predicate). Raw polyline direction is
    sampler bookkeeping, not loop orientation: the per-pair rim sampler
    always emits edges in increasing local parameter (rev flags in the
    loop entries carry orientation), so two adjacent tiles' seam rims
    typically arrive PARALLEL even though their loops traverse the
    shared seam oppositely."""
    mid_a = len(fa.stuv) // 2
    mid_b = len(fb.stuv) // 2
    if not _match_stuv(fa.stuv[mid_a], fb.stuv[mid_b],
                       fa.xyz[mid_a], fb.xyz[mid_b], ctx, atol):
        return False
    cross = (_match_stuv(fa.stuv[0], fb.stuv[-1], fa.xyz[0], fb.xyz[-1],
                         ctx, atol)
             and _match_stuv(fa.stuv[-1], fb.stuv[0], fa.xyz[-1],
                             fb.xyz[0], ctx, atol))
    if cross:
        return True
    return (_match_stuv(fa.stuv[0], fb.stuv[0], fa.xyz[0], fb.xyz[0],
                        ctx, atol)
            and _match_stuv(fa.stuv[-1], fb.stuv[-1], fa.xyz[-1],
                            fb.xyz[-1], ctx, atol))


def _shoelace_area(poly2):
    p = np.asarray(poly2, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _merge_certifications(tiles):
    """Conservative certification merge: max residuals, summed
    n_samples, AND of orientation flags — no re-verification.
    orientation_consistent is inherited from the tiles (ANDed), not
    re-verified against the re-chained unified loops."""
    cert = {
        'boundary_resid_max': max(
            float(t.certification.get('boundary_resid_max', 0.0))
            for t in tiles),
        'interior_resid': max(
            float(t.certification.get('interior_resid', 0.0))
            for t in tiles),
        'n_samples': int(sum(
            int(t.certification.get('n_samples', 0)) for t in tiles)),
        'orientation_consistent': all(
            bool(t.certification.get('orientation_consistent', True))
            for t in tiles),
    }
    return cert


def _segment_enters_rect(p, q, lo, hi):
    """True iff segment p->q passes through the OPEN axis-aligned 2-D
    rect (lo, hi) (parametric clip; touching the boundary only is not
    entering)."""
    p = np.asarray(p, dtype=np.float64)
    d = np.asarray(q, dtype=np.float64) - p
    t0, t1 = 0.0, 1.0
    for k in range(2):
        if abs(d[k]) < 1e-30:
            if p[k] <= lo[k] or p[k] >= hi[k]:
                return False
        else:
            ta = (lo[k] - p[k]) / d[k]
            tb = (hi[k] - p[k]) / d[k]
            if ta > tb:
                ta, tb = tb, ta
            t0 = max(t0, ta)
            t1 = min(t1, tb)
            if t0 >= t1:
                return False
    return True


def _rect_inside_region_2d(lo, hi, loops, eps):
    """Sound containment of an axis-aligned rect in a loop-bounded
    region: center strictly inside (outer loop, outside holes), all four
    corners inside-or-near (the engine's 8*ptol site band), and no
    boundary segment entering the eps-SHRUNKEN open rect. With the
    boundary excluded from the shrunken rect, that connected rect lies
    in a single face of the arrangement, so center-inside certifies all
    of it; the eps collar stays within the near-band acceptance the
    engine itself applies to multiplicity sites."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    center = 0.5 * (lo + hi)
    if not (_point_in_polygon(center, loops[0])
            and not any(_point_in_polygon(center, h) for h in loops[1:])):
        return False
    for c in (lo, np.array([lo[0], hi[1]]),
              np.array([hi[0], lo[1]]), hi):
        inside = (_point_in_polygon(c, loops[0])
                  and not any(_point_in_polygon(c, h) for h in loops[1:]))
        near = min(_dist_point_polyline_2d(c, lp) for lp in loops) <= eps
        if not (inside or near):
            return False
    slo, shi = lo + eps, hi - eps
    if np.all(slo < shi):
        for lp in loops:
            for k in range(len(lp) - 1):
                if _segment_enters_rect(lp[k], lp[k + 1], slo, shi):
                    return False
    return True


def _retire_multiplicity_if_region_explained(raw, regions, ctx, agg):
    """Engine L28 rule lifted to the unified assembly: a pair-level
    `unresolved_multiplicity` whose WHOLE pair rect is interior to one
    unified region (both parameter planes, same region — the two-sided
    site rule) can only have its unexposed ambiguity site inside the
    region's certified 2-D C2 set — resolved by the region. Retire only
    when EVERY such pair rect is contained; any rect escaping all
    regions (case-14 class) or a starved containment check keeps the
    reason (honest: never retire on unverified evidence)."""
    if not (regions and raw.mult_rects
            and REASON_MULTIPLICITY in agg.reasons):
        return
    eps12 = 8.0 * max(float(ctx.ptol[0]), float(ctx.ptol[1]))
    eps34 = 8.0 * max(float(ctx.ptol[2]), float(ctx.ptol[3]))
    for rect in raw.mult_rects:
        cost = sum(len(lp) for reg in regions
                   for lp in reg.uv1_loops + reg.uv2_loops)
        if not agg.charge_postprocess(max(1, cost // 4)):
            return
        s0, s1, t0, t1, u0, u1, v0, v1 = rect
        if not any(
                _rect_inside_region_2d((s0, t0), (s1, t1),
                                       reg.uv1_loops, eps12)
                and _rect_inside_region_2d((u0, v0), (u1, v1),
                                           reg.uv2_loops, eps34)
                for reg in regions):
            return
    agg.retire(REASON_MULTIPLICITY)


def _assemble_regions(raw, stitched, ctx, atol, agg,
                      s_cuts, t_cuts, u_cuts, v_cuts):
    """Unify per-pair region tiles into one region per connected
    coincidence component; dissolve interior-seam rims; drop stitched
    overlap branches absorbed by a unified region's interior; retire
    pair-level multiplicity marks whose whole pair rect is region
    interior (engine L28 rule).

    Unified regions guarantee loop ORDERING (outer loop first, by |area|
    in the uv1 plane) but not winding direction; the per-tile
    passthrough path preserves the engine's outer-CCW/holes-CW winding,
    the multi-tile path does not re-normalize it (no current consumer
    reads winding — revisit before building region trimming on top)."""
    if not raw.tiles:
        return stitched, []

    cuts_per_axis = (s_cuts, t_cuts, u_cuts, v_cuts)
    n_tiles = len(raw.tiles)

    # --- (0) normalize: split rims at cut bands, rebuild tile loops ----
    split_ids = {}
    rims = []
    for rid, frag in enumerate(raw.rim_frags):
        parts = _split_rim_at_cut_bands(frag, cuts_per_axis, ctx)
        ids = []
        for part in parts:
            ids.append(len(rims))
            rims.append(part)
        split_ids[rid] = ids

    tiles_loops = []
    for tile in raw.tiles:
        loops = []
        for loop in tile.loops:
            entries = []
            for rid, rev in loop:
                ids = split_ids[rid]
                entries.extend(
                    (pid, rev)
                    for pid in (reversed(ids) if rev else ids))
            loops.append(entries)
        tiles_loops.append(loops)

    # tile index per (normalized) rim id
    tile_of_rim = {}
    for ti in range(n_tiles):
        for loop in tiles_loops[ti]:
            for rid, _rev in loop:
                tile_of_rim[rid] = ti

    # --- (a) seam-rim dissolution ------------------------------------
    seam_tags = {rid: _part_seam_tags(rims[rid], cuts_per_axis, ctx)
                 for rid in tile_of_rim}
    dissolved = set()
    tile_parent = list(range(n_tiles))

    def _tfind(x):
        while tile_parent[x] != x:
            tile_parent[x] = tile_parent[tile_parent[x]]
            x = tile_parent[x]
        return x

    def _tunion(a, b):
        ra, rb = _tfind(a), _tfind(b)
        if ra != rb:
            tile_parent[max(ra, rb)] = min(ra, rb)

    rim_ids = sorted(tile_of_rim)
    for ai in range(len(rim_ids)):
        ra = rim_ids[ai]
        if ra in dissolved or not seam_tags[ra]:
            continue
        for bi in range(ai + 1, len(rim_ids)):
            rb = rim_ids[bi]
            if rb in dissolved or tile_of_rim[ra] == tile_of_rim[rb]:
                continue
            if not (seam_tags[ra] & seam_tags[rb]):
                continue
            ta, tb = raw.tiles[tile_of_rim[ra]], raw.tiles[tile_of_rim[rb]]
            if ta.agreement != tb.agreement:      # spec (d): never merge
                continue
            if not agg.charge_postprocess(
                    max(1, len(rims[ra].stuv) // 4)):
                break
            if _rims_are_partners(rims[ra], rims[rb], ctx, atol):
                dissolved.update((ra, rb))
                _tunion(tile_of_rim[ra], tile_of_rim[rb])
                break

    # --- (b) per-component loop chaining ------------------------------
    components = {}
    for ti in range(n_tiles):
        components.setdefault(_tfind(ti), []).append(ti)

    final_rim_branches = []      # SSXBranch, appended after stitched
    final_regions = []

    def _tile_passthrough(ti):
        """Emit one tile verbatim (single-tile component or fallback)."""
        tile = raw.tiles[ti]
        loops_out = []
        uv1_loops, uv2_loops = [], []
        for loop in tiles_loops[ti]:
            entries = []
            parts = []
            for rid, rev in loop:
                bi = len(stitched) + len(final_rim_branches)
                final_rim_branches.append(SSXBranch(
                    curve=(rims[rid].stuv, rims[rid].xyz),
                    kind='overlap', overlap=True))
                entries.append((bi, rev))
                parts.append(rims[rid].stuv[::-1] if rev
                             else rims[rid].stuv)
            chained = np.concatenate(parts, axis=0)
            closed4 = np.concatenate([chained, chained[:1]], axis=0)
            loops_out.append(entries)
            uv1_loops.append(closed4[:, :2].copy())
            uv2_loops.append(closed4[:, 2:].copy())
        final_regions.append(SSXOverlapRegion(
            boundary=loops_out, uv1_loops=uv1_loops, uv2_loops=uv2_loops,
            normal_agreement=tile.agreement,
            interior_stuv=tile.interior_stuv,
            certification=dict(tile.certification)))

    for root in sorted(components):
        member_tiles = components[root]
        if len(member_tiles) == 1:
            _tile_passthrough(member_tiles[0])
            continue
        surviving = [rid for ti in member_tiles
                     for loop in tiles_loops[ti]
                     for rid, _rev in loop if rid not in dissolved]
        surv_frags = [rims[rid] for rid in surviving]
        rim_ctx = _DomainCtx(ctx.lows, ctx.highs, ctx.spans, ctx.ptol, (False,) * 4)
        chains = _build_chains(surv_frags, rim_ctx, atol, agg, kind_barrier=False)
        if not chains or not all(closed for _chain, closed in chains):
            # Rim chaining failed to close every loop — inconsistent
            # dissolution evidence. Fall back to honest per-tile output.
            for ti in member_tiles:
                _tile_passthrough(ti)
            continue
        loops_data = []
        for chain, _closed in chains:
            entries = []
            parts = []
            for li, flip in chain:
                rid = surviving[li]
                bi = len(stitched) + len(final_rim_branches)
                final_rim_branches.append(SSXBranch(
                    curve=(rims[rid].stuv, rims[rid].xyz),
                    kind='overlap', overlap=True))
                entries.append((bi, bool(flip)))
                parts.append(rims[rid].stuv[::-1] if flip
                             else rims[rid].stuv)
            chained = np.concatenate(parts, axis=0)
            closed4 = np.concatenate([chained, chained[:1]], axis=0)
            loops_data.append((entries, closed4))
        # outer loop = largest |shoelace area| in the uv1 plane
        loops_data.sort(
            key=lambda ld: -abs(_shoelace_area(ld[1][:, :2])))
        tiles_objs = [raw.tiles[ti] for ti in member_tiles]
        final_regions.append(SSXOverlapRegion(
            boundary=[entries for entries, _c4 in loops_data],
            uv1_loops=[c4[:, :2].copy() for _e, c4 in loops_data],
            uv2_loops=[c4[:, 2:].copy() for _e, c4 in loops_data],
            normal_agreement=tiles_objs[0].agreement,
            interior_stuv=tiles_objs[0].interior_stuv,
            certification=_merge_certifications(tiles_objs)))

    # --- (c) interior absorption of stitched overlap branches ---------
    def _inside_region(stuv_path, region):
        p12 = 8.0 * max(float(ctx.ptol[0]), float(ctx.ptol[1]))
        p34 = 8.0 * max(float(ctx.ptol[2]), float(ctx.ptol[3]))

        def _half(pt2, loops, bar):
            inside = (_point_in_polygon(pt2, loops[0])
                      and not any(_point_in_polygon(pt2, h)
                                  for h in loops[1:]))
            near = min(_dist_point_polyline_2d(pt2, lp)
                       for lp in loops) <= bar
            return inside or near

        for x in stuv_path:
            if not (_half(x[:2], region.uv1_loops, p12)
                    and _half(x[2:], region.uv2_loops, p34)):
                return False
        return True

    kept_stitched = []
    for b in stitched:
        absorbed = False
        if b.kind == 'overlap' and final_regions:
            stuv_path = np.asarray(b.curve[0], dtype=np.float64)
            if agg.charge_postprocess(max(1, len(stuv_path))):
                absorbed = any(_inside_region(stuv_path, reg)
                               for reg in final_regions)
        if not absorbed:
            kept_stitched.append(b)

    # dropping stitched branches shifts rim base indices — rebuild refs
    shift = len(kept_stitched) - len(stitched)
    if shift != 0:
        for reg in final_regions:
            reg.boundary = [[(bi + shift, rev) for bi, rev in loop]
                            for loop in reg.boundary]

    # --- (d) multiplicity retirement (engine L28 rule; see helper) ----
    _retire_multiplicity_if_region_explained(raw, final_regions, ctx, agg)
    return kept_stitched + final_rim_branches, final_regions


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _candidate_pairs(first, second, atol):
    def boxes(patches):
        controls = np.stack([p.control_points.reshape(-1, 3) for p in patches])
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
    for axis in range(3):
        mask &= a[:, None, axis] <= d[:, axis]
        mask &= b[:, None, axis] >= c[:, axis]
    i, j = np.nonzero(mask)
    return list(zip(i.tolist(), j.tolist()))


def nurbs_ssx(surf1, surf2, atol=1e-3, **kwargs) -> dict:
    """NURBS x NURBS surface intersection over bez_ssx v5.

    See the module docstring for the contract; expert knobs and their
    aggregate semantics are in the spec's "Expert knobs" table.
    """
    _reject_unknown_kwargs("nurbs_ssx", kwargs, _ALLOWED_KWARGS)
    s1 = _as_surface_tuple(surf1)
    s2 = _as_surface_tuple(surf2)
    from mmcore.numeric.intersection.ssx._ssx_input import balance_weights, validate_control_data
    for index, surface in enumerate((s1, s2), 1):
        validate_control_data(surface.control_points, surface.weights,
                              context=f'nurbs_ssx surface {index}')
    atol = float(atol)
    s1 = s1._replace(weights=balance_weights(s1.weights, s1.weights))
    s2 = s2._replace(weights=balance_weights(s2.weights, s2.weights))
    rational = _is_rational(s1) or _is_rational(s2)
    ctx = _domain_ctx(s1, s2, atol)

    patches1 = decompose_surface(s1, "uv")
    patches2 = decompose_surface(s2, "uv")

    candidates = _candidate_pairs(patches1, patches2, atol)

    agg = _make_aggregate(kwargs, len(candidates))
    # Keep the existing AABB selection and candidate-scaled allowances.
    # Stronger padded hull bounds save whole Bezier solves without
    # reducing the resources available to their surviving geometry.
    if (agg.remaining_cells > 0 and agg.remaining_csx_calls > 0
            and agg.remaining_output_items > 0):
        candidates = _filter_patch_pairs(patches1, patches2, candidates, atol)
    forward = {k: kwargs[k] for k in _FORWARD_KWARGS if k in kwargs}

    raw = _RawResults()
    for k, (i, j) in enumerate(candidates):
        if (agg.remaining_cells <= 0 or agg.remaining_csx_calls <= 0
                or agg.remaining_output_items <= 0):
            agg.mark(REASON_WORK_BUDGET)
            break
        p1, p2 = patches1[i], patches2[j]
        if rational:
            P1 = to_homogeneous_2d(p1.control_points, p1.weights)
            P2 = to_homogeneous_2d(p2.control_points, p2.weights)
        else:
            P1 = np.ascontiguousarray(p1.control_points, dtype=np.float64)
            P2 = np.ascontiguousarray(p2.control_points, dtype=np.float64)
        _pair_cells, _pair_csx, _pair_out = _per_pair_allowance(
            agg, len(candidates) - k)
        result = bez_ssx(
            P1, P2, atol=atol, rational=rational,
            max_cells=_pair_cells,
            max_csx_calls=_pair_csx,
            max_output_items=min(_pair_out,
                                 agg.remaining_output_items),
            **forward)
        agg.consume(result)
        rect = _pair_rect(p1, p2)
        if REASON_MULTIPLICITY in (
                (result.get('status', {}) or {}).get('reasons', []) or []):
            raw.mult_rects.append(rect)
        _collect_pair(raw, result, rect, pair=(i, j))

    # Interior decomposition cut coordinates per stuv axis (for Task 5's
    # seam-rim classification).
    def _cuts(patches, side):
        vals = set()
        for p in patches:
            (a0, a1), (b0, b1) = p.interval()
            vals.update((a0, a1) if side == 0 else (b0, b1))
        lo = min(vals) if vals else 0.0
        hi = max(vals) if vals else 1.0
        return tuple(sorted(v for v in vals if lo < v < hi))

    s_cuts, t_cuts = _cuts(patches1, 0), _cuts(patches1, 1)
    u_cuts, v_cuts = _cuts(patches2, 0), _cuts(patches2, 1)

    stitched = _assemble_branches(raw.frags, ctx, atol, agg, raw.junctions)
    branches, regions = _assemble_regions(
        raw, stitched, ctx, atol, agg, s_cuts, t_cuts, u_cuts, v_cuts)
    _attach_fibers(raw, (s1, s2), branches, ctx, atol, agg)
    points = _assemble_points(raw.points, branches, ctx, atol, agg)
    singularities = _assemble_singularities(
        raw.singularities, branches, ctx, atol, agg, s1=s1)

    out = {
        'branches': branches,
        'points': points,
        'singularities': singularities,
        'overlap_regions': regions,
    }
    out.update(agg.result_fields())
    return out
