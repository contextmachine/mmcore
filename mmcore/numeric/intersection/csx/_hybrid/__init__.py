from collections import Counter, OrderedDict

import numpy as np

from mmcore.numeric._bezier_common import _COLLAPSE_EPS, eval_curve, eval_surface, geometry_collapsed
from . import exact, plane, refine, stationary
from .native import REASONS, Target, has_resolved_component, homogeneous


def _records(c, s, atol, route, roots, spans, spent):
    def witness(t, u, v):
        if not all(0.0 <= x <= 1.0 for x in (t, u, v)):
            raise exact.Unknown
        point = eval_curve(c, t, rational=True)
        surface = eval_surface(s, u, v, rational=True)
        distance = float(np.linalg.norm(point - surface))
        if not distance <= atol:
            raise exact.Unknown
        return point, distance

    isolated = []
    overlaps = []
    for first, last in spans or ():
        witness(*first)
        witness(*last)
        overlaps.append(
            dict(
                t_range=(first[0], last[0]),
                u_range=(first[1], last[1]),
                v_range=(first[2], last[2]),
                certification="exact",
                overlap_endpoints=[],
                boundary_zeros=[],
            )
        )
    for (t, u, v), multiplicity in roots:
        pt, gap = witness(t, u, v)
        point = dict(t=float(t), u=float(u), v=float(v), point=pt)
        if route == "roundoff" or (route in ("interval", "affine-plane") and any(x in (0.0, 1.0) for x in (t, u, v))):
            point.update(certification="tolerance", d_min=gap)
        if route == "stationary" and not isolated:
            point["classification"] = "tangent"
        if multiplicity:
            point["eliminant_multiplicity"] = multiplicity
        isolated.append(point)
    isolated.sort(key=lambda z: (z["t"], z["u"], z["v"]))
    return dict(
        isolated=isolated,
        overlaps=overlaps,
        parameter_fibers=[],
        boundary_topology_complete=True,
        budget_exhausted=False,
        cells_processed=spent,
        truncation_cause=None,
        unresolved_obligations_complete=True,
    )


def _triples(items):
    return [(tuple(v[:3]), None) for v in items]


class CSXContext:
    def __init__(self, field="quadric", *, cache_size=32, probe_limit=512, projected=True,
                 endpoints=True, retry_interior=False):
        if isinstance(field, str):
            if field not in ("quadric", "none"):
                raise ValueError("Unknown implicit filter")
            self.degree = 2 if field == "quadric" else 0
        else:
            from mmcore.implicit._bezier_evaluator import BezierImplicit

            if not isinstance(field, BezierImplicit) or not 1 <= field.report.degree <= 12:
                raise ValueError("Expected a BezierImplicit of degree 1 to 12")
            self.degree = field.report.degree
        self.field = field
        self.projected = projected
        self.endpoints = endpoints
        self.retry_interior = retry_interior
        self.cache_size = max(0, int(cache_size))
        self.probe_limit = max(0, int(probe_limit))
        self.targets = OrderedDict()
        self.edge_contacts = OrderedDict()
        self.counters = Counter()
        self.last = {}

    def _target(self, s, tol):
        if self.cache_size:
            key = (s.shape, tol, self.field, s.tobytes())
            target = self.targets.get(key)
            if target is not None:
                self.counters["reuse"] += 1
                self.targets.move_to_end(key)
                return target
        target = Target(s, tol, self.field)
        self.counters["preparations"] += 1
        if self.cache_size:
            self.targets[key] = target
            if len(self.targets) > self.cache_size:
                self.targets.popitem(last=False)
        return target

    def finish(self, result):
        route = self.last.get("route", "pp")
        self.last.update(route=route, charged=result["cells_processed"])
        self.counters["calls"] += 1
        self.counters["route_" + route] += 1
        self.counters["charged"] += result["cells_processed"]
        return result

    def _fallback(self, reason):
        self.last["fallback"] = reason
        self.counters["fallback_" + reason] += 1
        return None

    def _retry(self, c, s, atol, target, stats, proof, cap, isoline):
        try:
            return exact.solve(c, s, proof)
        except exact.Unknown:
            pass
        try:
            return plane.affine(c, s, atol, proof)
        except exact.Unknown:
            if stats["axis"] != -1 or stats["owner"] != 0:
                raise
        proposal = stationary.propose(c, s, stats["stop"], proof)
        try:
            anchor = stationary.candidate(c, s, proposal, proof)
        except exact.Unknown:
            anchor = None
        if anchor is None:
            items, trial = refine.isolate(c, s, target, stats, proof, cap, 2 * self.probe_limit,
                                          projected=self.projected, endpoints=self.endpoints)
        else:
            items, trial = target.test(
                c, projected=self.projected, endpoints=self.endpoints,
                limit=min(proof.remaining, 2 * self.probe_limit), cap=cap, _anchor=anchor)
            proof.take(trial["work"])
        route = "stationary" if anchor is not None else "recenter"
        self.last[route] = trial
        if items is None or (anchor is not None and not len(items)):
            raise exact.Unknown
        roots = _triples(items)
        if not roots and route == "recenter" and stationary.within_input_roundoff(c, s, proposal, proof, isoline):
            return [(tuple(proposal), None)], None, "roundoff"
        return roots, None, route

    def interior(self, C, S, atol, rational, cells, cap, known, radii):
        """Retry the equation search once PP has accounted for the CAD boundary.

        A boundary rejection of the initial hybrid query says little about
        the interior. Here only the roots of C(t) - S(u,v) remain. A failed
        attempt is charged but contributes no partial set of roots.
        """
        if (self.last.get("fallback") not in ("boundary", "unresolved", "work")
                or cap <= 0 or cells.remaining < 3 * self.probe_limit):
            return None
        c, s = homogeneous(C, 2, rational), homogeneous(S, 3, rational)
        resolved = next(((p["t"], p["u"], p["v"], *radii) for p in known
                         if p["t"] in (0., 1.) and p.get("certification") != "tolerance"), None)
        work = exact.Work(min(cells.remaining // 3, 8 * self.probe_limit))
        options = dict(cad=False, projected=self.projected, depth=32, _resolved=resolved)
        limit = min(work.remaining, 3 * self.probe_limit)
        try:
            target = self._target(s, float(atol))
            items, stats = target.test(c, limit=limit, cap=cap, **options)
            work.take(stats["work"])
            if items is None and REASONS[stats["reason"]] == "unresolved" and stats["axis"] == -1:
                items, stats = refine.isolate(c, s, target, stats, work, cap, limit, **options)
            if items is None:
                return None
            work.take(len(items))
            return items
        except (exact.Exhausted, exact.Unknown, ArithmeticError):
            return None
        finally:
            cells.spend(work.processed)

    def probe(self, C, S, atol, rational, cells, cap, isoline=None):
        c = homogeneous(C, 2, rational)
        s = homogeneous(S, 3, rational)
        if not (2 <= min(len(c), *s.shape[:2]) and max(len(c), *s.shape[:2]) <= 9):
            return self._fallback("degree")
        if not has_resolved_component(c, _COLLAPSE_EPS) and geometry_collapsed(c[:, :3] / c[:, 3:]):
            return self._fallback("fiber")
        count = s.shape[0] * s.shape[1]
        setup = 1 + (len(c) + count) // 8
        if self.degree:
            setup += max(1, (count * (self.degree + 1) ** 3) // 32)
        reserve = min(cells.remaining // 3, self.probe_limit)
        if reserve <= setup + 2:
            return self._fallback("preflight")
        cells.spend(setup)
        try:
            target = self._target(s, float(atol))
            items, stats = target.test(
                c,
                projected=self.projected,
                endpoints=self.endpoints,
                limit=reserve - setup,
                cap=cap,
            )
        except ArithmeticError:
            return self._fallback("frame")
        cells.spend(stats["work"])
        self.last = stats
        for key in ("visited", "faces", "steps", "clips", "splits"):
            self.counters[key] += stats[key]
        if stats["empty"]:
            self.counters["empty_box" if stats["empty"] == 1 else "empty_field"] += 1
        if items is not None:
            roots, spans, route = _triples(items), None, "interval"
        else:
            reason = REASONS[stats["reason"]]
            if reason not in ("boundary", "unresolved", "work") or (reason == "work" and stats["axis"] != -1):
                return self._fallback(reason)
            proof = exact.Work(min(cells.remaining // 3, 4096))
            try:
                roots, spans, route = self._retry(c, s, atol, target, stats, proof, cap, isoline)
            except (exact.Exhausted, exact.Unknown, ArithmeticError):
                return self._fallback(reason)
            finally:
                cells.spend(proof.processed)
            if reason == "boundary" and not spans and not roots:
                return self._fallback("boundary")
        if len(roots) + len(spans or ()) > cap:
            return self._fallback("output")
        try:
            result = _records(c, s, atol, route, roots, spans, cells.processed)
        except exact.Unknown:
            return self._fallback("representative")
        self.last["route"] = route
        return result
