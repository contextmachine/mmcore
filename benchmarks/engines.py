"""NURBS interchange and native result extraction. The timing boundary is call()."""

import os
import sys
from pathlib import Path

import numpy as np

from .fixtures import ROOT


def init(engine):
    global mm, mm_eval, mm_csx, mm_ccx, ns, nc, sm, Geom, GeomInt, GeomAPI, gp, TColgp, TColStd
    if engine == "mm":
        from mmcore.numeric.intersection.ssx import nurbs_ssx
        from mmcore.numeric.intersection.csx import nurbs_csx
        from mmcore.numeric.intersection.ccx import nurbs_ccx
        from mmcore.nurbs._nurbs_eval import NURBSSurfaceTuple, NURBSCurveTuple, evaluate_nurbs_surface
        from mmcore.nurbs import _core

        if not Path(_core.__file__).resolve().is_relative_to(ROOT / "mmcore"):
            raise RuntimeError(
                "Build this checkout's native modules with the project interpreter before benchmarking."
            )
        mm, mm_eval, ns, nc, mm_csx, mm_ccx = (
            nurbs_ssx,
            evaluate_nurbs_surface,
            NURBSSurfaceTuple,
            NURBSCurveTuple,
            nurbs_csx,
            nurbs_ccx,
        )
    if engine.startswith("sm"):
        if os.environ.get("SMLIB_PYEXT_LIB"):
            sys.path.insert(0, os.environ["SMLIB_PYEXT_LIB"])
        from importlib.util import find_spec

        if find_spec("_mmcore_bench_smlib"):
            import _mmcore_bench_smlib as sm
        else:
            import _smlib_bridge as sm

        if os.environ.get("SMLIB_PYEXT_LIB") and not Path(sm.__file__).resolve().is_relative_to(
            Path(os.environ["SMLIB_PYEXT_LIB"]).resolve()
        ):
            raise RuntimeError("SMLIB_PYEXT_LIB does not contain a compatible benchmark adapter")
    if engine.startswith("oc"):
        from OCC.Core import Geom, GeomInt, GeomAPI, gp, TColgp, TColStd


def arrays(s):
    return {k: np.ascontiguousarray(v, float) if isinstance(v, list) else v for k, v in s.items()}


def smlib_surface(s):
    w = s["weights"]
    return dict(
        control_points=s["control_points"],
        weights=w if not np.all(w == 1) else None,
        knots_u=s["knot_u"],
        knots_v=s["knot_v"],
        degree_u=s["order_u"] - 1,
        degree_v=s["order_v"] - 1,
    )


def occ_knots(k):
    vals, mults = np.unique(k, return_counts=True)
    t = TColStd.TColStd_Array1OfReal(1, len(vals))
    m = TColStd.TColStd_Array1OfInteger(1, len(vals))
    for i, (v, n) in enumerate(zip(vals, mults), 1):
        t.SetValue(i, float(v))
        m.SetValue(i, int(n))
    return t, m


def occ_surface(s):
    cp = s["control_points"]
    w = s["weights"]
    nu, nv, _ = cp.shape
    p = TColgp.TColgp_Array2OfPnt(1, nu, 1, nv)
    wt = TColStd.TColStd_Array2OfReal(1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            p.SetValue(i + 1, j + 1, gp.gp_Pnt(*cp[i, j]))
            wt.SetValue(i + 1, j + 1, float(w[i, j]))
    u, mu = occ_knots(s["knot_u"])
    v, mv = occ_knots(s["knot_v"])
    args = [p, wt] if not np.all(w == 1) else [p]
    return Geom.Geom_BSplineSurface(*args, u, v, mu, mv, s["order_u"] - 1, s["order_v"] - 1)


def prepare(e, ss):
    if e == "mm":
        return tuple(ns(**s) for s in ss)
    if e.startswith("sm"):
        return tuple(smlib_surface(s) for s in ss)
    if e.startswith("oc"):
        return tuple(occ_surface(s) for s in ss)
    raise ValueError(e)


def validate(e, pair, data):
    diffs = []
    for s, ref in zip(pair, data["tests"]):
        uv = np.array(ref["uv"])
        if e == "mm":
            points = np.array([mm_eval(s, u, v, d_order=0)["S"] for u, v in uv])
        elif e.startswith("sm"):
            points, _ = sm.surface_eval(**s, uv=uv)
        else:
            points = np.array([s.Value(u, v).Coord() for u, v in uv])
        err = np.linalg.norm(points - np.array(ref["xyz"]), axis=1)
        diffs.append(float(np.max(err)))
        if not np.isfinite(points).all() or max(err) >= 1e-7:
            raise ValueError(f"{e} surface conversion error {diffs}")
    return diffs


def call(e, pair, tol):
    if e == "mm":
        return mm(*pair, atol=tol)
    if e.startswith("sm"):
        return sm.ssx(*pair, approx_tol=None if e == "smdef" else tol, n_samples=2)
    if e == "ocapi":
        job = GeomAPI.GeomAPI_IntSS(*pair, tol)
    else:
        job = GeomInt.GeomInt_IntSS(*pair, tol, True, True, True)
    if not job.IsDone():
        return (job, [], [])
    # Materialize native handles, excluding any sampling for the audit.
    lines = []
    for i in range(1, job.NbLines() + 1):
        a, b = None, None
        if e != "ocapi":
            if job.HasLineOnS1(i):
                a = job.LineOnS1(i)
            if job.HasLineOnS2(i):
                b = job.LineOnS2(i)
        lines.append(("line", job.Line(i), a, b))
    pts = []
    if e != "ocapi":
        for i in range(1, job.NbBoundaries() + 1):
            lines.append(("boundary", job.Boundary(i), None, None))
        for i in range(1, job.NbPoints() + 1):
            pts.append(job.Point(i).Coord())
    return job, lines, pts


def occ_curve(c):
    if c is None:
        return None
    lo, hi = c.FirstParameter(), c.LastParameter()
    assert np.isfinite([lo, hi]).all() and max(abs(lo), abs(hi)) < 1e50, (lo, hi)
    from OCC.Core import Geom2d

    def cast(v):
        name = v.DynamicType().Name()
        cls = getattr(Geom2d if name.startswith("Geom2d_") else Geom, name, None)
        return cls.DownCast(v) if cls is not None and hasattr(cls, "DownCast") else v

    basis = cast(c)
    while hasattr(basis, "BasisCurve"):
        basis = cast(basis.BasisCurve())
    d = dict(interval=[lo, hi], native=c.DynamicType().Name(), kind="other", closed=bool(c.IsClosed()))
    if hasattr(basis, "NbPoles") and hasattr(basis, "NbKnots") and not basis.IsPeriodic():
        d.update(
            kind="bspline",
            degree=basis.Degree(),
            knots=[
                basis.Knot(i) for i in range(1, basis.NbKnots() + 1) for _ in range(basis.Multiplicity(i))
            ],
            control_points=[basis.Pole(i).Coord() for i in range(1, basis.NbPoles() + 1)],
            weights=[basis.Weight(i) for i in range(1, basis.NbPoles() + 1)],
        )
    n = 33 if d["kind"] == "bspline" else 4097
    d["samples"] = [c.Value(float(t)).Coord() for t in np.linspace(lo, hi, n)]
    return d


def summary(e, r):
    if e == "mm":
        return dict(
            ok=r["complete"],
            reasons=r["status"]["reasons"],
            branches=len(r["branches"]),
            points=len(r["points"]),
            regions=len(r["overlap_regions"]),
            singularities=len(r["singularities"]),
        )
    if e.startswith("sm"):
        return dict(ok=r["status"] == 1000, status=r["status"], branches=len(r["curves"]))
    job, ls, pts = r
    if not job.IsDone():
        return dict(ok=False)
    return dict(
        ok=True, branches=len(ls), points=len(pts), boundaries=sum(row[0] == "boundary" for row in ls)
    )


def materialize(e, r, pair, tol):
    out = summary(e, r)
    if e == "mm":
        out.update(
            curves=[
                dict(
                    type=b.kind,
                    closed=b.closed,
                    xyz=dict(kind="polyline", samples=b.curve[1]),
                    stuv=b.curve[0],
                )
                for b in r["branches"]
            ],
            isolated=[p.xyz for p in r["points"]],
            nodes=[dict(kind=n.kind, xyz=n.xyz, stuv=n.stuv) for n in r["singularities"]],
        )
    if e.startswith("sm"):
        n = 4097 if any(c["xyz"]["kind"] == "other" and c["type"] != "touching" for c in r["curves"]) else 33
        aux = sm.ssx(*pair, approx_tol=None if e == "smdef" else tol, n_samples=n)
        assert summary(e, r) == summary(e, aux)
        for before, after in zip(r["curves"], aux["curves"]):
            assert before["type"] == after["type"]
            assert np.allclose(
                before["xyz"]["samples"], after["xyz"]["samples"][[0, -1]], rtol=0, atol=1.0e-8
            )
        out.update(curves=aux["curves"], isolated=[], domains=aux["domains"])
    if e.startswith("oc"):
        job, ls, pts = r
        out.update(
            curves=[
                dict(
                    type=kind, closed=bool(c.IsClosed()), xyz=occ_curve(c), uv1=occ_curve(a), uv2=occ_curve(b)
                )
                for kind, c, a, b in ls
            ],
            isolated=pts,
        )
        if e != "ocapi" and job.IsDone():
            out["tol_reached"] = job.TolReached3d()
    return out
