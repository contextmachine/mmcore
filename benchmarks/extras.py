"""Full protocol checks requiring more than one case or engine."""

import numpy as np

from . import engines, fitting, rhino, seam, topology
from .fixtures import inputs, surface_case
from .geometry import Surface
from .records import write
from .ssx import read_raw


def edge_contact(out, peers):
    """Check case 16's boundary independently from the SSX classification."""
    engines.init("mm")
    case = surface_case("n1611")
    a, b = [engines.ns(**engines.arrays(s)) for s in case["surfaces"]]

    def boundary(s, k):
        return engines.nc(
            order=s.order_u,
            knot=s.knot_u,
            control_points=s.control_points[:, k, :].copy(),
            weights=s.weights[:, k].copy(),
        )

    edge0, edge11 = boundary(a, -1), boundary(b, 0)
    hits, _, ccx = engines.mm_ccx(edge0, edge11, tol=case["tol"])
    isolated, _, csx = engines.mm_csx(edge0, b, tol=case["tol"])
    result = dict(
        ccx_complete=ccx["complete"],
        csx_complete=csx["complete"],
        ccx=(
            [
                dict(cert=str(h["certification"]), dmin=h["d_min"], point=h["point"], u=h["u"], v=h["v"])
                for h in hits
            ]
            if hits is not None
            else []
        ),
        csx=[
            dict(t=h["t"], point=h["point"], cert=h.get("certification"), dmin=h.get("d_min"))
            for h in isolated or []
        ],
    )
    if "sm" in peers:
        points = []
        for c in read_raw(out, "n1611", "sm")["curves"]:
            if c["type"] != "touching":
                continue
            p = np.array(c["xyz"]["samples"][0])
            distances = []
            for surface in map(Surface, case["surfaces"]):
                ds, q = surface.distance(p[None, :])
                distances.append(dict(distance=ds[0], uv=q[0] * surface.span + surface.lo))
            points.append(dict(xyz=p, distances=distances))
        result["touching"] = points
    return result


def run_suite(run, report, standalone=False):
    """Keep probes and experimental fits out of the timings of the native APIs."""
    out = run.out
    checks = {}
    if "mm" in run.engines:
        print("Checking the case 16 edges and interpolated sections", flush=True)
        checks["edge16"] = edge_contact(out, run.engines)
        if "rhino3dm" in run.engines:
            run.launch("rhino-transfer", "rhino3dm", "rhino")
            checks["rhino19"] = rhino.evaluate(out)
        keys = (
            "n19",
            "n19fine",
            "n3",
            "n1611",
            "n1612",
            "n1621",
            "n1622",
            "n1631",
            "section",
            "n11",
            "n1",
            "n2",
        )
        checks["interpolated"] = {key: fitting.interpolate(out, key) for key in keys}
        peers = [e for e in ("sm", "oc", "smdef") if e in report["ssx"]["n19"]["results"]]
        if peers:
            checks["seam"] = {key: seam.compare(out, key, peers) for key in ("n19", "n19fine", "n19swap")}
            checks["coverage"] = {}
            for key in (*keys, "n19swap", "n19_trans", "n19_rev", "n4", "n7", "b11"):
                source = read_raw(out, key, "mm")
                checks["coverage"][key] = {
                    e: topology.compare(source, read_raw(out, key, e))
                    for e in peers
                    if e in report["ssx"][key]["results"]
                }
        if "sm" in peers:
            print("Matching spline degrees, pole counts and open endpoints", flush=True)
            checks["paired-fit"] = {
                k: fitting.paired_fit(out, k, peers) for k in ("n19", "n19fine", "n19swap")
            }
            checks["transfer"] = {
                q["name"]: fitting.transfer(out, q["name"]) for q in inputs()["main"] if q["name"] != "n10"
            }
    if standalone:
        from .smlib_check import direct

        checks["direct-smlib"] = direct(run, report)
    write(out / "checks" / "extras.json", checks)
    return checks
