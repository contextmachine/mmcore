"""Fresh evaluation of a candidate peak in the original CAD library."""

import numpy as np

from . import engines as en
from .fixtures import surface_case, load
from .records import write


def evaluate(out, engine, key):
    """Run in the binding's own interpreter, which may have no SciPy."""
    en.init(engine)
    data = surface_case(key)
    pair = en.prepare(engine, [en.arrays(s) for s in data["surfaces"]])
    where = out / "checks" / f"{key}.{engine}"
    trial = load(where / "peak.json")
    i = trial["branch"]
    if engine.startswith("sm"):
        n = 65537
        res = en.sm.ssx(*pair, approx_tol=None if engine == "smdef" else data["tol"], n_samples=n)
        curve = res["curves"][i]
        j = round(trial["normalized_t"] * (n - 1))
        t = j / (n - 1)
        p = curve["xyz"]["samples"][j]
        estimate = curve["deviation"]
    else:
        job, ls, _ = en.call(engine, pair, data["tol"])
        t = trial["normalized_t"]
        p = ls[i][1].Value(trial["parameter"]).Coord()
        estimate = job.TolReached3d()
    write(where / "native.json", dict(t=t, point=p, estimate=estimate))


def confirm(run, key, engine, raw, surfaces, probe):
    from .geometry import Curve, norm

    w = max(probe["points"], key=lambda x: x["upper"])
    i = w["branch"]
    j = w["operand"]
    s = surfaces[j]
    where = run.out / "checks" / f"{key}.{engine}"
    write(where / "peak.json", w)
    run.launch(f"recheck-{key}-{engine}", engine, "native", key)
    direct = load(where / "native.json")
    p = np.asarray(direct["point"])
    t = direct["t"]
    reconstructed = Curve(raw["curves"][i]["xyz"]).at(np.array([t]))[0]
    delta = norm(p - reconstructed)
    if delta > 1e-7:
        raise ValueError(f"{key} {engine}: native reconstruction error {delta}")
    u0 = (np.array(w["uv"]) - s.lo) / s.span
    dist, uv = s.solve(p[None, :], u0[None, :])
    dist = dist[0]
    guard = dist * (1.0 - 2.0e-5) - 128 * s.eps
    lower, it = s.lower(p, uv[0], guard, cap=20000) if guard > 0 else (0, 0)
    if lower == 0 and dist > 0:
        lower, it = s.lower(p, uv[0], dist * 0.99)
    return dict(
        solver_estimate=direct["estimate"],
        point=p,
        component=i,
        operand=j,
        normalized_parameter=t,
        error_vs_reconstruction=delta,
        lower=lower,
        upper=dist,
        source_uv=s.lo + s.span * uv[0],
        boxes=it,
    )
