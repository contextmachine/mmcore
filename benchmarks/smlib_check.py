"""Optional binding-independent comparison. Requires the USD BRep headers and libraries."""

import os
from pathlib import Path
import subprocess

import numpy as np
from .csx import modify, neutral, VARIANTS
from .fixtures import SUITE, inputs, surface_case, load, replay
from .geometry import Curve, norm
from .ssx import read_raw


def compile_helper(folder):
    include = Path(os.environ["USD_BREP_ROOT"]).expanduser().resolve() / "source"
    lib = Path(os.environ["SMLIB_PYEXT_LIB"]).expanduser().resolve()
    app = folder / "direct_smlib"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-DNOMINMAX",
            "-DSM_GRAPHICS_CALLBACKS=1",
            "-O2",
            "-I" + str(include / "SM_API/inc"),
            "-I" + str(include / "SMLib/inc"),
            str(SUITE / "direct_smlib.cpp"),
            "-L" + str(lib),
            "-Wl,-rpath," + str(lib),
            "-lSM_API",
            "-lSMLib",
            "-o",
            str(app),
        ],
        check=True,
    )
    return app


def shape(d):
    values = []
    for q in (["_u", "_v"] if "order_u" in d else [""]):
        knots, mult = np.unique(d["knot" + q], return_counts=True)
        values.extend([d["order" + q] - 1, len(knots)])
        for k, m in zip(knots, mult):
            values.extend([float(k), int(m)])
    pts = np.column_stack([np.asarray(d["control_points"]).reshape(-1, 3), np.ravel(d["weights"])])
    return " ".join(map(str, values + [len(pts)] + pts.ravel().tolist()))


def execute(app, mode, tol, t, s, v):
    body = " ".join([mode, str(tol), str(t), shape(s), shape(v)]) + "\n"
    val = subprocess.check_output([str(app)], text=True, input=body, timeout=120)
    lines = val.splitlines()
    assert lines[-1] == "done"
    return [l.split() for l in lines[:-1]]


def direct(run, report):
    app = compile_helper(run.out)
    demo = inputs()["examples"]
    reference = report["csx"]["engines"]["sm"]["batches"]
    out = dict(csx={}, ssx={})
    for key, grp in demo.items():
        info = []
        for d, r in zip(grp, reference[key]["answers"], strict=True):
            rows = execute(app, "csx", d["tol"], 0.5, d["s"], d["c"])
            assert len(rows) == len(r["points"]) + 2 * len(r["ranges"])
            delta = []
            idx = [0, 0]
            details = []
            for kind, i, j, *values in rows:
                t, u, v, *xyz = map(float, values)
                if kind == "span":
                    target = r["ranges"][idx[1]][int(j)]
                    idx[1] += int(j)
                else:
                    target = r["points"][idx[0]]
                    idx[0] += 1
                delta.append(norm(np.array(target) - [t, u, v]))
                details.append(
                    dict(
                        kind=kind,
                        i=int(i),
                        end=int(j),
                        params=[t, u, v],
                        curve=xyz[:3],
                        surface=xyz[3:],
                        gap=norm(np.array(xyz[:3]) - xyz[3:]),
                    )
                )
            assert max(delta, default=0) < 1e-8
            info.append(details)
        out["csx"][key] = info
    for key in (
        "n19",
        "n3",
        "n18offset",
        "n18s3",
        "gnested_circles",
        "gnearby_circles",
        "gnearby_circles_z64",
        "ring",
    ):
        d = surface_case(key)
        t = report["ssx"][key]["results"]["sm"].get("native_check", {}).get("normalized_parameter", 0.5)
        raw = read_raw(run.out, key, "sm")["curves"]
        rows = execute(app, "ssx", d["tol"], t, *d["surfaces"])
        assert len(rows) == len(raw)
        pts = np.array([list(map(float, row[3:])) for row in rows])
        delta = [norm(x - Curve(c["xyz"]).at(t)) for x, c in zip(pts, raw)]
        assert max(delta, default=0) < 1.0e-9
        out["ssx"][key] = dict(n=len(rows), parameter=t, points=pts, max_delta=max(delta, default=0))
    raw = load(run.out / "raw/csx/sm.0.json.gz")["replay"]
    records = replay()
    checks = {}
    for i in [105, 265, 271, 301, 302]:
        check = {}
        for tag in VARIANTS:
            row = records[i - 1]
            curve, patch = modify(row, tag)
            got = execute(app, "csx", row["atol"], 0.5, neutral(patch), neutral(curve))
            result = raw[tag]["answers"][i - 1]
            assert len(got) == len(result["points"]) + 2 * len(result["ranges"])
            check[tag] = got
        checks[i] = check
    out["weighted"] = checks
    return out
