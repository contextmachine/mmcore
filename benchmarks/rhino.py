"""Exercise a real .3dm file on the same untrimmed case 19 inputs."""

import numpy as np

from . import engines
from .fixtures import surface_case, load
from .records import write


def unpack_surface(s):
    # Converts a clamped, untrimmed rational NurbsSurface. Trim loop import
    # and frame/unit changes are outside this geometry-only example.
    def full(vector):
        return [
            vector.SuperfluousKnot(True),
            *[vector[i] for i in range(vector.Count)],
            vector.SuperfluousKnot(False),
        ]

    nu, nv = s.Points.CountU, s.Points.CountV
    pts = np.empty((nu, nv, 3))
    weights = np.empty((nu, nv))
    for i, j in np.ndindex(nu, nv):
        success, p = s.Points.GetPoint(i, j)
        if not success:
            raise ValueError("Surface control point unavailable")
        pts[i, j] = [p.X, p.Y, p.Z]
        weights[i, j] = s.Points.GetWeight(i, j)
    return dict(
        order_u=s.OrderU,
        order_v=s.OrderV,
        knot_u=full(s.KnotsU),
        knot_v=full(s.KnotsV),
        weights=weights.tolist(),
        control_points=pts.tolist(),
    )


def roundtrip(out):
    file = out / "tubes.3dm"
    import rhino3dm as r

    d = surface_case("n19")
    model = r.File3dm()
    for rec in d["surfaces"]:
        cp, w = np.array(rec["control_points"]), np.array(rec["weights"])
        s = r.NurbsSurface.Create(3, True, rec["order_u"], rec["order_v"], *w.shape)
        for vector, values in ((s.KnotsU, rec["knot_u"]), (s.KnotsV, rec["knot_v"])):
            assert len(values) == vector.Count + 2
            for i, v in enumerate(values[1:-1]):
                vector[i] = v
        for i, j in np.ndindex(w.shape):
            if not s.Points.SetPoint(i, j, r.Point3d(*cp[i, j]), float(w[i, j])):
                raise ValueError(f"rhino3dm rejected point {i},{j}")
        assert s.IsValid
        model.Objects.AddSurface(s)
    options = r.File3dmWriteOptions()
    options.Version = 8
    file.write_bytes(model.ToByteArray(options))
    recovered = r.File3dm.Read(str(file))
    assert len(recovered.Objects) == 2 and recovered.ArchiveVersion == 80
    ss = []
    kinds = []
    errors = []
    for i, obj in enumerate(recovered.Objects):
        geo = obj.Geometry
        kinds.append(geo.__class__.__name__)
        if isinstance(geo, r.Brep):
            assert len(geo.Faces) == 1 and len(geo.Surfaces) == 1
            geo = geo.Faces[0].UnderlyingSurface()
        s = geo.ToNurbsSurface()
        assert s.IsValid
        fresh = unpack_surface(s)
        ss.append(fresh)
        inp = d["surfaces"][i]
        for k in ("order_u", "order_v", "knot_u", "knot_v", "weights"):
            assert inp[k] == fresh[k], (k, inp[k], fresh[k])
        errors.append(float(np.max(abs(np.array(fresh["control_points"]) - inp["control_points"]))))
    write(out / "rhino19.json", dict(surfaces=ss, types=kinds, max_cp_component_error=errors))
    print("rhino3dm 8-format", kinds, "control component deltas", errors)


def evaluate(out):
    from .geometry import norm, Surface
    from .ssx import read_raw

    en = engines
    en.init("mm")
    record = load(out / "rhino19.json")
    pair = list(map(en.arrays, record.pop("surfaces")))
    original = surface_case("n19")
    errors = []
    for x, old in zip(pair, original["tests"]):
        s = Surface(x)
        params = (np.array(old["uv"]) - s.lo) / s.span
        errors.append(norm(s.at(params) - old["xyz"]).max())
    r = en.call("mm", en.prepare("mm", pair), 0.001)
    ref = read_raw(out, "n19", "mm")["curves"]
    summary = dict(
        **record,
        version=8,
        knots_and_weights_exact=True,
        max_input_probe_error=errors,
        output=en.summary("mm", r),
    )
    if not r["complete"] or len(r["branches"]) != 1 or not r["branches"][0].closed or len(ref) != 1:
        return dict(**summary, skipped="Round-trip comparison needs one full closed branch")
    uv, xyz = r["branches"][0].curve
    seam = np.flatnonzero(abs(np.diff(uv[:, 1])) > 0.8 * max(pair[0]["knot_v"]))
    ref = ref[0]
    from scipy.spatial import cKDTree

    def dist(a, b):
        return cKDTree(a).query(b)[0].max()

    pts = ref["xyz"]["samples"]
    delta = max(dist(pts, xyz), dist(xyz, pts))
    summary.update(
        vertices=len(xyz),
        seam_rows=seam,
        first_surface_t=uv[np.r_[seam, seam + 1], 1],
        max_bidirectional_vertex_cloud_distance=delta,
    )
    if len(pts) == len(xyz):
        summary.update(max_xyz_delta=norm(xyz - pts).max(), max_stuv_delta=norm(uv - ref["stuv"]).max())
    return summary
