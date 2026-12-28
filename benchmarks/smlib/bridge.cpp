// Benchmark-only Python interface for the public USD BRep SMLib libraries.
// Numeric inputs are Cartesian poles, optional weights and full clamped knots.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <SmApiGeneral.h>
#include <SmBSplineCurve.h>
#include <SmBSplineSurface.h>
#include <SmSolutionArray.h>
#include <SmTol.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using namespace pybind11::literals;

namespace {
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

void require(SmStatus status, const char* operation) {
    if (status != SM_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed, status " + std::to_string(status));
}

struct Axis {
    ULONG degree;
    SmTArray<double> values;
    SmTArray<ULONG> counts;

    Axis(const py::dict& data, const char* order, const char* knots, py::ssize_t size)
        : degree(data[order].cast<ULONG>()) {
        auto full = data[knots].cast<Array>();
        if (degree < 1 || degree >= size || full.ndim() != 1 || full.size() != size + degree + 1)
            throw py::value_error("Inconsistent degree, knots and control-point count");
        for (py::ssize_t i=0;i<full.size();++i) {
            double x = full.data()[i];
            ULONG n = values.GetSize();
            if (!std::isfinite(x) || (n && x < values[n-1]))
                throw py::value_error("Expected finite nondecreasing knots");
            if (n && x == values[n-1]) {
                ++counts[n-1];
            } else {
                values.Add(x);
                counts.Add(1);
            }
        }
        if (counts.GetSize() < 2 || counts[0] != degree + 1 || counts[counts.GetSize()-1] != degree + 1)
            throw py::value_error("Expected clamped knots");
    }
};

struct Net {
    Array points;
    SmTArray<SmPoint3d> poles;
    SmTArray<double> weights;

    Net(const py::dict& data, int rank) : points(data["control_points"].cast<Array>()) {
        if (points.ndim() != rank || points.shape(rank-1) != 3)
            throw py::value_error("Expected XYZ controls");
        const double* p = points.data();
        for (py::ssize_t i=0; i<points.size(); i+=3)
            poles.Add(SmPoint3d(p[i], p[i+1], p[i+2]));
        if (!data["weights"].is_none()) {
            auto w = data["weights"].cast<Array>();
            if (w.ndim() != rank-1 || w.size() != points.size()/3 || w.shape(0) != points.shape(0))
                throw py::value_error("Inconsistent weights");
            for (py::ssize_t i=0; i<w.size(); ++i) {
                double value = w.data()[i];
                if (!std::isfinite(value) || value <= 0)
                    throw py::value_error("Expected finite positive weights");
                weights.Add(value);
            }
        }
    }

    auto weight_data() { return weights.GetSize() ? &weights : nullptr; }
};

std::unique_ptr<SmBSplineSurface> make_patch(const py::dict& data) {
    Net grid(data,3);
    Axis u(data,"degree_u","knots_u",grid.points.shape(0));
    Axis v(data,"degree_v","knots_v",grid.points.shape(1));
    SmBSplineSurface* patch = nullptr;
    auto status = SmBSplineSurface::CreateCanonical(*SmApiGetOrCreateContext(), u.degree, v.degree,
        grid.poles, SM_SF_UNSPECIFIED, u.counts, v.counts, u.values, v.values, SM_KT_UNSPECIFIED,
        grid.weight_data(), nullptr, patch);
    require(status,"Creating surface");
    return std::unique_ptr<SmBSplineSurface>(patch);
}

std::unique_ptr<SmBSplineCurve> make_curve(const py::dict& data) {
    Net polygon(data,2);
    Axis t(data,"degree","knots",polygon.points.shape(0));
    SmBSplineCurve* curve = nullptr;
    auto status = SmBSplineCurve::CreateCanonical(*SmApiGetOrCreateContext(), 3, t.degree, polygon.poles,
        SM_CF_UNSPECIFIED, t.counts, t.values, SM_KT_UNSPECIFIED, polygon.weight_data(), nullptr, curve);
    require(status,"Creating curve");
    return std::unique_ptr<SmBSplineCurve>(curve);
}

py::tuple domain(const SmSurface& surface) {
    auto uv = surface.GetNaturalUVDomain();
    return py::make_tuple(uv.GetUMin(),uv.GetUMax(),uv.GetVMin(),uv.GetVMax());
}

py::array_t<double> xyz_array(py::ssize_t n) {
    return py::array_t<double>({n,static_cast<py::ssize_t>(3)});
}

void store(double* p, const SmPoint3d& x) {
    p[0]=x.x; p[1]=x.y; p[2]=x.z;
}

py::tuple surface_eval(const py::kwargs& data) {
    auto patch=make_patch(data);
    auto uv=data["uv"].cast<Array>();
    if (uv.ndim()!=2 || uv.shape(1)!=2)
        throw py::value_error("UV pairs must have shape (n, 2)");
    auto points=xyz_array(uv.shape(0));
    for (py::ssize_t i=0; i<uv.shape(0); ++i) {
        SmPoint3d x;
        require(patch->EvaluatePoint(SmPoint2d(uv.data()[2*i],uv.data()[2*i+1]),x),"Evaluating surface");
        store(points.mutable_data()+3*i,x);
    }
    return py::make_tuple(points,domain(*patch));
}

py::object export_curve(const SmCurve* curve, int n) {
    if (!curve) return py::none();
    if (n<2) throw py::value_error("Need at least two samples");
    auto interval=curve->GetNaturalInterval();
    double a=interval.GetMin(), b=interval.GetMax();
    auto samples=xyz_array(n);
    for (int i=0;i<n;++i) {
        SmPoint3d p;
        require(curve->EvaluatePoint(a+(b-a)*i/(n-1),p),"Evaluating curve");
        store(samples.mutable_data()+3*i,p);
    }
    py::dict result("interval"_a=py::make_tuple(a,b),"samples"_a=samples,"kind"_a="other");
    const auto* spline=dynamic_cast<const SmBSplineCurve*>(curve);
    if (!spline) return result;
    SmTArray<double> t,w;
    SmTArray<SmPoint3d> polygon;
    require(spline->GetKnotsAll(t),"Reading knots");
    require(spline->GetControlPolygon(polygon,w),"Reading control points");
    auto controls=xyz_array(polygon.GetSize());
    for (ULONG i=0; i<polygon.GetSize(); ++i) store(controls.mutable_data()+3*i,polygon[i]);
    py::array_t<double> knots(t.GetSize());
    for (ULONG i=0; i<t.GetSize(); ++i) knots.mutable_data()[i]=t[i];
    result["kind"]="bspline";
    result["control_points"]=controls;
    result["knots"]=knots;
    result["degree"]=spline->GetDegree();
    result["weights"]=py::none();
    if (w.GetSize()) {
        py::array_t<double> weights(w.GetSize());
        for (ULONG i=0;i<w.GetSize();++i) weights.mutable_data()[i]=w[i];
        result["weights"]=weights;
    }
    return result;
}

py::dict csx(const py::dict& c, const py::dict& s, double tol) {
    auto curve=make_curve(c);
    auto patch=make_patch(s);
    SmSolutionArray hits;
    auto status=patch->GlobalCurveIntersect(patch->GetNaturalUVDomain(),*curve,curve->GetNaturalInterval(),tol,hits);
    py::list solutions;
    auto tuple=[](const auto& r) {
        return py::make_tuple(r.m_adParameters[0],r.m_adParameters[1],r.m_adParameters[2]);
    };
    for (ULONG i=0;i<hits.GetSize();++i) {
        const auto& hit=hits[i];
        bool span=hit.m_eSolutionType==SM_ST_RANGE_OF_VALUES;
        if (!span && hit.m_eSolutionType!=SM_ST_SINGLE_VALUE)
            throw std::runtime_error("Unhandled SMLib solution type");
        py::dict entry("type"_a=span?"range":"point","start"_a=tuple(hit.m_vStart));
        if (span) entry["end"]=tuple(hit.m_vEnd);
        solutions.append(entry);
    }
    return py::dict("status"_a=static_cast<long>(status),"solutions"_a=solutions);
}

struct Curves {
    SmTArray<SmCurve*> array;
    ~Curves() {
        for (ULONG i=0;i<array.GetSize();++i) delete array[i];
    }
    py::object at(ULONG i, int n) {
        return i<array.GetSize() ? export_curve(array[i],n) : py::none();
    }
};

const char* type_name(SmTsectCurveType type) {
    switch (type) {
        case SM_TC_TOUCHING: return "touching";
        case SM_TC_CROSSING: return "crossing";
        case SM_TC_TANGENT: return "tangent";
        case SM_TC_COINCIDENT: return "coincident";
        case SM_TC_NEAR_TANGENT: return "near_tangent";
        case SM_TC_REGION_BOUNDARY: return "region_boundary";
        default: return "unknown";
    }
}

py::dict ssx(const py::dict& first, const py::dict& second, py::object tolerance, int n) {
    auto a=make_patch(first);
    auto b=make_patch(second);
    SmBoolean edges[2]={TRUE,TRUE};
    SmApproxTol3d tol;
    if (!tolerance.is_none()) tol=tolerance.cast<double>();
    Curves space,uv1,uv2;
    SmTArray<SmTsectCurveType> types;
    SmTArray<double> estimates;
    auto status=a->GlobalSurfaceIntersect(*SmApiGetOrCreateContext(),a->GetNaturalUVDomain(),
        *b,b->GetNaturalUVDomain(),edges,tolerance.is_none()?nullptr:&tol,nullptr,
        &space.array,&uv1.array,&uv2.array,&types,&estimates);
    py::list curves;
    for (ULONG i=0;i<space.array.GetSize();++i) {
        py::dict row("type"_a=i<types.GetSize()?type_name(types[i]):"unknown",
                     "xyz"_a=space.at(i,n),"uv1"_a=uv1.at(i,n),"uv2"_a=uv2.at(i,n));
        if (i<estimates.GetSize()) row["deviation"]=estimates[i];
        else row["deviation"]=py::none();
        curves.append(row);
    }
    return py::dict("status"_a=static_cast<long>(status),"domains"_a=py::make_tuple(domain(*a),domain(*b)),
                    "curves"_a=curves);
}
} // namespace

PYBIND11_MODULE(_mmcore_bench_smlib, m) {
    m.def("surface_eval",&surface_eval);
    m.def("curve_roundtrip",[](const py::kwargs& data) {
        return export_curve(make_curve(data).get(),data["n_samples"].cast<int>());
    });
    m.def("ssx",&ssx,"first"_a,"second"_a,"approx_tol"_a,"n_samples"_a);
    m.def("csx",&csx);
}
