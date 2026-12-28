// Small independent, single-process check of raw kernel results without Python bindings.
// The driver sends one curve/surface or surface/surface query on stdin.
#include <iostream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <SmApiGeneral.h>
#include <SmBSplineCurve.h>
#include <SmBSplineSurface.h>
#include <SmSolutionArray.h>
#include <SmTol.h>
using namespace std;
void ok(SmStatus value) {
    if (value != SM_SUCCESS) throw runtime_error("SMLib returned non-success status.");
}
struct Axis {
    ULONG degree;
    SmTArray<double> knots;
    SmTArray<ULONG> mult;
    Axis() {
        int n;
        cin >> degree >> n;
        for (int i=0;i<n;++i) {
            double k;
            ULONG m;
            cin >> k >> m;
            knots.Add(k);
            mult.Add(m);
        }
    }
};
struct Points {
    SmTArray<SmPoint3d> poles;
    SmTArray<double> weights;
    bool rational=false;
    Points() {
        int n;
        cin >> n;
        for(int i=0;i<n;++i) {
            double x,y,z,w;
            cin >> x >> y >> z >> w;
            poles.Add(SmPoint3d(x,y,z));
            weights.Add(w);
            rational |= w != 1.0;
        }
    }
};
unique_ptr<SmBSplineSurface> surface(SmContext& ctx) {
    Axis u,v;
    Points p;
    SmBSplineSurface* obj=nullptr;
    ok(SmBSplineSurface::CreateCanonical(ctx,u.degree,v.degree,p.poles,SM_SF_UNSPECIFIED,
            u.mult,v.mult,u.knots,v.knots,SM_KT_UNSPECIFIED,p.rational?&p.weights:nullptr,nullptr,obj));
    return unique_ptr<SmBSplineSurface>(obj);
}
int main() {
    cin.exceptions(ios_base::failbit|ios_base::badbit);
    cout<<setprecision(17);
    string mode;
    double tol,t;
    cin>>mode>>tol>>t;
    SmContext& ctx=*SmApiGetOrCreateContext();
    auto a=surface(ctx);
    if(mode=="csx") {
        Axis u; Points p;
        SmBSplineCurve* c=nullptr;
        ok(SmBSplineCurve::CreateCanonical(ctx,3,u.degree,p.poles,SM_CF_UNSPECIFIED,
                u.mult,u.knots,SM_KT_UNSPECIFIED,p.rational?&p.weights:nullptr,nullptr,c));
        unique_ptr<SmBSplineCurve> hold(c);
        SmSolutionArray sols;
        ok(a->GlobalCurveIntersect(a->GetNaturalUVDomain(),*c,c->GetNaturalInterval(),tol,sols));
        for(ULONG i=0;i<sols.GetSize();++i) {
            const auto& solution=sols[i];
            const bool range=solution.m_eSolutionType==SM_ST_RANGE_OF_VALUES;
            for(int j=0;j<(range?2:1);++j) {
                const auto& q=(j?solution.m_vEnd:solution.m_vStart).m_adParameters;
                SmPoint3d x,y;
                ok(c->EvaluatePoint(q[0],x));
                ok(a->EvaluatePoint(SmPoint2d(q[1],q[2]),y));
                cout<<(range?"span":"point")<<" "<<i<<" "<<j<<" "<<q[0]<<" "<<q[1]<<" "<<q[2]
                    <<" "<<x.x<<" "<<x.y<<" "<<x.z<<" "<<y.x<<" "<<y.y<<" "<<y.z<<"\n";
            }
        }
    } else {
        auto b=surface(ctx);
        SmBoolean edges[]={TRUE,TRUE};
        SmTArray<SmCurve*> xyz,uv1,uv2;
        SmTArray<SmTsectCurveType> types;
        SmTArray<double> deviations;
        SmApproxTol3d epsilon;
        epsilon=tol;
        ok(a->GlobalSurfaceIntersect(ctx,a->GetNaturalUVDomain(),*b,b->GetNaturalUVDomain(),
                 edges,&epsilon,nullptr,&xyz,&uv1,&uv2,&types,&deviations));
        for(ULONG i=0;i<xyz.GetSize();++i) {
            auto domain=xyz[i]->GetNaturalInterval();
            SmPoint3d x;
            ok(xyz[i]->EvaluatePoint(domain.GetMin()+t*(domain.GetMax()-domain.GetMin()),x));
            cout<<"curve "<<i<<" "<<t<<" "<<x.x<<" "<<x.y<<" "<<x.z<<"\n";
            delete xyz[i];
        }
        for(ULONG i=0;i<uv1.GetSize();++i)delete uv1[i];
        for(ULONG i=0;i<uv2.GetSize();++i)delete uv2[i];
    }
    cout<<"done\n";
}
