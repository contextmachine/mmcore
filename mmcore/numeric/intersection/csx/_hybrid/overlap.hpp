#pragma once

#include "search.hpp"

namespace mmcore::csx::overlap {

// Complete curve-on-surface coverage at modelling tolerance. The projections
// only propose a path. Interval tests must enclose its distance everywhere,
// exclude a second sheet and account for contacts outside the proposed arc.
constexpr int MaxDegree = 3;
constexpr int PathDegree = 3;
constexpr int PathTerms = 2 * MaxDegree * PathDegree + 1;
constexpr int ResidualTerms = PathTerms + MaxDegree;
constexpr int Samples = 65;
enum Kind { Unknown, Empty, Corner, Arc, Crossing, Attachment, Connector };
struct End {
    double t, u, v;
};
struct Contact {
    End st;
    V p;
    double gap;
    bool vertex;
};
struct Result {
    End a{}, b{}, mapped_ends[2]{};
    int work = 1;
    double path[2][PathDegree + 1];
    double sample_max = 0.;
    double bound = 0.;
    int count = 0;
    Contact contacts[Samples + 2];
};

inline double length_bound(const Box &a) {
    double sum = 0.;
    for (auto x : a)
        sum = up(sum + up(x.mag() * x.mag()));
    return up(std::sqrt(sum));
}
inline double curvature(const Net &a, bool surface, double du = 1., double dv = 1.) {
    Jets s(a, surface);
    auto second = [&](int i, int j) { return length_bound(s.second_derivative(i, j)); };
    double r = up(second(0, 0) * up(du * du));
    if (surface)
        r = up(r + up(up(2 * second(0, 1) * up(du * dv)) + up(second(1, 1) * up(dv * dv))));
    return r;
}

// Enclose all (t,u,v) with gap at most pad. Restrict parameters and clip
// again, first against Cartesian axes and then a local tangent frame.
bool clip(const Net &cc, const Net &ss, double pad, Box &b, int count) {
    for (int r = 0; r < count; r++) {
        Net c = cc.cut(b[0], I(0., 1.)), s = ss.cut(b[1], b[2]);
        Box k = unit();
        if (!test_axes(c, s, pad, k))
            return false;
        V J[3];
        residual(c, s, {.5, .5, .5}, J);
        if (!face_axes(c, s, J, 0, pad, k))
            return false;
        for (int i = 0; i < 3; i++)
            b[i] = world(b[i], k[i]);
    }
    return true;
}

// A is a fixed left inverse of the midpoint tangents. For any two surface
// points within tol of C(t), the absolute UV difference d on the clipped
// rectangle satisfies (I - M)d <= 2 tol ||A|| (row by row), M >= |I - A DS|.
// In two dimensions, positive diagonal and determinant of I - M
// suffice for a nonnegative inverse. This also handles long, thin
// rectangles whose two coordinates have very different scales.
double sheet_limit(const Net &s, const Box &bnd, double tol) {
    V a, b, normals[3], inv[3];
    evaluate(s, .5, .5, a, b);
    normals[0] = a;
    normals[1] = b;
    normals[2] = cross(a, b);
    if (!inverse(normals, inv))
        return 0.;
    double m[2][2], radius[2];
    for (int i = 0; i < 2; ++i) {
        Axis v(s, inv[i]);
        for (int j = 0; j < 2; ++j)
            m[i][j] = (I(double(i == j)) - v.deriv(j)).mag();
        if (m[i][i] >= 1.)
            return 0.;
        radius[i] = up(2. * tol * length_bound({inv[i][0], inv[i][1], inv[i][2]}));
    }
    I x = I(1.) - m[0][0], y = I(1.) - m[1][1];
    I det = x * y - m[0][1] * I(m[1][0]);
    if (det.l <= 0.)
        return 0.;
    double du = min(1., ((radius[0] * y + m[0][1] * I(radius[1])) / det).h);
    double dv = min(1., ((radius[1] * x + m[1][0] * I(radius[0])) / det).h);
    // A whole isoparametric line may be a tolerance fiber even when the
    // patch is regular. Leave those records to the bounded solver.
    if ((du == 1. && bnd[1].width() >= 1.) || (dv == 1. && bnd[2].width() >= 1.))
        return 0.;
    // Along the segment from a witness with gap g to any such contact,
    // gap(s) <= (1-s)g + s*tol + h*s*(1-s)/2. Thus g <= tol - h/2
    // connects every contact to the path inside the tolerance set.
    return dn(tol - up(.5 * curvature(s, true, du, dv)));
}

struct Poly {
    I p[PathTerms];
    int degree = 0;
    Poly() { p[0] = 1.; }
};
// Coefficients include the binomial factors. Products then use convolution.
Poly times(const Poly &a, const Poly &b) {
    Poly c;
    c.degree = a.degree + b.degree;
    if (c.degree >= PathTerms)
        throw Abort{Arithmetic};
    for (int k = 0; k <= c.degree; k++)
        c.p[k] = 0.;
    for (int i = 0; i <= a.degree; i++)
        for (int j = 0; j <= b.degree; j++)
            c.p[i + j] = c.p[i + j] + a.p[i] * b.p[j];
    return c;
}
void compose_basis(int count, const double *uv, Poly *out) {
    Poly t, r;
    t.degree = r.degree = PathDegree;
    for (int i = 0; i <= PathDegree; i++) {
        double m = choose(PathDegree, i);
        t.p[i] = m * I(uv[i]);
        r.p[i] = m * (I(1.) - I(uv[i]));
    }
    Poly left[MaxDegree + 1], right[MaxDegree + 1];
    for (int i = 1; i < count; i++) {
        left[i] = times(left[i - 1], t);
        right[i] = times(right[i - 1], r);
    }
    for (int i = 0; i < count; i++) {
        out[i] = times(left[i], right[count - 1 - i]);
        if (i > 0 && i < count - 1)
            for (int j = 0; j <= out[i].degree; j++)
                out[i].p[j] = choose(count - 1, i) * out[i].p[j];
    }
}
// The rational convex hull bounds the distance along the *entire* lift.
// Only tight cases need subdivision. An inconclusive bound always falls
// back, including an endpoint that we cannot certify under rounding.
double residual_bound(const H *p, int degree, double limit, int depth, int &work) {
    ++work;
    double gap = 0.;
    for (int i = 0; i <= degree; ++i) {
        const H &h = p[i];
        if (!(h[3].l > 0.))
            return Inf;
        double d = up(length_bound({h[0], h[1], h[2]}) / h[3].l);
        if (d > limit && (i == 0 || i == degree))
            return Inf;
        gap = max(gap, d);
    }
    if (gap <= limit || depth >= 3)
        return gap;
    H left[ResidualTerms], right[ResidualTerms];
    for (int i = 0; i <= degree; ++i) {
        right[i] = p[i];
        if (depth != 0)
            continue;
        // The first pass has binomial-scaled coefficients. The common
        // factor cancels in each ratio but must be removed before splitting.
        I factor = choose(degree, i);
        for (auto &x : right[i])
            x = x / factor;
    }
    left[0] = right[0];
    for (int i = 1; i <= degree; ++i) {
        for (int j = 0; j <= degree - i; ++j)
            right[j] = mix(right[j], right[j + 1], .5);
        left[i] = right[0];
    }
    double low = residual_bound(left, degree, limit, depth + 1, work);
    if (low > limit)
        return Inf;
    return max(low, residual_bound(right, degree, limit, depth + 1, work));
}

double bound(const Net &c, const Net &s, const double *u, const double *v, double limit, int &work) {
    Poly U[MaxDegree + 1], Vv[MaxDegree + 1];
    compose_basis(s.m, u, U);
    compose_basis(s.n, v, Vv);
    int d = PathDegree * (s.m + s.n - 2);
    H path[PathTerms];
    for (int k = 0; k <= d; k++)
        path[k] = {0., 0., 0., 0.};
    for (int i = 0; i < s.m; i++)
        for (int j = 0; j < s.n; j++) {
            const H &p = s.p[i * s.n + j];
            Poly y = times(U[i], Vv[j]);
            for (int k = 0; k <= d; k++)
                for (int l = 0; l < 4; l++)
                    path[k][l] = path[k][l] + p[l] * y.p[k];
        }
    // (C_xyz S_w - C_w S_xyz, C_w S_w), in the same univariate basis.
    H coefficients[ResidualTerms];
    for (int i = 0; i <= d + c.m - 1; i++) {
        H a{0., 0., 0., 0.};
        for (int j = max(0, i - d); j <= min(c.m - 1, i); j++) {
            auto &x = c.p[j];
            auto &y = path[i - j];
            double fac = choose(c.m - 1, j);
            a[3] = a[3] + fac * (x[3] * y[3]);
            for (int k = 0; k < 3; k++)
                a[k] = a[k] + fac * (x[k] * y[3] - y[k] * x[3]);
        }
        coefficients[i] = a;
    }
    return residual_bound(coefficients, d + c.m - 1, limit, 0, work);
}

int trial_step(V r, V x, V y, double &u, double &v) {
    double a = dot(x, x), b = dot(x, y), c = dot(y, y);
    double det = a * c - b * b;
    if (!(det > 1.e-12 * a * c))
        return -1;
    double dx = dot(x, r), dy = dot(y, r);
    double du = (c * dx - b * dy) / det, dv = (a * dy - b * dx) / det;
    u += du;
    v += dv;
    if (!(abs(u) <= 2. && abs(v) <= 2.))
        return -1;
    return max(abs(du), abs(dv)) < 2.e-14;
}

bool step(V r, V x, V y, double &u, double &v) {
    int status = trial_step(r, x, y, u, v);
    if (status < 0)
        throw Abort{Unresolved};
    return status > 0;
}

bool project_uv(const Net &c, const Net &s, End &a, double tol, bool bounded = false) {
    V x, y;
    V p = evaluate(c, a.t, 0, x, y);
    for (int k = 0; k < 12; k++) {
        V r = p - evaluate(s, a.u, a.v, x, y);
        if (step(r, x, y, a.u, a.v))
            break;
        if (k == 11)
            return false;
    }
    if (!bounded && !(a.u >= -1.e-10 && a.u <= 1. + 1.e-10 && a.v >= -1.e-10 && a.v <= 1. + 1.e-10))
        return false;
    a.u = max(0., min(1., a.u));
    a.v = max(0., min(1., a.v));
    return norm(p - evaluate(s, a.u, a.v, x, y)) <= tol;
}
bool edge(const Net &c, const Net &s, int k, double side, End &a, double tol) {
    double t = .5, z = .5;
    V J[3];
    for (int i = 0; i < 20; i++) {
        V r = residual(c, s, {t, k == 1 ? side : z, k == 2 ? side : z}, J);
        if (step(-1. * r, J[0], J[3 - k], t, z))
            break;
        if (i == 19)
            return false;
    }
    if (!(0. < t && t < 1. && 0. < z && z < 1.))
        return false;
    a = {t, k == 1 ? side : z, k == 2 ? side : z};
    return norm(residual(c, s, {a.t, a.u, a.v}, J)) <= .25 * tol;
}
bool endpoint(const Net &c, const Net &s, Box b, int dir, End &a, double tol) {
    double t = dir == 0 ? b[0].l : b[0].h;
    if (t == dir) {
        a = {t, b[1].mid(), b[2].mid()};
        return project_uv(c, s, a, tol);
    }
    for (int k = 1; k <= 2; k++)
        for (double side : {0., 1.})
            if ((b[k].l == side || b[k].h == side) && edge(c, s, k, side, a, tol))
                return true;
    return false;
}
void controls(double a, double b, double c, double d, double *p) {
    p[0] = a;
    p[3] = d;
    p[1] = 3 * b - 1.5 * c - (5 * a - 2 * d) / 6.;
    p[2] = 3 * c - 1.5 * b - (5 * d - 2 * a) / 6.;
}
bool uv_path(const Net &c, const Net &s, const Box &region, double tol, Result &out, bool bounded = false) {
    End a = out.a, z = out.b;
    End b{(a.t * 2. + z.t) / 3., (a.u * 2. + z.u) / 3., (a.v * 2. + z.v) / 3.};
    End d{(a.t + z.t * 2.) / 3., (a.u + z.u * 2.) / 3., (a.v + z.v * 2.) / 3.};
    if (!project_uv(c, s, b, tol, bounded) || !project_uv(c, s, d, tol, bounded))
        return false;
    if (bounded) {
        // Prefer a boundary witness if both ends use that edge. The
        // composed Bernstein bound below still has to certify it.
        if (a.u == z.u && (a.u == 0. || a.u == 1.))
            b.u = d.u = a.u;
        if (a.v == z.v && (a.v == 0. || a.v == 1.))
            b.v = d.v = a.v;
    }
    double *u = out.path[0], *v = out.path[1];
    controls(a.u, b.u, d.u, z.u, u);
    controls(a.v, b.v, d.v, z.v, v);
    for (int k = 0; k < 4; k++)
        if (!(u[k] >= 0. && u[k] <= 1. && v[k] >= 0. && v[k] <= 1.))
            return false;
    auto chart_limit = [&](const Box &p) { return sheet_limit(s.cut(p[1], p[2]), p, tol); };
    double limit = chart_limit(region);
    if (!(limit > 0.))
        return false;
    Net arc = c.cut({a.t, z.t}, {0., 1.});
    out.bound = bound(arc, s, u, v, limit, out.work);
    if (out.bound <= limit)
        return true;

    // Close to the tolerance boundary, a single Jacobian enclosure can
    // consume the remaining clearance. Tighten the UV rectangle over
    // shorter t intervals, with the same cubic witness throughout.
    double low = a.t;
    limit = tol;
    for (int i = 1; i <= 4; ++i) {
        Box part = region;
        double high = i == 4 ? z.t : a.t + (z.t - a.t) * (.25 * i);
        part[0] = {low, high};
        out.work += 2;
        if (!(low < high) || !clip(c, s, tol, part, 2))
            return false;
        limit = min(limit, chart_limit(part));
        if (!(limit > 0.))
            return false;
        low = high;
    }
    out.bound = bound(arc, s, u, v, limit, out.work);
    return out.bound <= limit;
}

// Where the path leaves the patch, bound every remaining tolerance
// contact by a segment to the pin. The second derivative of the residual
// on that segment bounds its departure from the chord. Require a separate
// exclusion of exact zeros in the remainder.
bool fringe(const Net &c, const Net &s, I t, double tol, double gap, int &work, Box b = unit()) {
    if (!b[0].trim(t))
        return false;
    for (int rounds : {1, 3}) {
        work += rounds;
        if (!clip(c, s, tol, b, rounds))
            return false;
        Net cc = c.cut(b[0], {0., 1.}), ss = s.cut(b[1], b[2]);
        if (up(curvature(cc, false) + curvature(ss, true)) <= 2. * dn(tol - gap)) {
            Box roots = b;
            work += 6;
            if (!clip(c, s, 0., roots, 6))
                return true;
        }
    }
    return false;
}

bool corner(const Net &c, const Net &s, const Box &b, const End &p, double tol) {
    Net cc = c.cut(b[0], {0., 1.}), ss = s.cut(b[1], b[2]);
    if (sheet_limit(ss, b, tol) <= 0. || up(curvature(cc, false) + curvature(ss, true)) > tol)
        return false;
    // A strict separating direction going away from the common corner
    // excludes another exact intersection in this tolerance component.
    V tangents[3], inv[3];
    evaluate(ss, p.u, p.v, tangents[0], tangents[1]);
    tangents[2] = cross(tangents[0], tangents[1]);
    if (!inverse(tangents, inv))
        return false;
    const double iu = p.u == 0 ? 1. : -1., iv = p.v == 0 ? 1. : -1.;
    // Try both biases of the inward dual directions. Only the interval
    // signs below can accept either proposed separating direction.
    for (double alpha : {.0625, 16.}) {
        V d = iu * inv[0] - (-alpha * iv) * inv[1];
        Axis a(cc, d), r(ss, d);
        if ((iu * r.deriv(0)).l > 0. && (iv * r.deriv(1)).l > 0. &&
            ((p.t == 0 ? 1. : -1.) * a.deriv(0)).h < 0.)
            return true;
    }
    return false;
}
bool same_vertex(const double *a, const double *b) {
    if (a[3] == b[3])
        return std::equal(a, a + 3, b);
    // Independent power-of-two weight rescalings are common. Compare
    // significands and exponents without dividing by the weights or
    // risking underflow in a product. Other gauges can use the fallback.
    int ea, eb;
    if (std::frexp(a[3], &ea) != std::frexp(b[3], &eb))
        return false;
    int shift = ea - eb;
    for (int i = 0; i < 3; ++i) {
        if (std::frexp(a[i], &ea) != std::frexp(b[i], &eb) || (a[i] != 0. && ea - eb != shift))
            return false;
    }
    return true;
}
bool shared(const double *curve, const double *surface, const Box &b, int k, int m, int n, int t, End &p) {
    if (t < b[0].l || t > b[0].h)
        return false;
    const double *a = curve + 4 * t * (k - 1);
    for (int u : {0, 1})
        for (int v : {0, 1}) {
            if (u < b[1].l || u > b[1].h || v < b[2].l || v > b[2].h)
                continue;
            const double *d = surface + 4 * ((m - 1) * u * n + v * (n - 1));
            if (same_vertex(a, d)) {
                p = {double(t), double(u), double(v)};
                return true;
            }
        }
    return false;
}
// Check the local and round-tripped knot positions together. For a width
// with zero TwoDiff remainder, fma yields the correctly rounded affine
// parameter. The general adapter has an exact rational fallback otherwise.
bool mapped(double local, const double *ab, double &global, I &both) {
    double lo = ab[0], hi = ab[1];
    if (!(std::isfinite(lo) && std::isfinite(hi) && lo < hi && local >= 0. && local <= 1.))
        return false;
    both = local;
    if (local == 0. || local == 1.) {
        global = local == 0. ? lo : hi;
        return true;
    }
    double width = hi - lo, z = width - hi;
    if (!std::isnormal(width) || (hi - (width - z)) - (lo + z) != 0.)
        return false;
    global = std::fma(local, width, lo);
    if (!(global > lo && global < hi))
        return false;
    both.grow((I(global) - I(lo)) / I(width));
    return both.trim({0., 1.});
}
Box map_end(const End &e, const double *knots, End &g) {
    Box q;
    if (!mapped(e.t, knots, g.t, q[0]) || !mapped(e.u, knots + 2, g.u, q[1]) ||
        !mapped(e.v, knots + 4, g.v, q[2]))
        throw Abort{Unresolved};
    return q;
}
double cubic(const double *p, double t) {
    double x = 1. - t;
    return x * x * (x * p[0] + 3. * t * p[1]) + t * t * (3. * x * p[2] + t * p[3]);
}
double save(const Net &c, const Net &s, const Frame &frame, double tol, End q, const Box &params, Result &out) {
    V a, b;
    V p = evaluate(c, q.t, 0., a, b);
    double gap = norm(p - evaluate(s, q.u, q.v, a, b));
    if (!(gap <= tol) || out.count >= Samples + 2)
        throw Abort{Unresolved};
    // Enclose the point actually stored, the curve, the surface and (at
    // both ends) their values at the represented global knot parameters.
    const H curve = c.value(params[0], 0.), surface = s.value(params[1], params[2]);
    Box hull;
    for (int j = 0; j < 3; j++) {
        p[j] = std::fma(p[j], frame.scale, frame.origin[j]);
        hull[j] = curve[j] / curve[3];
        hull[j].grow(surface[j] / surface[3]);
        hull[j].grow((I(p[j]) - frame.origin[j]) / frame.scale);
        hull[j] = hull[j] - hull[j];
    }
    double bound = length_bound(hull);
    if (bound > tol)
        throw Abort{Unresolved};
    out.contacts[out.count++] = {q, p, gap * frame.scale, false};
    return bound;
}
// These are proposals for the local certificate. A sign change need
// not be an algebraic root. The path bound is independent of sampling.
bool contacts(const Net &c, const Net &s, const Frame &frame, double tol, const double *knots, Result &out,
              bool bounded = false) {
    const double *u = out.path[0], *v = out.path[1];
    Box bb = s.bounds();
    double noise = 1.e-12 * max(1. / frame.scale, norm({bb[0].width(), bb[1].width(), bb[2].width()}));
    // The sign filter protects against spurious brackets. On a shallow
    // crossing that threshold would stop Newton far too early in t.
    double polish = bounded ? min(noise, 8. * std::numeric_limits<double>::epsilon()) : noise;
    End prev{};
    double prior = 0.;
    out.work += Samples;
    for (int i = 0; i < Samples; i++) {
        double f = double(i) / (Samples - 1);
        End q{out.a.t + f * (out.b.t - out.a.t), cubic(u, f), cubic(v, f)};
        if (i == 0)
            q = out.a;
        if (i == Samples - 1)
            q = out.b;
        V a, b;
        V p = evaluate(c, q.t, 0., a, b);
        V r = p - evaluate(s, q.u, q.v, a, b);
        if (i && i != Samples - 1) {
            step(r, a, b, q.u, q.v);
            if (bounded) {
                q.u = std::clamp(q.u, 0., 1.);
                q.v = std::clamp(q.v, 0., 1.);
            }
            if (!(q.u >= 0. && q.u <= 1. && q.v >= 0. && q.v <= 1.))
                return false;
            r = p - evaluate(s, q.u, q.v, a, b);
        }
        double gap = norm(r);
        if (!(gap <= tol))
            return false;
        out.sample_max = max(out.sample_max, gap);
        V n = cross(a, b);
        double h = dot(r, n) / norm(n);
        if (!std::isfinite(h))
            return false;
        if (abs(h) <= noise)
            continue;
        if (prior != 0. && (prior < 0.) != (h < 0.)) {
            out.work++;
            double t = prior / (prior - h);
            End proposal{prev.t + t * (q.t - prev.t), prev.u + t * (q.u - prev.u),
                         prev.v + t * (q.v - prev.v)};
            V y{proposal.t, proposal.u, proposal.v};
            for (int j = 0; j < (bounded ? 10 : 6); j++) {
                V J[3], inv[3];
                V d = residual(c, s, y, J);
                if (norm(d) < polish || !inverse(J, inv))
                    break;
                for (int l = 0; l < 3; l++)
                    y[l] -= dot(inv[l], d);
                if (!(y[0] >= prev.t && y[0] <= q.t && y[1] >= 0. && y[1] <= 1. && y[2] >= 0. && y[2] <= 1.))
                    break;
                proposal = {y[0], y[1], y[2]};
            }
            if (!project_uv(c, s, proposal, tol, bounded))
                return false;
            save(c, s, frame, tol, proposal, {proposal.t, proposal.u, proposal.v}, out);
        }
        prior = h;
        prev = q;
    }
    // If all samples are at roundoff, preserve the existing solver's
    // distinction between an exact overlap and a tolerance overlap.
    if (prior == 0.)
        return false;
    save(c, s, frame, tol, out.a, map_end(out.a, knots, out.mapped_ends[0]), out);
    save(c, s, frame, tol, out.b, map_end(out.b, knots, out.mapped_ends[1]), out);
    return out.mapped_ends[0].t < out.mapped_ends[1].t;
}
bool resolved_scale(const Frame &frame, double atol, double tol) {
    // Reject an unresolved coordinate scale before discarding contacts.
    return frame.scale > 128. * std::numeric_limits<double>::epsilon() && std::isnormal(atol) &&
           std::isnormal(tol) && tol >= 1.e-13 && tol <= .125 &&
           64. * std::numeric_limits<double>::epsilon() * maxabs(frame.origin) <= atol;
}

Kind attempt(const double *curve, int k, const double *surface, int m, int n, double atol,
             const double *knots, Result &out) {
    Frame frame;
    frame.from(curve, k);
    auto c = frame.encode(curve, k, 1), s = frame.encode(surface, m, n);
    double tol = atol / frame.scale;
    if (!resolved_scale(frame, atol, tol))
        return Unknown;
    Box b = unit();
    out.work += 2;
    if (!clip(c, s, tol, b, 2))
        return Empty;
    out.work += 2;
    auto &a = out.a;
    auto &z = out.b;
    bool ca = shared(curve, surface, b, k, m, n, 0, a);
    bool cz = shared(curve, surface, b, k, m, n, 1, z);
    if ((ca && b[0].h < 1.) || (cz && b[0].l > 0.)) {
        const End &p = ca ? a : z;
        // The Cartesian box can be loose after a rigid rotation. Tighten
        // it in the local tangent frame before giving up on a vertex.
        if (!corner(c, s, b, p, tol)) {
            out.work += 3;
            if (!clip(c, s, tol, b, 3) || !corner(c, s, b, p, tol))
                return Unknown;
        }
        a = p;
        return Corner;
    }
    out.work += 2;
    if (!ca && !endpoint(c, s, b, 0, a, tol))
        return Unknown;
    if (!cz && !endpoint(c, s, b, 1, z, tol))
        return Unknown;
    if (!(a.t < z.t))
        return Unknown;
    V x, y;
    // A tolerance neighborhood of a single touch is not span evidence.
    if (norm(evaluate(c, a.t, 0, x, y) - evaluate(c, z.t, 0, x, y)) < 8. * tol)
        return Unknown;
    out.work += 4;
    if (!uv_path(c, s, b, tol, out))
        return Unknown;
    if (a.t != 0. && !fringe(c, s, {0., a.t}, tol, out.bound, out.work))
        return Unknown;
    if (z.t != 1. && !fringe(c, s, {z.t, 1.}, tol, out.bound, out.work))
        return Unknown;
    if (!contacts(c, s, frame, tol, knots, out))
        return Unknown;
    out.contacts[out.count - 2].vertex = ca;
    out.contacts[out.count - 1].vertex = cz;
    out.bound = up(out.bound * frame.scale);
    out.sample_max *= frame.scale;
    return out.bound <= atol && out.sample_max <= atol ? Arc : Unknown;
}

Kind classify(const double *curve, int k, const double *surface, int m, int n, double atol,
              const double *knots, Result &out) {
    try {
        if (!valid_arithmetic() || k < 2 || m < 2 || n < 2 || k > MaxDegree + 1 || m > MaxDegree + 1 ||
            n > MaxDegree + 1)
            return Unknown;
        return attempt(curve, k, surface, m, n, atol, knots, out);
    } catch (const Abort &) {
        return Unknown;
    }
}
} // namespace mmcore::csx::overlap
