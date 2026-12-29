#pragma once
#include "overlap.hpp"

namespace mmcore::csx::overlap {

// Along two positive-weight linear spans, Cartesian chord coordinates are
// monotone. Compare the chord endpoints in a common scalar coordinate.
// Weight adjustment recovers each operand's original parameter.
double line_parameter(double a, double b, double x, double wa, double wb) {
    if (x == a)
        return 0.;
    if (x == b)
        return 1.;
    double left = abs(x - a) * wa, right = abs(b - x) * wb;
    double v = left / (left + right);
    if (!(v > 0. && v < 1.))
        throw Abort{Unresolved};
    return v;
}
V cartesian(const H &x) {
    return {x[0].mid() / x[3].mid(), x[1].mid() / x[3].mid(), x[2].mid() / x[3].mid()};
}
bool line_arc(const Net &c, const Net &s, const Box &b, int fixed, int side, const Frame &frame, double tol,
              End &a, End &z) {
    if (b[fixed].l > side || b[fixed].h < side)
        return false;
    int first = fixed == 1 ? (s.m - 1) * s.n * side : (s.n - 1) * side;
    const H &e = s.p[first], &g = s.p[first + (fixed == 1 ? 1 : s.n)];
    V x = cartesian(c.p[0]), y = cartesian(c.p[1]), p = cartesian(e), q = cartesian(g);
    V dir = y - x;
    int k = 0;
    for (int j : {1, 2})
        if (abs(dir[j]) > abs(dir[k]))
            k = j;
    double lo = max(min(x[k], y[k]), min(p[k], q[k])), hi = min(max(x[k], y[k]), max(p[k], q[k]));
    if (!(hi - lo > 8. * tol))
        return false;
    if (x[k] > y[k])
        std::swap(lo, hi);
    auto pin = [&](double value) {
        double t = line_parameter(x[k], y[k], value, c.p[0][3].mid(), c.p[1][3].mid());
        double w = line_parameter(p[k], q[k], value, e[3].mid(), g[3].mid());
        return End{t, fixed == 1 ? double(side) : w, fixed == 1 ? w : double(side)};
    };
    a = pin(lo);
    z = pin(hi);
    // Restrict proposals to roundoff in each input coordinate. An inset
    // line requires its own UV path, even if it is inside the CAD band.
    V J[3];
    for (auto at : {a, z}) {
        V delta = residual(c, s, {at.t, at.u, at.v}, J);
        for (int j = 0; j < 3; ++j) {
            double roundoff =
                std::numeric_limits<double>::epsilon() * (64. + 8. * abs(frame.origin[j]) / frame.scale);
            if (!(abs(delta[j]) <= min(.125 * tol, roundoff)))
                return false;
        }
    }
    return a.t < z.t;
}

// A tip of a neighboring span can be represented by an overlap endpoint
// only if all contacts there belong to its tolerance component. The
// residual chord estimate uses a pin of gap <= tol/4. Intersect the set of
// eligible pins with the parameter resolution of *every* possible zero.
// Never suppress a second root merely because it shares a curve parameter.
bool tip(const Net &c, const Net &s, Box &b, double t, double tol, const double *knots, const double *ptol,
         Result &out) {
    out.work += 2;
    if (up(curvature(c.cut(b[0], {0., 1.}), false) + curvature(s.cut(b[1], b[2]), true)) > tol)
        return false;
    Box roots = b;
    out.work += 5;
    if (!clip(c, s, 0., roots, 5))
        return true;
    H center = c.value(t, 0.);
    if (!inside_ball(c.cut(roots[0], {0., 1.}).bounds(), center, .125 * tol) ||
        !inside_ball(s.cut(roots[1], roots[2]).bounds(), center, .125 * tol))
        return false;
    for (int j = 0; j < 3; ++j) {
        double width = up(knots[2 * j + 1] - knots[2 * j]);
        if (!(width > 0. && ptol[j] > 0.))
            return false;
        double radius = dn(.5 * ptol[j] / width);
        if (!b[j].trim({up(roots[j].h - radius), dn(roots[j].l + radius)}))
            return false;
    }
    return true;
}
bool extension(const Net &c, const Net &s, I t, End pin, double tol, const double *knots, const double *ptol,
               Result &out) {
    Box b = unit();
    b[0] = t;
    out.work += 4;
    return clip(c, s, tol, b, 4) && tip(c, s, b, pin.t, tol, knots, ptol, out) &&
           in({pin.t, pin.u, pin.v}, b);
}

// On a degree-one axis, scaling the two homogeneous rows by positive
// constants is a monotone projective change of parameter. It preserves
// the whole clipped patch including its edges. Balance only the net used
// to prove injectivity and connectivity. All coordinates reported to the
// caller are still computed from the original weights.
bool regular_sheet(const Net &s, const Box &b, double tol, Result &out) {
    if (sheet_limit(s, b, tol) > .5 * tol)
        return true;
    Net balanced = s;
    for (int axis : {0, 1}) {
        if ((axis == 0 ? s.m : s.n) != 2)
            continue;
        int stride = axis == 0 ? s.n : 1;
        int count = axis == 0 ? s.n : s.m;
        for (int k : {0, 1}) {
            double w = balanced.p[k * stride][3].mid();
            for (int j = 0; j < count; ++j) {
                H &p = balanced.p[k * stride + j * (axis == 0 ? 1 : s.n)];
                for (I &x : p)
                    x = x / I(w);
            }
        }
    }
    out.work += 2;
    return sheet_limit(balanced, b, tol) > .5 * tol;
}

// A large change of speed can make a single derivative enclosure too
// wide. Split in t only, keeping every possible surface preimage of
// each subinterval. This cannot separate two lifts of the same point.
bool check_sheet(const Net &c, const Net &s, const Box &b, double tol, Result &out, int depth = 0) {
    ++out.work;
    if (regular_sheet(s.cut(b[1], b[2]), b, tol, out))
        return true;
    double mid = b[0].mid();
    if (depth >= 3 || !(b[0].l < mid && mid < b[0].h))
        return false;
    for (I span : {I(b[0].l, mid), I(mid, b[0].h)}) {
        Box part = b;
        part[0] = span;
        out.work += 2;
        if (clip(c, s, tol, part, 2) && !check_sheet(c, s, part, tol, out, depth + 1))
            return false;
    }
    return true;
}

// For a point, uv is the window that its owning endpoint must satisfy.
// For a span, fixed and side identify the linear edge in the local patch.
struct Edge {
    double uv[4];
    int fixed = 0, side = 0;
};
Kind straight_pair(const double *curve, const double *surface, int m, int n, double atol, const double *knots,
                   const double *ptol, Edge &edge, Result &out) {
    Frame frame;
    frame.from(curve, 2);
    auto c = frame.encode(curve, 2, 1, true), s = frame.encode(surface, m, n, true);
    double tol = atol / frame.scale;
    if (!resolved_scale(frame, atol, tol))
        return Unknown;
    Box b = unit();
    out.work += 3;
    if (!clip(c, s, tol, b, 3))
        return Empty;
    for (int k : {1, 2}) {
        if ((k == 1 ? n : m) != 2)
            continue;
        for (int side : {0, 1}) {
            auto &a = out.a;
            auto &z = out.b;
            if (!line_arc(c, s, b, k, side, frame, tol, a, z))
                continue;
            if (!check_sheet(c, s, b, tol, out))
                return Unknown;
            edge.fixed = k;
            edge.side = side;
            out.work += 2;
            // Both images are straight segments with positive weights. Pairing
            // their Cartesian chord fractions gives an affine residual, so the
            // larger endpoint bound controls the entire arc, even for unequal
            // parameter speeds. save also checks the rounded knot positions.
            double low = save(c, s, frame, .25 * tol, a, map_end(a, knots, out.mapped_ends[0]), out);
            double high = save(c, s, frame, .25 * tol, z, map_end(z, knots, out.mapped_ends[1]), out);
            if (!(out.mapped_ends[0].t < out.mapped_ends[1].t))
                return Unknown;
            if (a.t != 0. && !extension(c, s, {0., a.t}, a, tol, knots, ptol, out))
                return Unknown;
            if (z.t != 1. && !extension(c, s, {z.t, 1.}, z, tol, knots, ptol, out))
                return Unknown;
            out.bound = up(max(low, high) * frame.scale);
            out.sample_max = max(out.contacts[0].gap, out.contacts[1].gap);
            return Arc;
        }
    }
    // The adapter must supply the actual pin from an independently checked
    // overlap on the same patch. A standalone point needs the normal search.
    if ((b[0].l == 0.) == (b[0].h == 1.))
        return Unknown;
    out.a.t = b[0].l == 0. ? 0. : 1.;
    Net ss = s.cut(b[1], b[2]);
    ++out.work;
    if (!injective(c.cut(b[0], {0., 1.}), ss) || !regular_sheet(ss, b, tol, out) ||
        !tip(c, s, b, out.a.t, tol, knots, ptol, out) || !b[0].trim(out.a.t))
        return Unknown;
    for (int j = 0; j < 2; ++j) {
        edge.uv[2 * j] = b[j + 1].l;
        edge.uv[2 * j + 1] = b[j + 1].h;
    }
    return Corner;
}
Kind linear(const double *curve, int k, const double *surface, int m, int n, double atol, const double *knots,
            const double *ptol, Edge &edge, Result &out) {
    try {
        if (!valid_arithmetic() || k != 2 || min(m, n) != 2 || max(m, n) > MaxDegree + 1)
            return Unknown;
        return straight_pair(curve, surface, m, n, atol, knots, ptol, edge, out);
    } catch (const Abort &) {
        return Unknown;
    }
}
} // namespace mmcore::csx::overlap
