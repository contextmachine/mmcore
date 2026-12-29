#pragma once
#include "overlap.hpp"

namespace mmcore::csx::overlap {

// Two positive-distance witnesses at a shared knot can be rounded
// representatives of one constrained minimum. Require a strictly convex
// squared-distance function and an interior stationary point on the
// common face. The whole box must stay inside the tolerance band.
bool common_minimum(const double *curve, int count, const double *surface, int m, int n, int axis,
                    const double *bounds, double atol) {
    try {
        if (!valid_arithmetic() || min(count, min(m, n)) < 2 || max(count, max(m, n)) > MaxDegree + 1 ||
            axis < 0 || axis > 2)
            return false;
        Frame frame;
        frame.from(curve, count);
        double tol = atol / frame.scale;
        if (!resolved_scale(frame, atol, tol))
            return false;
        Box b;
        for (int i = 0; i < 3; ++i) {
            double lo = bounds[2 * i], hi = bounds[2 * i + 1];
            if (!(0. <= lo && lo <= hi && hi <= 1.) || ((i == axis) != (lo == hi)))
                return false;
            b[i] = {lo, hi};
        }
        Net c = frame.encode(curve, count, 1, true).cut(b[0], {0., 1.});
        Net s = frame.encode(surface, m, n, true).cut(b[1], b[2]);
        if (!inside_ball(c.bounds(), c.p[0], .5 * tol) || !inside_ball(s.bounds(), c.p[0], .5 * tol))
            return false;
        if (!(axis == 0 ? foot_proof(c.p[0], s) : edge_proof(c, s, axis)))
            return false;
        // A tolerance proposal can also be the rounded representative
        // of a true zero. Only consolidate strictly separated minima.
        for (int pass = 0; pass < 4; ++pass) {
            Box clipped = unit();
            if (!test_axes(c,s,0.,clipped))
                return true;
            V J[3];
            residual(c,s,{.5,.5,.5},J);
            if (!face_axes(c,s,J,axis,0.,clipped))
                return true;
            c = c.cut(clipped[0], {0.,1.});
            s = s.cut(clipped[1], clipped[2]);
        }
        return false;
    } catch (const Abort &) {
        return false;
    }
}

inline I dp(const Box &a, V n) { return n[0] * a[0] + n[1] * a[1] + n[2] * a[2]; }
inline double diameter(const Box &a) {
    Box d;
    for (int k = 0; k < 3; ++k)
        d[k] = a[k] - a[k];
    return length_bound(d);
}
inline V mid3(const Box &a) { return {a[0].mid(), a[1].mid(), a[2].mid()}; }

Box partial(const Net &n, int axis, I u, I v, const H &point) {
    const H d = grad_h(n, axis, true, u, v);
    Box r;
    for (int i = 0; i < 3; i++)
        r[i] = (d[i] - point[i] / point[3] * d[3]) / point[3];
    return r;
}

// At a tangential departure the ordinary straight segment bound in
// (t,u,v) can be much wider than the distance tolerance. Work on the
// clipped unit cube, oriented from the pin into the curve. For a contact
// at distance d in t, write its surface displacement as beta*d + e.
// Projecting the mean-value equations onto two coordinates bounds e
// for every contact, including contacts at the edge of the patch.
bool tangent_attachment(const Net &cc, const Net &ss, const Box &b, End pin, double tol, const double *knots,
                        const double *ptol) {
    if (!in({pin.t, pin.u, pin.v}, b))
        return false;
    Jets C(cc, false), S(ss, true);
    const double orient = pin.t == 0. ? 1. : -1.;
    I uv[2];
    for (int i = 0; i < 2; ++i) {
        auto w = b[i + 1];
        I delta = I(w.h) - w.l;
        if (!(delta.l > 0.))
            return false;
        uv[i] = (I(i ? pin.v : pin.u) - w.l) / delta;
        if (!uv[i].trim({0., 1.}))
            return false;
    }
    H hp = cc.value(pin.t, 0.), hs = ss.value(uv[0], uv[1]);
    Box r0, dc, pr = partial(cc, 0, pin.t, 0., hp);
    Box D[2] = {partial(ss, 0, uv[0], uv[1], hs), partial(ss, 1, uv[0], uv[1], hs)};
    for (int k = 0; k < 3; ++k) {
        r0[k] = hp[k] / hp[3] - hs[k] / hs[3];
        pr[k] = orient * pr[k];
        // Keep the derivative in Jets in the original orientation. It
        // enters the rational Hessian together with the weight derivative.
        dc[k] = orient * C.r[0][k];
    }
    V g[3], inv[3];
    g[0] = mid3(D[0]);
    g[1] = mid3(D[1]);
    g[2] = cross(g[0], g[1]);
    if (!inverse(g, inv))
        return false;
    V normal = (1. / norm(g[2])) * g[2];
    int drop = 0;
    for (int i : {1, 2})
        if (abs(normal[i]) > abs(normal[drop]))
            drop = i;
    int j = (drop + 1) % 3, k = (drop + 2) % 3;
    I det = S.r[0][j] * S.r[1][k] - S.r[0][k] * S.r[1][j];
    if (!det.outside())
        return false;
    I slope[2], offset[2];
    // Join the pin to any contact by t=lambda*d and
    // UV=UV0+lambda*beta*d+lambda^2*e. Clamp beta so the quadratic's
    // middle control stays in the square. speed bounds the derivative
    // of this path via UV' = deltaUV + (2*lambda-1)*e.
    double beta[2], dev[2], speed[2];
    Box acc = C.second_derivative(0, 0);
    double diam = diameter(acc);
    for (int i = 0; i < 2; ++i) {
        double sign = (i == 0) == (det.l > 0) ? 1. : -1.;
        auto &v = S.r[1 - i];
        I a = (sign * v[k]) / (det.l > 0. ? det : -det), z = (-sign * v[j]) / (det.l > 0. ? det : -det);
        slope[i] = a * dc[j] + z * dc[k];
        offset[i] = a * r0[j] + z * r0[k];
        double raw = dot(inv[i], mid3(pr));
        beta[i] = max(-2. * uv[i].l, min(raw, 2. * max(0., dn(1. - uv[i].h))));
        dev[i] =
            up((offset[i] + I(0., 1.) * (slope[i] - beta[i])).mag() + up(tol * length_bound({a, z, 0.})));
        double displacement = max(uv[i].h, up(1. - uv[i].l));
        dev[i] = min(dev[i], up(displacement + abs(beta[i])));
        speed[i] = up(displacement + dev[i]);
        diam = up(diam + up(2. * dev[i] * diameter(S.r[i])));
    }
    // Bound the oscillation of the residual second derivative along
    // each such path. The endpoint displacement and e are fixed on it.
    // Separately, for exact zeros deltaUV = offset + slope*d with no
    // tolerance perturbation. Taylor expansion along the straight chord
    // projected on the pin normal gives 0 in A + B*d + F*d^2.
    Box rp = pr;
    I A = dp(r0, normal), B = dp(pr, normal), F = 0.5 * dp(acc, normal);
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 3; k++)
            rp[k] = rp[k] - beta[i] * D[i][k];
        A = A - dp(D[i], normal) * offset[i];
        B = B - dp(D[i], normal) * slope[i];
        for (int j = 0; j < 2; ++j) {
            auto H = S.second_derivative(i, j);
            I g = 0.5 * dp(H, normal);
            A = A - g * offset[i] * offset[j];
            B = B - 2. * g * offset[i] * slope[j];
            F = F - g * slope[i] * slope[j];
            I span = diameter(H) * I(speed[i]) * I(speed[j]) +
                     2. * length_bound(H) * (I(dev[i]) * speed[j] + I(dev[j]) * speed[i]);
            diam = up(diam + span.h);
        }
    }
    // Interpolate r(0), r(1) with weights 1-lambda^2, lambda^2. The
    // integral remainder uses kernel (lambda-x)_+ - lambda^2*(1-x).
    // Its integral is zero and its positive area is
    // lambda^2*(1-lambda)/(2*(1+lambda)) <= (1-lambda^2)/8.
    // Together with lambda*(1-lambda) <= (1-lambda^2)/2 this proves
    // the whole path stays in the band whenever the endpoint does.
    double cost = up(up(length_bound(r0) + up(.5 * length_bound(rp))) + up(.125 * diam));

    if (!(cost <= tol))
        return false;
    if (F.h < 0) {
        A = -A;
        B = -B;
        F = -F;
    }
    if (F.l <= 0.)
        return false;
    // A lower quadratic envelope bounds the distance of every possible
    // root from the pin. Reserve half the parameter tolerance for assembly.
    double a = max(0., -A.l), f = F.l, d = max(0., -B.l);
    if (A.l > 0. && up(d * d) < dn(4. * f * A.l))
        return true;
    I delta = I(d) * d + 4. * I(f) * a;
    double bound = up(up(d + up(std::sqrt(delta.h))) / (2. * f));
    I x{0., bound};
    Box diff{x, offset[0] + x * slope[0], offset[1] + x * slope[1]};
    for (int i = 0; i < 3; i++) {
        double width = up(knots[2 * i + 1] - knots[2 * i]);
        if (!(up(up(diff[i].mag() * up(b[i].width())) * width) <= .5 * ptol[i]))
            return false;
    }
    return up(length_bound(C.r[0]) * bound) < .5 * tol;
}

// A face solve only proposes a pin. Select the direction of entry at a
// surface edge. Tangential motion along an edge cannot by itself pin t.
bool face_pin(const Net &c, const Net &s, const Box &b, int k, double side, End &ep, bool &enter,
              bool &clipped, double tol) {
    clipped = false;
    int i = k == 0 ? 1 : 0, j = k == 2 ? 1 : 2;
    V q{.5, .5, .5};
    q[k] = side;
    if (!k) {
        q[1] = b[1].mid();
        q[2] = b[2].mid();
    }
    V J[3];
    for (int it = 0; it < 20; it++) {
        V r = residual(c, s, q, J);
        int status = trial_step(-1. * r, J[i], J[j], q[i], q[j]);
        if (status < 0)
            return false;
        if (status > 0)
            break;
        if (it == 19)
            return false;
    }
    double gap = norm(residual(c, s, q, J));
    if (!(gap <= tol))
        return false;
    for (int id : {i, j}) {
        if (id == 0) {
            if (!(q[0] > 0. && q[0] < 1.))
                return false;
            continue;
        }
        double edge = q[id] < .5 ? 0. : 1.;
        // Near a noisy joint, try the shared edge when shifting to it costs
        // no more than the projection error. Never snap a resolved inset.
        double move = abs(q[id] - edge) * norm(J[id]);
        if (move <= min(.25 * tol, 2. * gap))
            q[id] = edge;
        clipped |= q[id] < 0. || q[id] > 1.;
        q[id] = std::clamp(q[id], 0., 1.);
    }
    if (k && c.m == 2 && (q[j] == 0. || q[j] == 1.)) {
        // Two incident patches can propose the same corner from
        // different edge tangents. Use the common vertex for the final
        // chord parameter, independent of the order of the edge solves.
        V x, y;
        V a = evaluate(c, 0., 0., x, y), d = evaluate(c, 1., 0., x, y) - a;
        V vertex = evaluate(s, q[1], q[2], x, y);
        double ratio = dot(vertex - a, d) / dot(d, d);
        if (!(ratio > 0. && ratio < 1.))
            return false;
        double r = ratio * c.p[0][3].mid();
        q[0] = r / (r + (1. - ratio) * c.p[1][3].mid());
    }
    if (!(norm(residual(c, s, q, J)) <= tol))
        return false;
    if (k == 0)
        enter = side == 0.;
    else {
        V tangents[3] = {-1. * J[1], -1. * J[2], cross(J[1], J[2])}, inv[3];
        if (!inverse(tangents, inv))
            return false;
        double rate = dot(inv[k - 1], J[0]);
        if (!(abs(rate) > 1.e-8 * norm(inv[k - 1]) * norm(J[0])))
            return false;
        enter = (rate > 0.) == (side == 0.);
    }
    ep = {q[0], q[1], q[2]};
    return true;
}

bool attached(const Net &c, const Net &s, Box b, End pin, double tol, const double *knots, const double *ptol,
              Result &out) {
    if (!in({pin.t, pin.u, pin.v}, b))
        return false;
    // Cheap transverse case. The endpoint must own the complete contact
    // box and no other zero may lie in it.
    out.work += 3;
    Net cc = c.cut(b[0], {0., 1.}), ss = s.cut(b[1], b[2]);
    if (sheet_limit(ss, b, tol) > 0. && up(curvature(cc, false) + curvature(ss, true)) <= tol) {
        Box roots = b;
        out.work += 5;
        if (!clip(c, s, 0., roots, 5))
            return true;
    }
    for (int rounds : {6, 6, 10}) {
        out.work += rounds + 5;
        if (!clip(c, s, tol, b, rounds))
            return false;
        cc = c.cut(b[0], {0., 1.});
        ss = s.cut(b[1], b[2]);
        if (sheet_limit(ss, b, tol) > 0. && tangent_attachment(cc, ss, b, pin, tol, knots, ptol))
            return true;
    }
    return false;
}

// Final separation on a tilted boundary. A Euclidean tolerance ball
// projects more tightly than the coordinate box used in the broad pass.
bool separated(const Net &c, const Net &s, const Box &b, double tol) {
    Net cc = c.cut(b[0], {0., 1.}), ss = s.cut(b[1], b[2]);
    V u, v;
    evaluate(ss, .5, .5, u, v);
    V n = cross(u, v);
    for (auto d : {cross(u, n), cross(v, n), n}) {
        double pad = up(tol * length_bound({d[0], d[1], d[2]}));
        Box region = unit();
        if (!clip2(Axis(cc, d), Axis(ss, d), pad, region))
            return true;
    }
    return false;
}

// Here clipping has excluded all six boundary faces. A strict Krawczyk
// inclusion isolates one root in the entire remaining parameter box.
Kind crossing(const Net &c, const Net &s, const Frame &frame, const Box &b, double atol, const double *knots,
              Result &out) {
    out.work += 3;
    Net cc = c.cut(b[0], {0., 1.}), ss = s.cut(b[1], b[2]);
    V J[3], inv[3];
    residual(cc, ss, {.5, .5, .5}, J);
    if (!inverse(J, inv))
        return Unknown;
    Box roots = unit();
    double q = 0.;
    if (kraw(cc, ss, inv, roots, true, q) != 1)
        return Unknown;
    Context ctx(frame, s, atol);
    Info info;
    double buf[9];
    Search search{ctx, c, 20, 1, 1, true, buf, info, nullptr, nullptr, false};
    if (!search.representative(cc, ss, b, roots, inv, q))
        return Unknown;
    out.work += info.steps;
    out.a = {buf[0], buf[1], buf[2]};
    save(c, s, frame, .5 * (atol / frame.scale), out.a, map_end(out.a, knots, out.mapped_ends[0]), out);
    return Crossing;
}

Kind span(const double *curve, int count, const double *surface, int m, int n, double atol,
          const double *knots, const double *ptol, Result &out) {
    try {
        if (!valid_arithmetic() || min(count, min(m, n)) < 2 || max(count, max(m, n)) > MaxDegree + 1)
            return Unknown;
        Frame frame;
        frame.from(curve, count);
        double tol = atol / frame.scale;
        if (!resolved_scale(frame, atol, tol))
            return Unknown;
        Net c = frame.encode(curve, count, 1, true), s = frame.encode(surface, m, n, true);
        Box b = unit();
        out.work += 2;
        if (!clip(c, s, tol, b, 2))
            return Empty;
        auto interior = [&] {
            return std::all_of(b.begin(), b.end(), [](I d) { return d.l > 0. && d.h < 1.; });
        };
        if (interior()) {
            Kind answer = crossing(c, s, frame, b, atol, knots, out);
            if (answer != Unknown)
                return answer;
        }
        if (b[0].l > 0. && b[0].h < 1.) {
            ++out.work;
            if (!clip(c, s, tol, b, 1))
                return Empty;
            if (interior())
                return crossing(c, s, frame, b, atol, knots, out);
        }
        End a{2., 0., 0.}, z{-1., 0., 0.};
        // A projection clamped from outside a patch is evidence for an
        // attached point, but must not extend an arc past its edge pin.
        End start = a, finish = z;
        for (int k = 0; k < 3 && !(a.t == 0. && z.t == 1.); ++k)
            for (double side : {0., 1.}) {
                if (b[k].l > side || b[k].h < side)
                    continue;
                out.work++;
                End p;
                bool enter, clipped;
                if (!face_pin(c, s, b, k, side, p, enter, clipped, tol))
                    continue;
                if (!k)
                    (enter ? start : finish) = p;
                if (clipped)
                    continue;
                if (enter && p.t < a.t)
                    a = p;
                if (!enter && p.t > z.t)
                    z = p;
            }
        V x, y;
        double chord = 0.;
        if (a.t < z.t)
            chord = norm(evaluate(c, a.t, 0, x, y) - evaluate(c, z.t, 0, x, y));
        // Two solutions of different face equations can describe just
        // one noisy endpoint. Only distinct proposals can be considered
        // for the short link between two independently verified arcs.
        if (chord > 0. && chord < 8. * tol) {
            V J[3];
            double first = norm(residual(c, s, {a.t, a.u, a.v}, J));
            double last = norm(residual(c, s, {z.t, z.u, z.v}, J));
            if (chord <= first + last + 64. * std::numeric_limits<double>::epsilon())
                chord = 0.;
        }
        if (!(chord > 0.)) {
            if ((start.t == 0.) == (finish.t == 1.)) {
                out.work += 3;
                if (!clip(c, s, tol, b, 2) || separated(c, s, b, tol))
                    return Empty;
                if (interior())
                    return crossing(c, s, frame, b, atol, knots, out);
                return Unknown;
            }
            End p = start.t == 0. ? start : finish;
            if (!attached(c, s, b, p, tol, knots, ptol, out))
                return Unknown;
            out.a = p;
            save(c, s, frame, .25 * tol, p, map_end(p, knots, out.mapped_ends[0]), out);
            return Attachment;
        }
        out.a = a;
        out.b = z;
        out.work += 4;
        if (!uv_path(c, s, b, tol, out, true))
            return Unknown;
        if (a.t != 0. && !fringe(c, s, {0., a.t}, tol, out.bound, out.work, b))
            return Unknown;
        if (z.t != 1. && !fringe(c, s, {z.t, 1.}, tol, out.bound, out.work, b))
            return Unknown;
        if (!contacts(c, s, frame, tol, knots, out, true))
            return Unknown;
        out.bound = up(out.bound * frame.scale);
        out.sample_max *= frame.scale;
        if (!(out.bound <= atol && out.sample_max <= atol))
            return Unknown;
        return chord < 8. * tol ? Connector : Arc;
    } catch (const Abort &) {
        return Unknown;
    }
}
} // namespace mmcore::csx::overlap
