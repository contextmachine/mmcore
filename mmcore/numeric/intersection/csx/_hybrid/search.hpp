#pragma once

#include "contact.hpp"
#include "field.hpp"

namespace mmcore::csx {
struct Info {
    int work = 0, visited = 0, faces = 0, segments = 0, steps = 0, clips = 0, splits = 0, roots = 0,
        reason = 0;
    int field = 0, all_empty = 0, maxdepth = 0, exactwindows = 0;
    double last[8] = {-1., -1., -1., -1., -1., -1., -1., -1.};
};
struct Search {
    const Context &ctx;
    const Net &c;
    int limit, cap, depthLimit;
    bool projected;
    double *output;
    Info &stats;
    const double *anchor;
    const double *zoom;
    bool endpoints, endpoint_active = false;
    void anchor_region() {
        if (cap < 1 || endpoint_active)
            throw Abort{Unresolved};
        for (int k = 0; k <= 14; k++) {
            spend(1);
            auto x = unit();
            double radius = std::scalbn(1., -k);
            for (int j = 0; j < 3; j++) {
                if (!x[j].trim(I(dn(anchor[j] - radius), up(anchor[j] + radius))))
                    throw Abort{Unresolved};
            }
            if (!turns_once(c.cut(x[0], {0., 1.}), ctx.s.cut(x[1], x[2]), anchor + 3))
                continue;
            owner = x;
            endpoint_active = true;
            for (int i = 0; i < 3; i++) {
                output[i] = anchor[i];
                output[3 + 2 * i] = x[i].l;
                output[4 + 2 * i] = x[i].h;
            }
            stats.roots = 1;
            return;
        }
        throw Abort{Unresolved};
    }
    Box owner{};
    int zoom_count = 0;
    std::vector<Box> previous;
    bool covered(const Box &b) const {
        if (in(b, owner))
            return true;
        for (const auto &box : previous)
            if (in(b, box))
                return true;
        return false;
    }
    bool disjoint(const Box &b) const {
        for (const auto &box : previous)
            if (!separate(b, box))
                return false;
        return true;
    }
    bool save_contact(const Box &box, int axis) {
        if (!endpoints || endpoint_active || stats.roots >= cap)
            return false;
        int a0 = axis == 0 ? 1 : 0, a1 = axis == 2 ? 1 : 2;
        Net cc = c.cut(box[0], {0., 1.}), ss = ctx.s.cut(box[1], box[2]);
        V param = {.5, .5, .5}, J[3];
        for (int i = 0; i < 14; i++) {
            V delta = -1. * residual(cc, ss, param, J);
            V u = J[a0], v = J[a1];
            double a = dot(u, u), b = dot(u, v), d0 = dot(v, v), e = dot(u, delta), f = dot(v, delta);
            double det = a * d0 - b * b;
            if (!(det > 0))
                return false;
            V next = param;
            next[a0] += (d0 * e - b * f) / det;
            next[a1] += (a * f - b * e) / det;
            if (next == param)
                break;
            if (next[a0] < 0 || next[a0] > 1 || next[a1] < 0 || next[a1] > 1)
                return false;
            param = next;
        }
        for (int i = 0; i < 3; i++)
            param[i] = std::clamp(std::fma(box[i].width(), param[i], box[i].l), box[i].l, box[i].h);
        double margin = dn(dn(ctx.tol));
        if (norm(residual(c, ctx.s, param, J)) > margin)
            return false;
        H pt = c.cut({param[0], param[0]}, {0., 1.}).p[0];
        if (!(axis == 0 ? foot_proof(pt, ss) : edge_proof(cc, ss, axis)))
            return false;
        V radii;
        for (int i = 0; i < 3; i++) {
            double speed = norm(J[i]);
            if (!(speed > 0))
                return false;
            radii[i] = min(1., margin * .25 / speed);
        }
        for (int k = 0; k < 8; k++) {
            spend(1);
            Box candidate = unit();
            for (int i = 0; i < 3; i++) {
                double e = std::scalbn(radii[i], -k);
                if (!candidate[i].trim({param[i] - e, param[i] + e}) || candidate[i].width() <= 0)
                    return false;
            }
            auto subc = c.cut(candidate[0], {0., 1.});
            auto subs = ctx.s.cut(candidate[1], candidate[2]);
            if (!inside_ball(subc.bounds(), pt, margin) || !inside_ball(subs.bounds(), pt, margin))
                continue;
            if (!injective(subc, subs))
                continue;
            owner = candidate;
            if (stats.roots >= cap)
                throw Abort{OutputLimit};
            double *dst = output + 9 * stats.roots;
            for (int i = 0; i < 3; i++) {
                dst[i] = param[i];
                dst[3 + 2 * i] = candidate[i].l;
                dst[4 + 2 * i] = candidate[i].h;
            }
            stats.roots++;
            endpoint_active = true;
            return true;
        }
        return false;
    }
    void spend(int amount) {
        if (amount < 0 || stats.work + amount > limit)
            throw Abort{WorkLimit};
        stats.work += amount;
    }
    bool representative(const Net &cc, const Net &ss, Box region, Box search, const V *inv0,
                        double contraction) {
        V x = {search[0].mid(), search[1].mid(), search[2].mid()};
        V best = x;
        double lowest = Inf;
        for (int k = 0; k < 14; k++) {
            V J[3], inv[3];
            V f = residual(cc, ss, x, J);
            double distance = norm(f);
            if (distance < lowest) {
                lowest = distance;
                best = x;
            }
            if (!distance || !inverse(J, inv))
                break;
            V trial = x;
            for (int i = 0; i < 3; i++)
                trial[i] = std::clamp(x[i] - dot(inv[i], f), 0., 1.);
            if (x == trial)
                break;
            x = trial;
            stats.steps++;
        }
        if (!(lowest <= ctx.tol && contraction < 1.))
            return false;
        H p1 = cc.cut({best[0], best[0]}, {0., 1.}).p[0];
        H p2 = ss.cut({best[1], best[1]}, {best[2], best[2]}).p[0];
        double step = 0;
        for (int i = 0; i < 3; i++) {
            I residual = project(p1, inv0[i]) / p1[3] - project(p2, inv0[i]) / p2[3];
            step = max(step, residual.mag());
        }
        double err = up(step / dn(1. - contraction));
        Box enclosure{};
        for (int i = 0; i < 3; i++) {
            if (!search[i].trim(I(best[i]).expand(err)))
                return false;
            enclosure[i] = world(region[i], search[i]);
        }
        V v{};
        for (int i = 0; i < 3; i++)
            v[i] = std::clamp(std::fma(best[i], region[i].width(), region[i].l), region[i].l, region[i].h);
        V J[3];
        V f = residual(c, ctx.s, v, J);
        if (!(norm(f) <= ctx.tol))
            return false;
        I owned = enclosure[0];
        owned.grow(v[0]);
        if (!inside_ball(c.cut(owned, {0., 1.}).bounds(), p1, dn(dn(ctx.tol)) * .5))
            return false;
        if (stats.roots >= cap)
            throw Abort{OutputLimit};
        for (int i = 0; i < stats.roots; i++) {
            bool equal = true;
            for (int j = 0; j < 3; j++)
                equal &= v[j] == output[9 * i + j];
            if (equal)
                throw Abort{Unresolved};
        }
        double *p = output + stats.roots * 9;
        for (int j = 0; j < 3; j++) {
            p[j] = v[j];
            p[3 + 2 * j] = enclosure[j].l;
            p[4 + 2 * j] = enclosure[j].h;
        }
        stats.roots++;
        return true;
    }
    void visit(Box b, int axis, int depth) {
        const bool face = axis >= 0;
        const double tol = face ? ctx.tol : 0.;
        stats.maxdepth = max(stats.maxdepth, depth);
        if (depth > depthLimit)
            throw Abort{face ? Boundary : Unresolved};
        for (int round = 0; round < 12; round++) {
            if (!face && endpoint_active && covered(b))
                return;
            stats.last[6] = axis;
            stats.last[7] = endpoint_active;
            for (int k = 0; k < 3; k++) {
                stats.last[2 * k] = b[k].l;
                stats.last[2 * k + 1] = b[k].h;
            }
            spend(1);
            if (face)
                stats.faces++;
            else
                stats.visited++;
            Net cc = c.cut(b[0], {0., 1.}), ss = ctx.s.cut(b[1], b[2]);
            Box clipped = unit();
            if (!test_axes(cc, ss, tol, clipped))
                return;
            V J[3], B[3];
            V r = residual(cc, ss, {.5, .5, .5}, J);
            if (face) {
                if (norm(r) <= tol && (!endpoints || endpoint_active))
                    throw Abort{Boundary};
                if (!face_axes(cc, ss, J, axis, tol, clipped))
                    return;
            } else if (inverse(J, B)) {
                double contraction = 0.;
                int kind = kraw(cc, ss, B, clipped, projected, contraction);
                if (kind < 0)
                    return;
                bool allow = true;
                if (endpoint_active) {
                    Box rem;
                    for (int i = 0; i < 3; i++)
                        rem[i] = world(b[i], clipped[i]);
                    if (covered(rem))
                        return;
                    allow = separate(rem, owner) && disjoint(rem);
                }
                if (kind == 1 && allow) {
                    if (representative(cc, ss, b, clipped, B, contraction))
                        return;
                    throw Abort{Unresolved};
                }
            }
            double min_ratio = 1.;
            int split = -1;
            double remaining = 0.;
            for (int i = 0; i < 3; i++)
                if (i != axis) {
                    double extent = clipped[i].width();
                    double score = maxabs(J[i]) * extent;
                    if (score > remaining) {
                        remaining = score;
                        split = i;
                    }
                    if (extent < .9) {
                        double extra = max(.15 * extent, .0078125);
                        I a = clipped[i].expand(extra);
                        a.trim({0., 1.});
                        auto child = world(b[i], a);
                        if (!(child.width() > 0.))
                            throw Abort{face ? Boundary : Unresolved};
                        min_ratio = min(min_ratio, child.width() / b[i].width());
                        b[i] = child;
                    }
                }
            if (min_ratio < .8 && round < 11) {
                stats.clips++;
                continue;
            }
            if (face && save_contact(b, axis))
                return;
            if (split < 0 || depth >= depthLimit)
                throw Abort{face ? Boundary : Unresolved};
            double mid = b[split].mid();
            if (!(b[split].l < mid && mid < b[split].h))
                throw Abort{face ? Boundary : Unresolved};
            Box left = b;
            left[split].h = mid;
            b[split].l = mid;
            stats.splits++;
            visit(left, axis, depth + 1);
            visit(b, axis, depth + 1);
            return;
        }
    }
    void refine_region(const double *p) {
        if (endpoint_active)
            throw Abort{Unresolved};
        for (int j = 0; j < 3; j++) {
            owner[j] = {p[2 * j], p[2 * j + 1]};
            if (!(owner[j].l >= 0 && owner[j].h <= 1. && owner[j].width() > 0))
                throw Abort{Unresolved};
        }
        if (!disjoint(owner))
            throw Abort{Unresolved};
        p += 6;
        Net zc = c;
        Context zs = ctx;
        zs.tol = up(ctx.world_tol);
        for (Net *obj : {&zc, &zs.s}) {
            for (auto &h : obj->p) {
                for (int j = 0; j < 4; j++) {
                    h[j] = {dn(*p), up(*p)};
                    p++;
                }
                if (!(h[3].l > 0.))
                    throw Abort{Arithmetic};
            }
        }
        const int offset = stats.roots;
        Search z{zs, zc, limit, cap - offset, depthLimit, projected, output + 9 * offset,
                 stats, nullptr, nullptr, false};
        stats.roots = 0;
        z.visit(unit(), -1, 0);
        stats.roots += offset;
        for (int i = offset; i < stats.roots; i++) {
            double *row = output + 9 * i;
            for (int j = 0; j < 3; j++) {
                I q = world(owner[j], {row[3 + 2 * j], row[4 + 2 * j]});
                row[3 + 2 * j] = q.l;
                row[4 + 2 * j] = q.h;
                row[j] = std::clamp(std::fma(owner[j].width(), row[j], owner[j].l), owner[j].l, owner[j].h);
            }
            for (int k = 0; k < i; k++)
                if (row[0] == output[9 * k] && row[1] == output[9 * k + 1] && row[2] == output[9 * k + 2])
                    throw Abort{Unresolved};
        }
        endpoint_active = true;
    }
    // Phase 1 has already returned this curve endpoint. Phase 2 normally
    // retires boxes within 2*ptol of such a point. Use a smaller box here
    // and also enclose *both* images inside a ball of radius tol/2.
    void resolved_endpoint(const double *p) {
        if (!(p[0] == 0. || p[0] == 1.))
            throw Abort{Unresolved};
        const H &pt = p[0] == 0. ? c.p.front() : c.p.back();
        const double radius = dn(.5 * dn(ctx.tol));
        Box b = unit();
        for (int i = 0; i < 3; ++i) {
            if (!(p[i] >= 0. && p[i] <= 1. && p[i + 3] > 0.))
                throw Abort{Unresolved};
            b[i].trim({p[i] - p[i + 3], p[i] + p[i + 3]});
        }
        for (int k = 0; k < 8; ++k) {
            spend(1);
            if (inside_ball(c.cut(b[0], {0., 1.}).bounds(), pt, radius) &&
                inside_ball(ctx.s.cut(b[1], b[2]).bounds(), pt, radius)) {
                if (!disjoint(b) || (endpoint_active && !separate(owner, b)))
                    throw Abort{Unresolved};
                if (endpoint_active)
                    previous.push_back(owner);
                owner = b;
                endpoint_active = true;
                return;
            }
            // Curve motion can dominate on an almost tangent span.
            double step = std::scalbn(p[3], -k - 1);
            b[0].trim({p[0] - step, p[0] + step});
        }
        throw Abort{Unresolved};
    }
    void run(bool cad, bool gate, const double *resolved = nullptr) {
        spend(1);
        auto ch = c.bounds();
        for (int j = 0; j < 3; j++) {
            I target = ctx.hull[j].expand(cad ? ctx.tol : 0);
            if (!target.trim(ch[j])) {
                stats.all_empty = 1;
                return;
            }
        }
        stats.field = ctx.degree;
        if (ctx.degree)
            spend(1 + ctx.degree * ctx.degree);
        auto segs = windows(ctx, c, cad);
        stats.segments = int(segs.size());
        if (segs.empty()) {
            stats.all_empty = 2;
            return;
        }
        auto check_faces = [&](I seg) {
            for (int i = 0; i < 3; i++)
                for (int side = 0; side < 2; side++) {
                    if (i == 0 && (side < seg.l || side > seg.h))
                        continue;
                    Box b = unit();
                    b[0] = seg;
                    b[i] = double(side);
                    visit(b, i, 0);
                }
        };
        auto equations = cad && ctx.degree ? windows(ctx, c, false) : segs;
        stats.exactwindows = int(equations.size());
        if (cad && segs.size() > 1 && !anchor && !zoom) {
            for (I group : segs) {
                endpoint_active = false;
                check_faces(group);
                if (!gate)
                    for (I r : equations)
                        if (r.trim(group)) {
                            Box b = unit();
                            b[0] = r;
                            visit(b, -1, 0);
                        }
            }
            return;
        }
        if (cad)
            for (I seg : segs)
                check_faces(seg);
        if (gate)
            return;
        if (anchor)
            anchor_region();
        if (zoom) {
            const auto stride = 6 + 4 * (c.p.size() + ctx.s.p.size());
            for (int i = 0; i < zoom_count; i++) {
                if (i) {
                    spend(i);
                    previous.push_back(owner);
                    endpoint_active = false;
                }
                refine_region(zoom + i * stride);
            }
        }
        if (resolved)
            resolved_endpoint(resolved);
        for (I seg : equations) {
            Box b = unit();
            b[0] = seg;
            visit(b, -1, 0);
        }
    }
};
bool valid_arithmetic() {
    volatile double half = 0.5;
    volatile double tiny = std::numeric_limits<double>::min();
    volatile double subnormal = half * tiny;
    return std::fegetround() == FE_TONEAREST && subnormal + subnormal == tiny;
}
Context *prepare_target(const double *s, int m, int n, double tol, int d, const double *coeff,
                        const double *o, double scale) {
    try {
        if (!valid_arithmetic())
            return nullptr;
        return new Context(s, m, n, tol, d, coeff, o, scale);
    } catch (const Abort &) {
        return nullptr;
    }
}

void run_search(const Context &ctx, const double *c, int n, bool cad, bool projected, bool gate,
                bool endpoints, int limit, int cap, int depth, double *output, Info &stats,
                const double *anchor, const double *zoom, int zoom_count, const double *resolved) {
    try {
        if (!valid_arithmetic() || n < 2 || n > Max || cap < 0 || depth < 0 || depth > 32)
            throw Abort{Arithmetic};
        Net curve = ctx.frame.encode(c, n, 1);
        Search s{ctx, curve, limit, cap, depth, projected, output, stats, anchor, zoom, endpoints};
        s.zoom_count = zoom_count;
        s.run(cad, gate, resolved);
    } catch (const Abort &e) {
        stats.reason = e.reason;
    }
}
}
