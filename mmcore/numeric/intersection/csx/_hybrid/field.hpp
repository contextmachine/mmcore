#pragma once

#include "interval.hpp"

namespace mmcore::csx {
double choose(int n, int i) {
    double v = 1;
    for (int j = 1; j <= min(i, n - i); j++)
        v = (v * (n - j + 1)) / j;
    return v;
}
struct Poly {
    int m = 0, n = 0;
    std::vector<I> a;
    Poly() = default;
    Poly(int x, int y) : m(x), n(y), a(x * y, I(0.)) {}
    void sum(const Poly &other) {
        if (!other.m)
            return;
        if (!m) {
            *this = other;
            return;
        }
        if (m != other.m || n != other.n)
            throw Abort{Arithmetic};
        for (std::size_t i = 0; i < a.size(); i++)
            a[i] = a[i] + other.a[i];
    }
    Poly times(const Poly &x) const {
        if (!m || !x.m)
            return {};
        Poly z(m + x.m - 1, n + x.n - 1);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < x.m; k++)
                    for (int l = 0; l < x.n; l++) {
                        I &v = z.a[(i + k) * z.n + j + l];
                        v = v + a[i * n + j] * x.a[k * x.n + l];
                    }
        return z;
    }
};
struct Pullback {
    Poly h[4];
    std::vector<Poly> weights;
    int side;
    const double *coeff;
    Pullback(const Net &a, int d, const double *c) : side(d + 1), coeff(c) {
        for (int k = 0; k < 4; k++) {
            h[k] = Poly(a.m, a.n);
            for (int i = 0; i < a.m; i++)
                for (int j = 0; j < a.n; j++) {
                    double factor = choose(a.m - 1, i) * choose(a.n - 1, j);
                    h[k].a[i * a.n + j] = factor * a.p[i * a.n + j][k];
                }
        }
        weights.reserve(side);
        weights.emplace_back(1, 1);
        weights[0].a[0] = 1.;
        for (int k = 0; k < d; k++)
            weights.push_back(weights.back().times(h[3]));
    }
    Poly compose(int axis, int offset, int d) const {
        if (axis == 3) {
            double value = coeff[offset];
            if (value == 0)
                return {};
            Poly z = weights[d];
            for (auto &c : z.a)
                c = value * c;
            return z;
        }
        Poly result;
        for (int i = d; i >= 0; i--) {
            Poly term = compose(axis + 1, offset * side + i, d - i);
            result = result.times(h[axis]);
            result.sum(term);
        }
        return result;
    }
};
std::vector<double> fit_quadric(const Net &s) {
    V du, dv;
    V center = evaluate(s, .5, .5, du, dv);
    V n = cross(du, dv);
    if (!norm(n))
        return {};
    n = (1. / norm(n)) * n;
    double M[9][10] = {};
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++) {
            V x = evaluate(s, .25 * i, .25 * j, du, dv) - center;
            double a = x[0], b = x[1], c = x[2];
            double d[9] = {a, b, c, a * a, b * b, c * c, a * b, b * c, a * c};
            for (int k = 0; k < 9; k++)
                for (int l = 0; l < 9; l++)
                    M[k][l] += d[k] * d[l];
        }
    double weight = 0;
    for (int k = 0; k < 9; k++)
        weight = max(weight, M[k][k]);
    if (!(weight > 0))
        return {};
    for (int k = 0; k < 9; k++) {
        M[k][k] += weight * 0x1p-38;
        if (k < 3) {
            for (int l = 0; l < 3; l++)
                M[k][l] += weight * n[k] * n[l];
            M[k][9] = weight * n[k];
        }
    }
    for (int j = 0; j < 9; j++) {
        int p = j;
        for (int k = j + 1; k < 9; k++)
            if (abs(M[k][j]) > abs(M[p][j]))
                p = k;
        if (p != j)
            for (int k = j; k <= 9; k++)
                std::swap(M[p][k], M[j][k]);
        double a = M[j][j];
        if (!std::isfinite(a) || a == 0.)
            return {};
        for (int k = j; k <= 9; k++)
            M[j][k] /= a;
        for (int i = 0; i < 9; i++)
            if (i != j) {
                double z = M[i][j];
                for (int k = j; k <= 9; k++)
                    M[i][k] -= z * M[j][k];
            }
    }
    double a[9];
    for (int j = 0; j < 9; j++)
        a[j] = M[j][9];
    const auto [x, y, z] = center;
    std::vector<double> q(27);
    q[18] = a[3];
    q[6] = a[4];
    q[2] = a[5];
    q[12] = a[6];
    q[4] = a[7];
    q[10] = a[8];
    q[9] = a[0] - 2 * a[3] * x - a[6] * y - a[8] * z;
    q[3] = a[1] - 2 * a[4] * y - a[6] * x - a[7] * z;
    q[1] = a[2] - 2 * a[5] * z - a[7] * y - a[8] * x;
    q[0] = x * (a[3] * x - a[0]) + y * (a[4] * y - a[1]) + z * (a[5] * z - a[2]) + a[6] * x * y +
           a[7] * y * z + a[8] * x * z;
    return q;
}

struct Context {
    Frame frame;
    Net s;
    Box hull;
    double tol, world_tol;
    int degree = 0;
    std::vector<double> coeff;
    I field;
    double pad = 0.;
    Context(const Frame &f, Net net, double tau)
        : frame(f), s(std::move(net)), hull(s.bounds()), tol(up(tau / frame.scale)), world_tol(tau) {}
    Context(const double *pts, int m, int n, double tau, int d, const double *c, const double *origin,
            double scale) {
        if (m < 2 || n < 2 || m > Max || n > Max || d > 12 || d < -1 || !(tau > 0 && std::isfinite(tau)))
            throw Abort{Arithmetic};
        if (d > 0) {
            if (!c || !origin || !std::isnormal(scale) || scale <= 0 ||
                std::scalbn(1., std::ilogb(scale)) != scale)
                throw Abort{Arithmetic};
            frame = {{origin[0], origin[1], origin[2]}, scale};
        } else
            frame.from(pts, m * n);
        s = frame.encode(pts, m, n);
        hull = s.bounds();
        world_tol = tau;
        tol = up(tau / frame.scale);
        if (d == 0)
            return;
        if (d < 0) {
            degree = 2;
            coeff = fit_quadric(s);
            if (coeff.empty()) {
                degree = 0;
                return;
            }
        } else {
            degree = d;
            coeff.assign(c, c + (d + 1) * (d + 1) * (d + 1));
        }
        Pullback pull(s, degree, coeff.data());
        Poly f = pull.compose(0, 0, degree);
        if (!f.m) {
            degree = 0;
            return;
        }
        auto &w = pull.weights.back();
        for (std::size_t i = 0; i < f.a.size(); i++)
            field.grow(f.a[i] / w.a[i]);
        I power[3][13];
        for (int k = 0; k < 3; k++) {
            I range = hull[k].expand(tol);
            power[k][0] = 1.;
            for (int j = 1; j <= degree; j++)
                power[k][j] = power[k][j - 1] * range;
        }
        I grad[3] = {0., 0., 0.};
        int r = degree + 1;
        for (int i = 0; i <= degree; i++)
            for (int j = 0; j <= degree - i; j++)
                for (int k = 0; k <= degree - i - j; k++) {
                    int p[3] = {i, j, k};
                    double v = coeff[(i * r + j) * r + k];
                    if (!v)
                        continue;
                    for (int axis = 0; axis < 3; axis++)
                        if (p[axis]) {
                            I g = double(p[axis]) * I(v);
                            for (int l = 0; l < 3; l++)
                                g = g * power[l][p[l] - (l == axis)];
                            grad[axis] = grad[axis] + g;
                        }
                }
        pad = gap_margin({grad[0].mag(), grad[1].mag(), grad[2].mag()}, tol);
    }
};
using Segments = std::vector<I>;
void carve(std::vector<I> w, int depth, I dom, Segments &out) {
    int n = int(w.size());
    if (n == 0) {
        out.push_back(dom);
        return;
    }
    bool pos = true, neg = true, all = true;
    for (I a : w) {
        pos &= a.l > 0;
        neg &= a.h < 0;
        all &= !a.outside();
    }
    if (pos || neg)
        return;
    if (depth > 0 && !all) {
        std::vector<I> lo(n), hi(n);
        for (int i = 0; i < n; i++) {
            lo[i] = w[0];
            hi[n - i - 1] = w[n - 1 - i];
            for (int j = 0; j + 1 < n - i; j++)
                w[j] = .5 * (w[j] + w[j + 1]);
        }
        carve(std::move(lo), depth - 1, {dom.l, dom.mid()}, out);
        carve(std::move(hi), depth - 1, {dom.mid(), dom.h}, out);
        return;
    }
    I r(0., 1.);
    if (!all && !clip1(w.data(), n, r))
        return;
    if (!all)
        r = r.expand(r.width() * .5);
    r.trim({0., 1.});
    I cut = world(dom, r);
    if (!out.empty() && cut.l <= out.back().h)
        out.back().grow(cut);
    else
        out.push_back(cut);
}
Segments windows(const Context &ctx, const Net &c, bool cad) {
    if (ctx.degree <= 0)
        return {{0., 1.}};
    Pullback p(c, ctx.degree, ctx.coeff.data());
    Poly f = p.compose(0, 0, ctx.degree);
    if (!f.m)
        return {{0., 1.}};
    I band = ctx.field.expand(cad ? ctx.pad : 0);
    int deg = f.m - 1;
    I comb = 1.;
    for (int i = 0; i <= deg; i++) {
        f.a[i] = (f.a[i] - band * p.weights.back().a[i]) / comb;
        if (i < deg)
            comb = double(deg - i) * comb / I(double(i + 1));
    }
    Segments answer;
    carve(std::move(f.a), 2, {0., 1.}, answer);
    return answer;
}
}
