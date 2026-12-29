#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace mmcore::csx {
using std::abs;
using std::max;
using std::min;
using V = std::array<double, 3>;
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == sizeof(std::uint64_t));
enum Failure { Boundary = 2, Unresolved, WorkLimit, Arithmetic, OutputLimit };
struct Abort {
    Failure reason;
};
constexpr int Max = 9;
constexpr double Inf = std::numeric_limits<double>::infinity();
inline double up(double x) {
    if (!std::isfinite(x))
        throw Abort{Arithmetic};
    if (x == 0.)
        return std::numeric_limits<double>::denorm_min();
    std::uint64_t bits;
    std::memcpy(&bits, &x, sizeof(x));
    bits = x > 0 ? bits + 1 : bits - 1;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}
inline double dn(double x) { return -up(-x); }
struct I {
    double l, h;
    I() : l(Inf), h(-Inf) {}
    I(double a) : l(a), h(a) {}
    I(double a, double b) : l(a), h(b) {}
    double mag() const { return max(abs(l), abs(h)); }
    double mid() const { return l * .5 + h * .5; }
    void grow(I v) {
        l = min(l, v.l);
        h = max(h, v.h);
    }
    bool trim(I v) {
        l = max(l, v.l);
        h = min(h, v.h);
        return l <= h;
    }
    bool outside() const { return l > 0 || h < 0; }
    double width() const { return h - l; }
    I expand(double d) const { return d == 0 ? *this : I(dn(l - d), up(h + d)); }
};
I operator+(I a, I b) { return {dn(a.l + b.l), up(a.h + b.h)}; }
I operator-(I a, I b) { return {dn(a.l - b.h), up(a.h - b.l)}; }
I operator-(I a) { return {-a.h, -a.l}; }
I operator*(double a, I b) {
    if (a == 0)
        return 0.;
    return a > 0 ? I(dn(a * b.l), up(a * b.h)) : I(dn(a * b.h), up(a * b.l));
}
I operator*(I a, I b) {
    double x = a.l * b.l, y = a.l * b.h, z = a.h * b.l, w = a.h * b.h;
    return {dn(min(min(x, y), min(z, w))), up(max(max(x, y), max(z, w)))};
}
I operator/(I a, I b) {
    if (!(b.l > 0))
        throw Abort{Arithmetic};
    return {dn(a.l / (a.l >= 0 ? b.h : b.l)), up(a.h / (a.h >= 0 ? b.l : b.h))};
}
using H = std::array<I, 4>;
using Box = std::array<I, 3>;
Box unit() { return {I(0., 1.), I(0., 1.), I(0., 1.)}; }
V operator-(V a, V b) {
    for (int j = 0; j < 3; j++)
        a[j] -= b[j];
    return a;
}
V operator*(double b, V a) {
    for (double &t : a)
        t *= b;
    return a;
}
double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(V a) { return std::sqrt(dot(a, a)); }
double maxabs(V a) { return max(abs(a[0]), max(abs(a[1]), abs(a[2]))); }
V cross(V a, V b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
bool inverse(const V *x, V *b) {
    for (int i = 0; i < 3; i++)
        b[i] = cross(x[(i + 1) % 3], x[(i + 2) % 3]);
    double d = dot(b[0], x[0]);
    if (d == 0 || !std::isfinite(d) || !std::isfinite(1. / d))
        return false;
    for (int j = 0; j < 3; j++)
        b[j] = (1. / d) * b[j];
    return true;
}
I lerp(I a, I b, I t) {
    if (t.l == t.h) {
        if (t.l == 0)
            return a;
        if (t.l == 1)
            return b;
        if (t.l == .5)
            return .5 * (a + b);
    }
    return (I(1.) - t) * a + t * b;
}
H mix(H a, H b, I t) {
    for (int j = 0; j < 4; j++)
        a[j] = lerp(a[j], b[j], t);
    return a;
}
void restrict_axis(H *p, int n, int stride, I span) {
    if (n == 1 || (span.l == 0 && span.h == 1))
        return;
    if (span.l == span.h && (span.l == 0 || span.l == 1)) {
        H v = p[span.l == 1 ? (n - 1) * stride : 0];
        for (int i = 0; i < n; i++)
            p[i * stride] = v;
        return;
    }
    H buf[Max];
    if (span.h < 1.) {
        for (int j = 0; j < n; j++)
            buf[j] = p[j * stride];
        for (int k = 1; k < n; k++) {
            for (int j = 0; j < n - k; j++)
                buf[j] = mix(buf[j], buf[j + 1], span.h);
            p[k * stride] = buf[0];
        }
    }
    if (span.l > 0.) {
        I t = I(span.l) / I(span.h);
        for (int j = 0; j < n; j++)
            buf[j] = p[j * stride];
        for (int k = 1; k < n; k++) {
            for (int j = 0; j < n - k; j++)
                buf[j] = mix(buf[j], buf[j + 1], t);
            p[(n - 1 - k) * stride] = buf[n - 1 - k];
        }
    }
}
struct Net {
    int m, n;
    std::vector<H> p;
    int size() const { return m * n; }
    Net cut(I u, I v) const {
        Net r = *this;
        if (u.l != 0 || u.h != 1)
            for (int j = 0; j < n; j++)
                restrict_axis(r.p.data() + j, m, n, u);
        if (v.l != 0 || v.h != 1)
            for (int i = 0; i < m; i++)
                restrict_axis(r.p.data() + i * n, n, 1, v);
        return r;
    }
    H value(I u, I v) const {
        H row[Max], buf[Max];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++)
                buf[j] = p[i * n + j];
            for (int k = n - 1; k > 0; k--)
                for (int j = 0; j < k; j++)
                    buf[j] = mix(buf[j], buf[j + 1], v);
            row[i] = buf[0];
        }
        for (int k = m - 1; k > 0; k--)
            for (int i = 0; i < k; i++)
                row[i] = mix(row[i], row[i + 1], u);
        return row[0];
    }
    H midpoint() const { return value(.5, .5); }
    Box bounds() const {
        Box r;
        for (auto &h : p)
            for (int k = 0; k < 3; k++)
                r[k].grow(h[k] / h[3]);
        return r;
    }
};
struct Frame {
    V origin;
    double scale;
    void from(const double *p, int count) {
        double r = 0;
        for (int j = 0; j < 3; j++) {
            double lo = Inf, hi = -Inf;
            for (int i = 0; i < count; i++) {
                double v = p[i * 4 + j] / p[4 * i + 3];
                lo = min(lo, v);
                hi = max(hi, v);
            }
            origin[j] = .5 * lo + .5 * hi;
            r = max(r, hi - lo);
        }
        if (!(r > 0 && std::isfinite(r)))
            throw Abort{Arithmetic};
        scale = std::scalbn(1., std::ilogb(r));
    }
    Net encode(const double *raw, int m, int n, bool rounded_products = false) const {
        if (m > Max || n > Max || m < 1 || n < 1 || !std::isnormal(scale) || scale <= 0)
            throw Abort{Arithmetic};
        double w = 0;
        for (int i = 0; i < m * n; i++) {
            if (!std::isnormal(raw[4 * i + 3]) || raw[4 * i + 3] <= 0)
                throw Abort{Arithmetic};
            w = max(w, raw[i * 4 + 3]);
        }
        int e = std::ilogb(w);
        Net r{m, n, std::vector<H>(m * n)};
        for (int i = 0; i < m * n; i++) {
            auto a = raw + 4 * i;
            double v = std::scalbn(a[3], -e);
            if (!(v > 0x1p-80))
                throw Abort{Arithmetic};
            r.p[i][3] = v;
            for (int j = 0; j < 3; j++) {
                // A NURBS adapter can supply freshly rounded w*x products.
                // Include their source values before centering, since a
                // large translation can otherwise hide the rounding error.
                bool expand = rounded_products && a[3] != 1.;
                double lo = std::fma(-a[3], origin[j], expand ? dn(a[j]) : a[j]);
                double hi = expand ? std::fma(-a[3], origin[j], up(a[j])) : lo;
                int shift = -e - std::ilogb(scale);
                r.p[i][j] = {dn(std::scalbn(dn(lo), shift)), up(std::scalbn(up(hi), shift))};
                if (r.p[i][j].mag() > 0x1p90)
                    throw Abort{Arithmetic};
            }
        }
        return r;
    }
};
void basis(int n, double t, double *v, double *d) {
    v[0] = 1;
    for (int i = 1; i < n; i++) {
        v[i] = t * v[i - 1];
        for (int j = i - 1; j > 0; j--)
            v[j] = (1 - t) * v[j] + t * v[j - 1];
        v[0] *= 1 - t;
    }
    d[0] = 0;
    if (n == 1)
        return;
    d[0] = 1;
    for (int i = 1; i < n - 1; i++) {
        d[i] = t * d[i - 1];
        for (int j = i - 1; j > 0; j--)
            d[j] = (1 - t) * d[j] + t * d[j - 1];
        d[0] *= 1 - t;
    }
    d[n - 1] = (n - 1) * d[n - 2];
    for (int i = n - 2; i > 0; i--)
        d[i] = (n - 1) * (d[i - 1] - d[i]);
    d[0] *= 1 - n;
}
V evaluate(const Net &a, double u, double v, V &du, V &dv) {
    double bu[Max], bv[Max], U[Max], W[Max];
    basis(a.m, u, bu, U);
    basis(a.n, v, bv, W);
    double p[4] = {}, x[4] = {}, y[4] = {};
    for (int i = 0; i < a.m; i++)
        for (int j = 0; j < a.n; j++) {
            auto &h = a.p[i * a.n + j];
            for (int k = 0; k < 4; k++) {
                double z = h[k].mid();
                p[k] += z * (bu[i] * bv[j]);
                x[k] += z * (U[i] * bv[j]);
                y[k] += z * (bu[i] * W[j]);
            }
        }
    V r{};
    for (int j = 0; j < 3; j++) {
        r[j] = p[j] / p[3];
        du[j] = (x[j] - r[j] * x[3]) / p[3];
        dv[j] = (y[j] - r[j] * y[3]) / p[3];
    }
    return r;
}
V residual(const Net &c, const Net &s, V p, V *J) {
    V t, u, v, d;
    V ca = evaluate(c, p[0], 0, t, d);
    V sb = evaluate(s, p[1], p[2], u, v);
    J[0] = t;
    J[1] = -1. * u;
    J[2] = -1. * v;
    return ca - sb;
}
I project(const H &p, V d) { return d[0] * p[0] + d[1] * p[1] + d[2] * p[2]; }
struct Axis {
    const Net &a;
    I y[Max * Max];
    I span, wt;
    Axis(const Net &obj, V d) : a(obj) {
        for (int i = 0; i < a.size(); i++) {
            const H &h = a.p[i];
            wt.grow(h[3]);
            y[i] = project(h, d);
            span.grow(y[i] / h[3]);
        }
    }
    I deriv(int axis) const {
        int degree = (axis ? a.n : a.m) - 1;
        int stride = axis ? 1 : a.n;
        I d;
        for (int i = 0; i < a.m - (axis == 0); i++)
            for (int j = 0; j < a.n - (axis == 1); j++) {
                int k = i * a.n + j;
                I wt_diff = a.p[k + stride][3] - a.p[k][3];
                d.grow((y[k + stride] - y[k]) - span * wt_diff);
            }
        return (double(degree) * d) / wt;
    }
};
double gap_margin(V d, double tol) {
    if (!tol)
        return 0.;
    return up(tol * up(up(abs(d[0]) + abs(d[1])) + abs(d[2])));
}
I world(I b, I x) {
    if (b.l == b.h)
        return b;
    I a = I(b.l) + (I(b.h) - I(b.l)) * x;
    if (!a.trim(b))
        throw Abort{Arithmetic};
    return a;
}
double crossing(const I *x, int n, bool rev) {
    auto get = [&](int i) { return x[rev ? n - 1 - i : i]; };
    if (!get(0).outside())
        return 0.;
    const bool positive = get(0).l > 0.;
    auto low = [&](int i) { return positive ? get(i).l : -get(i).h; };
    int j = 1;
    while (j < n && low(j) > 0)
        j++;
    if (j == n)
        return 2.;
    double result = double(j);
    for (int i = 0; i < j; i++) {
        double a = low(i);
        for (int k = j; k < n; k++) {
            double b = -low(k);
            if (b < 0)
                continue;
            double f = dn(a / up(a + b));
            result = min(result, dn(i + dn((k - i) * f)));
        }
    }
    return max(0., dn(result / (n - 1)));
}
bool clip1(const I *x, int n, I &b) {
    if (n == 1)
        return !x[0].outside();
    double lo = crossing(x, n, false);
    if (lo > 1.)
        return false;
    return b.trim({lo, min(1., up(1. - crossing(x, n, true)))});
}
bool clip2(const Axis &c, const Axis &s, double pad, Box &b) {
    I a = c.span.expand(pad), d = s.span.expand(pad);
    if (c.span.l > d.h || c.span.h < d.l)
        return false;
    I t[Max], u[Max], v[Max];
    for (int i = 0; i < c.a.m; i++)
        t[i] = c.y[i] - d * c.a.p[i][3];
    if (!clip1(t, c.a.m, b[0]))
        return false;
    for (int i = 0; i < s.a.m; i++)
        for (int j = 0; j < s.a.n; j++) {
            int k = i * s.a.n + j;
            I y = s.y[k] - a * s.a.p[k][3];
            u[i].grow(y);
            v[j].grow(y);
        }
    return clip1(u, s.a.m, b[1]) && clip1(v, s.a.n, b[2]);
}
bool test_axes(const Net &c, const Net &s, double tol, Box &b) {
    for (int i = 0; i < 3; i++) {
        V t{};
        t[i] = 1;
        if (!clip2(Axis(c, t), Axis(s, t), tol, b))
            return false;
    }
    return true;
}
bool face_axes(const Net &c, const Net &s, const V *J, int a, double tol, Box &b) {
    V t = J[(a + 1) % 3], u = J[(a + 2) % 3];
    V d = cross(t, u);
    V axes[] = {d, cross(t, d), cross(u, d)};
    for (V z : axes) {
        if (!maxabs(z))
            continue;
        if (!clip2(Axis(c, z), Axis(s, z), gap_margin(z, tol), b))
            return false;
    }
    return true;
}
int kraw(const Net &c, const Net &s, const V *B, Box &b, bool projected, double &contraction) {
    const H cm = c.midpoint(), sm = s.midpoint();
    bool interior = true;
    for (int i = 0; i < 3; i++) {
        V d = B[i];
        Axis cp(c, d), sp(s, d);
        if (projected && !clip2(cp, sp, 0, b))
            return -1;
        I g = project(cm, d) / cm[3] - project(sm, d) / sm[3];
        I jt = I(double(i == 0)) - cp.deriv(0);
        I ju = I(double(i == 1)) + sp.deriv(0);
        I jv = I(double(i == 2)) + sp.deriv(1);
        double radius = up(.5 * up(up(jt.mag() + ju.mag()) + jv.mag()));
        contraction = max(contraction, up(2. * radius));
        I K = (I(.5) - g).expand(radius);
        if (!b[i].trim(K))
            return -1;
        if (!(K.l > 0 && K.h < 1 && radius < .5))
            interior = false;
    }
    return interior ? 1 : 0;
}
}
