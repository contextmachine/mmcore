#pragma once

#include "interval.hpp"

namespace mmcore::csx {
H grad_h(const Net &a, int axis, bool at_point, I at_u = .5, I at_v = .5) {
    int u = a.m - (axis == 0), v = a.n - (axis == 1);
    int d = axis ? v : u;
    Net g{u, v, std::vector<H>(u * v)};
    H hull;
    for (int i = 0; i < u; i++)
        for (int j = 0; j < v; j++) {
            int id = i * a.n + j;
            for (int k = 0; k < 4; k++) {
                I r = double(d) * (a.p[id + (axis ? 1 : a.n)][k] - a.p[id][k]);
                g.p[i * v + j][k] = r;
                hull[k].grow(r);
            }
        }
    return at_point ? g.value(at_u, at_v) : hull;
}
H second_h(const Net &a, int u, int v) {
    int dx = u == 0 ? a.n : 1, dy = v == 0 ? a.n : 1;
    int nx = (u == 0) + (v == 0), ny = 2 - nx;
    double d = double((u == 0 ? a.m : a.n) - 1) * ((v == 0 ? a.m : a.n) - 1 - (u == v));
    H r;
    if (!d)
        return H{0., 0., 0., 0.};
    for (int i = 0; i < a.m - nx; i++)
        for (int j = 0; j < a.n - ny; j++) {
            int id = i * a.n + j;
            for (int k = 0; k < 4; k++) {
                r[k].grow(d * ((a.p[id + dx + dy][k] - a.p[id + dy][k]) - (a.p[id + dx][k] - a.p[id][k])));
            }
        }
    return r;
}
bool minimum_proof(const I J[2][2], const I h[2]) {
    if (J[0][0].l <= 0 || (J[0][0] * J[1][1] - J[0][1] * J[0][1]).l <= 0)
        return false;
    double a = J[0][0].mid(), b = J[0][1].mid(), c = J[1][1].mid(), det = a * c - b * b;
    if (!(det > 0))
        return false;
    double M[2][2] = {{c / det, -b / det}, {-b / det, a / det}};
    for (int i = 0; i < 2; i++) {
        I t = I(.5) - M[i][0] * h[0] - M[i][1] * h[1];
        for (int j = 0; j < 2; j++)
            t = t + I(-.5, .5) * (I(double(i == j)) - M[i][0] * J[0][j] - M[i][1] * J[1][j]);
        if (!(t.l > 0 && t.h < 1))
            return false;
    }
    return true;
}
bool foot_proof(const H &p, const Net &s) {
    I w;
    for (const H &h : s.p)
        w.grow(h[3]);
    H dm[2] = {grad_h(s, 0, true), grad_h(s, 1, true)};
    H d[2] = {grad_h(s, 0, false), grad_h(s, 1, false)};
    H mid = s.midpoint();
    Box X = s.bounds();
    I h[2] = {0., 0.}, J[2][2];
    Box dir[2];
    for (int i = 0; i < 2; i++)
        for (int k = 0; k < 3; k++) {
            I sm = mid[k] / mid[3];
            I dv = (dm[i][k] - sm * dm[i][3]) / mid[3];
            h[i] = h[i] + dv * (sm - p[k] / p[3]);
            dir[i][k] = (d[i][k] - X[k] * d[i][3]) / w;
        }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j <= i; j++) {
            H dd = second_h(s, i, j);
            I r = 0.;
            for (int k = 0; k < 3; k++) {
                I d2 = (dd[k] - X[k] * dd[3] - d[i][3] * dir[j][k] - d[j][3] * dir[i][k]) / w;
                r = r + dir[i][k] * dir[j][k] + (X[k] - p[k] / p[3]) * d2;
            }
            J[i][j] = J[j][i] = r;
        }
    return minimum_proof(J, h);
}
bool injective(const Net &c, const Net &s) {
    V J[3], inv[3];
    residual(c, s, {.5, .5, .5}, J);
    if (!inverse(J, inv))
        return false;
    for (int i = 0; i < 3; i++) {
        Axis x(c, inv[i]), y(s, inv[i]);
        I a = I(double(i == 0)) - x.deriv(0);
        I b = I(double(i == 1)) + y.deriv(0);
        I d = I(double(i == 2)) + y.deriv(1);
        if (up(up(a.mag() + b.mag()) + d.mag()) >= 1)
            return false;
    }
    return true;
}
bool inside_ball(Box b, const H &center, double tol) {
    double sq = 0;
    for (int i = 0; i < 3; i++) {
        auto v = (b[i] - center[i] / center[3]).mag();
        sq = up(sq + up(v * v));
    }
    return sq <= dn(tol * tol);
}
bool in(const Box &a, const Box &b) {
    for (int i = 0; i < 3; i++)
        if (a[i].l < b[i].l || a[i].h > b[i].h)
            return false;
    return true;
}
bool separate(const Box &a, const Box &b) {
    for (int i = 0; i < 3; i++)
        if (a[i].h < b[i].l || a[i].l > b[i].h)
            return true;
    return false;
}
struct Jets {
    I w;
    Box x;
    H d[2];
    Box r[2];
    const Net &a;
    Jets(const Net &z, bool surface) : x(z.bounds()), a(z) {
        for (auto &h : a.p)
            w.grow(h[3]);
        for (int i = 0; i < 1 + int(surface); i++) {
            d[i] = grad_h(a, i, false);
            for (int j = 0; j < 3; j++)
                r[i][j] = (d[i][j] - x[j] * d[i][3]) / w;
        }
    }
    Box second_derivative(int i, int j) const {
        H h = second_h(a, i, j);
        Box result;
        for (int k = 0; k < 3; k++)
            result[k] = (h[k] - x[k] * h[3] - d[i][3] * r[j][k] - d[j][3] * r[i][k]) / w;
        return result;
    }
    I second(int i, int j, const Box &normal) const {
        const Box v = second_derivative(i, j);
        I y = 0.;
        for (int k = 0; k < 3; k++)
            y = y + v[k] * normal[k];
        return y;
    }
};
bool turns_once(const Net &curve, const Net &surface, const double *n) {
    Jets C(curve, false), S(surface, true);
    int h = 0;
    for (int i = 1; i < 3; i++)
        if (abs(n[i]) > abs(n[h]))
            h = i;
    int a = (h + 1) % 3, b = (h + 2) % 3;
    auto &t = C.r[0];
    auto &u = S.r[0];
    auto &v = S.r[1];
    I det = u[a] * v[b] - v[a] * u[b];
    if (!det.outside())
        return false;
    I x = t[a] * v[b] - v[a] * t[b];
    I y = u[a] * t[b] - t[a] * u[b];
    if (det.h < 0) {
        det = -det;
        x = -x;
        y = -y;
    }
    x = x / det;
    y = y / det;
    Box normal;
    for (int k = 0; k < 3; k++)
        normal[k] = {dn(n[k]), up(n[k])};
    I curvature = C.second(0, 0, normal) - x * x * S.second(0, 0, normal) -
                  2. * (x * y) * S.second(0, 1, normal) - y * y * S.second(1, 1, normal);
    return curvature.outside();
}
bool edge_proof(const Net &cc, const Net &ss, int axis) {
    const int free = axis == 1 ? 1 : 0;
    H hc = cc.midpoint(), hs = ss.midpoint();
    H dc = grad_h(cc, 0, true), ds = grad_h(ss, free, true);
    Jets C(cc, false), S(ss, true);
    Box delta;
    I h[2] = {0., 0.};
    I J[2][2] = {{0., 0.}, {0., 0.}};
    for (int k = 0; k < 3; k++) {
        I ca = hc[k] / hc[3], sa = hs[k] / hs[3];
        delta[k] = C.x[k] - S.x[k];
        h[0] = h[0] + (ca - sa) * ((dc[k] - ca * dc[3]) / hc[3]);
        h[1] = h[1] - (ca - sa) * ((ds[k] - sa * ds[3]) / hs[3]);
        I a = C.r[0][k], b = S.r[free][k];
        J[0][0] = J[0][0] + a * a;
        J[1][1] = J[1][1] + b * b;
        J[0][1] = J[0][1] - a * b;
    }
    J[1][0] = J[0][1];
    J[0][0] = J[0][0] + C.second(0, 0, delta);
    J[1][1] = J[1][1] - S.second(free, free, delta);
    return minimum_proof(J, h);
}
}
