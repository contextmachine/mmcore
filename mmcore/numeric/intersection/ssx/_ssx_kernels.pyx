import numpy as np
from libc.float cimport DBL_EPSILON, DBL_MIN
from libc.math cimport fabs, fmax, fmin, sqrt, nextafter, INFINITY, isfinite


cdef void _restrict(double *data, Py_ssize_t size, Py_ssize_t width,
                    Py_ssize_t stride, double a, double b) noexcept nogil:
    cdef Py_ssize_t block, base, i, j, k, row
    if width <= 1:
        return
    if a > 0.:
        for block in range(size // (stride * width)):
            base = block * stride * width
            for i in range(width - 1, 0, -1):
                for j in range(i):
                    row = base + j * stride
                    for k in range(row, row + stride):
                        data[k] = (1. - a) * data[k] + a * data[k + stride]
        if a >= 1.:
            return
        b = (b - a) / (1. - a)
    if b < 1.:
        for block in range(size // (stride * width)):
            base = block * stride * width
            for i in range(width - 1):
                for j in range(width - 1, i, -1):
                    row = base + j * stride
                    for k in range(row, row + stride):
                        data[k] = (1. - b) * data[k - stride] + b * data[k]


def restrict_tensor(net, bounds):
    a = np.array(net, dtype=np.float64, order='C', copy=True)
    cdef double[::1] flat = a.reshape(-1)
    cdef Py_ssize_t stride = flat.shape[0]
    cdef Py_ssize_t axis, width
    cdef double lo, hi
    if len(bounds) > a.ndim or not a.size:
        raise ValueError("Invalid tensor restriction")
    for axis, (lo, hi) in enumerate(bounds):
        if not 0. <= lo <= hi <= 1.:
            raise ValueError("Expected unit bounds")
        width = a.shape[axis]
        stride = stride // width
        if lo > 0. or hi < 1.:
            _restrict(&flat[0], flat.shape[0], width, stride, lo, hi)
    return a


cdef bint _hull(double* lower, double* upper, Py_ssize_t n, double margin,
                double* lo, double* hi) noexcept nogil:
    cdef double a, b, x, left = 1., right = 0., scale = DBL_MIN
    cdef Py_ssize_t i, j, u, v
    cdef double step = 1. / (n - 1) if n > 1 else 0.
    for i in range(n):
        lower[i] -= margin
        upper[i] += margin
        if not isfinite(lower[i]) or not isfinite(upper[i]):
            return True
        scale = fmax(scale, fmax(fabs(lower[i]), fabs(upper[i])))
        if lower[i] <= 0. <= upper[i]:
            left = fmin(left, i * step)
            right = fmax(right, i * step)
    if n == 1:
        return left <= right
    if left == 0. and right == 1.:
        return True
    for u in range(2 * n):
        i = u if u < n else u - n
        a = -lower[i] if u < n else -upper[i]
        if a <= 0.:
            continue
        a /= scale
        for v in range(2 * n):
            j = v if v < n else v - n
            b = lower[j] if v < n else upper[j]
            if b <= 0.:
                continue
            b /= scale
            if a + b == 0.:
                return True
            x = ((i * step) * b + (j * step) * a) / (a + b)
            left = fmin(left, x)
            right = fmax(right, x)
    if left > right:
        return False
    lo[0] = fmax(lo[0], left - 64. * DBL_EPSILON)
    hi[0] = fmin(hi[0], right + 64. * DBL_EPSILON)
    return lo[0] <= hi[0]


def contract_residual(double[:, :, :, :, ::1] net not None, double margin, int passes,
                      tolerance, charge, int units, stats):
    cdef Py_ssize_t dims[4]
    cdef Py_ssize_t axis, i, component, step, stride, base, k, width, row, block
    cdef Py_ssize_t count = 3, longest = 1
    cdef double* data
    cdef double lo, hi, a, b, left, right, span, change, scale, v
    cdef double bounds[4][2]
    cdef double tol[4]
    cdef bint resolved, denied = False
    if net.shape[4] != 3 or not net.is_c_contig():
        raise ValueError("Expected a contiguous XYZ residual")
    for axis in range(4):
        dims[axis] = net.shape[axis]
        if dims[axis] < 1:
            raise ValueError("Empty residual")
        count *= dims[axis]
        longest = max(longest, dims[axis])
        bounds[axis][0] = 0.
        bounds[axis][1] = 1.
        tol[axis] = 0. if tolerance is None else tolerance[axis]
    data = &net[0, 0, 0, 0, 0]
    cdef double[:, ::1] hull = np.empty((6, longest))
    for step in range(passes):
        stats['passes'] += 1
        change = 0.
        stride = count
        resolved = tolerance is not None
        for axis in range(4):
            if charge is not None and not charge(units):
                denied = True
                stats['denied'] = True
                break
            stats['axes'] += 1
            stats['work'] += units
            width = dims[axis]
            stride = stride // width
            for i in range(width):
                for component in range(3):
                    hull[component, i] = INFINITY
                    hull[component + 3, i] = -INFINITY
            for block in range(count // (stride * width)):
                base = block * stride * width
                for i in range(width):
                    row = base + i * stride
                    for k in range(row, row + stride, 3):
                        for component in range(3):
                            v = data[k + component]
                            if v < hull[component, i]:
                                hull[component, i] = v
                            if v > hull[component + 3, i]:
                                hull[component + 3, i] = v
            scale = 0.
            for i in range(width):
                for component in range(3):
                    scale = fmax(scale, fmax(-hull[component, i], hull[component + 3, i]))
            a, b = 0., 1.
            for component in range(3):
                if not _hull(&hull[component, 0], &hull[component + 3, 0],
                             width, margin, &a, &b):
                    stats['empty'] = True
                    return None
            lo, hi = bounds[axis][0], bounds[axis][1]
            span = hi - lo
            if span > 64. * DBL_EPSILON:
                left = fmax(lo, nextafter(lo + a * span, -INFINITY))
                right = fmin(hi, nextafter(lo + b * span, INFINITY))
                if left > lo or right < hi:
                    margin += 4. * DBL_EPSILON * (width - 1) * scale
                    _restrict(data, count, width, stride, (left - lo) / span, (right - lo) / span)
                    bounds[axis][0], bounds[axis][1] = left, right
                    change = fmax(change, fmax(left - lo, hi - right))
            if bounds[axis][1] - bounds[axis][0] > tol[axis]:
                resolved = False
        if denied or resolved or change <= 64. * DBL_EPSILON:
            break
    return tuple((bounds[i][0], bounds[i][1]) for i in range(4))


def patch_product(const double[:, :, :] p not None,
                  const double[:, :, :] q not None,
                  const double[:, :] u not None, const double[:, :] v not None,
                  bint cross):
    cdef Py_ssize_t m = p.shape[0], n = p.shape[1], r = q.shape[0], s = q.shape[1]
    cdef Py_ssize_t i, j, k, l, d
    cdef double c
    if (m < 1 or n < 1 or r < 1 or s < 1 or p.shape[2] not in (1, 3)
            or u.shape[0] != m or u.shape[1] != r or v.shape[0] != n or v.shape[1] != s
            or (cross and (p.shape[2] != 3 or q.shape[2] != 3))
            or (not cross and q.shape[2] != 1)):
        raise ValueError("Invalid patch product")
    result = np.zeros((m + r - 1, n + s - 1, p.shape[2]), dtype=np.float64)
    cdef double[:, :, ::1] out = result
    for i in range(m):
        for j in range(n):
            for k in range(r):
                for l in range(s):
                    c = u[i, k] * v[j, l]
                    if cross:
                        out[i+k,j+l,0] += c * (p[i,j,1] * q[k,l,2] - p[i,j,2] * q[k,l,1])
                        out[i+k,j+l,1] += c * (p[i,j,2] * q[k,l,0] - p[i,j,0] * q[k,l,2])
                        out[i+k,j+l,2] += c * (p[i,j,0] * q[k,l,1] - p[i,j,1] * q[k,l,0])
                    else:
                        for d in range(p.shape[2]):
                            out[i+k,j+l,d] += c * p[i,j,d] * q[k,l,0]
    return result


cdef inline void _basis(double t, Py_ssize_t n, double* b, double* db) noexcept nogil:
    cdef Py_ssize_t i, k
    b[0] = 1.
    if n == 0:
        db[0] = 0.
        return
    for k in range(1, n + 1):
        b[k] = t * b[k-1]
        db[k] = k * b[k-1]
        for i in range(k-1, 0, -1):
            db[i] = k * (b[i-1] - b[i])
            b[i] = (1. - t) * b[i] + t * b[i-1]
        db[0] = -k * b[0]
        b[0] *= 1. - t


def evaluate4(const double[:, :, :, :, :] net not None, const double[:] point not None,
              bint jacobian=False):
    cdef Py_ssize_t i, j, k, l, d, n, columns = net.shape[4], longest = 1
    cdef double st, stu, c
    cdef double value[4]
    cdef double slope[4]
    if point.shape[0] != 4 or columns < 1 or columns > 4:
        raise ValueError("Invalid Bernstein field")
    for d in range(4):
        if net.shape[d] <= 0:
            raise ValueError("Empty tensor")
        longest = max(longest, net.shape[d])
    cdef double[:, ::1] basis = np.empty((8, longest), dtype=np.float64)
    result = np.zeros((5 if jacobian else 1, columns), dtype=np.float64)
    cdef double[:, ::1] out = result
    for d in range(4):
        _basis(point[d], net.shape[d] - 1, &basis[d,0], &basis[d+4,0])
    for i in range(net.shape[0]):
        for j in range(net.shape[1]):
            st = basis[0,i] * basis[1,j]
            for k in range(net.shape[2]):
                stu = st * basis[2,k]
                for d in range(columns):
                    value[d], slope[d] = 0., 0.
                for l in range(net.shape[3]):
                    for d in range(columns):
                        c = net[i,j,k,l,d]
                        value[d] += c * basis[3,l]
                        if jacobian:
                            slope[d] += c * basis[7,l]
                for d in range(columns):
                    out[0,d] += stu * value[d]
                    if jacobian:
                        out[1,d] += basis[4,i] * basis[1,j] * basis[2,k] * value[d]
                        out[2,d] += basis[0,i] * basis[5,j] * basis[2,k] * value[d]
                        out[3,d] += st * basis[6,k] * value[d]
                        out[4,d] += stu * slope[d]
    return result


cdef inline double _dot(const double *a, const double *b) noexcept nogil:
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


cdef inline void _cross(const double *a, const double *b, double *out) noexcept nogil:
    out[0] = a[1]*b[2] - a[2]*b[1]
    out[1] = a[2]*b[0] - a[0]*b[2]
    out[2] = a[0]*b[1] - a[1]*b[0]


cdef bint _jet(const double[:, :, :] net, double u, double v, double[:, ::1] work,
               double *point, double *du, double *dv) noexcept nogil:
    cdef Py_ssize_t i, j, k
    cdef double a, s, t, value
    cdef double h[4]
    cdef double hu[4]
    cdef double hv[4]
    _basis(u, net.shape[0]-1, &work[0,0], &work[1,0])
    _basis(v, net.shape[1]-1, &work[2,0], &work[3,0])
    for k in range(4):
        h[k], hu[k], hv[k] = 0., 0., 0.
    for i in range(net.shape[0]):
        for j in range(net.shape[1]):
            a = work[0,i] * work[2,j]
            s = work[1,i] * work[2,j]
            t = work[0,i] * work[3,j]
            for k in range(4):
                value = net[i,j,k]
                h[k] += a * value
                hu[k] += s * value
                hv[k] += t * value
    if not h[3] > 0. or not isfinite(h[3]):
        return False
    for k in range(3):
        point[k] = h[k] / h[3]
        du[k] = (hu[k] - point[k] * hu[3]) / h[3]
        dv[k] = (hv[k] - point[k] * hv[3]) / h[3]
    return True


def regular_tangent(const double[:, :, :] a not None, const double[:, :, :] b not None,
                    double s, double t, double u, double v):
    if (a.shape[2] != 4 or b.shape[2] != 4 or min(a.shape[0], a.shape[1], b.shape[0], b.shape[1]) < 2):
        return None
    cdef double[:, ::1] work = np.empty((4, max(a.shape[0], a.shape[1], b.shape[0], b.shape[1])))
    cdef double j[4][3]
    cdef double p[3]
    cdef double q[3]
    cdef double n[3]
    cdef double m[3]
    cdef double tang[4]
    cdef double total = 0., norm2 = 0., length
    cdef int i
    if not (_jet(a, s, t, work, p, j[0], j[1]) and _jet(b, u, v, work, q, j[2], j[3])):
        return None
    _cross(j[0], j[1], n)
    _cross(j[2], j[3], m)
    tang[0], tang[1] = _dot(j[1], m), -_dot(j[0], m)
    tang[2], tang[3] = -_dot(n, j[3]), _dot(n, j[2])
    for i in range(4):
        total += _dot(j[i], j[i])
        norm2 += tang[i] * tang[i]
    if not (isfinite(norm2) and norm2 > DBL_EPSILON*total*total*total):
        return None
    length = sqrt(norm2)
    return (np.array((tang[0]/length, tang[1]/length, tang[2]/length, tang[3]/length)),
            np.array((p[0],p[1],p[2])), np.array((q[0],q[1],q[2])))


def invert_point(const double[:, :, :] net not None, const double[:] point not None,
                 seed=None, int max_iter=30):
    if (net.shape[2] != 4 or min(net.shape[0],net.shape[1]) < 1 or point.shape[0] != 3):
        raise ValueError("Invalid source or target dimensions")
    cdef double[:, ::1] work = np.empty((4, max(net.shape[0],net.shape[1])))
    cdef int i, j, k
    cdef double u = .5, v = .5, x, y, a, b, d, f, g, det, gap, best = INFINITY
    cdef double p[3]
    cdef double du[3]
    cdef double dv[3]
    cdef double normal[3]
    cdef double r[3]
    cdef double damping = 64.*DBL_EPSILON
    if seed is not None:
        u, v = seed
    else:
        for i in range(5):
            for j in range(5):
                if not _jet(net, i*.25, j*.25, work, p, du, dv):
                    return u, v, INFINITY
                for k in range(3):
                    r[k] = p[k] - point[k]
                gap = _dot(r, r)
                if gap < best:
                    best, u, v = gap, i*.25, j*.25
    for i in range(max_iter):
        if not _jet(net, u, v, work, p, du, dv):
            return u, v, INFINITY
        for k in range(3):
            r[k] = p[k] - point[k]
        a, b, d = _dot(du, du), _dot(du, dv), _dot(dv, dv)
        f, g = _dot(du, r), _dot(dv, r)
        _cross(du, dv, normal)
        det = _dot(normal, normal) + damping * (a+d+damping)
        if not (det > 0. and isfinite(det)):
            break
        x = fmin(1., fmax(0., u - ((d+damping)*f - b*g)/det))
        y = fmin(1., fmax(0., v - ((a+damping)*g - b*f)/det))
        if fmax(fabs(x-u), fabs(y-v)) <= 4.*DBL_EPSILON:
            u, v = x, y
            break
        u, v = x, y
    if not _jet(net, u, v, work, p, du, dv):
        return u, v, INFINITY
    for k in range(3):
        r[k] = p[k] - point[k]
    return u, v, sqrt(_dot(r, r))


cdef bint _dual_step(double j[4][3], double *r, double *q) noexcept nogil:
    cdef double a = 0., b = 0., c = 0., d = 0., e = 0., f = 0.
    cdef double x, y, z, tau, value, updated
    cdef int i
    cdef bint moved = False
    for i in range(4):
        a += j[i][0] * j[i][0]
        b += j[i][0] * j[i][1]
        c += j[i][0] * j[i][2]
        d += j[i][1] * j[i][1]
        e += j[i][1] * j[i][2]
        f += j[i][2] * j[i][2]
    tau = sqrt(DBL_EPSILON) * (a + d + f)
    if not a > tau:
        return False
    b /= a
    c /= a
    d -= a * b * b
    e -= a * b * c
    f -= a * c * c
    if not d > tau:
        return False
    e /= d
    f -= d * e * e
    if not f > tau:
        return False
    x = r[0]
    y = r[1] - b * x
    z = (r[2] - c * x - e * y) / f
    y = y / d - e * z
    x = x / a - b * y - c * z
    for i in range(4):
        value = x * j[i][0] + y * j[i][1] + z * j[i][2]
        updated = q[i] - value if i < 2 else q[i] + value
        if not isfinite(updated):
            return False
        updated = fmin(1., fmax(0., updated))
        moved |= updated != q[i]
        q[i] = updated
    return moved


def regular_correct(const double[:, :, :] a not None, const double[:, :, :] b not None,
                    double s, double t, double u, double v, int iterations, double tol):
    cdef int i
    cdef double q[4]
    cdef double p1[3]
    cdef double p2[3]
    cdef double r[3]
    cdef double j[4][3]
    cdef double n[3]
    cdef double m[3]
    cdef double product[3]
    cdef double denominator, gap2, sine
    if (a.shape[2] != 4 or b.shape[2] != 4 or a.shape[0] == 0 or a.shape[1] == 0
            or b.shape[0] == 0 or b.shape[1] == 0):
        return None
    cdef Py_ssize_t longest = max(a.shape[0], a.shape[1], b.shape[0], b.shape[1])
    cdef double[:, ::1] work = np.empty((4, longest), dtype=np.float64)
    q[0], q[1], q[2], q[3] = s, t, u, v
    for i in range(iterations+1):
        if not (_jet(a, q[0], q[1], work, p1, j[0], j[1])
                and _jet(b, q[2], q[3], work, p2, j[2], j[3])):
            return None
        r[0], r[1], r[2] = p1[0]-p2[0], p1[1]-p2[1], p1[2]-p2[2]
        gap2 = _dot(r, r)
        if gap2 < tol * tol:
            _cross(j[0], j[1], n)
            _cross(j[2], j[3], m)
            _cross(n, m, product)
            denominator = _dot(n, n) * _dot(m, m)
            if not denominator > 0. or not isfinite(denominator):
                return None
            sine = sqrt(_dot(product, product) / denominator)
            if not sine > sqrt(DBL_EPSILON):
                return None
            return q[0], q[1], q[2], q[3], sqrt(gap2), sine
        if i == iterations or not _dual_step(j, r, q):
            return None
    return None


cdef double _chord_bound(const double[:, :, :] net, const double[:, :] blend,
                         double u0, double u1, double v0, double v1,
                         const double *x, const double *y,
                         double *tmp, double *curve, double roundoff=-1.) noexcept nogil:
    cdef Py_ssize_t m = net.shape[0], n = net.shape[1], count = 4*m*n
    cdef Py_ssize_t i, j, k, row, col, term, size = m+n-1
    cdef double w, alpha, a, b, d, magnitude, upper = 0., scale = 0., weight = 0.
    cdef double guard
    if not (0. <= u0 <= 1. and 0. <= u1 <= 1. and 0. <= v0 <= 1. and 0. <= v1 <= 1.):
        return INFINITY
    for i in range(m):
        for j in range(n):
            col = 4 * (i*n + j)
            w = net[i,j,3]
            if not w > 0. or not isfinite(w):
                return INFINITY
            tmp[col+3] = w
            weight = fmax(weight, w)
            for k in range(3):
                tmp[col+k] = net[i,j,k] - w*x[k]
                scale = fmax(scale, fabs(net[i,j,k]) + w * (fabs(x[k]) + fabs(y[k])))
    _restrict(tmp, count, m, n*4, fmin(u0,u1), fmax(u0,u1))
    _restrict(tmp, count, n, 4, fmin(v0,v1), fmax(v0,v1))
    for k in range(size*4):
        curve[k] = 0.
    for i in range(m):
        row = i if u0 <= u1 else m-1-i
        for j in range(n):
            col = j if v0 <= v1 else n-1-j
            term = 4 * (row*n + col)
            for k in range(4):
                curve[4*(i+j)+k] += blend[i,j] * tmp[term+k]
    guard = 32. * (m+n+1) * DBL_EPSILON if roundoff < 0. else 0.
    for i in range(size+1):
        alpha = (<double>i) / size
        a, b = 1.-alpha, alpha
        w = (a * curve[i*4+3] if i < size else 0.) + (b * curve[(i-1)*4+3] if i else 0.)
        w -= guard * weight
        if not w > 0.:
            return INFINITY
        magnitude = 0.
        for k in range(3):
            d = a * curve[i*4+k] if i < size else 0.
            if i:
                d += b * (curve[(i-1)*4+k] - (y[k]-x[k]) * curve[(i-1)*4+3])
            magnitude += d * d
        if not isfinite(magnitude):
            return INFINITY
        upper = fmax(upper, (sqrt(magnitude) + guard * scale) / w)
    return upper + fmax(0., roundoff)


def chord_bounds(const double[:, :, :] net not None, const double[:, :] blend not None,
                 const double[:, :] q not None, const double[:, ::1] xyz not None,
                 double roundoff=-1.):
    cdef Py_ssize_t m = net.shape[0], n = net.shape[1], i, count = q.shape[0]
    if (m < 1 or n < 1 or net.shape[2] != 4 or blend.shape[0] != m or blend.shape[1] != n
            or q.shape[1] != 2 or count < 1 or xyz.shape[0] != count or xyz.shape[1] != 3):
        raise ValueError("Invalid source or chord dimensions")
    cdef double[::1] workspace = np.empty(4 * (m*n + m+n-1))
    bounds = np.empty(count-1)
    cdef double[::1] values = bounds
    for i in range(count-1):
        values[i] = _chord_bound(net, blend, q[i,0], q[i+1,0], q[i,1], q[i+1,1],
                                 &xyz[i,0], &xyz[i+1,0], &workspace[0], &workspace[m*n*4], roundoff)
    return bounds


include "_ssx_regular.pxi"
