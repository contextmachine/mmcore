cdef bint _inverse3(const double *x, const double *y, const double *z,
                    double rows[3][3]) noexcept nogil:
    cdef double det, scale
    cdef int i, k
    _cross(y, z, rows[0])
    det = _dot(x, rows[0])
    scale = sqrt(_dot(x, x) * _dot(y, y) * _dot(z, z))
    if not (isfinite(det) and fabs(det) > sqrt(DBL_EPSILON) * scale):
        return False
    _cross(z, x, rows[1])
    _cross(x, y, rows[2])
    for i in range(3):
        for k in range(3):
            rows[i][k] /= det
    return True


cdef bint _linearize(const double[:, :, :] a, const double[:, :, :] b,
                     double[:, ::1] work, double *state, double j[4][3],
                     double *gap) noexcept nogil:
    cdef double p[3]
    cdef double q[3]
    cdef int k
    if not (_jet(a, state[0], state[1], work, p, j[0], j[1])
            and _jet(b, state[2], state[3], work, q, j[2], j[3])):
        return False
    for k in range(3):
        j[2][k] = -j[2][k]
        j[3][k] = -j[3][k]
        state[4+k] = .5 * (p[k] + q[k])
        gap[k] = p[k] - q[k]
    return isfinite(_dot(gap, gap))


cdef void _lift_range(const double[:, :, ::1] net, int axis, double sign, double *row,
                      double *low, double *high) noexcept nogil:
    cdef Py_ssize_t m = net.shape[0], n = net.shape[1], i, k
    cdef Py_ssize_t length = m if axis == 0 else n
    cdef Py_ssize_t lanes = n if axis == 0 else m
    cdef const double *p
    cdef double u, v, t, w, prev = 0., weight = 0., lo = INFINITY, hi = -INFINITY
    for k in range(lanes):
        for i in range(length):
            p = &net[i,k,0] if axis == 0 else &net[k,i,0]
            w = p[3]
            u = sign * _dot(row, p)
            if axis < 0:
                v = u / w
            elif i == 0:
                v = u / w
            else:
                t = (<double>i) / length
                v = ((1.-t)*u + t*(prev+weight)) / ((1.-t)*w + t*weight)
            lo = fmin(lo, v)
            hi = fmax(hi, v)
            prev, weight = u, w
        if axis >= 0:
            v = 1. + prev / weight
            lo = fmin(lo, v)
            hi = fmax(hi, v)
    low[0] += lo
    high[0] += hi


cdef double _contract_pair(const double[:, :, ::1] a, const double[:, :, ::1] b,
                           double[:, ::1] work, double bounds[4][2], double tol,
                           double guard) noexcept nogil:
    cdef int i, k, axis
    cdef double j[4][3]
    cdef double center[7]
    cdef double gap[3]
    cdef double rows[3][3]
    cdef double lo[4]
    cdef double hi[4]
    cdef double left, right, change = 0., width, start, pad
    for i in range(4):
        center[i], lo[i], hi[i] = .5, 0., 1.
    if not _linearize(a, b, work, center, j, gap):
        return -1.
    for i in range(4):
        if not _inverse3(j[(i+1)%4], j[(i+2)%4], j[(i+3)%4], rows):
            continue
        for k in range(3):
            axis = (i+k+1)%4
            left, right = 0., 0.
            _lift_range(a, axis if axis < 2 else -1, -1., rows[k], &left, &right)
            _lift_range(b, axis - 2, 1., rows[k], &left, &right)
            pad = (tol + guard) * sqrt(_dot(rows[k], rows[k])) + 128.*DBL_EPSILON
            if not (isfinite(left) and isfinite(right) and isfinite(pad)):
                return -1.
            lo[axis] = fmax(lo[axis], left - pad)
            hi[axis] = fmin(hi[axis], right + pad)
    for i in range(4):
        start = bounds[i][0]
        width = bounds[i][1] - start
        if lo[i] > hi[i]:
            return -2.
        if lo[i] > 0.:
            bounds[i][0] = fmax(start, nextafter(start + lo[i]*width, -INFINITY))
        if hi[i] < 1.:
            bounds[i][1] = fmin(bounds[i][1], nextafter(start + hi[i]*width, INFINITY))
        change = fmax(change, fmax(lo[i], 1.-hi[i]))
        if not bounds[i][0] < bounds[i][1]:
            return -1.
    return change


cdef bint _variation(const double[:, :, ::1] p, double *row, double sign, int start,
                     int target, double guard, double *errors) noexcept nogil:
    cdef int axis
    cdef Py_ssize_t i, k, m = p.shape[0], n = p.shape[1], degree
    cdef double lo = INFINITY, hi = -INFINITY, wmin = INFINITY, wmax = 0.
    cdef double vl, vh, lower, upper, dw, value, pad, goal
    cdef const double *a
    cdef const double *b
    for i in range(m):
        for k in range(n):
            a = &p[i,k,0]
            value = sign * _dot(row, a) / a[3]
            lo = fmin(lo, value)
            hi = fmax(hi, value)
            wmin = fmin(wmin, a[3])
            wmax = fmax(wmax, a[3])
    for axis in range(2):
        degree = (m if axis == 0 else n) - 1
        lower, upper = INFINITY, -INFINITY
        for i in range(m - (axis == 0)):
            for k in range(n - (axis == 1)):
                a = &p[i,k,0]
                b = &p[i+(axis == 0), k+(axis == 1),0]
                dw = b[3] - a[3]
                value = sign * (_dot(row, b) - _dot(row, a))
                vl, vh = value-lo*dw, value-hi*dw
                lower = fmin(lower, fmin(vl, vh))
                upper = fmax(upper, fmax(vl, vh))
        lower *= degree / (wmin if lower < 0. else wmax)
        upper *= degree / (wmin if upper > 0. else wmax)
        pad = (1. + degree) * guard * sqrt(_dot(row, row)) * wmax / wmin
        goal = 1. if start+axis == target else 0.
        errors[start+axis] = fmax(fabs(lower-goal), fabs(upper-goal)) + pad
        if not isfinite(errors[start+axis]):
            return False
    return True


cdef bint _contraction(const double[:, :, ::1] a, const double[:, :, ::1] b,
                       double j[4][3], int fixed, double guard, double *gain) noexcept nogil:
    cdef double rows[3][3]
    cdef double e[3][4]
    cdef double matrix[3][3]
    cdef double inverse[3][3]
    cdef double norms[3]
    cdef int i, k, axis
    cdef double needed
    if not _inverse3(j[(fixed+1)%4], j[(fixed+2)%4], j[(fixed+3)%4], rows):
        return False
    for i in range(3):
        axis = (fixed+i+1)%4
        if not (_variation(a, rows[i], 1., 0, axis, guard, e[i])
                and _variation(b, rows[i], -1., 2, axis, guard, e[i])):
            return False
        norms[i] = sqrt(_dot(rows[i], rows[i]))
        for k in range(3):
            matrix[k][i] = (1. if i == k else 0.) - e[i][(fixed+k+1)%4]
    if not _inverse3(matrix[0], matrix[1], matrix[2], inverse):
        return False
    gain[fixed] = 0.
    for i in range(3):
        gain[(fixed+i+1)%4] = 1.125 * _dot(inverse[i], norms)
        if not gain[(fixed+i+1)%4] > 0.:
            return False
    for i in range(3):
        needed = norms[i]
        for k in range(4):
            needed += e[i][k] * gain[k]
        if not isfinite(needed) or not gain[(fixed+i+1)%4] > needed * (1. + 128.*DBL_EPSILON):
            return False
    return True


cdef double _operand_guard(const double[:, :, :] p) noexcept nogil:
    cdef double wmin = INFINITY, wmax = 0., peak = 0., w
    cdef Py_ssize_t i, k
    cdef int d
    for i in range(p.shape[0]):
        for k in range(p.shape[1]):
            w = p[i,k,3]
            if not (w > 0. and isfinite(w)):
                return INFINITY
            wmin = fmin(wmin, w)
            wmax = fmax(wmax, w)
            for d in range(3):
                if not isfinite(p[i,k,d]):
                    return INFINITY
                peak = fmax(peak, fabs(p[i,k,d]) / w)
    return 64.*DBL_EPSILON * (p.shape[0]+p.shape[1]+1) * peak * wmax / wmin


cdef double _speed(const double[:, :, ::1] net, int axis, double guard) noexcept nogil:
    cdef Py_ssize_t m = net.shape[0], n = net.shape[1], i, k
    cdef int d
    cdef const double *a
    cdef const double *b
    cdef double lo[3]
    cdef double hi[3]
    cdef double delta[3]
    cdef double diameter, value, wmin = INFINITY, speed = 0.
    for d in range(3):
        lo[d], hi[d] = INFINITY, -INFINITY
    for i in range(m):
        for k in range(n):
            a = &net[i,k,0]
            wmin = fmin(wmin, a[3])
            for d in range(3):
                lo[d] = fmin(lo[d], a[d] / a[3])
                hi[d] = fmax(hi[d], a[d] / a[3])
    for d in range(3):
        delta[d] = hi[d] - lo[d]
    diameter = sqrt(_dot(delta, delta))
    for i in range(m - (axis == 0)):
        for k in range(n - (axis == 1)):
            a = &net[i,k,0]
            b = &net[i+(axis == 0),k+(axis == 1),0]
            for d in range(3):
                delta[d] = b[d] / b[3] - a[d] / a[3]
            value = (fmin(a[3], b[3]) * sqrt(_dot(delta, delta))
                     + fabs(a[3]-b[3]) * diameter)
            speed = fmax(speed, value)
    return (net.shape[axis]-1) * (speed / wmin + guard)


cdef void _crop(const double[:, :, :] net, double[:, :, ::1] cropped,
                double bounds[4][2], int offset) noexcept nogil:
    cdef Py_ssize_t m = net.shape[0], n = net.shape[1], i, k, d
    for i in range(m):
        for k in range(n):
            for d in range(4):
                cropped[i,k,d] = net[i,k,d]
    _restrict(&cropped[0,0,0], 4*m*n, m, 4*n, bounds[offset][0], bounds[offset][1])
    _restrict(&cropped[0,0,0], 4*m*n, n, 4, bounds[offset+1][0], bounds[offset+1][1])


cdef bint _station(const double[:, :, :] a, const double[:, :, :] b,
                   double[:, ::1] work, double *state, int fixed, double *gain,
                   double guard, double *radius) noexcept nogil:
    cdef double j[4][3]
    cdef double gap[3]
    cdef double rows[3][3]
    cdef double error, v
    cdef int it, k, axis
    for it in range(12):
        if not _linearize(a, b, work, state, j, gap):
            return False
        error = sqrt(_dot(gap, gap))
        if error <= guard:
            for k in range(4):
                radius[k] = (error+guard) * gain[k]
                if k != fixed and not radius[k] < fmin(state[k], 1.-state[k]):
                    return False
            return True
        if not _inverse3(j[(fixed+1)%4], j[(fixed+2)%4], j[(fixed+3)%4], rows):
            return False
        for k in range(3):
            axis = (fixed+k+1)%4
            v = state[axis] - _dot(rows[k], gap)
            if not isfinite(v):
                return False
            state[axis] = fmax(0., fmin(1., v))
    return False


def regular_graph(const double[:, :, :] first not None, const double[:, :, :] second not None,
                  const double[:, :] blend_a not None, const double[:, :] blend_b not None,
                  double tol, double step, int limit):
    cdef int i, it, k, fixed = -1, count = 0, depth = 1, size = 1, used = 0
    cdef int axes[2]
    cdef int sides[2]
    cdef bint valid[4]
    cdef double bounds[4][2]
    cdef double gain[4][4]
    cdef double j[4][3]
    cdef double stack[54][7]
    cdef double radius[2][4]
    cdef double pad[4]
    cdef double speed[4]
    cdef double gap[3]
    cdef double *left
    cdef double *right
    cdef double *mid
    cdef double guard, change, error_a, error_b, factor = INFINITY, score, overlap, uncertainty
    cdef Py_ssize_t m = first.shape[0], n = first.shape[1], r = second.shape[0], s = second.shape[1]
    if (first.shape[2] != 4 or second.shape[2] != 4 or min(m,n,r,s) < 2
            or blend_a.shape[0] != m or blend_a.shape[1] != n
            or blend_b.shape[0] != r or blend_b.shape[1] != s):
        raise ValueError("Invalid source or blend dimensions")
    if max(m,n,r,s) > 9 or not (tol > 0. and step > 0. and isfinite(tol)):
        return 0, None
    cdef int unit = (m*n + r*s + 15) // 16
    if limit < 4*unit:
        return 0, None
    used = unit
    guard = _operand_guard(first) + _operand_guard(second)
    if not 0. < guard < .25*tol:
        return used, None
    cdef double[:, :, ::1] a = np.empty((m,n,4))
    cdef double[:, :, ::1] b = np.empty((r,s,4))
    cdef double[:, ::1] work = np.empty((4, max(m,n,r,s)))
    for i in range(4):
        bounds[i][0], bounds[i][1] = 0., 1.
    _crop(first, a, bounds, 0)
    _crop(second, b, bounds, 2)
    for it in range(6):
        if used + 3*unit > limit:
            return used, None
        used += 3*unit
        change = _contract_pair(a, b, work, bounds, tol, guard)
        if change == -2.:
            return used, np.empty((0,7))
        if change < 0.:
            return used, None
        _crop(first, a, bounds, 0)
        _crop(second, b, bounds, 2)
        if change <= sqrt(DBL_EPSILON):
            break
    count = 0
    for i in range(4):
        count += (bounds[i][0] == 0.) + (bounds[i][1] == 1.)
    if count > 2:
        for it in range(6):
            if used + 3*unit > limit:
                return used, None
            used += 3*unit
            change = _contract_pair(a, b, work, bounds, 8.*guard, guard)
            if change < 0.:
                return used, None
            _crop(first, a, bounds, 0)
            _crop(second, b, bounds, 2)
            if change <= sqrt(DBL_EPSILON):
                break
    count = 0
    for i in range(4):
        for k in range(2):
            if bounds[i][k] == k:
                if count >= 2:
                    return used, None
                axes[count], sides[count] = i, k
                count += 1
        stack[0][i] = .5
    if count != 2 or used + 6*unit > limit:
        return used, None
    used += 6*unit
    if not _linearize(a, b, work, stack[0], j, gap):
        return used, None
    for i in range(4):
        valid[i] = _contraction(a, b, j, i, guard, gain[i])
        speed[i] = _speed(a, i, guard) if i < 2 else _speed(b, i-2, guard)
    if not ((valid[0] or valid[1]) and (valid[2] or valid[3])
            and valid[axes[0]] and valid[axes[1]]):
        return used, None
    for i in range(2):
        for k in range(4):
            stack[i][k] = sides[i] if k == axes[i] else .5
        if not _station(a, b, work, stack[i], axes[i], gain[axes[i]], guard, radius[i]):
            return used, None
    for i in range(4):
        if not valid[i]:
            continue
        overlap = fmax(radius[0][i], radius[1][i])
        if fabs(stack[0][i]-stack[1][i]) <= 2.*overlap:
            continue
        score = 1. + speed[i^1]*gain[i][i^1]
        if score < factor:
            fixed, factor, uncertainty = i, score, speed[i]*overlap
    if fixed < 0 or not factor*(guard + uncertainty) < .25*tol:
        return used, None
    cdef Py_ssize_t controls = 4*max(m*n,r*s)
    cdef double[::1] scratch = np.empty(controls + 4*max(m+n,r+s))
    cdef int capacity = min(limit // unit + 2, 4096)
    result = np.empty((capacity,7))
    cdef double[:, ::1] data = result
    for k in range(7):
        data[0,k] = stack[0][k]
    while depth > 0:
        if used + unit > limit or size >= capacity:
            return used, None
        used += unit
        left = &data[size-1,0]
        right = stack[depth]
        for k in range(3):
            gap[k] = left[k+4] - right[k+4]
        if _dot(gap, gap) <= step*step:
            error_a = _chord_bound(a, blend_a, left[0], right[0], left[1], right[1],
                                   left+4, right+4, &scratch[0], &scratch[controls])
            error_b = _chord_bound(b, blend_b, left[2], right[2], left[3], right[3],
                                   left+4, right+4, &scratch[0], &scratch[controls])
            if factor * (error_a + error_b + uncertainty + guard) <= tol:
                for k in range(7):
                    data[size,k] = right[k]
                size += 1
                depth -= 1
                continue
        if depth >= 53 or used + unit > limit:
            return used, None
        used += unit
        depth += 1
        mid = stack[depth]
        for k in range(4):
            mid[k] = .5 * (left[k] + right[k])
        if (mid[fixed] == left[fixed] or mid[fixed] == right[fixed]
                or not _station(a, b, work, mid, fixed, gain[fixed], guard, pad)):
            return used, None
    for i in range(size):
        for k in range(4):
            data[i,k] = ((1.-data[i,k])*bounds[k][0] + data[i,k]*bounds[k][1])
    return used, result[:size].copy()


def regular_station(const double[:, :, :] a not None, const double[:, :, :] b not None,
                    const double[:] seed not None, int fixed, double tolerance):
    if (fixed < 0 or fixed > 3 or seed.shape[0] != 4 or a.shape[2] != 4 or b.shape[2] != 4
            or min(a.shape[0], a.shape[1], b.shape[0], b.shape[1]) < 2):
        return None
    cdef double guard = _operand_guard(a) + _operand_guard(b)
    if not (guard > 0. and isfinite(guard) and tolerance > 0.):
        return None
    cdef double[:, ::1] work = np.empty((4, max(a.shape[0],a.shape[1],b.shape[0],b.shape[1])))
    cdef double point[7]
    cdef double gain[4]
    cdef double radius[4]
    cdef double j[4][3]
    cdef double gap[3]
    cdef double rows[3][3]
    cdef int k
    for k in range(4):
        if not 0. <= seed[k] <= 1.:
            return None
        point[k], gain[k] = seed[k], 0.
    if not _station(a, b, work, point, fixed, gain, guard, radius):
        return None
    if not (_linearize(a, b, work, point, j, gap)
            and _inverse3(j[(fixed+1)%4], j[(fixed+2)%4], j[(fixed+3)%4], rows)):
        return None
    for k in range(3):
        if not 2.*guard*sqrt(_dot(rows[k], rows[k])) < tolerance:
            return None
    return np.array((point[0], point[1], point[2], point[3]))
