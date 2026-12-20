from libc.float cimport DBL_EPSILON
from libc.math cimport fabs, fmax, fmin, isfinite, sqrt


cdef inline f64 _inner3(const f64 *x, const f64 *y) noexcept nogil:
    return x[0]*y[0] + x[1]*y[1] + x[2]*y[2]


cdef bint _normal_step(f64 j[3][3], f64 *r, int size, f64 damping, f64 *step) noexcept nogil:
    cdef int i, k, row, pivot
    cdef f64 a[3][4]
    cdef f64 factor, scale = 0., value
    for i in range(size):
        for k in range(size):
            a[i][k] = _inner3(j[i], j[k])
        a[i][i] += damping
        a[i][size] = -_inner3(j[i], r)
        scale = fmax(scale, a[i][i])
    if not (isfinite(scale) and scale > damping):
        return False
    for i in range(size):
        pivot = i
        for row in range(i+1, size):
            if fabs(a[row][i]) > fabs(a[pivot][i]):
                pivot = row
        if not fabs(a[pivot][i]) > sqrt(DBL_EPSILON)*scale:
            return False
        if pivot != i:
            for k in range(i, size+1):
                a[i][k], a[pivot][k] = a[pivot][k], a[i][k]
        for row in range(i+1, size):
            factor = a[row][i] * (1. / a[i][i])
            for k in range(i+1, size+1):
                a[row][k] -= factor * a[i][k]
    for i in range(size-1, -1, -1):
        value = a[i][size]
        for k in range(size-1, i, -1):
            value -= a[i][k] * step[k]
        step[i] = value / a[i][i]
        if not isfinite(step[i]):
            return False
    return True


cdef void _surface_values(const f64[:, :, ::1] net, f64 u, f64 v, f64 *p,
                          f64 *du, f64 *dv, bint derivatives) noexcept nogil:
    cdef f64 bu[_STACK_MAX+1]
    cdef f64 bv[_STACK_MAX+1]
    cdef f64 dbu[_STACK_MAX+1]
    cdef f64 dbv[_STACK_MAX+1]
    cdef int i, k, d, m = net.shape[0] - 1, n = net.shape[1] - 1
    cdef f64 w, wu, wv
    _bernstein_basis_fill(m, u, bu)
    _bernstein_basis_fill(n, v, bv)
    if derivatives:
        _bernstein_basis_deriv_fill(m, u, dbu)
        _bernstein_basis_deriv_fill(n, v, dbv)
    for d in range(4):
        p[d] = du[d] = dv[d] = 0.
    for i in range(m+1):
        for k in range(n+1):
            w = bu[i] * bv[k]
            if derivatives:
                wu = dbu[i] * bv[k]
                wv = bu[i] * dbv[k]
            for d in range(4):
                p[d] += w * net[i, k, d]
                if derivatives:
                    du[d] += wu * net[i, k, d]
                    dv[d] += wv * net[i, k, d]


cdef bint _system_values(const f64[:, ::1] curve, const f64[:, ::1] edge,
                         const f64[:, :, ::1] surface, const f64[::1] point,
                         f64 *x, f64 *r, f64 j[3][3], bint derivatives) noexcept nogil:
    cdef int d, offset = 0
    cdef f64 p[4]
    cdef f64 q[4]
    cdef f64 dt[4]
    cdef f64 du[4]
    cdef f64 dv[4]
    cdef f64 ip, iq
    if curve is not None:
        _eval_curve_point(curve, curve.shape[0]-1, 4, x[0], p)
        if derivatives:
            _eval_curve_d1(curve, curve.shape[0]-1, 4, x[0], dt)
        offset = 1
    else:
        for d in range(3):
            p[d] = point[d]
        p[3] = 1.
    if edge is not None:
        _eval_curve_point(edge, edge.shape[0]-1, 4, x[1], q)
        if derivatives:
            _eval_curve_d1(edge, edge.shape[0]-1, 4, x[1], du)
    else:
        _surface_values(surface, x[offset], x[offset+1], q, du, dv, derivatives)
    if not (p[3] > 0. and q[3] > 0.):
        return False
    ip, iq = 1. / p[3], 1. / q[3]
    for d in range(3):
        if derivatives:
            r[d] = p[d]*ip - q[d]*iq
            if curve is not None:
                j[0][d] = (p[3]*dt[d] - p[d]*dt[3]) * (ip*ip)
            j[offset][d] = -(q[3]*du[d] - q[d]*du[3]) * (iq*iq)
            if edge is None:
                j[offset+1][d] = -(q[3]*dv[d] - q[d]*dv[3]) * (iq*iq)
        else:
            r[d] = p[d]/p[3] - q[d]/q[3]
        if not isfinite(r[d]):
            return False
    return True


def correct_bezier(const f64[:, ::1] curve, const f64[:, ::1] edge,
                   const f64[:, :, ::1] surface, const f64[::1] point,
                   parameters, bounds, f64 tol, f64 step_tol, int max_it, f64 damping):
    cdef int i, k, col, attempt, size = 2 if curve is None or edge is not None else 3
    cdef f64 x[3]
    cdef f64 lo[3]
    cdef f64 hi[3]
    cdef f64 target[3]
    cdef f64 delta[3]
    cdef f64 last[3]
    cdef f64 residual[3]
    cdef f64 jacobian[3][3]
    cdef f64 gap, length, step
    cdef f64[:, ::1] jt
    cdef f64[::1] g
    matrix = None
    if ((curve is None) == (point is None) or (surface is None) == (edge is None)
            or (edge is not None and curve is None)
            or (point is not None and point.shape[0] != 3)
            or (curve is not None and (curve.shape[1] != 4 or not 1 <= curve.shape[0] <= _STACK_MAX+1))
            or (edge is not None and (edge.shape[1] != 4 or not 1 <= edge.shape[0] <= _STACK_MAX+1))
            or (surface is not None and (surface.shape[2] != 4
                or not 1 <= surface.shape[0] <= _STACK_MAX+1
                or not 1 <= surface.shape[1] <= _STACK_MAX+1))
            or len(parameters) != size or (bounds is not None and len(bounds) != 2*size)):
        return None
    for i in range(size):
        x[i], last[i] = parameters[i], 1.
        lo[i] = 0. if bounds is None else bounds[2*i]
        hi[i] = 1. if bounds is None else bounds[2*i+1]
        if not 0. <= lo[i] <= x[i] <= hi[i] <= 1.:
            return None
    for i in range(max_it):
        if not _system_values(curve, edge, surface, point, x, residual, jacobian, True):
            return None
        gap = _inner3(residual, residual)
        if gap < tol*tol:
            for k in range(size):
                last[k] = 0.
            break
        if not _normal_step(jacobian, residual, size, damping, delta):
            if point is not None:
                return None
            if matrix is None:
                matrix = np.empty((3, size))
                gap_vec = np.empty(3)
                diagonal = damping * np.eye(size)
                jt, g = matrix, gap_vec
            for k in range(3):
                g[k] = residual[k]
                for col in range(size):
                    jt[k, col] = jacobian[col][k]
            try:
                update = np.linalg.solve(matrix.T @ matrix + diagonal, -matrix.T @ gap_vec)
            except np.linalg.LinAlgError:
                for k in range(size):
                    last[k] = 0.
                break
            for k in range(size):
                delta[k] = update[k]
                if not isfinite(delta[k]):
                    return None
        length = 0.
        for k in range(size):
            length += delta[k]*delta[k]
        if length < step_tol*step_tol:
            for k in range(size):
                last[k] = delta[k]
            break
        step = 1.
        for attempt in range(8):
            for k in range(size):
                target[k] = fmax(lo[k], fmin(hi[k], x[k] + step*delta[k]))
            if not _system_values(curve, edge, surface, point, target, residual, jacobian, False):
                return None
            if _inner3(residual, residual) <= gap:
                break
            step *= .5
        else:
            for k in range(size):
                last[k] = 0.
            break
        length = 0.
        for k in range(size):
            last[k] = target[k] - x[k]
            length += fabs(last[k])
            x[k] = target[k]
        if length == 0.:
            break
    if not _system_values(curve, edge, surface, point, x, residual, jacobian, False):
        return None
    if point is not None:
        return x[0], x[1], sqrt(_inner3(residual, residual))
    result = np.array((residual[0], residual[1], residual[2]))
    if size == 2:
        return x[0], x[1], result, (last[0], last[1])
    return x[0], x[1], x[2], result, (last[0], last[1], last[2])


def closest_grid_parameter(const f64[:, ::1] curve not None, const f64[::1] point not None,
                           int steps):
    cdef f64 value[4]
    cdef f64 best = 0., best_gap = 0., gap, delta, t
    cdef Py_ssize_t i, k, d = point.shape[0]
    if (steps < 1 or d < 1 or d > 3 or curve.shape[1] != d + 1
            or not 1 <= curve.shape[0] <= _STACK_MAX+1):
        return None
    for i in range(<Py_ssize_t>steps + 1):
        t = (<double>i)/steps
        _eval_curve_point(curve, curve.shape[0]-1, d+1, t, value)
        if not value[d] > 0.:
            return None
        gap = 0.
        for k in range(d):
            delta = value[k]/value[d] - point[k]
            gap += delta * delta
        if not isfinite(gap):
            return None
        if not i or gap < best_gap:
            best, best_gap = t, gap
    return best
