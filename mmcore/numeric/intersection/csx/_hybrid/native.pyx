from libc.math cimport isfinite, fabs
from libcpp cimport bool as cppbool
from cython.operator cimport dereference
cimport numpy as cnp
import numpy as np


cdef extern from "search.hpp" namespace "mmcore::csx" nogil:
    cdef cppclass Context:
        pass

    cdef cppclass Info:
        int work, visited, faces, segments, steps, clips, splits, roots, reason
        int field, all_empty, maxdepth, exactwindows
        double last[8]

    cdef enum Failure:
        Boundary
        Unresolved
        WorkLimit
        Arithmetic
        OutputLimit

    Context *prepare_target(const double *s, int m, int n, double tol, int d,
                            const double *coeff, const double *origin, double scale) except +
    void run_search(const Context &ctx, const double *c, int n, cppbool cad, cppbool projected,
                    cppbool gate, cppbool endpoints, int limit, int cap, int depth, double *output,
                    Info &stats, const double *anchor, const double *zoom, int zoom_count,
                    const double *resolved) except +


REASONS = {
    Boundary: "boundary",
    Unresolved: "unresolved",
    WorkLimit: "work",
    Arithmetic: "arithmetic",
    OutputLimit: "output",
}


cdef cnp.ndarray aligned(data):
    cdef cnp.ndarray a = np.asarray(data, dtype=np.float64, order="C")
    if not cnp.PyArray_ISALIGNED(a):
        return a.copy()
    return a


def homogeneous(data, int ndim, bint rational):
    cdef cnp.ndarray a = aligned(data)
    cdef Py_ssize_t k, count = cnp.PyArray_SIZE(a)
    cdef const double *p = <const double *>cnp.PyArray_DATA(a)
    if ndim not in (2, 3) or a.ndim != ndim or a.shape[ndim-1] != 3 + rational or not count:
        raise ValueError("Expected spatial controls with optional homogeneous weights")
    for k in range(count):
        if not isfinite(p[k]):
            raise ValueError("Expected finite controls")
        if rational and k % 4 == 3 and p[k] <= 0:
            raise ValueError("Positive weights required")
    if not rational:
        if ndim == 2:
            out = np.empty((a.shape[0], 4))
        else:
            out = np.empty((a.shape[0], a.shape[1], 4))
        out[..., :3] = a
        out[..., 3] = 1.
        return out
    return a


def has_resolved_component(curve, double resolution):
    cdef cnp.ndarray c = aligned(curve)
    cdef const double *p = <const double *>cnp.PyArray_DATA(c)
    cdef Py_ssize_t i
    cdef int k
    if c.ndim != 2 or c.shape[1] != 4:
        raise ValueError("Expected a homogeneous curve")
    for i in range(1, c.shape[0]):
        for k in range(3):
            if fabs(p[4*i+k] / p[4*i+3] - p[k] / p[3]) > resolution:
                return True
    return False


cdef class Target:
    cdef Context *_target
    cdef int _surface_size

    def __cinit__(self, surface, double atol, field="quadric"):
        cdef cnp.ndarray s = homogeneous(surface, 3, True)
        cdef cnp.ndarray coefficients, origin
        cdef int d, m, n
        cdef double scale = 1.
        cdef const double *cp = NULL
        cdef const double *op = NULL
        cdef const double *sp = <const double *>cnp.PyArray_DATA(s)
        if not (2 <= s.shape[0] <= 9 and 2 <= s.shape[1] <= 9):
            raise ValueError("Expected surface degrees from 1 to 8")
        m, n = s.shape[0], s.shape[1]
        if isinstance(field, str):
            if field == "quadric":
                d = -1
            elif field == "none":
                d = 0
            else:
                raise ValueError("Use 'quadric', 'none' or a built BezierImplicit")
        else:
            d = field.report.degree
            if not 1 <= d <= 12:
                raise ValueError("Expected implicit degree from 1 to 12")
            coefficients = aligned(field._power_coefficients())
            origin = aligned(field._origin)
            scale = field._scale
            if (coefficients.ndim != 3 or coefficients.shape[0] != d + 1 or
                    coefficients.shape[1] != d + 1 or coefficients.shape[2] != d + 1 or
                    cnp.PyArray_SIZE(origin) != 3 or not np.isfinite(coefficients).all()
                    or not np.isfinite(origin).all()):
                raise ValueError("Invalid implicit polynomial")
            cp = <const double *>cnp.PyArray_DATA(coefficients)
            op = <const double *>cnp.PyArray_DATA(origin)
        self._surface_size = 4 * m * n
        with nogil:
            self._target = prepare_target(sp, m, n, atol, d, cp, op, scale)
        if self._target == NULL:
            raise ArithmeticError("Unsupported target frame")

    def __dealloc__(self):
        del self._target

    def test(self, curve, bint cad=True, bint projected=True, bint gate=False, bint endpoints=True,
             limit=384, cap=64, depth=16, _anchor=None, _zoom=None, _resolved=None):
        cdef cnp.ndarray c = homogeneous(curve, 2, True)
        cdef cnp.ndarray output, anchor, zoom, resolved
        cdef int n, allowance, capacity, max_depth
        cdef Info stats
        cdef const double *p = <const double *>cnp.PyArray_DATA(c)
        cdef const double *anchor_data = NULL
        cdef const double *zoom_data = NULL
        cdef const double *resolved_data = NULL
        cdef int zoom_count = 0, stride
        cdef double *out
        if not 2 <= c.shape[0] <= 9:
            raise ValueError("Expected curve degree from 1 to 8")
        n = c.shape[0]
        capacity = min(256, max(0, int(cap)))
        allowance = min(100000, max(0, int(limit)))
        max_depth = min(32, max(0, int(depth)))
        output = np.empty((capacity, 9), dtype=np.float64)
        out = <double *>cnp.PyArray_DATA(output)
        if _anchor is not None:
            anchor = aligned(_anchor)
            if cnp.PyArray_SIZE(anchor) != 6 or not np.isfinite(anchor).all() or _zoom is not None:
                raise ValueError("Invalid stationary witness")
            anchor_data = <const double *>cnp.PyArray_DATA(anchor)
        if _resolved is not None:
            resolved = aligned(_resolved)
            if (cad or gate or _anchor is not None or cnp.PyArray_SIZE(resolved) != 6
                    or not np.isfinite(resolved).all()):
                raise ValueError("Invalid resolved endpoint")
            resolved_data = <const double *>cnp.PyArray_DATA(resolved)
        if _zoom is not None:
            zoom = aligned(_zoom)
            stride = 6 + 4 * n + self._surface_size
            if (zoom.ndim not in (1, 2) or (zoom.ndim == 2 and zoom.shape[1] != stride)
                    or (zoom.ndim == 1 and zoom.shape[0] != stride)
                    or not stride <= cnp.PyArray_SIZE(zoom) <= 256 * stride
                    or not np.isfinite(zoom).all()):
                raise ValueError("Invalid restricted control nets")
            zoom_count = cnp.PyArray_SIZE(zoom) // stride
            zoom_data = <const double *>cnp.PyArray_DATA(zoom)
        with nogil:
            run_search(dereference(self._target), p, n, cad, projected, gate, endpoints, allowance,
                       capacity, max_depth, out, stats, anchor_data, zoom_data, zoom_count, resolved_data)
        info = dict(work=stats.work, visited=stats.visited, faces=stats.faces, segments=stats.segments,
                    steps=stats.steps, clips=stats.clips, splits=stats.splits, roots=stats.roots,
                    reason=stats.reason, degree=stats.field, empty=stats.all_empty, max_depth=stats.maxdepth,
                    exact_windows=stats.exactwindows)
        if stats.reason:
            info["stop"] = [[stats.last[2 * i], stats.last[2 * i + 1]] for i in range(3)]
            info["axis"] = int(stats.last[6])
            info["owner"] = int(stats.last[7])
            return None, info
        return output[:stats.roots].copy(), info


cdef extern from "overlap.hpp" namespace "mmcore::csx::overlap" nogil:
    cdef enum Kind:
        Unknown
        Empty
        Corner
        Arc
        Crossing
        Attachment
        Connector

    cdef cppclass End:
        double t, u, v

    cdef cppclass Contact:
        End st
        double p[3]
        double gap
        cppbool vertex

    cdef cppclass Result:
        End a, b
        End mapped_ends[2]
        int work, count
        double bound, sample_max
        double path[2][4]
        Contact contacts[67]

    Kind classify(const double *c, int k, const double *s, int m, int n,
                  double tol, const double *knots, Result &out) except +

cdef extern from "edge.hpp" namespace "mmcore::csx::overlap" nogil:
    cdef cppclass Edge:
        double uv[4]
        int fixed, side

    Kind linear(const double *c, int k, const double *s, int m, int n,
                double tol, const double *knots, const double *ptol, Edge &edge, Result &out) except +

cdef extern from "span.hpp" namespace "mmcore::csx::overlap" nogil:
    Kind span(const double *c, int k, const double *s, int m, int n,
              double tol, const double *knots, const double *ptol, Result &out) except +
    cppbool common_minimum(const double *c, int k, const double *s, int m, int n,
                           int axis, const double *box, double tol) except +


def shared_minimum(curve, patch, bint rational, int axis, box, double tol):
    cdef cnp.ndarray c = homogeneous(curve, 2, rational)
    cdef cnp.ndarray s = homogeneous(patch, 3, rational)
    cdef int k = c.shape[0], m = s.shape[0], n = s.shape[1], i
    cdef double bounds[6]
    if len(box) != 3:
        raise ValueError("Expected a parameter box")
    for i in range(3):
        bounds[2*i], bounds[2*i+1] = box[i]
    return common_minimum(<double *>cnp.PyArray_DATA(c), k, <double *>cnp.PyArray_DATA(s),
                          m, n, axis, bounds, tol)


def overlap_piece(curve, patch, bounds, double tol):
    """Return charged work and one possible disposition of the complete pair.

    None leaves the pair undecided. An empty tuple excludes it. A triple
    denotes a shared vertex that still needs a matching overlap endpoint.
    A dictionary contains the mapped arc and its local certificate.
    """
    return _piece(curve, patch, bounds, tol, None, False)


def edge_piece(curve, patch, bounds, double tol, ptol):
    """Linear edge variant. A point returns t and an admissible UV box."""
    return _piece(curve, patch, bounds, tol, ptol, True)


def span_piece(curve, patch, bounds, double tol, ptol):
    """Try to discharge one bounded span pair for NURBS assembly."""
    return _piece(curve, patch, bounds, tol, ptol, False)


cdef object _piece(curve, patch, bounds, double tol, ptol, bint straight):
    cdef cnp.ndarray c = homogeneous(curve, 2, True)
    cdef cnp.ndarray s = homogeneous(patch, 3, True)
    cdef int i, j, k = c.shape[0], m = s.shape[0], n = s.shape[1]
    cdef Kind kind
    cdef const double *cp = <const double *>cnp.PyArray_DATA(c)
    cdef const double *sp = <const double *>cnp.PyArray_DATA(s)
    cdef Result out
    cdef Edge edge
    cdef double radii[3]
    cdef End a, b
    cdef Contact hit
    cdef double knots[6]
    if len(bounds) != 3:
        raise ValueError("Expected curve and patch parameter bounds")
    for i in range(3):
        knots[2*i], knots[2*i+1] = bounds[i]
    if ptol is None:
        with nogil:
            kind = classify(cp, k, sp, m, n, tol, knots, out)
    else:
        radii[0], radii[1], radii[2] = ptol
        with nogil:
            if straight:
                kind = linear(cp, k, sp, m, n, tol, knots, radii, edge, out)
            else:
                kind = span(cp, k, sp, m, n, tol, knots, radii, out)
    if kind == Unknown:
        return out.work, None
    if kind == Empty:
        return out.work, ()
    if kind == Crossing or kind == Attachment:
        a = out.mapped_ends[0]
        if kind == Attachment:
            return out.work, (a.t, a.u, a.v)
        hit = out.contacts[0]
        return out.work, dict(t=a.t, u=a.u, v=a.v, point=np.array([hit.p[0], hit.p[1], hit.p[2]]),
                              _local_parameter_payload=dict(local_parameters=(hit.st.t, hit.st.u, hit.st.v),
                                                            parameter_bounds=bounds))
    if kind == Corner:
        if ptol is not None:
            return out.work, (knots[<int>out.a.t], edge.uv[0], edge.uv[1], edge.uv[2], edge.uv[3])
        return out.work, (knots[<int>out.a.t], knots[2+<int>out.a.u], knots[4+<int>out.a.v])
    contacts = []
    for i in range(out.count):
        hit = out.contacts[i]
        point = dict(t=hit.st.t, u=hit.st.u, v=hit.st.v,
                     point=np.array([hit.p[0], hit.p[1], hit.p[2]]))
        if not hit.vertex:
            point.update(certification="tolerance", d_min=hit.gap)
        contacts.append(point)
    local = dict(t_range=(out.a.t, out.b.t), u_range=(out.a.u, out.b.u),
                 v_range=(out.a.v, out.b.v), certification="tolerance",
                 boundary_zeros=[], overlap_endpoints=[], boundary_contacts=contacts,
                 residual_max=out.sample_max, residual_bound=out.bound)
    if not straight:
        local['uv_controls'] = tuple((out.path[0][j], out.path[1][j]) for j in range(4))
        if kind == Connector:
            local['_connector'] = True
    else:
        local['patch_edge'] = (edge.fixed, edge.side)
    a, b = out.mapped_ends[0], out.mapped_ends[1]
    return out.work, dict(t_range=(a.t, b.t), u_range=(a.u, b.u), v_range=(a.v, b.v),
                          local_overlap_certificate=dict(local_result=local, parameter_bounds=bounds))
