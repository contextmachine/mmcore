"""Curated imports. Signatures and source links are read from the matching checkout."""
import ast
from functools import lru_cache
from html import escape as h
from itertools import groupby

from catalog import ROOT, REPO
from layout import icon


CONSTRUCT = 'mmcore.construction'
EVAL = 'mmcore.nurbs._nurbs_eval'
KNOTS = 'mmcore.nurbs._nurbs_knots'
CLOSEST = 'mmcore.numeric._bez_closest_point'
IX = 'mmcore.numeric.intersection'
BOOL = 'mmcore.topo.brep.boolean2d'
FUSE = 'mmcore.topo.mesh.fuse'
API = {
    'Intersections': [
        (IX+'.ccx', 'nurbs_ccx', IX+'.ccx._nccx4', 'Two NURBS curves. Return isolated and overlapping records as structured arrays or None, followed by status.', 'curve-curve.html'),
        (IX+'.ccx', 'nurbs_ccx_multiple', IX+'.ccx._nccx4', 'Pairwise curve intersections with curve1_i and curve2_i in the records. Enable self_intersections to include spans from the same curve.', 'curve-curve.html#read-the-arrays'),
        (IX+'.csx', 'nurbs_csx', IX+'.csx._ncsx4', 'A NURBS curve and surface. Return two lists or None and the shared status. Inspect parameter_fibers as well as isolated hits.', 'nurbs-intersections.html#read-the-records'),
        (IX+'.csx', 'bez_csx', IX+'.csx._bez_csx4', 'One bounded Bézier curve and patch. The default inputs are homogeneous. Read boundary_topology_complete and budget_exhausted together.', 'curve-surface.html'),
        (IX+'.ssx', 'nurbs_ssx', IX+'.ssx._nssx5', 'Two bounded surfaces. Return branches, points, singularities and overlap regions with completion and work diagnostics.', 'surface-surface.html'),
    ],
    'NURBS data types': [
        (CONSTRUCT, 'NURBSCurveTuple', EVAL, 'An order, a full knot vector, Cartesian controls and a separate weight per control point. Use interval() to read the parameter domain.', 'nurbs-intersections.html#input-conventions'),
        (CONSTRUCT, 'NURBSSurfaceTuple', EVAL, 'Two orders, two knot vectors, a Cartesian control grid and a matching grid of weights. The first grid axis corresponds to u.', 'nurbs-intersections.html#input-conventions'),
    ],
    'Construction': [
        (CONSTRUCT, 'nurbs_curve', 'mmcore.nurbs._nurbs_construct', 'Create a curve with generated knots. Use interval to choose its domain. The rational flag selects homogeneous input.', 'geometry.html#a-quadratic-curve'),
        (CONSTRUCT, 'nurbs_surface', 'mmcore.nurbs._nurbs_construct', 'Create a NURBS surface tuple from a grid of controls. Axis zero varies in u and axis one in v.', 'geometry.html#a-surface-from-a-grid'),
        (CONSTRUCT, 'circle', 'mmcore.nurbs._nurbs_construct', 'Construct a rational circle or arc. Angles are in radians.', 'planar-geometry.html#intersect-two-circles'),
        (CONSTRUCT, 'cylinder_surface', 'mmcore.construction._cylinder', 'Build a cylindrical wall over a height and angle interval. The result has no end caps.', 'first-intersection.html'),
        (CONSTRUCT, 'circular_cone', 'mmcore.construction._cone', 'Create a cone with a circular base or an angular section of one.', 'case-n14.html'),
        (CONSTRUCT, 'torus', 'mmcore.construction._torus', 'Revolve a circular profile around the major circle. Use major_radius and minor_radius in model units.', 'nurbs-intersections.html#read-the-records'),
        (CONSTRUCT, 'ruled', 'mmcore.construction._ruled', 'Create a ruled surface between two curves. Check the mixed-degree limitation in the development guide.', 'architecture.html#nurbs-representations'),
        (CONSTRUCT, 'revolved', 'mmcore.construction._revolved', 'Sweep a profile around an axis over an angular interval.', f'{REPO}/blob/tiny/examples/construction/revolved_surface.py'),
    ],
    'Evaluation': [
        (EVAL, 'evaluate_nurbs_curve', EVAL, 'Evaluate at a curve parameter. The C field is the position. Request first or second derivatives with d_order.', 'geometry.html#a-quadratic-curve'),
        (EVAL, 'evaluate_nurbs_surface', EVAL, 'The S field is a point on the surface. Su and Sv are tangent vectors when d_order is at least one.', 'geometry.html#a-surface-from-a-grid'),
        (EVAL, 'to_homogeneous_1d', EVAL, 'Combine Cartesian curve controls and weights into homogeneous coordinates.', 'geometry.html#rational-controls'),
        (EVAL, 'to_homogeneous_2d', EVAL, 'Combine a Cartesian control grid and weights for rational Bézier routines.', 'bezier-implicit.html#quarter-cylinder'),
        (EVAL, 'from_homogeneous_1d', EVAL, 'Recover Cartesian coordinates and weights from a homogeneous control polygon.', 'geometry.html#rational-controls'),
        (EVAL, 'from_homogeneous_2d', EVAL, 'Recover the control grid and separate weights from a homogeneous surface net.', 'geometry.html#rational-controls'),
        ('mmcore.implicit.bezier', 'build_implicit', 'mmcore.implicit.bezier', 'Build a reusable signed evaluator. The report bounds the error of the matched sheet over a single regular patch.', 'bezier-implicit.html'),
    ],
    'Knots and isocurves': [
        (KNOTS, 'insert_knot_curve', KNOTS, 'Insert a knot into a curve while retaining its locus.', 'geometry.html#knots-and-spans'),
        (KNOTS, 'split_curve', KNOTS, 'Split a curve into two pieces at an interior parameter.', 'geometry.html#knots-and-spans'),
        (KNOTS, 'trim_curve', KNOTS, 'Restrict a curve to a parameter interval.', 'geometry.html#knots-and-spans'),
        (KNOTS, 'decompose_curve', KNOTS, 'Extract the active nonempty spans as individual curves.', 'nurbs-intersections.html#work-shared-across-spans'),
        (KNOTS, 'decompose_surface', KNOTS, 'Extract patches in both parameter directions by default.', 'nurbs-intersections.html#work-shared-across-spans'),
        (KNOTS, 'split_surface_u', KNOTS, 'Split a surface along a line of constant u.', 'geometry.html#a-surface-from-a-grid'),
        (KNOTS, 'split_surface_v', KNOTS, 'Split a surface along a line of constant v.', 'geometry.html#a-surface-from-a-grid'),
        ('mmcore.nurbs.nurbs_iso', 'extract_isocurve', 'mmcore.nurbs.nurbs_iso', 'Fix the parameter named by direction. The returned curve varies along the other axis.', f'{REPO}/blob/tiny/examples/topo/simple_topo_example.py'),
    ],
    'Closest points': [
        (CLOSEST, 'nurbs_curve_closest_points', CLOSEST, 'Return globally closest entities in the distance band. Pass stats to detect an incomplete search.', 'closest-points.html#a-circle-and-its-center'),
        (CLOSEST, 'nurbs_surface_closest_points', CLOSEST, 'Find surface minima including equidistant curve and surface entities. Check stats before relying on completeness.', 'closest-points.html#a-ring-on-a-cylinder'),
    ],
    'Planar regions': [
        (BOOL, 'make_region_2d', BOOL, 'Construct planar regions from ordered XY loops. Counterclockwise loops enclose material and clockwise loops describe holes.', 'planar-geometry.html#intersect-two-regions'),
        *[(BOOL, name, BOOL, action + ' The inputs are regions in the XY plane.', 'planar-geometry.html#intersect-two-regions')
          for name, action in [('union', 'Keep either region.'), ('intersection', 'Keep the common region.'),
                               ('difference', 'Remove the second region from the first.'), ('xor', 'Keep points in exactly one region.')]],
    ],
    'Mesh and exchange': [
        (FUSE, 'fuse_meshes', FUSE, 'Concatenate indexed meshes and retain the per-input vertex and face counts.', 'mesh.html#combine-and-split-meshes'),
        (FUSE, 'split_mesh', FUSE, 'Recover individual meshes from a pair of position and face arrays and the saved counts.', 'mesh.html#combine-and-split-meshes'),
        ('mmcore.compat.step', 'to_step', 'mmcore.compat.step', 'Write NURBS surfaces to a STEP file at the supplied path.', 'mesh.html#write-a-step-surface'),
    ],
}


@lru_cache(maxsize=None)
def module_path(name):
    path = ROOT.joinpath(*name.split('.'))
    return path / '__init__.py' if path.is_dir() else path.with_suffix('.py')


@lru_cache(maxsize=None)
def definitions(module):
    return {f.name: f for f in ast.parse(module_path(module).read_text(encoding='utf-8')).body
            if isinstance(f, (ast.FunctionDef, ast.ClassDef))}


def signature(module, name):
    f = definitions(module)[name]
    if isinstance(f, ast.ClassDef):
        fields = [node.target.id for node in f.body if isinstance(node, ast.AnnAssign)]
        return name + '(' + ', '.join(fields) + ')'
    args = f.args
    defaults = [None] * (len(args.args) - len(args.defaults)) + args.defaults

    def param(arg, default):
        return arg.arg + ('=' + ast.unparse(default) if default is not None else '')

    parts = [param(a, d) for a, d in zip(args.args, defaults)]
    kw = [param(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults)
          if not a.arg.startswith('_')]
    if args.vararg:
        parts.append('*' + args.vararg.arg)
    elif kw:
        parts.append('*')
    parts.extend(kw)
    if args.kwarg:
        parts.append('**' + args.kwarg.arg)
    return name + '(' + ', '.join(parts) + ')'


def entries():
    """Keep the rendered, structured and offline public API in sync."""
    for group, items in API.items():
        for module, name, impl, text, guide in items:
            f = definitions(impl)[name]
            yield dict(group=group, module=module, name=name, description=text, guide=guide,
                       statement=f'from {module} import {name}', signature=signature(impl, name),
                       source=f'{REPO}/blob/tiny/{module_path(impl).relative_to(ROOT).as_posix()}#L{f.lineno}')


def reference():
    body = ['<p>Common Python entry points with their public arguments and defaults. '
            'Copy the import, then open a worked example or jump to the implementation.</p>',
            '<label class="inline-search">' + icon('search') + '<input type="search" data-api-filter '
            'aria-label="Filter functions" placeholder="Filter by function, module or task"></label>',
            '<p class="filter-count" role="status"></p>']
    for group, items in groupby(entries(), key=lambda entry: entry['group']):
        anchor = group.lower().replace(' ', '-')
        body.append(f'<section class="api-group"><h2 id="{anchor}">{group}</h2>')
        for entry in items:
            name = entry['name']
            body.append(f'''<section class="function"><h3 id="{name}"><code>{name}</code></h3>
                <div class="import-line"><code>{entry['statement']}</code>
                <button data-copy aria-label="Copy import for {name}">Copy</button></div>
                <code class="signature">{h(entry['signature'])}</code><p>{h(entry['description'])}</p>
                <div class="function-links"><a href="{entry['guide']}">View example {icon("arrow")}</a>
                <a href="{entry['source']}">Source {icon("diagonal")}</a>
                <a href="api/{name}.md">Markdown</a></div></section>''')
        body.append('</section>')
    return ''.join(body)
