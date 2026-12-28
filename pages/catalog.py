from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

PAGES = Path(__file__).resolve().parent
ROOT = PAGES.parent
DOCS = ROOT / 'docs'
SITE = 'https://contextmachine.github.io/mmcore/'
REPO = 'https://github.com/contextmachine/mmcore'


def source_version():
    # The offline edition also builds on Python 3.9/3.10, before tomllib.
    project = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    try:
        import tomllib
    except ImportError:
        section = project.split('[tool.poetry]', 1)[1].split('\n[', 1)[0]
        return re.search(r'^version\s*=\s*"([^"]+)"', section, re.M)[1]
    return tomllib.loads(project)['tool']['poetry']['version']


def source_revision():
    stamp = PAGES / '_revision.txt'
    if (ROOT / '.git').exists():
        try:
            return subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    if stamp.is_file():
        value = stamp.read_text(encoding='ascii').strip()
        if re.fullmatch('[a-f0-9]{40}', value):
            return value
    return None


VERSION = source_version()
REVISION = source_revision()
PYPI = f'https://pypi.org/project/mmcore/{VERSION}/'
ART = ('nurbs-bestiary.svg', 'ssx-section.svg', 'ssx-examples.svg', 'csx-overlaps.svg', 'ssx-case14.svg')
DATA = ('intersection_benchmarks.json', 'bezier_implicit_benchmark.json')


@dataclass(frozen=True)
class Page:
    slug: str
    label: str
    title: str
    description: str
    source: str = ''

    @property
    def url(self):
        return self.slug + '.html'


GROUPS = {
    'Get started': [
        Page('installation', 'Installation', 'Installation',
             'Install mmcore, check the loaded extensions and set up an editable checkout.'),
        Page('first-intersection', 'First intersection', 'Your first intersection',
             'Slice a cylinder with a tilted plane and recover the same curve on both surfaces.'),
    ],
    'Modeling': [
        Page('geometry', 'Curves and surfaces', 'Curves and surfaces',
             'Create NURBS curves and surfaces from control points, evaluate derivatives and insert knots.'),
        Page('closest-points', 'Closest points', 'Closest points',
             'Find the minimum distance to a curve or surface, including sets of equally close points.'),
        Page('planar-geometry', 'Planar geometry', 'Planar geometry',
             'Intersect circles, project points onto planes and perform 2D Boolean operations on planar regions.'),
        Page('mesh', 'Meshes and STEP', 'Meshes and STEP',
             'Export NURBS surfaces to STEP for CAD exchange. Combine and split indexed triangle meshes.'),
        Page('bezier-implicit', 'Implicit fields', 'Signed Bézier fields',
             'Build a reusable signed evaluator for a rational Bézier patch and interpret its error bound.',
             'bezier_implicit.md'),
    ],
    'Intersections': [
        Page('nurbs-intersections', 'NURBS inputs and results', 'NURBS intersections',
             'Choose tolerances, work in source knot domains and handle contacts across spans.',
             'nurbs_intersections.md'),
        Page('curve-curve', 'Curve–curve', 'Curve–curve intersection',
             'Intersect two NURBS curves (CCX). Distinguish tolerance contacts and reversed overlaps.',
             'ccx_v4_algorithm.md'),
        Page('curve-surface', 'Curve–surface', 'Bézier curve–surface intersection',
             'Understand bounded curve–surface intersection (CSX), implicit clipping and tangency.',
             'bezier_csx.md'),
        Page('parametric-search', 'Parametric search', 'Parametric search in CSX',
             'Follow the bounded parametric search for isolated roots, overlaps and free parameters.',
             'csx_v4_algorithm.md'),
        Page('surface-surface', 'Surface–surface', 'Surface–surface intersection',
             'Intersect two NURBS surfaces (SSX). Recover paired UV traces across seams and handle points, singularities and overlaps.',
             'general_ssx.md'),
    ],
    'Resources': [
        Page('api', 'API reference', 'API reference',
             'Look up Python imports, signatures, tolerances and return values for common geometry operations.'),
        Page('agents', 'For agents', 'Documentation for agents',
             'Search the version installed in your Python environment, retrieve a single API entry or replay a CAD case offline.'),
        Page('bestiary', 'Intersection bestiary', 'Intersection bestiary',
             'Explore 20 interactive examples of NURBS surface and curve intersections.'),
        Page('benchmarks', 'Benchmarks', 'Intersection benchmarks',
             'Compare measured solve times using identical input geometry across three mmcore releases.',
             'nurbs_intersections.md'),
        Page('migration', 'From the old docs', 'Moving from the old docs',
             'Find current alternatives to older mmcore.geom, mesh fusion, PDE and polygon examples.'),
        Page('architecture', 'Development', 'Architecture and development',
             'Build the native modules, run tests and understand how mmcore organizes geometry and solvers.',
             'ARCHITECTURE.md'),
    ],
}
HOME = Page('index', 'Home', 'mmcore documentation',
            'Python computational geometry for CAD. Build, evaluate and intersect NURBS and rational Bézier curves and surfaces.')
PAGES_LIST = [page for group in GROUPS.values() for page in group]
BY_SLUG = {page.slug: page for page in PAGES_LIST + [HOME]}
SECTION = {p.slug: group for group, pages in GROUPS.items() for p in pages}
DOC_URL = {p.source: p.url for p in PAGES_LIST if p.source and p.slug != 'benchmarks'}
ABBR = {'curve-curve': 'CCX', 'curve-surface': 'CSX', 'surface-surface': 'SSX'}
MAIN_LINKS = [
    ('installation', 'Guides'), ('api', 'API reference'), ('bestiary', 'Bestiary'), ('benchmarks', 'Benchmarks')
]
README_LINKS = {
    'install': 'installation.html',
    'work-from-a-checkout': 'installation.html#build-from-a-checkout',
    'a-nurbs-intersection-bestiary': 'bestiary.html',
    'slice-a-cylinder': 'first-intersection.html#run-the-solve',
    'choose-an-intersection-solver': 'first-intersection.html#choose-a-solver',
    'what-changed-in-0630': 'benchmarks.html',
    'query-a-rational-bézier-patch': 'bezier-implicit.html#quarter-cylinder',
    'find-the-closest-set': 'closest-points.html',
    'more-geometry-tools': 'geometry.html',
}
LEGACY = {
    'index.html': ['starter-topic', 'starter'],
    'first-intersection.html': ['test-snippets'],
    'geometry.html': ['geometryexamples', 'geometry-examples'],
    'geometry.html#evaluate-many-parameters': ['vectorization'],
    'planar-geometry.html': ['2d-cases'],
    'planar-geometry.html#plane-coordinates': ['plane', 'refiment'],
    'planar-geometry.html#intersect-two-regions': [
        'rectangle', 'polygon-clipping', 'polygon-clipping-exanple', 'polygon-clipping-example'],
    'migration.html#planes-curves-and-regions': [
        'polyline', 'usage', 'polycurve', 'polycurve-usage', 'polyline-usage'],
    'migration.html#differential-geometry': [
        'overview', '2d-surfaces', 'pde', 'pde-example-usage', 'planelinepointsurface-class'],
    'migration.html#earlier-integrations': ['groupfabric', 'variable-offset'],
    'migration.html#points-arrays-and-vectorization': [
        'aabb-example', 'nd-objects-implementation', 'nd-objects', 'point-data-type'],
    'mesh.html#mesh-arrays': ['mesh-overwiew', 'mesh-overview'],
    'mesh.html#combine-and-split-meshes': [
        'mesh-fusing-user-guide', 'mesh-fusion-overview', 'mesh-fusion-perfomance', 'mesh-fusion-xml',
        'mesh-fusion', 'mesh-fusion-user-guide', 'mesh-fusion-performance-considerations',
        'performance-considerations'],
    'planar-geometry.html#intersect-two-circles': ['circle', 'circles'],
    'bestiary.html': ['user-guides'],
}

CASE_NOTES = {
    'section': 'Follow the ellipse across the cylinder seam. Two rows can share a spatial point while their cylinder parameters lie at opposite ends of the domain.',
    'n1': 'Four closed loops sit beside an open arc. Rotate the sheets to see where the open branch reaches a boundary.',
    'n2': 'The coiled surfaces meet in a mix of open and closed branches. Select one branch to follow it through the other crossings in projection.',
    'n3': 'A cut through the folded sheet yields four distinct arcs. Look along the folds to separate traces that appear to cross in a flat drawing.',
    'n4': 'Two cylinders cross in a pair of closed loops. Select each loop to see its separate path on the tube walls.',
    'n6': 'The cylinder extends beyond the finite plane. The green curve ends at the patch boundary, leaving an open arc.',
    'n7': 'The two rounded surfaces give one closed section. Rotate the view to see how an almost edge-on loop opens up.',
    'n8': 'Two boundary traces meet at a tangent junction. An overlap branch alone does not imply a shared area.',
    'n9': 'Two finite cylinders with skew axes produce two open arcs. Their endpoints lie on the bounded inputs.',
    'n10': 'The sheets share a tangent plane along a curve. This is a one-dimensional contact, even though its normals align.',
    'n11': 'An inclined patch cuts the curved surface in one loop. The branch closes inside the parameter domains.',
    'n14': 'The same pair of opposed rational patches admits two descriptions close to tangency. Switch tolerances to see the change in extent.',
    'n19': 'A short crossing between patches helps join a single closed loop on two swept surfaces.',
    'n18offset': 'This is the offset variant of example 18. The two cones meet along a tangential branch between their tips.',
    'tor': 'A closed loop passes between neighboring patches. Its continuity depends on keeping short arcs when local results are assembled.',
    'line': 'The line crosses the cylinder twice. Each hit has a parameter on the segment and two coordinates on the cylinder.',
    'b5': 'Two wavy patches intersect in two separate arcs. Both are open, so a downstream operation must retain all four ends.',
    'b6': 'A short open arc coexists with a much longer closed loop. Counting just the boundary crossings would miss the interior component.',
    'b11': 'A small loop lies inside both parameter domains. Its intersection never reaches a boundary.',
    'b15': 'The transversal branch comes very close to a patch edge. The curve turns inside the patch instead of exiting at the near contact.',
}
