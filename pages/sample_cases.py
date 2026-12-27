"""Recompute the downloadable examples with a built matching mmcore checkout."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import BSpline, NdBSpline

from mmcore.construction import cylinder_surface, nurbs_curve, nurbs_surface
from mmcore.numeric.intersection.csx import nurbs_csx
from mmcore.numeric.intersection.ssx import nurbs_ssx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.ssx.benchmark_general_ssx import _patch, audit, inputs


def surfaces(key):
    if key == 'section':
        side = (-1.5, 1.5)
        return (cylinder_surface(height=2., origin=(0., 0., -1.)),
                nurbs_surface([[[x, y, x * .5] for y in side] for x in side]))
    if key.startswith('n') and key[1:].isdigit() and int(key[1:]) <= 11:
        path = ROOT / 'examples' / 'ssx' / f'nurbs_nurbs_intersection_{key[1:]}.py'
        with contextlib.redirect_stdout(io.StringIO()):
            data = runpy.run_path(str(path), run_name='__main__')
        return data['s1'], data['s2']
    return tuple(_patch(s) if isinstance(s, np.ndarray) else s for s in inputs(key))


def as_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def solve_ssx(key, tol):
    a, b = surfaces(key)
    result = nurbs_ssx(a, b, atol=tol)
    if not result['complete'] or result['points'] or result['overlap_regions']:
        raise ValueError(f'Unexpected topology for {key}, inspect the source result.')
    checks = audit((a, b), result)
    if any(not gap <= tol for metric, gap in checks.items() if metric.startswith('max_')):
        raise ValueError(f'Geometry check failed for {key}.')
    return dict(case=key, atol=tol, surfaces=[s._asdict() for s in (a, b)],
                branches=[dict(kind=c.kind, closed=c.closed, stuv=c.curve[0], xyz=c.curve[1])
                          for c in result['branches']],
                singularities=[dict(kind=s.kind, xyz=s.xyz, stuv=s.stuv) for s in result['singularities']],
                checks={k: v for k, v in checks.items() if k != 'analytic'},
                complete=result['complete'])


def solve_csx():
    line = nurbs_curve([[-2., .5, 0.], [2., .5, 0.]], interval=(0., 4.))
    wall = surfaces('section')[0]
    tol = 1e-6
    hits, spans, status = nurbs_csx(line, wall, tol=tol)
    if not status['complete'] or len(hits or []) != 2 or spans or status['parameter_fibers']:
        raise ValueError('Unexpected curve result.')
    weights = wall.weights[..., None]
    a = BSpline(line.knot, line.control_points, line.degree, extrapolate=False)
    b = NdBSpline((wall.knot_u, wall.knot_v),
                  np.concatenate((wall.control_points * weights, weights), axis=2),
                  wall.degree, extrapolate=False)
    points = []
    for h in hits:
        t, u, v = (h[k] for k in 'tuv')
        w = b([u, v])
        if not np.linalg.norm(w[:3] / w[3] - a(t)) <= tol:
            raise ValueError('Invalid cylinder hit.')
        points.append(dict(tuv=[t, u, v], xyz=h['point']))
    return dict(case='line', tol=tol, surfaces=[wall._asdict()], curve=line._asdict(),
                hits=points, complete=status['complete'])


def main():
    if len(sys.argv) != 1:
        raise SystemExit('Run without arguments.')
    gallery = ET.parse(ROOT / 'docs' / 'nurbs-bestiary.svg').getroot()
    cases = [e.get('id') for e in gallery.findall('./{*}g/{*}g')]
    dest = ROOT / 'pages' / 'models'
    dest.mkdir(exist_ok=True)
    for name in cases + ['n14-fine']:
        if name == 'line':
            result = solve_csx()
        elif name == 'n14-fine':
            result = solve_ssx('n14', 1e-4)
        else:
            result = solve_ssx(name, .001)
        (dest / f'{name}.json').write_text(json.dumps(result, default=as_json,
                                                       separators=(',', ':'), allow_nan=False) + '\n')
        print(name, len(result.get('hits', result.get('branches', []))), 'complete')


if __name__ == '__main__':
    main()
