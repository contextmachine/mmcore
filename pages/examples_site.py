from functools import lru_cache
import html
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from catalog import CASE_NOTES, DOCS, PAGES, REPO, Page
from layout import icon, pagination, shell
from render import markdown


@lru_cache(maxsize=1)
def collection():
    root = ET.parse(DOCS / 'nurbs-bestiary.svg').getroot()
    legend = (DOCS / 'general_ssx.md').read_text(encoding='utf-8').split('\n## Bestiary\n')[1]
    sources = re.findall(r'\[([^\]]+)\]\(([^)]+)\)', legend)[1:]
    groups = root.findall('./{*}g/{*}g')
    if len(groups) != len(sources) or len(groups) != len(CASE_NOTES):
        raise ValueError('Gallery, case notes and source links disagree')
    cases = {}
    for i, (g, (label, href)) in enumerate(zip(groups, sources)):
        key = g.get('id')
        code, name = label.split(' · ', 1)
        if not g.find('{*}title').text.startswith(label + '.'):
            raise ValueError(f'Caption mismatch at {key}')
        data = read_model(key)
        paths = g.findall('.//{*}path[@class="result"]')
        branches = data.get('branches', [])
        if len(paths) != len(branches) or not data['complete']:
            raise ValueError(f'Check result for {key}')
        if href.startswith('../'):
            source = f'{REPO}/blob/tiny/{href[3:]}'
        elif key == 'line':
            source = 'nurbs-intersections.html#intersect-a-line-with-a-cylinder'
        else:
            source = 'first-intersection.html#run-the-solve'
        closed = sum(b['closed'] for b in branches)
        tags = ['loops'] if closed else []
        if len(branches) > closed:
            tags.append('open')
        if any(b['kind'] != 'transversal' for b in branches):
            tags.append('contacts')
        if key == 'line':
            tags.append('points')
        page = Page('case-' + key, name, name, CASE_NOTES[key])
        cases[key] = dict(key=key, code=code, name=name, source=source, idx=i, page=page,
                          closed=closed, count=len(branches), tags=tags, group=g)
    return cases


def read_model(key):
    data = json.loads((PAGES / 'models' / f'{key}.json').read_text())
    if data['case'] != key.split('-')[0] or not data['complete']:
        raise ValueError(key)
    if 'branches' in data:
        if max(v for k, v in data['checks'].items() if k.startswith('max_')) > data['atol']:
            raise ValueError(f'Geometry check failed for {key}')
        for b in data['branches']:
            if len(b['stuv']) != len(b['xyz']) or not b['xyz']:
                raise ValueError(f'Unpaired vertices in {key}')
    return data


def write_drawings(dest):
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    for key, c in collection().items():
        x, y = c['idx'] % 4 * 336, c['idx'] // 4 * 295
        group = c['group']
        # Isolated CSX hits are sibling circles alongside the surface groups.
        art = ''.join(ET.tostring(child, encoding='unicode') for child in group
                      if child.tag.endswith(('}g', '}circle')))
        image = f'''<svg xmlns="http://www.w3.org/2000/svg" width="336" height="272" viewBox="{x} {y} 336 272">
<title>{html.escape(c['name'])}</title><style>
.edge{{stroke:#dde0e4;stroke-width:1.04}} .iso{{stroke:#8c929a;stroke-width:.78}}
.result{{stroke:#4fc49a;stroke-width:1.42}} circle{{fill:#4fc49a}}
@media (prefers-color-scheme:light){{
  .edge{{stroke:#202625}} .iso{{stroke:#87918f}} .result{{stroke:#008359}} circle{{fill:#008359}}
}}
</style><g fill="none" stroke-linecap="round" stroke-linejoin="round">{art}</g></svg>'''
        (dest / f'{key}.svg').write_text(image, encoding='utf-8')


def card(key):
    c = collection()[key]
    tags = ' '.join(c['tags'])
    return f'''<a href="{c['page'].url}" class="specimen" data-tags="{tags}">
      <div class="specimen-art"><img src="assets/cases/{key}.svg" alt="" width="336" height="272" loading="lazy"></div>
      <div><small>{c['code']}</small><span>{html.escape(c['name'])}</span>{icon('diagonal')}</div></a>'''


def gallery():
    choices = [('all', 'All cases'), ('loops', 'Closed loops'), ('open', 'Open branches'),
               ('contacts', 'Contacts'), ('points', 'Isolated points')]
    buttons = ''.join(f'<button data-tag="{tag}" aria-pressed="{str(tag == "all").lower()}">{name}</button>'
                      for tag, name in choices)
    return f'''<div class="frame portal">
      <div class="eyebrow">Examples <span>/</span> 20 cases</div><h1>Intersection bestiary</h1>
      <p class="lead">Nineteen pairs of surfaces and one visiting curve. Choose a case to rotate the model, inspect the green traces or download its inputs.</p>
      <div class="case-tools"><div class="filters" role="group" aria-label="Filter examples">{buttons}</div>
      <span class="case-count" role="status">20 cases</span></div>
      <div class="specimens">{''.join(card(key) for key in collection())}</div>
      <div class="gallery-end"><a href="assets/nurbs-bestiary.svg">Full-size drawing {icon('diagonal')}</a>
      <a href="surface-surface.html#bestiary">Source index {icon('arrow')}</a></div>
    </div>'''


def control(action, symbol, label):
    return f'<button type="button" class="tool" data-{action} title="{label}" aria-label="{label}">{icon(symbol)}</button>'


def viewer(key, *, home=False):
    c = collection()[key]
    if home:
        foot = f'''<div class="model-footer">
         <a class="model-caption" href="{c["page"].url}"><span class="model-code">{c["code"]}</span>
         <span data-name>{html.escape(c["name"])}</span>{icon('diagonal')}</a>
         <div class="model-nav">{control('prev', 'left', 'Previous model')}{control('next', 'right', 'Next model')}</div></div>'''
    else:
        foot = '''<div class="model-footer"><span class="model-legend">Intersection</span>
            <span class="model-hint">Drag to rotate · Arrow keys to turn</span></div>'''
    return f'''<div class="model {'model-home' if home else 'model-case'}" data-model="{key}">
      <div class="stage">
        <img class="fallback" src="assets/cases/{key}.svg" alt="{html.escape(c['name'])}">
        <canvas tabindex="0" role="img" aria-label="{html.escape(c['name'])}. Use arrow keys to rotate and Home to reset."></canvas>
        <div class="orbit-tip">{icon("drag")} Drag to rotate</div>
        <div class="model-tools">{control('zoom-out','minus','Zoom out') if not home else ''}
        {control('zoom-in','plus','Zoom in') if not home else ''}{control('reset','reset','Reset view')}</div>
        <span class="sr" data-message role="status"></span>
      </div>{foot}
    </div>'''


def replay(key, *, standalone=False):
    common = '''import json
from pathlib import Path
import numpy as np
from mmcore.construction import NURBSSurfaceTuple
'''
    raw = f'Path("{key}.json").read_text()'
    if standalone:
        # Embed only the inputs. The result should come from the user's solver.
        data = read_model(key)
        inputs = {k: data[k] for k in ('curve', 'surfaces', 'tol', 'atol') if k in data}
        raw = repr(json.dumps(inputs, separators=(',', ':')))
        common = common.replace('from pathlib import Path\n', '')
    load = f'''
data = json.loads({raw})

def unpack(record):
    return {{k: np.asarray(v) if isinstance(v, list) else v
            for k, v in record.items()}}

surfaces = [NURBSSurfaceTuple(**unpack(s)) for s in data["surfaces"]]
'''
    if key == 'line':
        return common + '''from mmcore.construction import NURBSCurveTuple
from mmcore.numeric.intersection.csx import nurbs_csx
''' + load + '''line = NURBSCurveTuple(**unpack(data["curve"]))
hits, spans, status = nurbs_csx(line, surfaces[0], tol=data["tol"])
assert status["complete"] and len(hits) == 2 and spans is None
print([hit["point"] for hit in hits])'''
    return common + '''from mmcore.numeric.intersection.ssx import nurbs_ssx
''' + load + '''result = nurbs_ssx(*surfaces, atol=data["atol"])
if not result["complete"]:
    raise RuntimeError(result["status"]["reasons"])
for branch in result["branches"]:
    stuv, xyz = branch.curve
    print(branch.kind, branch.closed, len(xyz))'''


def case_page(key):
    c = collection()[key]
    name = html.escape(c['name'])
    idx = c['idx']
    entries = list(collection().values())
    adj = pagination(entries[idx-1]['page'] if idx else BY_GALLERY,
                     entries[idx+1]['page'] if idx + 1 < len(entries) else BY_GALLERY)
    data = read_model(key)
    line = key == 'line'
    explanation = ('Read the curve parameter <code>t</code> and the cylinder coordinates <code>u, v</code>.'
                   if line else 'Each sample pairs <code>x, y, z</code> with <code>s, t</code> on the first surface and <code>u, v</code> on the second.')
    branches = data.get('branches', [])
    description = ('Two isolated points' if line else
                   f'{len(branches)} {"branch" if len(branches)==1 else "branches"} · {c["closed"]} closed')
    label = 'Hit' if line else 'Branch'
    tolerance = 'tol' if line else 'atol'
    comparison = ''
    if key == 'n14':
        comparison = '''<div class="comparison"><label for="tolerance">Compare solves</label>
        <select id="tolerance"><option value="n14">atol = 0.001</option><option value="n14-fine">atol = 0.0001</option></select></div>'''
    inspector = f'''<aside class="inspector" aria-label="Sample inspector">
      <div class="inspector-head"><h2>Inspect the result</h2><span class="done">Complete</span></div>
      <p class="model-summary" data-summary>{description} · {tolerance} = {data[tolerance]:g}</p>
      {comparison}
      <label for="branch">{label}</label><select id="branch" disabled></select>
      <div class="sample-control"{' hidden' if line else ''}>
        <label for="vertex">Vertex <output for="vertex" id="counter"></output></label>
        <input id="vertex" type="range" min="0" max="1" value="0" disabled>
      </div>
      <dl class="coordinates"></dl>
      <p class="muted">{explanation}</p>
    </aside>'''
    fine_note = ('<p>The download uses the selected tolerance. <a href="surface-surface.html#case-14-at-two-tolerances">See why the result changes.</a></p>'
                 if key == 'n14' else '')
    action = ('nurbs_csx' if line else 'nurbs_ssx')
    example = markdown('```python\n' + replay(key) + '\n```\n')
    body = f'''<div class="frame portal detail">
      <a class="return-link" href="bestiary.html">{icon("back")} All cases</a>
      <div class="case-title"><div><div class="eyebrow">{action} <span>/</span> {c['code']}</div>
        <h1>{name}</h1></div>
        <a class="secondary" data-download href="assets/models/{key}.json" download="{key}.json">{icon("download")} Download case</a>
      </div>
      <p class="lead">{html.escape(CASE_NOTES[key])}</p>
      <div class="workbench">{viewer(key)}{inspector}</div>
      <article class="prose replay">
        <h2 id="replay">Run this case in Python</h2>
        <p>Save <a data-download href="assets/models/{key}.json" download="{key}.json">the JSON file</a> in your working directory and
        <a href="installation.html">install mmcore</a>. The browser displays a recorded solve.
        This example recomputes it from the supplied knots, weights and control points.</p>
        {fine_note}{example}
        <p><a href="{c['source']}">Original example or fixture {icon('diagonal')}</a></p>
      </article>{adj}
    </div>'''
    return shell(c['page'], body, viewer=True)


BY_GALLERY = Page('bestiary', 'All cases', 'Intersection bestiary', '')
