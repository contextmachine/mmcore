"""Produce a Markdown and JSON edition for GitHub Pages and the offline CLI.

This module also runs inside the isolated Python package build. Keep generation
independent of Pandoc, compiled geometry modules and third-party packages.
"""
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import sys
from urllib.parse import urljoin
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from catalog import (CASE_NOTES, DOCS, GROUPS, HOME, PAGES, PAGES_LIST,
                     REPO, REVISION, ROOT, SITE, VERSION)
from examples_site import collection, read_model, replay
from reference import entries
from render import source_text, url_for


EDITION = {'schema_version': 1, 'version': VERSION, 'revision': REVISION}
SKILL = '.agents/skills/mmcore/SKILL.md'
SOLVERS = {
    'nurbs_ccx': 'Two NURBS curves. Test `status["complete"]` before reading the structured arrays. Preserve paired overlap endpoints.',
    'nurbs_ccx_multiple': 'Several NURBS curves. Preserve curve indices and the parameters on each original input.',
    'nurbs_csx': 'Curve and surface. Check `status["complete"]` and `status["parameter_fibers"]` even when there are no ordinary hits.',
    'nurbs_ssx': 'Two surfaces. Check `result["complete"]` and `result["status"]["reasons"]`. Inspect points, singularities and overlap regions as well as branches.',
    'bez_csx': 'Bézier curve and patch. Require `boundary_topology_complete` and check that `budget_exhausted` is false.',
}


def pinned(url):
    if REVISION:
        for kind in ('blob', 'tree'):
            url = url.replace(f'{REPO}/{kind}/tiny/', f'{REPO}/{kind}/{REVISION}/')
    return url


def guide_url(href, current='index.md'):
    """Resolve links before combining chapters. A source archive omits examples/ and tests/."""
    dest = url_for(href, check_source=False)
    if not dest.startswith('https://'):
        dest = re.sub(r'\.html(?=#|$)', '.md', dest)
    return pinned(urljoin(SITE + current, dest))


def header(title, html):
    revision = f' · [Source revision]({REPO}/tree/{REVISION})' if REVISION else ''
    return f'# {title}\n\nmmcore {VERSION} · [View online]({SITE}{html}){revision}\n\n'


def chapter(page):
    # Keep TeX, code, indentation and tables intact. Only rewrite inline links
    # outside fenced code blocks in the project's Markdown sources.
    parts = re.split(r'(^```[^\n]*\n.*?^```[ \t]*$)', source_text(page), flags=re.M | re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r'\]\(([^\s)]+)\)', lambda m: '](' + guide_url(m[1], page.slug + '.md') + ')', parts[i])
    return header(page.title, page.url) + ''.join(parts)


def benchmark_rows():
    data = json.loads((DOCS / 'intersection_benchmarks.json').read_text(encoding='utf-8'))
    releases = tuple(data['commits'])
    if releases != ('0.61.0', '0.62.0', '0.63.0'):
        raise ValueError('Update the benchmark comparison to match the recorded releases')
    rows = []
    for key, case in data['general_ssx']['cases'].items():
        times = [median(case[v]['solve_ms']) for v in releases]
        rows.append((key, times, times[0] / times[-1]))
    return releases, rows


def benchmark_table():
    releases, rows = benchmark_rows()
    lines = ['## Surface pairs by case', '',
             'Historical median solve times in milliseconds. Speedup compares 0.61.0 with 0.63.0.', '',
             '| Case | ' + ' | '.join(releases) + ' | Speedup |', '|---|---:|---:|---:|---:|']
    for key, times, ratio in rows:
        label = f'[{key}]({SITE}cases/{key}.md)' if key in CASE_NOTES else key
        lines.append(f'| {label} | ' + ' | '.join(f'{v:,.2f}' for v in times) + f' | {ratio:.2f}× |')
    return '\n'.join(lines)


def symbol(entry):
    name = entry['name']
    return dict(entry, source=pinned(entry['source']), guide=guide_url(entry['guide']),
                url=SITE + 'api.html#' + name, markdown=SITE + f'api/{name}.md',
                guidance=SOLVERS.get(name))


def symbol_body(item):
    text = (f"```python\n{item['statement']}\n```\n\n`{item['signature']}`\n\n"
            f"{item['description']}\n\n")
    if item['guidance']:
        text += item['guidance'] + '\n\n'
    return text + f"[Example or guide]({item['guide']}) · [Source]({item['source']})\n"


def case_record(key, info):
    data = read_model(key)
    line = 'hits' in data
    parameter = 'tol' if line else 'atol'
    result = {'complete': data['complete']}
    if line:
        result['hits'] = data['hits']
    else:
        result['branches'] = [dict(kind=b['kind'], closed=b['closed'], vertices=len(b['xyz']))
                              for b in data['branches']]
        result['singularities'] = [p['kind'] for p in data['singularities']]
        result['checks'] = data['checks']
    return {
        'key': key, 'name': info['name'], 'description': info['page'].description,
        'solver': 'nurbs_csx' if line else 'nurbs_ssx', parameter: data[parameter],
        'url': SITE + info['page'].url, 'markdown': SITE + f'cases/{key}.md',
        'source': guide_url(info['source']), 'data': SITE + f'assets/models/{key}.json',
        'expected': result,
    }


def case_text(item):
    key, solver = item['key'], item['solver']
    expected = item['expected']
    parameter = 'atol' if 'atol' in item else 'tol'
    title = f"{key} · {item['name']}"
    lines = [header(title, item['url'][len(SITE):]) + item['description'], '',
             '## Recorded result', '',
             f"- Solver [`{solver}`]({SITE}api/{solver}.md) with `{parameter}={item[parameter]}` in model units.",
             f"- Complete: `{expected['complete']}`."]
    if 'hits' in expected:
        for hit in expected['hits']:
            lines.append(f"- Isolated hit at `(t, u, v) = {tuple(hit['tuv'])}` and `xyz = {hit['xyz']}`.")
    else:
        counts = Counter((b['kind'], b['closed']) for b in expected['branches'])
        for (kind, closed), count in counts.items():
            shape = 'closed' if closed else 'open'
            lines.append(f"- {count} {shape} {kind} " + ('branch.' if count == 1 else 'branches.'))
        if expected['singularities']:
            lines.append('- Singularities: ' + ', '.join(expected['singularities']) + '.')
        lines.extend(['', 'Recorded geometric checks (vertex and chord samples)', '', '```json',
                      json.dumps(expected['checks'], indent=2), '```'])
    if key in ('n14', 'n14-fine'):
        lines.extend(['', f'Compare [atol=0.001]({SITE}cases/n14.md) and [atol=0.0001]({SITE}cases/n14-fine.md) '
                      f'on the same inputs. See [the fold near tangency]({SITE}surface-surface.md#case-14-at-two-tolerances).'])
    lines.extend(['', '## Reproduce in Python', '',
                  f"Save [the recorded inputs and results]({item['data']}) as `{key}.json`. "
                  f"Alternatively, `python -m mmcore.docs example {key} --python` prints a self-contained script.",
                  '', '```python', replay(key), '```', '', f"[Original example]({item['source']})"])
    return '\n'.join(lines) + '\n'


def index_text():
    lines = ['# mmcore', '', f'> Python CAD and computational geometry, version {VERSION}. '
             'Construct and intersect NURBS and rational Bézier geometry, recover paired parameters, '
             'query closest points, combine planar regions and export STEP surfaces.', '',
             'Start with the task below. Use `python -m mmcore.docs search "surface intersection"` '
             'for the installed release. Check completion before treating an intersection as empty.', '',
             '## Intersection solvers', '']
    for name in ('nurbs_ccx', 'nurbs_csx', 'nurbs_ssx', 'bez_csx'):
        lines.append(f'- [{name}]({SITE}api/{name}.md): {SOLVERS[name]}')
    for group, pages in GROUPS.items():
        lines.extend(['', '## ' + group, ''])
        for p in pages:
            lines.append(f'- [{p.title}]({SITE}{p.slug}.md): {p.description}')
    return '\n'.join(lines) + '\n'


def encoded(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def edition():
    """Return UTF-8 resources keyed by their names relative to the site root."""
    docs = {'llms.txt': index_text(), 'skills/mmcore/SKILL.md': (ROOT / SKILL).read_text(encoding='utf-8')}
    docs['index.md'] = (header('NURBS geometry in Python', '') + HOME.description +
                        '\n\n```sh\npython -m pip install mmcore\n```\n\n' +
                        f'[First intersection]({SITE}first-intersection.md) · '
                        f'[Agent index]({SITE}llms.txt) · [Full manual]({SITE}llms-full.txt)\n\n' +
                        docs['llms.txt'].split('\n\n', 2)[2])
    for page in PAGES_LIST:
        if page.slug not in ('bestiary', 'api'):
            docs[page.slug + '.md'] = chapter(page)
    docs['benchmarks.md'] += '\n' + benchmark_table() + '\n'
    symbols = {item['name']: symbol(item) for item in entries()}
    docs['api.json'] = encoded(dict(EDITION, symbols=symbols))
    api = [header('API reference', 'api.html') + f'[Structured API index]({SITE}api.json)']
    for name, item in symbols.items():
        body = symbol_body(item)
        docs[f'api/{name}.md'] = header(name, f'api.html#{name}') + body
        api.extend([f"## [{name}]({item['markdown']})", body.rstrip()])
    docs['api.md'] = '\n\n'.join(api) + '\n'
    cases = {}
    gallery = [header('Intersection bestiary', 'bestiary.html') + f'[Recorded cases and tolerances]({SITE}cases.json)']
    for key, info in collection().items():
        for variant in ([key, 'n14-fine'] if key == 'n14' else [key]):
            item = cases[variant] = case_record(variant, info)
            body = case_text(item)
            docs[f'cases/{variant}.md'] = body
            if key == variant:
                docs[f'case-{key}.md'] = body
            gallery.append(f"- [{variant} · {info['name']}]({item['markdown']}) — {item['description']}")
    docs['cases.json'] = encoded(dict(EDITION, cases=cases))
    docs['bestiary.md'] = '\n'.join(gallery) + '\n'
    order = ['index.md'] + [p.slug + '.md' for p in PAGES_LIST] + [f'cases/{key}.md' for key in cases]
    docs['llms-full.txt'] = '\n\n---\n\n'.join(docs[path].rstrip() for path in order) + '\n'
    return docs


def write_site(destination):
    for name, content in edition().items():
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(content.encode('utf-8'))


def write_bundle(target):
    """Package one copy of each resource. Keep the saved arrays out of text search."""
    docs = edition()
    guides = {p.slug: dict(title=p.title, description=p.description) for p in [HOME, *PAGES_LIST]}
    docs['guides.json'] = encoded(dict(EDITION, guides=guides))
    for key in json.loads(docs['cases.json'])['cases']:
        docs[f'assets/models/{key}.json'] = (PAGES / 'models' / f'{key}.json').read_text(encoding='utf-8')
        docs[f'examples/{key}.py'] = replay(key, standalone=True) + '\n'
    with ZipFile(target, 'w', compression=ZIP_DEFLATED) as z:
        for name, content in sorted(docs.items()):
            if name.startswith('case-') or name == 'llms-full.txt':
                continue
            z.writestr(ZipInfo(name), content.encode('utf-8'), compress_type=ZIP_DEFLATED)


if __name__ == '__main__':
    write_bundle(sys.stdout.buffer if sys.argv[1] == '-' else sys.argv[1])
