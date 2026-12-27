"""Build the public site from the tracked guides and the published examples."""
from html import escape as h
import json
from pathlib import Path
import shutil
import statistics
import tempfile

from catalog import (ART, DATA, DOCS, HOME, LEGACY, PAGES, PAGES_LIST, REPO, ROOT,
                     SECTION, SITE, VERSION, Page)
from examples_site import card, case_page, collection, gallery, read_model, viewer, write_drawings
from layout import article, icon, shell
from reference import reference
from render import markdown, search_sections, source_text


def home():
    solvers = [
        ('curve-curve', 'CCX', 'Curve–curve', 'nurbs_ccx', 'Intersect two curves and distinguish crossings, contacts and shared intervals.'),
        ('curve-surface', 'CSX', 'Curve–surface', 'nurbs_csx', 'Find points and overlaps on a bounded surface, including its edges and seams.'),
        ('surface-surface', 'SSX', 'Surface–surface', 'nurbs_ssx', 'Follow each branch in space and in the parameter domains of both surfaces.'),
    ]
    links = ''.join(f'''<a href="{slug}.html" class="solver">
        <div class="solver-top"><img src="assets/{slug}.svg" width="104" height="62" alt=""><span>{short}</span>{icon("diagonal")}</div>
        <h3>{name}</h3><p>{text}</p><code>{fn}</code></a>''' for slug, short, name, fn, text in solvers)
    picks = ''.join(card(k) for k in ('n6', 'n10', 'n2', 'n19'))
    return f'''<div class="frame landing">
      <section class="hero">
        <div class="intro">
          <div class="eyebrow"><span class="marker"></span>Documentation <a href="https://pypi.org/project/mmcore/{VERSION}/">v{VERSION}</a></div>
          <h1>NURBS geometry<br>in Python<span class="dot">.</span></h1>
          <p>Build rational curves and surfaces, find where they intersect, and recover the parameters on both inputs.</p>
          <div class="install"><a class="primary" href="installation.html">Get started {icon("arrow")}</a>
          <div class="terminal"><span aria-hidden="true">$</span><code>pip install mmcore</code><button class="tool" aria-label="Copy install command" data-copy>{icon("copy")}</button></div></div>
        </div>
        {viewer("n1", home=True)}
      </section>
      <section class="landing-section">
        <div class="heading-row"><h2>Intersection guides</h2><a href="first-intersection.html">Run a first example {icon("arrow")}</a></div>
        <div class="solver-grid">{links}</div>
      </section>
      <section class="landing-section">
        <div class="heading-row"><h2>Intersection bestiary</h2><a href="bestiary.html">Explore all 20 cases {icon("arrow")}</a></div>
        <p>Rotate the models and inspect the coordinates behind each green trace.</p>
        <div class="specimens">{picks}</div>
      </section>
      <section class="landing-section shelf">
        <div><h2>Work with geometry</h2><p>Start from a control net or build a primitive. Follow a shape from evaluation to export.</p></div>
        <div class="resource-links">
        <a href="geometry.html">Curves and surfaces {icon('arrow')}</a>
        <a href="bezier-implicit.html">Signed Bézier fields {icon('arrow')}</a>
        <a href="closest-points.html">Closest points {icon('arrow')}</a>
        <a href="planar-geometry.html">Planar geometry {icon('arrow')}</a>
        <a href="mesh.html">Meshes and STEP {icon('arrow')}</a>
        <a href="migration.html">Moving from the old docs {icon('arrow')}</a></div>
      </section></div>'''


def measured_cases():
    data = json.loads((DOCS / 'intersection_benchmarks.json').read_text(encoding='utf-8'))
    releases = tuple(data['commits'])
    if releases != ('0.61.0', '0.62.0', '0.63.0'):
        raise ValueError('Update the benchmark comparison to match the recorded releases')
    rows = []
    for key, c in data['general_ssx']['cases'].items():
        times = [statistics.median(c[v]['solve_ms']) for v in releases]
        ratio = times[0] / times[-1]
        name = f'<a href="case-{key}.html">{h(key)}</a>' if key in collection() else h(key)
        rows.append(f'<tr><th scope="row">{name}</th>' +
                    ''.join(f'<td data-value="{v}">{v:,.2f}</td>' for v in times) +
                    f'<td data-value="{ratio}">{ratio:.2f}×</td></tr>')
    heads = ''.join(f'<th scope="col"><button data-sort="{i}">{t}<span aria-hidden="true"> ↕</span></button></th>'
                    for i, t in enumerate(('Case', *releases, 'Speedup')))
    return f'''<h2 id="case-times">Surface pairs by case</h2>
      <p>Each column shows the median solve time in milliseconds. Speedup is the 0.61.0 median divided by the 0.63.0 median.
      All {len(rows)} pairs completed on all three builds. Choose a column to sort the measurements.</p>
      <label class="inline-search">{icon("search")}<input type="search" data-bench-filter aria-label="Filter by case name" placeholder="Find a case, e.g. n14"></label>
      <span class="filter-count" role="status"></span>
      <div class="table-wrap benchmark-table" tabindex="0" role="region" aria-label="Benchmark results">
        <table><thead><tr>{heads}</tr></thead><tbody>{''.join(rows)}</tbody></table>
      </div>'''


def alias(target):
    url = h(target)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta http-equiv="refresh" content="0;url={url}">'
            f'<link rel="canonical" href="{SITE}{url}"><title>mmcore documentation</title>'
            f'</head><body><p><a href="{url}">Continue to the current mmcore guide</a></p></body></html>\n')


def build(destination):
    assets = destination / 'assets'
    cases = assets / 'cases'
    models = assets / 'models'
    cases.mkdir(parents=True)
    models.mkdir()
    for name in ('style.css', 'site.js', 'viewer.js', 'mark.svg', 'curve-curve.svg',
                 'curve-surface.svg', 'surface-surface.svg'):
        shutil.copyfile(PAGES / 'assets' / name, assets / name)
    for name in ART + DATA:
        shutil.copyfile(DOCS / name, assets / name)
    write_drawings(cases)
    gallery_cases = collection()
    model_index = []
    for k, item in gallery_cases.items():
        name = k + '.json'
        shutil.copyfile(PAGES / 'models' / name, models / name)
        model_index.append({field: item[field] for field in ('key', 'code', 'name')})
    read_model('n14-fine')
    shutil.copyfile(PAGES / 'models' / 'n14-fine.json', models / 'n14-fine.json')
    (assets / 'cases.json').write_text(json.dumps(model_index, ensure_ascii=False), encoding='utf-8')
    pages = []
    search = []

    def publish(page, output):
        (destination / page.url).write_text(output, encoding='utf-8')
        pages.append(page)

    publish(HOME, shell(HOME, home(), viewer=True))
    search.append([HOME.title, HOME.url, 'Home', HOME.description, ''])
    for page in PAGES_LIST:
        if page.slug == 'bestiary':
            publish(page, shell(page, gallery()))
            search.append([page.title, page.url, 'Examples', page.description, 'gallery models fixtures'])
            continue
        if page.slug == 'api':
            body = reference()
            source = f'{REPO}/blob/codex/github-pages/pages/reference.py'
        else:
            body = markdown(source_text(page))
            source = None
        if page.slug == 'benchmarks':
            body = body.replace('<h3 id="reproduce-the-runs">', '<h2 id="reproduce-the-runs">')
            body = body.replace('Reproduce the runs</h3>', 'Reproduce the runs</h2>')
            body += measured_cases()
        if page.slug == 'surface-surface':
            body = body.replace('href="assets/nurbs-bestiary.svg"', 'href="bestiary.html"')
            for number in (6, 10, 1):
                source_url = f'{REPO}/blob/tiny/examples/ssx/nurbs_nurbs_intersection_{number}.py'
                body = body.replace(f'href="{source_url}"', f'href="case-n{number}.html"', 1)
        search.extend(search_sections(page, body, SECTION[page.slug]))
        publish(page, article(page, body, source))
    for k, item in gallery_cases.items():
        entry = item['page']
        publish(entry, case_page(k))
        search.append([item['code'] + ' · ' + entry.title, entry.url, 'Bestiary',
                       entry.description, ' '.join(item['tags'])])
    (assets / 'search.json').write_text(json.dumps(search, separators=(',', ':'), ensure_ascii=False), encoding='utf-8')
    missing = Page('404', 'Not found', 'Page not found', 'Find your way back to the current documentation.')
    (destination / '404.html').write_text(shell(missing, '''<div class="frame portal missing">
        <div class="eyebrow">404</div><h1>Page not found</h1>
        <p class="lead">If you followed a link to the old site, the migration guide lists the current equivalents.</p>
        <a class="primary" href="index.html">Documentation home</a>
        <a class="secondary" href="migration.html">Migration guide</a></div>''', error=True), encoding='utf-8')
    for target, slugs in LEGACY.items():
        for slug in slugs:
            file = destination / (slug + '.html')
            if slug == 'starter-topic':
                shutil.copyfile(destination / 'index.html', file)
                continue
            if file.exists() and file.read_text(encoding='utf-8') != alias(target):
                raise ValueError(f'Legacy URL collision for {slug}')
            file.write_text(alias(target), encoding='utf-8')
    (destination / '.nojekyll').touch()
    (destination / 'robots.txt').write_text('User-agent: *\nAllow: /mmcore/\nSitemap: ' + SITE + 'sitemap.xml\n')
    urls = ''.join(f'<url><loc>{SITE}{"" if p == HOME else p.url}</loc></url>\n' for p in pages)
    (destination / 'sitemap.xml').write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + urls + '</urlset>\n')
    print(f'Built {len(pages)} pages, {len(search)} search entries and {len(gallery_cases)} interactive cases.')


if __name__ == '__main__':
    dest = ROOT / 'build' / 'pages'
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / 'site'
        build(folder)
        if dest.exists():
            if dest.is_symlink() or not (dest / '.nojekyll').exists():
                raise SystemExit(f'Unrecognized output directory at {dest}')
            shutil.rmtree(dest)
        folder.rename(dest)
