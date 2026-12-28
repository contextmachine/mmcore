"""Verify the Pages artifact, its navigation and the legacy URL map before deployment."""
from collections import Counter
import html.parser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from catalog import CASE_NOTES, ROOT, REPO, REVISION, SITE, VERSION
from reference import entries

OUTPUT = ROOT / 'build' / 'pages'
LEGACY_2024 = set('''starter-topic vectorization installation 2d-cases mesh mesh-overwiew
mesh-fusion-xml mesh-fusion-overview mesh-fusion-perfomance geometryexamples plane refiment
polyline usage polycurve polycurve-usage rectangle pde overview pde-example-usage 2d-surfaces
planelinepointsurface-class user-guides groupfabric polygon-clipping polygon-clipping-exanple
mesh-fusing-user-guide circles variable-offset test-snippets'''.split())


class Inspect(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = Counter()
        self.headings = 0
        self.links = []
        self.destination = None
        self.canonical = None
        self.title = False
        self.has_main = False
        self.markdown = None
        self.index = None

    def handle_starttag(self, tag, raw):
        attrs = dict(raw)
        if 'id' in attrs:
            self.ids[attrs['id']] += 1
        if tag == 'title':
            self.title = True
        if tag == 'main':
            self.has_main = True
        if tag == 'h1':
            self.headings += 1
        if tag == 'link' and attrs.get('rel') == 'canonical':
            self.canonical = attrs['href']
        elif tag == 'link' and attrs.get('rel') == 'alternate' and attrs.get('type') == 'text/markdown':
            self.markdown = attrs['href']
            self.links.append(self.markdown)
        elif tag == 'link' and attrs.get('rel') == 'describedby':
            self.index = attrs['href']
            self.links.append(self.index)
        elif tag in ('a', 'link') and 'href' in attrs:
            self.links.append(attrs['href'])
        if tag == 'img' or (tag == 'script' and 'src' in attrs):
            self.links.append(attrs['src'])
        if tag == 'img':
            assert 'alt' in attrs
        if tag == 'meta' and attrs.get('http-equiv') == 'refresh':
            self.destination = attrs['content'].split('url=', 1)[1]
            self.links.append(self.destination)


def main():
    files = [p for p in OUTPUT.rglob('*') if p.is_file()]
    docs = {}
    for p in files:
        assert not p.is_symlink() and p.stat().st_nlink == 1, p
        assert p.suffix in ('.html', '.md', '.json', '.js', '.css', '.svg', '.txt', '.xml') or p.name == '.nojekyll', p
        raw = p.read_text(encoding='utf-8')
        assert not any(token in raw for token in ('/Users/', '/private/tmp/', 'file:///', 'localhost:', '127.0.0.1:', '@VERSION@')), p
        if p.suffix in ('.xml', '.svg'):
            ET.fromstring(raw)
        if p.suffix == '.json':
            json.loads(raw)
        if p.suffix != '.html':
            continue
        page = Inspect()
        page.feed(raw)
        page.close()
        assert page.title
        if not page.destination:
            assert page.has_main and page.headings == 1, p
            assert not page.ids or max(page.ids.values()) == 1, (p, page.ids.most_common(3))
            if p.name != '404.html':
                assert page.canonical == SITE + ('' if p.name in ('index.html', 'starter-topic.html') else p.name), p
                assert page.index == 'llms.txt' and page.markdown == ('index' if p.stem == 'starter-topic' else p.stem) + '.md', p
            assert f'v{VERSION}' in raw
        docs[p.name] = page

    def check(url, page):
        if url.startswith(SITE):
            url = url[len(SITE):] or 'index.html'
        u = urlsplit(url)
        if u.netloc:
            assert u.scheme == 'https', url
            for ref in ('tiny', REVISION):
                prefix = f'{REPO}/blob/{ref}/'
                if url.startswith(prefix):
                    assert (ROOT / unquote(urlsplit(url[len(prefix):]).path)).is_file(), (page, url)
            return
        assert not u.scheme and not url.startswith('/'), (page, url)
        target = unquote(u.path) or page
        path = OUTPUT / target
        assert path.resolve().is_relative_to(OUTPUT) and path.is_file(), (page, url)
        if u.fragment:
            html = target.removesuffix('.md') + '.html' if target.endswith('.md') else target
            assert html in docs and unquote(u.fragment) in docs[html].ids, (page, url)
        if target in docs:
            assert docs[target].destination is None, (page, url, 'Redirect chain')

    for p, doc in docs.items():
        for link in doc.links:
            check(link, p)
    for path in [*OUTPUT.rglob('*.md'), OUTPUT / 'llms.txt', OUTPUT / 'llms-full.txt']:
        text = path.read_text(encoding='utf-8')
        assert not re.search(r'@[A-Z_]+@', text), path
        assert len(re.findall(r'^```', text, re.M)) % 2 == 0, path
        prose = re.sub(r'^```.*?^```', '', text, flags=re.M | re.S)
        for href in re.findall(r'\]\(([^\s)]+)\)', prose):
            assert href.startswith('https://'), (path, href)
            check(href, str(path.relative_to(OUTPUT)))
    index = (OUTPUT / 'llms.txt').read_text(encoding='utf-8')
    full = (OUTPUT / 'llms-full.txt').read_text(encoding='utf-8')
    assert index.startswith('# mmcore\n') and VERSION in index
    for doc in docs.values():
        if doc.markdown:
            body = (OUTPUT / doc.markdown).read_text(encoding='utf-8')
            assert body.startswith('# ') and body.strip() in full, doc.markdown
    api = json.loads((OUTPUT / 'api.json').read_text(encoding='utf-8'))
    cases = json.loads((OUTPUT / 'cases.json').read_text(encoding='utf-8'))
    for dataset in (api, cases):
        assert dataset['version'] == VERSION and dataset['revision'] == REVISION
    assert set(api['symbols']) == {entry['name'] for entry in entries()}
    for name, symbol in api['symbols'].items():
        body = (OUTPUT / f'api/{name}.md').read_text(encoding='utf-8')
        assert symbol['statement'] in body and symbol['signature'] in body, name
        for k in ('url', 'markdown', 'source', 'guide'):
            check(symbol[k], 'api.json')
    assert set(cases['cases']) == set(CASE_NOTES) | {'n14-fine'}
    for key, case in cases['cases'].items():
        body = (OUTPUT / f'cases/{key}.md').read_text(encoding='utf-8')
        assert body.strip() in full and case['data'] in body, key
        for k in ('url', 'markdown', 'source', 'data'):
            check(case[k], 'cases.json')
        data = json.loads((OUTPUT / f'assets/models/{key}.json').read_text(encoding='utf-8'))
        assert case['expected']['complete'] == data['complete']
        assert case.get('atol', case.get('tol')) == data.get('atol', data.get('tol'))
        if 'hits' in data:
            assert case['expected']['hits'] == data['hits']
        else:
            assert case['expected']['checks'] == data['checks']
            assert case['expected']['branches'] == [
                dict(kind=b['kind'], closed=b['closed'], vertices=len(b['xyz'])) for b in data['branches']
            ], key
    for name in LEGACY_2024:
        assert name + '.html' in docs, name
    for entry in json.loads((OUTPUT / 'assets/search.json').read_text(encoding='utf-8')):
        check(entry[1], 'index.html')
        assert entry[0].strip(), entry
    for key in CASE_NOTES:
        assert f'case-{key}.html' in docs
        assert len(docs[f'case-{key}.html'].ids) > 0
        drawing = ET.parse(OUTPUT / f'assets/cases/{key}.svg')
        model = json.loads((OUTPUT / f'assets/models/{key}.json').read_text())
        assert model['case'] == key and model['complete']
        assert len(drawing.findall('.//{*}circle')) == len(model.get('hits', [])), (key, 'isolated points')
        assert len(drawing.findall('.//{*}path[@class="result"]')) == len(model.get('branches', [])), (key, 'branches')
    fine = json.loads((OUTPUT / 'assets/models/n14-fine.json').read_text())
    assert fine['atol'] == .0001 and fine['complete']
    urls = {e.text for e in ET.parse(OUTPUT / 'sitemap.xml').findall('.//{*}loc')}
    assert urls == {d.canonical for d in docs.values() if not d.destination and d.canonical}
    assert len(urls) >= 38
    assert (OUTPUT / 'starter-topic.html').read_bytes() == (OUTPUT / 'index.html').read_bytes()
    print(f'Checked {len(files)} files, {len(urls)} canonical pages, {sum(len(d.links) for d in docs.values())} links, '
          f'{len(LEGACY_2024)} previous addresses, {len(api["symbols"])} symbols and {len(cases["cases"])} recorded solves.')


if __name__ == '__main__':
    main()
