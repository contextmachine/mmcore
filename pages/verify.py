"""Verify the Pages artifact, its navigation and the legacy URL map before deployment."""
from collections import Counter
import html.parser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

from catalog import CASE_NOTES, ROOT, REPO, SITE, VERSION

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
        assert p.suffix in ('.html', '.json', '.js', '.css', '.svg', '.txt', '.xml') or p.name == '.nojekyll', p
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
            assert f'v{VERSION}' in raw
        docs[p.name] = page

    def check(url, page):
        u = urlsplit(url)
        if u.netloc:
            assert u.scheme == 'https', url
            prefix = REPO + '/blob/tiny/'
            if url.startswith(prefix):
                assert (ROOT / unquote(urlsplit(url[len(prefix):]).path)).is_file(), (page, url)
            return
        assert not u.scheme and not url.startswith('/'), (page, url)
        target = unquote(u.path) or page
        path = OUTPUT / target
        assert path.resolve().is_relative_to(OUTPUT) and path.is_file(), (page, url)
        if u.fragment:
            assert target in docs and unquote(u.fragment) in docs[target].ids, (page, url)
        if target in docs:
            assert docs[target].destination is None, (page, url, 'Redirect chain')

    for p, doc in docs.items():
        for link in doc.links:
            check(link, p)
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
          f'{len(LEGACY_2024)} previous addresses and {len(CASE_NOTES)} case models.')


if __name__ == '__main__':
    main()
