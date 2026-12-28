from functools import lru_cache
import html
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit

from catalog import ART, DATA, DOC_URL, ROOT, REPO, README_LINKS, VERSION, BY_SLUG, CASE_NOTES

README = (ROOT / 'README.md').read_text(encoding='utf-8')
SECTIONS = {part.splitlines()[0].strip(): part.partition('\n')[2].strip()
            for part in re.split(r'^## ', README, flags=re.M)[1:]}


def first_code(heading):
    return re.search(r'```python\n.*?\n```', SECTIONS[heading], re.S).group()


def source_text(page):
    if page.source:
        text = (ROOT / 'docs' / page.source).read_text(encoding='utf-8')
        if page.source == 'nurbs_intersections.md':
            guide, times = text.split('## Performance\n', 1)
            if page.slug == 'benchmarks':
                text = '# Benchmarks\n\n' + times
            else:
                text = guide.rstrip() + '\n\nSee the [benchmarks and reproduction commands](benchmarks.html).\n'
        if page.slug == 'bezier-implicit':
            marker = '## What the report certifies'
            quarter = '## Quarter cylinder\n\n' + SECTIONS['Query a rational Bézier patch']
            text = text.replace(marker, quarter + '\n\n' + marker)
    else:
        text = (ROOT / 'pages' / 'content' / (page.slug + '.md')).read_text(encoding='utf-8')
    parts = {
        'VERSION': VERSION,
        'CHECKOUT': SECTIONS['Work from a checkout'].split('The API is under active development')[0].strip(),
        'SECTION_CODE': first_code('Slice a cylinder'),
        'CLOSEST_CODE': first_code('Find the closest set'),
        'SOLVER_CODE': first_code('Choose an intersection solver'),
        'SOLVER_TABLE': '\n'.join(line for line in SECTIONS['Choose an intersection solver'].splitlines()
                                 if line.startswith('|')),
    }
    text = re.sub('@([A-Z_]+)@', lambda m: parts[m[1]], text)
    return re.sub(r'\A# .+?\n', '', text).strip() + '\n'


def url_for(url, *, check_source=True):
    if url.startswith(('https://github.com/contextmachine/mmcore/blob/tiny/docs/',
                       'https://raw.githubusercontent.com/contextmachine/mmcore/tiny/docs/')):
        url = url.split('/tiny/docs/', 1)[1]
    if url.startswith(('#', 'https://', 'mailto:')):
        return url
    value = urlsplit(url)
    name = unquote(value.path)
    fragment = '#' + value.fragment if value.fragment else ''
    if name in ART + DATA:
        return 'assets/' + name + fragment
    if name in ('llms.txt', 'llms-full.txt', 'api.json', 'cases.json', 'skills/mmcore/SKILL.md') or (
            name.endswith('.md') and (name[:-3] in BY_SLUG or name.startswith(('api/', 'cases/')))):
        return url
    if name == '../README.md':
        return README_LINKS[value.fragment] if value.fragment else 'index.html'
    if name == 'nurbs_intersections.md' and value.fragment in ('performance', 'reproduce-the-runs'):
        return 'benchmarks.html' + ('#reproduce-the-runs' if value.fragment != 'performance' else '')
    if name in DOC_URL:
        return DOC_URL[name] + fragment
    if name.endswith('.html') and (name[:-5] in BY_SLUG or name[5:-5] in CASE_NOTES):
        return url
    source = posixpath.normpath(posixpath.join('docs', name))
    if source.startswith(('../', '/')) or (check_source and not (ROOT / source).exists()):
        raise ValueError(f'Unresolved link {url}')
    kind = 'tree' if name.endswith('/') or (ROOT / source).is_dir() else 'blob'
    return f'{REPO}/{kind}/tiny/{source}{fragment}'


def plain(markup):
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', '', markup)).split())


def headings(markup, level='23'):
    return [(int(m[1]), m[2], plain(m[3])) for m in re.finditer(
        rf'<h([{level}]) id="([^"]+)">(.*?)</h\1>', markup, re.S)]


def codebox(code, language):
    label = {'python': 'Python', 'sh': 'Shell', 'bash': 'Shell', 'json': 'JSON'}.get(language, language)
    return (f'<div class="codebox"><div class="codebar"><span>{html.escape(label)}</span>'
            '<button type="button" class="copy" data-copy aria-label="Copy code">Copy</button></div>'
            + code + '</div>')


def block(m):
    body = m[0]
    language = re.search(r'<pre class="sourceCode ([a-z0-9]+)', body)
    return codebox(body, language[1] if language else 'Code')


@lru_cache(maxsize=32)
def markdown(text):
    p = subprocess.run(['pandoc', '-f', 'gfm+tex_math_dollars', '-t', 'html5', '--mathml',
                        '--wrap=none', '--fail-if-warnings'], input=text, capture_output=True,
                       encoding='utf-8')
    if p.returncode:
        raise RuntimeError(p.stderr)
    out = p.stdout
    out = re.sub(r'<a href="#cb\d+-\d+" aria-hidden="true" tabindex="-1"></a>', '', out)
    out = re.sub(r' (href|src)="([^"]+)"',
                 lambda m: f' {m[1]}="{html.escape(url_for(html.unescape(m[2])), quote=True)}"', out)
    out = re.sub(r'<div class="sourceCode" id="cb\d+">.*?</pre></div>', block, out, flags=re.S)
    out = re.sub(r'<pre class="text"><code>.*?</code></pre>', lambda m: codebox(m[0], 'Text'), out, flags=re.S)
    out = re.sub(r'<pre><code>(.*?)</code></pre>', r'<pre class="tree"><code>\1</code></pre>', out, flags=re.S)
    out = re.sub(r'<colgroup>.*?</colgroup>', '', out, flags=re.S)
    out = re.sub(r'<table(?: [^>]*)?>(.*?)</table>',
                 r'<div class="table-wrap" tabindex="0" role="region" aria-label="Data table"><table>\1</table></div>',
                 out, flags=re.S)
    out = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)" ?/?></p>',
                 r'<figure><a class="drawing" href="\1" title="Open full-size diagram"><img src="\1" alt="\2" /></a></figure>',
                 out)
    out = re.sub(r'<math display="block"([^>]*)>(.*?)</math>',
                 r'<span class="equation"><math display="block"\1>\2</math></span>', out, flags=re.S)
    return out


def attach_anchors(body):
    return re.sub(r'<h([23]) id="([^"]+)">(.*?)</h\1>',
                  r'<h\1 id="\2">\3<a href="#\2" class="permalink" aria-label="Link to this section">#</a></h\1>',
                  body, flags=re.S)


def search_sections(page, body, group):
    text = re.sub(r'<math\b.*?</math>', ' ', body, flags=re.S)
    text = re.sub(r'<button\b.*?</button>', ' ', text, flags=re.S)
    chunks = re.split(r'<h[23] id="([^"]+)">(.*?)</h[23]>', text, flags=re.S)
    entries = [[page.title, page.url, group, page.description, plain(chunks[0])[:1500]]]
    for i in range(1, len(chunks), 3):
        anchor, heading, content = chunks[i:i+3]
        cleaned = plain(content.replace('</p>', ' ').replace('</td>', ' ').replace('</li>', ' '))
        entries.append([plain(heading), page.url + '#' + anchor, page.title, cleaned[:165], cleaned[:2600]])
    return entries
