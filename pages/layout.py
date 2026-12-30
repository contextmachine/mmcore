from html import escape as h

from catalog import (ABBR, BY_SLUG, GROUPS, HOME, MAIN_LINKS, PAGES_LIST, PYPI, REPO,
                     SECTION, SITE, VERSION)
from render import attach_anchors, headings


SHAPES = {
    'arrow': 'M4 12h16m-6-6 6 6-6 6',
    'back': 'M20 12H4m6-6-6 6 6 6',
    'diagonal': 'M5 19 19 5M6 5h13v13',
    'left': 'm15 6-6 6 6 6', 'right': 'm9 6 6 6-6 6',
    'down': 'm6 9 6 6 6-6',
    'search': 'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0Zm-2.2 5.3L21 21',
    'sun': 'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 1v2m0 18v2M1 12h2m18 0h2M4.2 4.2l1.5 1.5m12.6 12.6 1.5 1.5M4.2 19.8l1.5-1.5M18.3 5.7l1.5-1.5',
    'moon': 'M20.5 14.5A9 9 0 0 1 9.5 3.4 9 9 0 1 0 20.5 14.5Z',
    'close': 'M5 5l14 14m0-14L5 19', 'menu': 'M3 6h18M3 12h18M3 18h18',
    'copy': 'M9 9h11v12H9zM15 5V3H4v12h1',
    'reset': 'M3 11a9 9 0 1 1 2.5 7M3 4v7h7',
    'expand': 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
    'drag': 'M12 2v20M2 12h20M9 5l3-3 3 3M5 9l-3 3 3 3m14-6 3 3-3 3M9 19l3 3 3-3',
    'download': 'M12 2v13m-5-5 5 5 5-5M4 16v5h16v-5',
    'plus': 'M5 12h14M12 5v14', 'minus': 'M5 12h14',
    'grid': 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
    'book': 'M12 6C8.5 3 5 3 2 4v15c4-1.5 7-1 10 1 3-2 6-2.5 10-1V4C18 3 15 3 12 6zm0 0v14',
    'code': 'M7 6l-6 6 6 6M17 6l6 6-6 6M14 3l-4 18',
    'check': 'm4 12 5 5L20 6',
}
GH_MARK = ('<svg class="icon" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
           '<path d="M12 .5a12 12 0 0 0-3.8 23.4c.6.1.82-.26.82-.58l-.02-2.2c-3.34.73-4.04-1.42-4.04-1.42-.55-1.4-1.34-1.77-1.34-1.77-1.1-.75.08-.74.08-.74 1.2.09 1.84 1.25 1.84 1.25 1.08 1.84 2.82 1.31 3.51 1 .11-.78.43-1.31.77-1.61-2.66-.31-5.46-1.33-5.46-5.93 0-1.31.47-2.38 1.23-3.22-.12-.31-.53-1.53.12-3.18 0 0 1-.32 3.3 1.23a11.5 11.5 0 0 1 6 0c2.29-1.55 3.3-1.23 3.3-1.23.65 1.65.24 2.87.12 3.18.77.84 1.23 1.91 1.23 3.22 0 4.61-2.8 5.62-5.48 5.92.43.38.81 1.11.81 2.24l-.02 3.23c0 .32.22.69.83.57A12 12 0 0 0 12 .5Z"/></svg>')


def icon(name):
    if name == 'github':
        return GH_MARK
    return (f'<svg class="icon i-{name}" aria-hidden="true" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round">'
            f'<path d="{SHAPES[name]}"/></svg>')


def brand():
    return ('<a class="brand" href="index.html" aria-label="mmcore documentation home">'
            '<img src="assets/wordmark.svg" width="168" height="27" alt="mmcore"></a>')


def nav(page):
    current = page.slug
    tabs = []
    for slug, label in MAIN_LINKS:
        active = current == slug or (current.startswith('case-') and slug == 'bestiary')
        if slug == 'installation' and current not in ('api', 'bestiary', 'benchmarks', 'index', '404'):
            active = not current.startswith('case-')
        attr = ' class="selected"' if active else ''
        tabs.append(f'<a href="{BY_SLUG[slug].url}"{attr}>{h(label)}</a>')
    return f'''<header class="masthead">
    <div class="topbar">
      {brand()}
      <nav class="tabs" aria-label="Primary">{"".join(tabs)}</nav>
      <div class="actions">
        <button class="search-open" aria-label="Search documentation" aria-haspopup="dialog" data-search>{icon('search')}<span>Search docs</span><kbd>/</kbd></button>
        <a class="tool github" href="{REPO}" title="GitHub" aria-label="mmcore on GitHub">{icon('github')}</a>
        <button class="tool theme" aria-label="Change color theme" title="Change color theme">{icon('sun')}{icon('moon')}</button>
        <button class="tool nav-open" aria-label="Navigation menu" aria-controls="mobile-menu" aria-expanded="false">{icon('menu')}</button>
      </div>
    </div>
    </header>'''


def sidebar(page):
    out = [f'<a class="sidebar-title" href="index.html">{icon("book")} Documentation</a>']
    for group, records in GROUPS.items():
        out.append(f'<h2>{h(group)}</h2>')
        for item in records:
            active = ' aria-current="page"' if item.slug == page.slug else ''
            short = f'<small>{ABBR[item.slug]}</small>' if item.slug in ABBR else ''
            out.append(f'<a href="{item.url}"{active}>{h(item.label)}{short}</a>')
    return ''.join(out)


def markdown_tools(page):
    return f'''<div class="markdown-tools">
        <a href="{page.slug}.md">Markdown</a>
        <button type="button" class="tool" data-copy-markdown="{page.slug}.md" aria-label="Copy as Markdown"
                title="Copy as Markdown" hidden>{icon("copy")}</button></div>'''


def footer(page):
    tools = '' if page.slug == '404' else markdown_tools(page)
    return f'''<footer class="footer"><div class="frame"><div>{brand()}<a class="version" href="{PYPI}">v{VERSION}</a></div>
        <nav aria-label="Footer">{tools}<a href="agents.html">For agents</a><a href="llms.txt">llms.txt</a>
        <a href="architecture.html">Development</a><a href="{REPO}">GitHub</a>
        <a href="{PYPI}">PyPI</a><a href="{REPO}/blob/tiny/LICENSE">Apache 2.0</a></nav></div></footer>'''


def shell(page, body, *, viewer=False, error=False):
    title = page.title + (' · mmcore' if page != HOME else '')
    canonical = SITE + ('' if page == HOME else page.url)
    meta = ('<meta name="robots" content="noindex">' if error
            else f'''<link rel="canonical" href="{canonical}">
  <link rel="alternate" type="text/markdown" href="{page.slug}.md">
  <link rel="describedby" type="text/plain" href="llms.txt">''')
    base = f'<base href="{SITE}">' if error else ''
    scripts = '<script src="assets/viewer.js" defer></script>' if viewer else ''
    return f'''<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  {base}
  <title>{h(title)}</title>
  {meta}
  <meta name="description" content="{h(page.description)}">
  <meta property="og:title" content="{h(title)}">
  <meta property="og:description" content="{h(page.description)}">
  <meta property="og:type" content="website">
  <meta property="og:url" content="{canonical}">
  <meta name="theme-color" content="#1b1b1b">
  <link rel="icon" type="image/svg+xml" href="assets/mark.svg">
  <script>try{{if(localStorage.getItem('mmcore-theme')==='light')document.documentElement.dataset.theme='light'}}catch(e){{}}</script>
  <link rel="stylesheet" href="assets/style.css">
  <script src="assets/site.js" defer></script>
  {scripts}
</head>
<body class="page-{page.slug}">
  <a class="skip" href="#content">Skip to content</a>
  {nav(page)}
  <dialog id="mobile-menu" aria-label="Site navigation">
    <div class="drawer-header">{brand()}<button class="tool" data-close aria-label="Close menu">{icon('close')}</button></div>
    <nav class="sidebar" aria-label="All guides">{sidebar(page)}</nav>
  </dialog>
  <dialog id="search" aria-label="Search the documentation">
    <div class="search-field">{icon("search")}<input type="search" autocomplete="off" placeholder="Search mmcore" aria-label="Search terms" aria-controls="results" autofocus><button class="tool" data-close aria-label="Close search">Close</button></div>
    <div class="search-status" role="status"></div><div id="results"></div>
    <div class="search-tips"><span>↑ ↓ Navigate</span><span>↵ Open</span><span>Esc Close</span></div>
  </dialog>
  <main id="content">{body}</main>
  {footer(page)}
  <script src="https://context7.com/widget.js" data-library="/contextmachine/mmcore" async></script>
</body>
</html>
'''


def pagination(prev_page, next_page):
    out = ['<nav class="pagination" aria-label="Adjacent pages">']
    for p, label, name in [(prev_page, 'Previous', 'back'), (next_page, 'Next', 'arrow')]:
        if p:
            out.append(f'<a href="{p.url}">{icon(name)}<span><small>{label}</small>{h(p.label)}</span></a>')
        else:
            out.append('<span></span>')
    return ''.join(out) + '</nav>'


def article(page, body, source=None):
    idx = PAGES_LIST.index(page)
    anchors = headings(body)
    links = ''.join(f'<a class="toc-{level}" href="#{ref}">{h(name)}</a>'
                    for level, ref, name in anchors)
    nav = pagination(PAGES_LIST[idx - 1] if idx else HOME,
                     PAGES_LIST[idx + 1] if idx + 1 < len(PAGES_LIST) else None)
    if source is None:
        source = (f'{REPO}/blob/tiny/docs/{page.source}' if page.source else
                  f'{REPO}/blob/tiny/pages/content/{page.slug}.md')
    source_link = f'<a class="source" href="{source}">{icon("github")} View source {icon("diagonal")}</a>'
    toc = f'<div class="toc-title">On this page</div>{links}' if links else ''
    return shell(page, f'''<div class="handbook">
      <nav class="sidebar" aria-label="Documentation">{sidebar(page)}</nav>
      <article class="prose">
        <header class="article-title"><div class="eyebrow">{SECTION[page.slug]} <span>/</span> v{VERSION}</div>
          <h1>{h(page.title)}</h1></header>
        <details class="toc-small"><summary>On this page {icon('down')}</summary>{links}</details>
        {attach_anchors(body)}
        <div class="end-source">{source_link}</div>
        {nav}
      </article>
      <nav class="toc" aria-label="On this page">{toc}{source_link}{markdown_tools(page)}</nav>
    </div>''')
