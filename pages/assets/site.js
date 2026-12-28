(function navigation() {
  'use strict';
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));
  const normalize = value => value.toLowerCase().normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '').replace(/[–—/_.-]+/g, ' ').replace(/\s+/g, ' ').trim();

  const theme = $('.theme');
  const html = document.documentElement;
  const setTheme = mode => {
    html.dataset.theme = mode;
    const label = mode === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
    theme.title = label;
    theme.setAttribute('aria-label', label);
    $('meta[name="theme-color"]').content = getComputedStyle(html).getPropertyValue('--bg').trim();
  };
  setTheme(html.dataset.theme);
  theme.addEventListener('click', () => {
    setTheme(html.dataset.theme === 'dark' ? 'light' : 'dark');
    try { localStorage.setItem('mmcore-theme', html.dataset.theme); } catch { /* Private session. */ }
  });

  const menu = $('#mobile-menu');
  const search = $('#search');
  const toggleMenu = $('.nav-open');
  toggleMenu.addEventListener('click', () => {
    toggleMenu.setAttribute('aria-expanded', 'true');
    menu.showModal();
  });
  menu.addEventListener('close', () => toggleMenu.setAttribute('aria-expanded', 'false'));
  for (const dialog of [search, menu]) {
    $('[data-close]', dialog).addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', event => {
      const rect = dialog.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right ||
          event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
      if (event.target.closest('a')) dialog.close();
    });
  }
  addEventListener('pageshow', () => {
    if (menu.open) menu.close();
    if (search.open) search.close();
  });
  const selected = $('.handbook .sidebar [aria-current]');
  if (selected) {
    const parent = selected.closest('.sidebar');
    const b = selected.getBoundingClientRect();
    if (b.bottom > innerHeight - 45) parent.scrollTop = b.top - parent.clientHeight * 0.6;
  }

  const query = $('input', search);
  const results = $('#results');
  let records = [], cursor = 0, pending;
  function showCursor(i, scroll) {
    const options = $$('.hit', results);
    if (!options.length) return;
    cursor = (i + options.length) % options.length;
    options.forEach((a, n) => a.classList.toggle('active', n === cursor));
    if (scroll) options[cursor].scrollIntoView({block: 'nearest'});
  }
  const shortcuts = new Map([
    ['ssx', 'surface-surface.html'], ['csx', 'curve-surface.html'], ['ccx', 'curve-curve.html'],
    ['surface intersection', 'surface-surface.html'], ['curve intersection', 'curve-curve.html'],
    ['implicit', 'bezier-implicit.html'], ['implicitization', 'bezier-implicit.html'],
    ['nurbs', 'geometry.html'], ['step', 'mesh.html#write-a-step-surface'],
    ['ssxbranch', 'surface-surface.html#read-a-branch'], ['ssxpoint', 'surface-surface.html#identify-the-result'],
    ['ssxoverlapregion', 'surface-surface.html#identify-the-result'],
    ['ssxsingularity', 'surface-surface.html#identify-the-result'],
    ['vectorization', 'geometry.html#evaluate-many-parameters'],
    ['status', 'nurbs-intersections.html#tolerance-and-limits'],
    ['case 14', 'case-n14.html'], ['cone', 'case-n14.html']
  ]);
  function searchNow() {
    const term = normalize(query.value);
    const words = term.split(' ').filter(Boolean);
    const matches = [];
    for (const r of records) {
      if (!term) {
        if (['installation.html', 'first-intersection.html', 'nurbs-intersections.html',
             'api.html', 'bestiary.html', 'benchmarks.html'].includes(r.url)) matches.push({...r, score: 0});
        continue;
      }
      if (r.url === shortcuts.get(term)) {
        matches.push({...r, score: 500});
        continue;
      }
      if (!words.every(w => r.all.includes(w))) continue;
      let score = (r.name === term ? 180 : r.name.startsWith(term) ? 80 : r.name.includes(term) ? 50 : 0);
      if (r.url.split('#').at(-1) === query.value.toLowerCase()) score += 100;
      if (r.head.includes(term)) score += 20;
      for (const w of words) {
        if (r.name.split(' ').includes(w)) score += 32;
        else if (r.name.includes(w)) score += 15;
        if (r.head.includes(w)) score += 6;
      }
      if (!r.url.includes('#')) score += 2;
      matches.push({...r, score});
    }
    matches.sort((a, b) => b.score - a.score);
    results.replaceChildren();
    $('.search-status').textContent = term ?
      (matches.length ? `Showing ${Math.min(15, matches.length)} of ${matches.length} results` : 'No results. Try “knot”, “CSX” or “cylinder”.') :
      'Quick links';
    for (const match of matches.slice(0, 15)) {
      const el = document.createElement('a');
      el.href = match.url;
      el.className = 'hit';
      for (const [type, content] of [['small', match.group], ['b', match.title], ['p', match.detail]]) {
        if (!content) continue;
        const child = document.createElement(type);
        child.textContent = content;
        el.append(child);
      }
      results.append(el);
    }
    results.scrollTop = 0;
    showCursor(0, false);
  }
  async function openSearch(initial = '') {
    if (menu.open) menu.close();
    if (!search.open) search.showModal();
    query.value = initial;
    query.focus();
    if (!records.length) {
      $('.search-status').textContent = 'Loading index…';
      try {
        pending ||= fetch('assets/search.json').then(res => {
          if (!res.ok) throw new Error(res.status);
          return res.json();
        });
        const raw = await pending;
        records = raw.map(([title, url, group, detail, copy]) => ({
          title, url, group, detail, name: normalize(title), head: normalize(title + ' ' + group),
          all: normalize([title, group, detail, copy, url].join(' '))
        }));
      } catch {
        pending = null;
        $('.search-status').textContent = 'Search is unavailable. Use the guide navigation.';
        return;
      }
    }
    searchNow();
  }
  $$('[data-search]').forEach(button => button.addEventListener('click', () => openSearch()));
  query.addEventListener('input', searchNow);
  query.addEventListener('keydown', e => {
    if (e.isComposing) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      search.close();
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      showCursor(cursor + (e.key === 'ArrowDown' ? 1 : -1), true);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      $('.hit.active', results)?.click();
    }
  });
  document.addEventListener('keydown', e => {
    if (search.open) return;
    if ((e.key === '/' && !/input|textarea|select/i.test(e.target.tagName) && !e.ctrlKey && !e.metaKey) ||
        ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) {
      e.preventDefault();
      openSearch();
    }
  });

  async function loadMarkdown(path) {
    const response = await fetch(path);
    if (!response.ok) throw Error(response.status);
    const text = await response.text();
    if (!text.startsWith('# ')) throw Error('Expected Markdown');
    return text;
  }

  for (const button of $$('[data-copy],[data-copy-markdown]')) {
    const path = button.dataset.copyMarkdown;
    if (path && !navigator.clipboard?.writeText) continue;
    button.hidden = false;
    const code = path ? null : $('code', button.closest('.codebox,.import-line,.terminal'));
    const original = button.innerHTML;
    const label = button.getAttribute('aria-label');
    const title = button.title;
    let timer;
    button.addEventListener('click', async () => {
      try {
        if (path && window.ClipboardItem && navigator.clipboard.write) {
          // Begin the clipboard write during the user gesture, before fetching.
          const content = loadMarkdown(path).then(s => new Blob([s], {type:'text/plain'}));
          await navigator.clipboard.write([new ClipboardItem({'text/plain': content})]);
        } else {
          await navigator.clipboard.writeText(path ? await loadMarkdown(path) : code.textContent.trimEnd());
        }
        button.innerHTML = button.classList.contains('tool') ?
          '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m4 12 5 5L20 6"/></svg>' :
          'Copied';
        button.classList.add('copied');
        button.setAttribute('aria-label', 'Copied');
        button.title = 'Copied';
        clearTimeout(timer);
        timer = setTimeout(() => {
          button.innerHTML = original;
          button.classList.remove('copied');
          button.setAttribute('aria-label', label);
          button.title = title;
        }, 1550);
      } catch {
        if (path) {
          button.title = 'Open the Markdown link to copy manually';
          button.setAttribute('aria-label', button.title);
          button.closest('.markdown-tools').querySelector('a').focus();
          return;
        }
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.title = 'Text selected. Copy it with your keyboard.';
      }
    });
  }

  const links = $$('.toc a[href^="#"]');
  const sections = links.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  let ticking = false;
  function syncToc() {
    ticking = false;
    let active = 0;
    sections.forEach((s, i) => { if (s && !s.closest('[hidden]') && s.getBoundingClientRect().top < 135) active = i; });
    links.forEach((link, index) => {
      if (index === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  if (links.length) {
    syncToc();
    addEventListener('scroll', () => {
      if (!ticking) requestAnimationFrame(syncToc);
      ticking = true;
    }, {passive: true});
  }
  $$('.toc-small a').forEach(link => link.addEventListener('click', () => link.closest('details').open = false));

  const filters = $$('.filters [data-tag]');
  const gallery = $$('.page-bestiary .specimen');
  function filterGallery(tag) {
    let count = 0;
    for (const link of gallery) {
      link.hidden = tag !== 'all' && !link.dataset.tags.split(' ').includes(tag);
      if (!link.hidden) count++;
    }
    filters.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.tag === tag)));
    $('.case-count').textContent = `${count} ${count === 1 ? 'case' : 'cases'}`;
  }
  for (const button of filters) button.addEventListener('click', () => filterGallery(button.dataset.tag));

  const apiFilter = $('[data-api-filter]');
  if (apiFilter) {
    const filter = () => {
      const words = normalize(apiFilter.value).split(' ');
      let count = 0;
      $$('.function').forEach(item => {
        const text = normalize(item.textContent);
        item.hidden = !words.every(w => text.includes(w));
        if (!item.hidden) count++;
      });
      $$('.api-group').forEach(group => group.hidden = !$('.function:not([hidden])', group));
      $('.filter-count').textContent = apiFilter.value ?
        (count ? `${count} matching ${count === 1 ? 'function' : 'functions'}` : 'No matching functions.') : '';
      syncToc();
    };
    apiFilter.addEventListener('input', filter);
    addEventListener('hashchange', () => {
      if (apiFilter.value) {
        apiFilter.value = '';
        filter();
        document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
      }
    });
  }
  const bench = $('.benchmark-table');
  if (bench) {
    const rows = $$('tbody tr', bench);
    const field = $('[data-bench-filter]');
    field.addEventListener('input', () => {
      let count = 0;
      for (const row of rows) {
        row.hidden = !normalize(row.cells[0].textContent).includes(normalize(field.value));
        if (!row.hidden) count++;
      }
      $('.filter-count').textContent = field.value ? `${count} of ${rows.length} cases` : '';
    });
    $$('button[data-sort]', bench).forEach(button => button.addEventListener('click', () => {
      const index = Number(button.dataset.sort);
      const head = button.closest('th');
      const direction = head.getAttribute('aria-sort') === 'ascending' ? -1 : 1;
      $$('thead th', bench).forEach(th => {
        th.removeAttribute('aria-sort');
        $('span', th).textContent = ' ↕';
      });
      head.setAttribute('aria-sort', direction === 1 ? 'ascending' : 'descending');
      $('span', head).textContent = direction === 1 ? ' ↑' : ' ↓';
      rows.sort((a, b) => direction * (index === 0 ?
        a.cells[0].textContent.localeCompare(b.cells[0].textContent, 'en', {numeric: true}) :
        Number(a.cells[index].dataset.value) - Number(b.cells[index].dataset.value)));
      $('tbody', bench).append(...rows);
      bench.scrollTop = 0;
    }));
  }
})();
