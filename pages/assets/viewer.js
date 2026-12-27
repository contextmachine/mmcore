(function geometryViewer() {
  'use strict';
  const root = document.querySelector('[data-model]');
  if (!root) return;

  const $ = selector => document.querySelector(selector);
  const stage = root.querySelector('.stage');
  const canvas = root.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const home = root.classList.contains('model-home');
  const degrees = Math.PI / 180;
  const branch = $('#branch'), slider = $('#vertex'), level = $('#tolerance');
  const fallback = $('.fallback');
  const message = $('[data-message]');
  let data, surfaces, focusPoint, caseIndex = [], selection = -1;
  let azimuth, elevation, zoom, drag, frame, sequence = 0;
  let current = root.dataset.model;

  function basisSamples(knots, order, count) {
    const degree = order - 1;
    const end = knots.length - order;
    const steps = count === 2 ? 2 : Math.max(56, Math.min(832, 8 * count + 2 * (count % 2)));
    const rows = [];
    let span = degree;
    for (let n = 0; n <= steps; n++) {
      const t = n === steps ? knots[end] : knots[degree] + (knots[end] - knots[degree]) * n / steps;
      while (span < end - 1 && t >= knots[span + 1]) span++;
      const weights = [1];
      for (let j = 1; j <= degree; j++) {
        let carry = 0;
        for (let k = 0; k < j; k++) {
          const left = t - knots[span + k + 1 - j];
          const right = knots[span + k + 1] - t;
          const part = left + right ? weights[k] / (left + right) : 0;
          weights[k] = carry + right * part;
          carry = left * part;
        }
        weights.push(carry);
      }
      rows.push({offset: span - degree, weights});
    }
    return rows;
  }

  function sample(s) {
    const cp = s.control_points;
    const us = basisSamples(s.knot_u, s.order_u, cp.length);
    const vs = basisSamples(s.knot_v, s.order_v, cp[0].length);
    return us.map(u => vs.map(v => {
      let x = 0, y = 0, z = 0, w = 0;
      for (let i = 0; i < u.weights.length; i++) {
        const a = i + u.offset;
        for (let j = 0; j < v.weights.length; j++) {
          const b = j + v.offset;
          const c = cp[a][b];
          const k = u.weights[i] * v.weights[j] * s.weights[a][b];
          x += c[0] * k;
          y += c[1] * k;
          z += c[2] * k;
          w += k;
        }
      }
      return [x / w, y / w, z / w];
    }));
  }

  function paint() {
    frame = null;
    if (!data || !ctx) return;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const cw = Math.round(dpr * width), ch = Math.round(dpr * height);
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    ctx.resetTransform();
    ctx.clearRect(0, 0, cw, ch);
    const a = azimuth * degrees, e = elevation * degrees;
    const ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
    const roll = data.case === 'n14' ? -46 * degrees : 0;
    const cr = Math.cos(roll), sr = Math.sin(roll);
    const project = ([x, y, z]) => {
      const px = ca * x + sa * y;
      const py = se * (sa * x - ca * y) - ce * z;
      return [cr * px - sr * py, sr * px + cr * py];
    };
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    function trace(p) {
      const [x, y] = project(p);
      x0 = Math.min(x, x0); x1 = Math.max(x, x1);
      y0 = Math.min(y, y0); y1 = Math.max(y, y1);
      return [x, y];
    }
    const nets = surfaces.map(s => s.map(row => row.map(trace)));
    const line = data.curve?.control_points.map(trace);
    const room = home ? 0.94 : 0.88;
    const scale = room * zoom * Math.min((width-18) / Math.max(x1-x0, 1e-10),
                                       (height-(home ? 12 : 42)) / Math.max(y1-y0, 1e-10));
    const dx = (width - scale * (x0 + x1)) / 2;
    const dy = (height - scale * (y0 + y1)) / 2 + (home ? 0 : 13);
    ctx.setTransform(scale*dpr, 0, 0, scale*dpr, dx*dpr, dy*dpr);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    function stroke(points, color, size) {
      ctx.beginPath();
      for (const [x, y] of points) ctx.lineTo(x, y);
      ctx.strokeStyle = color;
      ctx.lineWidth = size / scale;
      ctx.stroke();
    }
    function marker(position, color, radius) {
      const [x, y] = project(position);
      ctx.beginPath();
      ctx.arc(x, y, radius / scale, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }
    for (const net of nets) {
      const cols = net[0].length - 1, rows = net.length - 1;
      const front = new Uint8Array(rows * cols);
      const back = new Uint8Array(rows * cols);
      const borders = [new Map(), new Map()];
      function side(p, q, r) {
        return (q[0] - p[0]) * (r[1] - p[1]) > (q[1] - p[1]) * (r[0] - p[0]) ? 1 : 0;
      }
      function edge(layer, p, q) {
        const map = borders[layer];
        if (!map.has(p)) map.set(p, []);
        map.get(p).push(q);
      }
      // Cancel shared edges before filling. A single canvas path with every
      // triangle is expensive to rasterize, particularly on the tube pair.
      for (let u = 0, i = 0; u < rows; u++) {
        const p = net[u], q = net[u + 1];
        for (let v = 0; v < cols; v++, i++) {
          front[i] = side(p[v], q[v], q[v+1]);
          back[i] = side(p[v], q[v+1], p[v+1]);
        }
      }
      for (let u = 0, i = 0; u < rows; u++) {
        const p = net[u], q = net[u + 1];
        for (let v = 0; v < cols; v++, i++) {
          const a = p[v], b = q[v], c = q[v+1], d = p[v+1];
          const f = front[i], g = back[i];
          if (!v || f !== back[i-1]) edge(f, a, b);
          if (u+1 === rows || f !== back[i+cols]) edge(f, b, c);
          if (f !== g) { edge(f, c, a); edge(g, a, c); }
          if (v+1 === cols || g !== front[i+1]) edge(g, c, d);
          if (!u || g !== front[i-cols]) edge(g, d, a);
        }
      }
      ctx.fillStyle = home ? 'rgba(116,131,192,.12)' : 'rgba(100,109,177,.105)';
      for (const border of borders) {
        ctx.beginPath();
        for (const [start, outgoing] of border) {
          while (outgoing.length) {
            let at = start;
            ctx.moveTo(start[0], start[1]);
            do {
              at = border.get(at).pop();
              ctx.lineTo(at[0], at[1]);
            } while (at !== start);
            ctx.closePath();
          }
        }
        ctx.fill();
      }
    }
    const wire = home ? '#e5ecee' : '#f2f6f7';
    const iso = home ? '#7f8a94' : '#81868c';
    for (const net of nets) {
      const last = net[0].length - 1;
      stroke(net[(net.length - 1) / 2], iso, .85);
      stroke(net.map(row => row[last / 2]), iso, .85);
      stroke(net[0], wire, 1.05);
      stroke(net.at(-1), wire, 1.05);
      stroke(net.map(row => row[0]), wire, 1.05);
      stroke(net.map(row => row[last]), wire, 1.05);
    }
    if (line) stroke(line, wire, 1.3);
    if (data.branches) {
      data.branches.forEach((b, i) => {
        const active = home || i === selection;
        stroke(b.xyz.map(project), active ? '#36f5a1' : '#26bc86', active ? 1.85 : 1.1);
      });
    }
    if (data.hits) data.hits.forEach(hit => marker(hit.xyz, '#35f5a5', 4.5));
    if (focusPoint) {
      marker(focusPoint, '#0f1716', 6.4);
      marker(focusPoint, '#f3fff9', 5);
      marker(focusPoint, '#08b671', 3.2);
    }
    fallback.hidden = true;
    root.dataset.ready = 'true';
  }

  function redraw() {
    if (!frame) frame = requestAnimationFrame(paint);
  }
  function reset() {
    azimuth = data?.case === 'n14' ? 12 : 23;
    elevation = data?.case === 'n14' ? 47 : 32;
    zoom = 1;
    stage.classList.remove('interacted');
    redraw();
  }
  function zoomBy(factor) {
    zoom = Math.min(4, Math.max(.45, zoom * factor));
    redraw();
  }
  function report() {
    const i = Number(slider.value);
    const b = data.branches?.[selection];
    const hit = data.hits?.[selection];
    focusPoint = hit?.xyz || b.xyz[i];
    const rows = [['Position · x, y, z', focusPoint]];
    if (hit) {
      rows.push(['Line · t', hit.tuv.slice(0, 1)], ['Cylinder · u, v', hit.tuv.slice(1)]);
    } else {
      rows.push(['First surface · s, t', b.stuv[i].slice(0, 2)], ['Second surface · u, v', b.stuv[i].slice(2)]);
      $('#counter').textContent = `${i + 1} of ${b.xyz.length}`;
    }
    const grid = $('.coordinates');
    grid.replaceChildren();
    for (const [label, values] of rows) {
      const group = document.createElement('div'), term = document.createElement('dt'), value = document.createElement('dd');
      term.textContent = label;
      value.textContent = values.map(x => String(Number(x.toPrecision(7)))).join(', ');
      value.title = values.join(', ');
      group.append(term, value);
      grid.append(group);
    }
    redraw();
  }
  function chooseBranch() {
    selection = branch.selectedIndex;
    slider.min = 0;
    slider.max = (data.branches?.[selection].xyz.length || 1) - 1;
    slider.value = 0;
    slider.disabled = Number(slider.max) < 1;
    report();
  }
  function inspect(name) {
    const choices = data.branches || data.hits;
    branch.replaceChildren(...choices.map((b, i) => new Option(
      b.kind ? `${i + 1} · ${b.kind} · ${b.closed ? 'closed' : 'open'}` :
               `${i + 1} · t = ${b.tuv[0].toFixed(6)}`, String(i))));
    branch.disabled = choices.length === 1;
    const summary = data.hits ? `${choices.length} isolated points · tol = ${data.tol}` :
      `${choices.length} ${choices.length === 1 ? 'branch' : 'branches'} · ${choices.filter(b => b.closed).length} closed · atol = ${data.atol}`;
    $('[data-summary]').textContent = summary;
    if (level) {
      const file = `${name}.json`;
      for (const link of document.querySelectorAll('[data-download]')) {
        link.href = 'assets/models/' + file;
        link.download = file;
      }
      const code = $('.replay pre code');
      const walker = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) {
        const node = walker.currentNode;
        if (/n14(-fine)?\.json/.test(node.nodeValue)) node.nodeValue = node.nodeValue.replace(/n14(-fine)?\.json/, file);
      }
    }
    chooseBranch();
  }
  async function load(name, preserve = false) {
    const ticket = ++sequence;
    try {
      const response = await fetch(`assets/models/${name}.json`);
      if (!response.ok) throw Error(response.status);
      const next = await response.json();
      if (ticket !== sequence) return;
      const geometry = next.surfaces.map(sample);
      data = next;
      surfaces = geometry;
      current = name;
      root.dataset.model = name;
      if (home) {
        const item = caseIndex.find(item => item.key === name);
        if (item) {
          $('[data-name]').textContent = item.name;
          $('.model-code').textContent = item.code;
          $('.model-caption').href = `case-${name}.html`;
          canvas.setAttribute('aria-label', item.name + '. Arrow keys to rotate. Home resets the view.');
          fallback.src = `assets/cases/${name}.svg`;
          fallback.alt = item.name;
        }
      } else inspect(name);
      message.className = 'sr';
      message.textContent = 'Model loaded';
      stage.querySelector('.orbit-tip').hidden = false;
      root.querySelector('.model-tools').hidden = false;
      if (!home) $('.inspector').classList.remove('offline');
      if (!preserve) reset();
      redraw();
    } catch (error) {
      if (ticket !== sequence) return;
      if (level) level.value = current;
      if (!data) {
        stage.querySelector('.orbit-tip').hidden = true;
        root.querySelector('.model-tools').hidden = true;
        if (!home) $('.inspector').classList.add('offline');
      }
      message.classList.remove('sr');
      message.classList.add('model-error');
      message.textContent = 'Interactive data unavailable. Reload to try again.';
    }
  }

  if (home) {
    const buttons = [$('[data-prev]'), $('[data-next]')];
    buttons.forEach(b => b.disabled = true);
    fetch('assets/cases.json').then(r => r.json()).then(items => {
      caseIndex = items;
      let position = items.findIndex(item => item.key === current);
      buttons.forEach((button, i) => {
        button.disabled = false;
        button.addEventListener('click', () => {
          position = (position + (i ? 1 : -1) + items.length) % items.length;
          load(items[position].key);
        });
      });
    }).catch(() => buttons.forEach(b => b.hidden = true));
  } else {
    branch.addEventListener('change', chooseBranch);
    slider.addEventListener('input', report);
    level?.addEventListener('change', () => load(level.value, true));
    $('[data-zoom-in]').addEventListener('click', () => zoomBy(1.2));
    $('[data-zoom-out]').addEventListener('click', () => zoomBy(1 / 1.2));
  }
  $('[data-reset]').addEventListener('click', reset);
  canvas.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !data) return;
    canvas.setPointerCapture(e.pointerId);
    drag = {id:e.pointerId,x:e.clientX,y:e.clientY,a:azimuth,e:elevation};
  });
  canvas.addEventListener('lostpointercapture', () => drag = null);
  canvas.addEventListener('pointermove', e => {
    if (drag?.id !== e.pointerId) return;
    stage.classList.add('interacted');
    azimuth = drag.a + (e.clientX - drag.x) * .46;
    elevation = drag.e - (e.clientY - drag.y) * .46;
    redraw();
  });
  canvas.addEventListener('keydown', e => {
    if (!data) return;
    if (e.key === 'ArrowLeft') azimuth -= 7;
    else if (e.key === 'ArrowRight') azimuth += 7;
    else if (e.key === 'ArrowUp') elevation += 7;
    else if (e.key === 'ArrowDown') elevation -= 7;
    else if (e.key === 'Home') reset();
    else if (e.key === '+' || e.key === '=') zoomBy(1.2);
    else if (e.key === '-') zoomBy(1 / 1.2);
    else return;
    e.preventDefault();
    redraw();
  });
  new ResizeObserver(redraw).observe(canvas);
  reset();
  load(current);
})();
