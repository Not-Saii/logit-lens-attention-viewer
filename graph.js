'use strict';

// The attribution graph card. Loaded after the main script in index.html and
// built on its helpers: $, el, tokenNode, posNode, posText, quote, pct, tip,
// placeTip and hideTip.
//
// The graph is laid out like the logit lens: one column per token, layers from
// top to bottom, the answer in the bottom right corner. The lines are SVG and
// everything that can be selected is an ordinary button on top of them.

const G = {
  data: null,       // the graph on screen
  prompt: '',       // the prompt it belongs to
  detail: 0.6,      // share of the influence that the nodes on screen hold together
  focus: 0,         // which answer is explained: 0 is the most likely one
  sel: -1,          // index of the selected node
  trail: [],        // the nodes selected before it, for the Back button
  request: null,    // aborts the request in flight
  buttons: [],      // per node, its button in the plot
  spots: [],        // per node, where that button is: { x, y, top, bottom }
};

const PITCH = 24;        // distance between neighbouring dots, and the size of their hit area
const FAINT_EDGES = 150; // strongest edges drawn in the background, whatever is selected
const LIST_ROWS = 8;     // inputs or outputs listed before "Show more"
const calm = matchMedia('(prefers-reduced-motion: reduce)');

// ---- Wording ---------------------------------------------------------------

// What a node is, as strings mixed with { token } and { pos } pieces, so that
// one wording serves both the page (visible whitespace) and screen readers.
function title(n) {
  if (n.kind === 'token') return ['Prompt token ', { pos: n.pos }];
  if (n.kind === 'logit') return ['Answer ', { token: n.token }];
  if (n.kind === 'error') return [`Unexplained part of layer ${n.layer}`];
  if (n.label) return [n.label[0].toUpperCase() + n.label.slice(1)];
  const [lead, list] = n.fires.length ? ['Fires on ', n.fires] : ['Promotes ', n.promotes];
  return [lead, ...list.slice(0, 3).flatMap((token, i) => (i ? [', ', { token }] : [{ token }]))];
}

const isDot = n => n.kind === 'feature' || n.kind === 'error';
const place = n => (isDot(n) ? [`L${n.layer} at `, { pos: n.pos }] : []);

function tokenPill(piece) {
  const pill = el('span', 'tk');
  pill.append('pos' in piece ? posNode(piece.pos, G.data) : tokenNode(piece.token));
  return pill;
}

const dom = pieces => pieces.map(p => (typeof p === 'string' ? p : tokenPill(p)));
const text = pieces => pieces.map(p => (typeof p === 'string' ? p : 'pos' in p ? posText(p.pos, G.data) : quote(p.token))).join('');

const share = w => (Math.abs(w) >= 0.0005 ? pct(Math.abs(w)) : (Math.abs(w) * 100).toFixed(2) + '%');
const signed = w => (w < 0 ? '−' : '+') + share(w);

// ---- Loading ---------------------------------------------------------------

function graphState(message, done, total) {
  $('graphState').hidden = !message;
  $('graphMessage').textContent = message || '';
  $('graphCommand').hidden = true;
  const bar = $('graphProgress');
  bar.hidden = done === undefined;
  if (total) {
    bar.max = total;
    bar.value = done;
  } else {
    bar.removeAttribute('value');
  }
}

function showGraphProblem({ text: message, command }) {
  G.request?.abort();
  graphState(message);
  $('graphCommand').textContent = command || '';
  $('graphCommand').hidden = !command;
  $('graphBody').hidden = true;
}

// Fetch the graph of a prompt. The server answers with one JSON object per
// line: progress while it traces, then the graph. It keeps the last traces, so
// another level of detail or another answer for the same prompt is quick.
async function loadGraph(prompt, isNew) {
  G.request?.abort();
  const request = G.request = new AbortController();
  G.prompt = prompt;
  if (isNew) {
    G.focus = 0;
    graphState('Tracing how the prompt leads to the answer…', 0);
  }
  // The graph on screen stays, dimmed, until the next one is ready. If it
  // belongs to another prompt it cannot be used in the meantime either.
  $('graphBody').classList.add('stale');
  $('graphBody').inert = isNew;
  try {
    const res = await fetch('/api/graph', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, detail: G.detail, focus: G.focus }),
      signal: request.signal,
    });
    if (!res.ok) throw new Error((await res.json()).error || res.statusText);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '', graph = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        if (event.progress && isNew) graphState('Tracing how the prompt leads to the answer…', ...event.progress);
        if (event.graph) graph = event.graph;
      }
    }
    if (request !== G.request) return;
    if (!graph) throw new Error('The connection closed before the graph was ready.');
    graphState('');
    $('graphBody').classList.remove('stale');
    $('graphBody').inert = false;
    showGraph(graph, isNew);
  } catch (err) {
    if (request !== G.request) return;  // a newer request took over
    graphState('Error: ' + err.message);
    if (isNew) $('graphBody').hidden = true;
  }
}

const nodeKey = n => [n.kind, n.layer, n.pos, n.feature, n.rank].join();

function showGraph(data, isNew) {
  // Which of the selected nodes are still there at this level of detail?
  const old = isNew || !G.data || G.data.focus !== data.focus ? [] : [...G.trail, G.sel].map(i => nodeKey(G.data.nodes[i]));
  const index = new Map(data.nodes.map((n, i) => [nodeKey(n), i]));
  const kept = old.map(key => index.get(key));

  data.inputs = data.nodes.map(() => []);    // [source, share] pairs, strongest first
  data.outputs = data.nodes.map(() => []);   // [target, share] pairs, strongest first
  for (const [source, target, w] of data.edges) {
    data.inputs[target].push([source, w]);
    data.outputs[source].push([target, w]);
  }
  for (const list of [...data.inputs, ...data.outputs]) list.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  data.answer = data.nodes.findIndex(n => n.kind === 'logit' && n.rank === data.focus);

  G.data = data;
  const last = kept.at(-1);
  G.sel = last ?? data.answer;
  // Without the nodes that are gone, the same one can follow itself: keep it once.
  G.trail = last === undefined ? [] : kept.filter(i => i !== undefined).filter((i, k, a) => i !== a[k + 1]).slice(0, -1);

  const select = $('graphFocus');
  select.replaceChildren(...data.nodes.filter(n => n.kind === 'logit').sort((a, b) => a.rank - b.rank).map(n => {
    const option = el('option', null, `${quote(n.token)}  ${pct(n.p)}`);
    option.value = n.rank;
    option.selected = n.rank === data.focus;
    return option;
  }));

  $('graphBody').hidden = false;
  buildPlot();
  renderTable();
  renderFoot();
  applySelection();
  if (isNew) $('graphScroll').scrollLeft = $('graphScroll').scrollWidth;  // long prompts: start at the answer
}

// ---- The plot --------------------------------------------------------------

function svg(tag, attrs) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  return node;
}

function buildPlot() {
  const { nodes, layers, answer } = G.data;
  const biggest = Math.max(...nodes.filter(isDot).map(n => n.influence), 1e-9);
  G.buttons = nodes.map((n, i) => {
    if (n.kind === 'logit' && i !== answer) return null;  // the other answers are in the menu
    const button = el('button', isDot(n) ? `mark ${n.kind}` : 'chip');
    button.type = 'button';
    button.dataset.i = i;
    if (isDot(n)) {
      button.style.setProperty('--r', (3.5 + 6 * Math.sqrt(n.influence / biggest)).toFixed(1) + 'px');
    } else {
      button.append(...(n.kind === 'token' ? [posNode(n.pos, G.data)] : [tokenNode(n.token)]),
        el('small', null, n.kind === 'token' ? share(n.influence) : pct(n.p)));
    }
    const amount = n.kind === 'logit' ? `probability ${pct(n.p)}` : `${share(n.influence)} of the influence`;
    button.setAttribute('aria-label', [text(title(n)), text(place(n)), amount].filter(Boolean).join(', '));
    return button;
  });
  const lines = svg('svg', { 'aria-hidden': 'true' });
  lines.append(svg('path', { class: 'rules' }), svg('path', { class: 'faint' }), svg('g'));
  $('graphPlot').replaceChildren(lines, ...G.buttons.filter(Boolean));
  $('graphLayers').replaceChildren(...['Prompt', ...Array.from({ length: layers }, (_, l) => 'L' + l), 'Answer'].map(name => el('span', null, name)));
  placeNodes();
}

function placeNodes() {
  const { nodes, tokens, layers, answer, edges } = G.data;
  const scroll = $('graphScroll'), plot = $('graphPlot'), names = $('graphLayers');
  if (!scroll.clientWidth) { G.spots = []; return; }  // hidden behind the table

  // Dots that share a token and a layer sit side by side, most influential first.
  const cells = new Map();
  nodes.forEach((n, i) => {
    if (!isDot(n)) return;
    const key = `${n.layer}:${n.pos}`;
    if (!cells.has(key)) cells.set(key, { layer: n.layer, pos: n.pos, list: [] });
    cells.get(key).list.push(i);
  });

  // A column is as wide as its token or its busiest cell needs; spare room is shared out.
  const perLine = tokens.map(() => 1);
  for (const { pos, list } of cells.values()) {
    list.sort((a, b) => nodes[b].influence - nodes[a].influence);
    perLine[pos] = Math.max(perLine[pos], Math.min(list.length, Math.max(4, Math.ceil(list.length / 3))));
  }
  const width = perLine.map(k => k * PITCH + 14);
  nodes.forEach((n, i) => {
    if (n.kind === 'token') width[n.pos] = Math.max(width[n.pos], G.buttons[i].offsetWidth + 10);
  });
  width[width.length - 1] = Math.max(width.at(-1), G.buttons[answer].offsetWidth + 10);
  const spare = scroll.clientWidth - names.offsetWidth - width.reduce((a, b) => a + b, 0);
  if (spare > 0) width.forEach((w, p) => { width[p] = w + spare / width.length; });
  const centre = [];
  let x = 0;
  for (const w of width) { centre.push(x + w / 2); x += w; }

  const height = Array(layers).fill(PITCH + 6);
  for (const { layer, pos, list } of cells.values()) {
    height[layer] = Math.max(height[layer], Math.ceil(list.length / perLine[pos]) * PITCH + 6);
  }
  const chipHeight = Math.max(...G.buttons.map(b => (b?.classList.contains('chip') ? b.offsetHeight : 0)));
  const top = [chipHeight + 12];
  for (const h of height) top.push(top.at(-1) + h);
  const answerTop = top[layers] + 12;

  plot.style.width = x + 'px';
  plot.style.height = names.style.height = answerTop + chipHeight + 'px';

  G.spots = nodes.map((n, i) => {
    if (!G.buttons[i] || isDot(n)) return null;
    const y = n.kind === 'token' ? 0 : answerTop;
    const at = n.kind === 'token' ? centre[n.pos] : centre.at(-1);
    return { x: at, y: y + chipHeight / 2, top: y, bottom: y + chipHeight };
  });
  for (const { layer, pos, list } of cells.values()) {
    const k = perLine[pos];
    list.forEach((i, j) => {
      const line = Math.floor(j / k), inLine = Math.min(k, list.length - line * k);
      const y = top[layer] + 3 + PITCH * (line + 0.5);
      G.spots[i] = { x: centre[pos] + (j % k - (inLine - 1) / 2) * PITCH, y, top: y, bottom: y };
    });
  }
  G.buttons.forEach((b, i) => {
    if (!b) return;
    const spot = G.spots[i];
    b.style.left = spot.x + 'px';
    b.style.top = (isDot(nodes[i]) ? spot.y : spot.top) + 'px';
  });

  [...names.children].forEach((name, r) => {
    const y = r === 0 ? chipHeight / 2 : r > layers ? answerTop + chipHeight / 2 : top[r - 1] + 3 + PITCH / 2;
    name.style.top = y + 'px';
  });
  plot.querySelector('.rules').setAttribute('d', top.map(y => `M0 ${y}H${x}`).join(''));

  // A faint picture of the whole: the edges that matter most for the answer.
  const weight = ([, target, w]) => Math.abs(w) * (target === answer ? 1 : nodes[target].influence);
  const main = [...edges].sort((a, b) => weight(b) - weight(a)).slice(0, FAINT_EDGES);
  plot.querySelector('.faint').setAttribute('d', main.map(([s, t]) => curve(G.spots[s], G.spots[t])).join(''));
  drawSelected();
}

function curve(a, b) {
  const middle = (a.bottom + b.top) / 2;
  // An edge that stays in its column bends to the side, so it does not hide behind the dots between.
  const bend = Math.abs(a.x - b.x) < PITCH ? -Math.min(34, 4 + (b.top - a.bottom) * 0.09) : 0;
  return `M${a.x} ${a.bottom}C${a.x + bend} ${middle} ${b.x + bend} ${middle} ${b.x} ${b.top}`;
}

function drawSelected() {
  const { inputs, outputs } = G.data;
  const lines = [
    ...inputs[G.sel].map(([i, w]) => [i, G.sel, w]),
    ...outputs[G.sel].map(([i, w]) => [G.sel, i, w]),
  ].sort((a, b) => Math.abs(a[2]) - Math.abs(b[2]));  // strongest on top
  $('graphPlot').querySelector('g').replaceChildren(...lines.map(([s, t, w]) => svg('path', {
    class: w < 0 ? 'down' : 'up',
    d: curve(G.spots[s], G.spots[t]),
    'stroke-width': (0.8 + 6 * Math.sqrt(Math.abs(w))).toFixed(1),
    'stroke-opacity': Math.min(0.85, 0.12 + 22 * Math.abs(w)).toFixed(2),
  })));
}

// ---- Selecting -------------------------------------------------------------

function select(i, back) {
  if (i === G.sel) return;
  if (!back) G.trail.push(G.sel);
  G.sel = i;
  applySelection();
  showInPlot(i);
}

// In a wide graph, scroll sideways if the node is out of sight.
function showInPlot(i) {
  const scroll = $('graphScroll'), spot = G.spots[i], names = $('graphLayers').offsetWidth;
  if (!spot) return;
  const left = spot.x - scroll.scrollLeft, room = scroll.clientWidth - names;
  if (left < PITCH * 2 || left > room - PITCH * 2) scroll.scrollTo({ left: spot.x - room / 2, behavior: calm.matches ? 'auto' : 'smooth' });
}

function applySelection() {
  const { inputs, outputs } = G.data;
  const effect = new Map([...inputs[G.sel], ...outputs[G.sel]]);
  G.buttons.forEach((b, i) => {
    if (!b) return;
    b.classList.toggle('is-up', effect.get(i) > 0);
    b.classList.toggle('is-down', effect.get(i) < 0);
    b.setAttribute('aria-pressed', String(i === G.sel));
    b.tabIndex = i === G.sel ? 0 : -1;
  });
  for (const row of $('graphTable').querySelectorAll('tr[data-i]')) row.setAttribute('aria-selected', String(+row.dataset.i === G.sel));
  if (G.spots.length) drawSelected();
  renderPanel();
}

// ---- The panel beside the plot ---------------------------------------------

function fact(name, ...value) {
  const dd = el('dd');
  dd.append(...value);
  return [el('dt', null, name), dd];
}

const pills = tokens => tokens.flatMap((token, i) => (i ? [' ', tokenPill({ token })] : [tokenPill({ token })]));

function renderPanel() {
  const { nodes, inputs, outputs, answer } = G.data;
  const n = nodes[G.sel];
  const out = [];
  if (G.trail.length) {
    const back = el('button', 'link back', '← Back');
    back.type = 'button';
    back.addEventListener('click', () => { select(G.trail.pop(), true); $('graphPanel').querySelector('.back')?.focus(); });
    out.push(back);
  }
  const heading = el('h3');
  heading.append(...dom(title(n)));
  out.push(heading);

  const answerPill = tokenPill({ token: nodes[answer].token });
  const facts = [];
  if (n.kind === 'logit') {
    facts.push(...fact('Probability', pct(n.p)));
  } else {
    if (isDot(n)) facts.push(...fact('Where', `Layer ${n.layer}, at `, tokenPill({ pos: n.pos })));
    facts.push(...fact('Influence', `${share(n.influence)} of what decides `, answerPill,
      n.kind === 'feature' ? ' passes through here' : ' starts here'));
  }
  if (n.kind === 'feature') {
    if (n.fires.length) facts.push(...fact('Fires on, alone', ...pills(n.fires)));
    facts.push(...fact('Promotes', ...pills(n.promotes)));
    facts.push(...fact('Activation', String(n.act)));
  }
  const list = el('dl');
  list.append(...facts);
  out.push(list);
  if (n.kind === 'error') {
    out.push(el('p', null, `What layer ${n.layer} did here that its features do not account for. Its effect is counted, but nothing describes it.`));
  }

  if (n.kind === 'feature' || n.kind === 'logit') {
    const seen = inputs[G.sel].reduce((sum, [, w]) => sum + Math.abs(w), 0);
    const rest = 1 - seen;
    out.push(...flow('What feeds it', 'share of the input counted here', inputs[G.sel],
      rest > 0.005 ? `The other ${share(rest)} comes from inputs not shown at this level of detail.` : ''));
  }
  if (n.kind !== 'logit') out.push(...flow('What it feeds', 'share of the input each one gets', outputs[G.sel], ''));
  if (n.kind === 'feature' && n.label) {
    const link = el('a', 'link', 'See examples on Neuronpedia');
    link.href = `https://www.neuronpedia.org/gpt2-small/${n.layer}-tres-dc/${n.feature}`;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    const p = el('p');
    p.style.marginTop = '14px';
    p.append(link);
    out.push(p);
  }
  $('graphPanel').replaceChildren(...out);
}

// A list of inputs or outputs with signed bars. Every percentage is a share of
// all the input the receiving node gets, whether or not that input is shown.
function flow(name, unit, list, note) {
  const rows = el('div', 'flow');
  const biggest = Math.abs(list[0]?.[1] || 1);
  const add = part => rows.append(...part.map(([i, w]) => {
    const n = G.data.nodes[i];
    const row = el('button', 'flow-row');
    row.type = 'button';
    row.dataset.i = i;
    const bar = el('span', 'signed');
    const fill = el('i', w < 0 ? 'down' : null);
    fill.style.setProperty('--f', (Math.abs(w) / biggest).toFixed(3));
    bar.append(fill);
    const what = el('span', 'what');
    what.append(...dom(title(n)));
    if (isDot(n)) {
      const where = el('span', 'where');
      where.append(' ', ...dom(place(n)));
      what.append(where);
    }
    row.append(bar, el('span', 'amount', signed(w)), what);
    return row;
  }));
  add(list.slice(0, LIST_ROWS));
  const heading = el('h4', null, name);
  if (list.length) heading.append(el('small', null, unit));
  const out = [heading, rows];
  if (!list.length) rows.replaceWith(out[1] = el('p', null, 'Nothing strong enough to show at this level of detail.'));
  if (list.length > LIST_ROWS) {
    const more = el('button', 'link', `Show ${list.length - LIST_ROWS} more`);
    more.type = 'button';
    more.addEventListener('click', () => {
      add(list.slice(LIST_ROWS));
      more.remove();
      rows.children[LIST_ROWS].focus();
    });
    out.push(more);
  }
  if (note) out.push(el('p', null, note));
  return out;
}

// ---- Table view and footnote -----------------------------------------------

function renderTable() {
  const { nodes } = G.data;
  const head = el('tr');
  for (const [name, cls] of [['Influence', 'num'], ['What it is'], ['Layer', 'num'], ['Token'], ['Activation', 'num']]) {
    const th = el('th', cls, name);
    th.scope = 'col';
    head.append(th);
  }
  const body = el('tbody');
  const order = nodes.map((_, i) => i).filter(i => nodes[i].kind !== 'logit').sort((a, b) => nodes[b].influence - nodes[a].influence);
  for (const i of order) {
    const n = nodes[i];
    const row = el('tr');
    row.dataset.i = i;
    const what = el('button', 'link');
    what.type = 'button';
    what.dataset.i = i;
    what.append(...dom(n.kind === 'token' ? ['Prompt token'] : title(n)));
    const cells = [el('td', 'num', share(n.influence)), el('td'), el('td', 'num', n.layer ?? ''), el('td'), el('td', 'num', n.act ?? '')];
    cells[1].append(what);
    cells[3].append(tokenPill({ pos: n.pos }));
    row.append(...cells);
    body.append(row);
  }
  const thead = el('thead');
  thead.append(head);
  const table = el('table', 'node-table');
  table.append(thead, body);
  $('graphTable').replaceChildren(table);
}

function renderFoot() {
  const { nodes, replacement, active, answer } = G.data;
  const shown = nodes.filter(n => n.kind === 'feature').length;
  const [how, limits] = [el('p'), el('p')];
  how.append(
    `${pctRound(replacement)} of the influence on `, tokenPill({ token: nodes[answer].token }),
    ` traces back to the prompt and its start marker. The other ${pctRound(1 - replacement)} starts in the unexplained parts, where the features fall short of what a layer really did. `
    + `The graph shows ${shown} of the ${active.toLocaleString('en')} features active on this prompt. Shares of influence overlap, because the same influence passes through several nodes.`);
  limits.append(
    'Read it as a map of what mattered, not as proof. Up and down are direct effects: later layers often compensate, so switching off a feature in the real model can move the answer the other way, above all in the early layers. '
    + 'Attention is taken as given, so the graph shows what was carried between tokens but not why a head looked there. Word position also feeds features, most of all in layer 0, and is not counted. '
    + 'Most feature descriptions were written by a language model and can be wrong: check them against the examples on Neuronpedia.');
  $('graphFoot').replaceChildren(how, limits);
}

// ---- Events ----------------------------------------------------------------

function describeNode(i) {
  const n = G.data.nodes[i];
  const head = el('div');
  head.append(...dom(title(n)));
  const out = [head];
  const where = el('div', 'tip-foot');
  where.append(...dom(place(n)), isDot(n) ? ' · ' : '', n.kind === 'logit' ? `${pct(n.p)} probability` : `${share(n.influence)} of the influence`);
  out.push(where);
  const gives = G.data.outputs[i].find(([t]) => t === G.sel), gets = G.data.inputs[i].find(([s]) => s === G.sel);
  if (gives) out.push(el('div', 'tip-head', `${signed(gives[1])} of the selected node's input`));
  if (gets) out.push(el('div', 'tip-head', `Gets ${signed(gets[1])} of its input from the selected node`));
  return out;
}

{
  const plot = $('graphPlot'), panel = $('graphPanel');
  const nodeAt = e => e.target.closest('[data-i]');
  let hovered = null;

  plot.addEventListener('click', e => { const b = nodeAt(e); if (b) select(+b.dataset.i); });
  plot.addEventListener('pointermove', e => {
    const b = nodeAt(e);
    if (b !== hovered) {
      hovered = b;
      if (b) tip.replaceChildren(...describeNode(+b.dataset.i));
    }
    if (b) placeTip(e.clientX, e.clientY); else hideTip();
  });
  plot.addEventListener('pointerleave', () => { hovered = null; hideTip(); });
  plot.addEventListener('focusin', e => {
    const b = nodeAt(e);
    if (!b || !b.matches(':focus-visible')) return;
    tip.replaceChildren(...describeNode(+b.dataset.i));
    const box = b.getBoundingClientRect();
    placeTip(box.right, box.bottom - 6);
  });
  plot.addEventListener('focusout', hideTip);

  // Arrow keys go to the nearest node in that direction: along the same line of
  // dots, or to the closest line above or below.
  plot.addEventListener('keydown', e => {
    const b = nodeAt(e);
    const step = { ArrowUp: ['y', -1], ArrowDown: ['y', 1], ArrowLeft: ['x', -1], ArrowRight: ['x', 1] }[e.key];
    if (!b || !step) return;
    e.preventDefault();
    const here = G.spots[+b.dataset.i];
    const [axis, sign] = step, other = axis === 'x' ? 'y' : 'x';
    let near = G.spots.map((spot, i) => ({ spot, i })).filter(({ spot }) => spot && (spot[axis] - here[axis]) * sign > 1);
    if (axis === 'x') near = near.filter(({ spot }) => Math.abs(spot.y - here.y) < 1);
    if (!near.length) return;
    const gap = Math.min(...near.map(({ spot }) => Math.abs(spot[axis] - here[axis])));
    near = near.filter(({ spot }) => Math.abs(spot[axis] - here[axis]) < gap + 1);
    near.sort((p, q) => Math.abs(p.spot[other] - here[other]) - Math.abs(q.spot[other] - here[other]));
    G.buttons[near[0].i].focus();
  });

  // Rows in the panel select a node, and point it out in the plot while hovered or focused.
  const peek = (e, on) => { const row = e.target.closest('.flow-row'); if (row) G.buttons[+row.dataset.i]?.classList.toggle('peek', on); };
  panel.addEventListener('click', e => {
    const row = e.target.closest('.flow-row');
    if (!row) return;
    G.buttons[+row.dataset.i]?.classList.remove('peek');
    const byKeyboard = e.detail === 0;
    select(+row.dataset.i);
    if (byKeyboard) panel.querySelector('.back')?.focus();
  });
  for (const [on, off] of [['pointerover', 'pointerout'], ['focusin', 'focusout']]) {
    panel.addEventListener(on, e => peek(e, true));
    panel.addEventListener(off, e => peek(e, false));
  }
  $('graphTable').addEventListener('click', e => { const row = nodeAt(e); if (row) select(+row.dataset.i); });

  $('graphFocus').addEventListener('change', e => { G.focus = +e.target.value; loadGraph(G.prompt, false); });
  let wait = 0;
  $('graphDetail').addEventListener('input', e => {
    G.detail = e.target.value / 100;
    $('graphDetailOut').textContent = e.target.value + '%';
    clearTimeout(wait);
    wait = setTimeout(() => loadGraph(G.prompt, false), 150);
  });
  $('graphAsTable').addEventListener('change', e => {
    $('graphScroll').hidden = e.target.checked;
    $('graphTable').hidden = !e.target.checked;
    if (!e.target.checked) placeNodes();
  });

  let seenWidth = 0;
  new ResizeObserver(([entry]) => {
    const width = Math.round(entry.contentRect.width);
    if (width && width !== seenWidth && G.data) { seenWidth = width; placeNodes(); }
  }).observe($('graphScroll'));
}
