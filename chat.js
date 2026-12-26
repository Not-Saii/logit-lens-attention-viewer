'use strict';

const $ = id => document.getElementById(id);
function el(tag, cls, ...content) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.append(...content);
  return node;
}
const pct = p => (p < 0.0005 ? '<0.1%' : (p * 100).toFixed(1) + '%');
const plain = s => s === '<|im_end|>' ? 'end of reply' : s.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '→');
const pill = s => el('span', 'tk', plain(s) || '∅');

// Post a request and hand every line of the answer, one JSON object each, to `each`.
async function stream(url, body, signal, each) {
  const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal });
  if (!res.ok) throw new Error((await res.json()).error || res.statusText);
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    const lines = (buffer + value).split('\n');
    buffer = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      if (event.error) throw new Error(event.error);
      each(event);
    }
  }
}

// ---- Chat ------------------------------------------------------------------

const C = {
  messages: [],     // what the model gets to see
  writing: null,    // aborts the reply being written
  shown: null,      // the reply in the timeline: { id, tokens, spots, traces, finished }
  at: -1,           // the selected token
  follow: true,     // stay on the newest token while the reply is written
};

function bubble(role) {
  const box = el('div', 'msg ' + role);
  $('log').append(box);
  return box;
}

const toEnd = () => { $('log').scrollTop = $('log').scrollHeight; };

async function send() {
  const content = $('input').value.trim();
  if (!content || C.writing) return;
  C.messages.push({ role: 'user', content });
  bubble('user').textContent = content;
  $('input').value = '';
  const box = bubble('assistant');
  const thoughts = { box: el('div', 'md'), source: '' }, answer = { box: el('div', 'md'), source: '' };
  const thought = el('details', null, el('summary', null, 'Thinking'), thoughts.box);
  thought.open = true;
  thought.hidden = true;
  box.append(thought, answer.box);
  const look = el('button', 'look', 'Show in the timeline');
  look.type = 'button';
  const reply = { id: null, tokens: [], spots: [], traces: new Map(), finished: false, look };
  look.addEventListener('click', () => show(reply));
  toEnd();
  show(reply);

  const abort = C.writing = new AbortController();
  buttons();
  $('log').setAttribute('aria-busy', 'true');
  $('status').textContent = 'Reading…';
  let end = '';
  try {
    await stream('/api/chat', { messages: C.messages, thinking: $('thinking').checked, sample: $('sample').checked }, abort.signal, event => {
      if (event.reply) { reply.id = event.reply; return; }
      if (event.done) {
        end = `${event.tokens} tokens in ${event.seconds} s` + (event.done === 'limit' ? ', cut off at the length limit' : '');
        return;
      }
      const near = $('log').scrollHeight - $('log').scrollTop - $('log').clientHeight < 60;
      const part = event.think ? thoughts : answer;
      // The first line breaks of a part are layout, not text.
      const text = part.source ? event.text : event.text.trimStart();
      reply.spots.push([part, part.source.length, text.length]);
      part.source += text;
      renderMarkdown(part.box, part.source);
      if (thoughts.source) thought.hidden = false;
      reply.tokens.push(event);
      $('status').textContent = `${event.think ? 'Thinking' : 'Answering'}… ${reply.tokens.length} tokens`;
      if (C.shown === reply) addTick(event, reply.tokens.length - 1);
      if (near) toEnd();
    });
  } catch (err) {
    end = abort.signal.aborted ? 'Stopped.' : 'Error: ' + err.message;
  }
  $('status').textContent = end;
  $('log').setAttribute('aria-busy', 'false');
  reply.finished = true;
  if (abort === C.writing) C.writing = null;
  if (C.messages.at(-1)?.content === content) {
    // A reply that never got to its answer would only confuse the next turn.
    if (answer.source.trim()) C.messages.push({ role: 'assistant', content: answer.source.trim() });
    else C.messages.pop();
  }
  if (reply.tokens.length) box.append(look);
  else { box.remove(); $('input').value ||= content; }
  toEnd();
  buttons();
  if (C.shown !== reply) return;
  // Rest on the last word rather than on the token that ends the reply.
  if (C.follow && reply.tokens.length > 1 && reply.tokens.at(-1).special) select(reply.tokens.length - 2);
  askTrace();
}

function buttons() {
  $('go').textContent = C.writing ? 'Stop' : 'Send';
  $('clear').disabled = !!C.writing;
}

$('form').addEventListener('submit', e => {
  e.preventDefault();
  if (C.writing) C.writing.abort(); else send();
});
$('input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
$('clear').addEventListener('click', () => {
  C.messages = [];
  $('log').replaceChildren();
  $('status').textContent = '';
  show(null);
  $('input').focus();
});

// ---- Timeline --------------------------------------------------------------

// The same controls stand above the timeline and above the neurons.
$('spaceSteps').append(document.querySelector('.steps').cloneNode(true));
const steps = (part, each) => document.querySelectorAll('.steps ' + part).forEach(each);

function show(reply) {
  stop();
  C.shown?.look.setAttribute('aria-pressed', 'false');
  reply?.look.setAttribute('aria-pressed', 'true');
  C.shown = reply;
  C.at = -1;
  C.follow = true;
  $('strip').replaceChildren();
  $('timeBody').hidden = $('spaceSteps').hidden = true;
  $('timeEmpty').hidden = false;
  mark(null);
  clearSpace();
  if (!reply?.tokens.length) return;
  $('strip').append(...reply.tokens.map(tick));
  $('timeBody').hidden = $('spaceSteps').hidden = false;
  $('timeEmpty').hidden = true;
  steps('.scrub', node => { node.max = reply.tokens.length - 1; });
  select(reply.tokens.length - 1);
}

function tick(t, i) {
  const node = el('div', 'tick' + (t.think ? ' think' : '') + (t.rank ? ' other' : ''), el('i'), el('b', /^\s*$/.test(t.token) ? 'ws' : null, plain(t.token)));
  node.dataset.i = i;
  node.style.setProperty('--p', t.p);
  return node;
}

function addTick(t, i) {
  $('strip').append(tick(t, i));
  $('timeBody').hidden = $('spaceSteps').hidden = false;
  $('timeEmpty').hidden = true;
  steps('.scrub', node => { node.max = i; });
  if (C.follow) select(i, true);
  else label();
}

function label() {
  const { tokens } = C.shown, t = tokens[C.at];
  steps('.where', node => { node.textContent = `${C.at + 1} of ${tokens.length}`; });
  steps('.scrub', node => node.setAttribute('aria-valuetext', `Token ${C.at + 1} of ${tokens.length}: ${JSON.stringify(t.token)}, ${pct(t.p)}`));
}

// Show a token in the chat. One inside a formula marks the whole formula; one that is only markup, such as **, marks nothing.
function mark(spot) {
  document.querySelectorAll('.now').forEach(node => node.classList.remove('now'));
  CSS.highlights?.delete('now');
  if (!spot) return;
  const [part, from, length] = spot, { ranges, formulas } = locate(part.box, from, from + length);
  formulas.forEach(node => node.classList.add('now'));
  if (window.Highlight && CSS.highlights) CSS.highlights.set('now', new Highlight(...ranges));
}

function select(i, byWriting) {
  const { tokens, spots } = C.shown;
  i = Math.max(0, Math.min(tokens.length - 1, i));
  if (!byWriting) C.follow = i === tokens.length - 1;
  if (i === C.at) return;
  $('strip').children[C.at]?.classList.remove('on');
  C.at = i;
  const t = tokens[i], node = $('strip').children[i], box = $('scroller');
  node.classList.add('on');
  // Not scrollIntoView: that would move the whole page too.
  const x = node.offsetLeft - $('strip').offsetLeft;
  if (x < box.scrollLeft + 40 || x + node.offsetWidth > box.scrollLeft + box.clientWidth - 40) box.scrollLeft = x - box.clientWidth / 2;
  steps('.scrub', node => { node.value = i; });
  label();

  mark(spots[i]);

  const listed = t.top.some(([, , on]) => on) ? t.top : [...t.top.slice(0, 5), [t.token, t.p, true]];
  $('choices').replaceChildren(...listed.flatMap(([piece, p, on]) => {
    const name = el('span', 'name' + (on ? ' on' : ''), pill(piece)), bar = el('span', 'bar' + (on ? ' on' : ''));
    bar.style.setProperty('--p', p);
    return [name, bar, el('span', 'num', pct(p))];
  }));
  $('chance').replaceChildren('It picked ', pill(t.token), t.rank === 0 ? ', its first choice.' : `, its choice number ${t.rank + 1}, by chance.`,
    t.chance < 0.9995 ? ` After dropping unlikely options, it had a ${pct(t.chance)} chance.` : t.rank === 0 ? ' Nothing else was in the running.' : '');

  $('rungs').replaceChildren(...t.lens.map(([guess, p], l) => {
    const rung = el('div', 'rung' + (t.settled !== null && l >= t.settled ? ' on' : ''), el('i'), el('span', null, l % 5 ? '' : String(l)), el('b', null, plain(guess)));
    rung.style.setProperty('--p', p);
    rung.title = `Layer ${l} would have said ${JSON.stringify(guess)}. It gives ${JSON.stringify(t.token)} ${pct(p)}.`;
    return rung;
  }));
  $('settled').replaceChildren('The words are what each layer would have said. The bars show how likely it found ', pill(t.token), '. ',
    t.settled === null ? 'It was not the first choice in the end.' : `It has been the first choice from layer ${t.settled} on.`);
  askTrace();
}

const REST = 2000;       // milliseconds to look at a token's neurons before playing on
let timer = 0, patient = false;     // patient: playing, but waiting for the neurons of each token
function stop() {
  clearInterval(timer);
  timer = 0;
  patient = false;
  steps('.play', node => { node.textContent = 'Play'; });
}
function step(by) { stop(); select(C.at + by); }
steps('.prev', node => node.addEventListener('click', () => step(-1)));
steps('.next', node => node.addEventListener('click', () => step(1)));
steps('.scrub', node => node.addEventListener('input', () => { stop(); select(+node.value); }));
$('strip').addEventListener('click', e => {
  const node = e.target.closest('.tick');
  if (node) { stop(); select(+node.dataset.i); }
});
steps('.play', node => node.addEventListener('click', () => {
  if (timer) { stop(); askTrace(); return; }
  const waits = $('spaceSteps').contains(node);
  timer = setInterval(() => {
    if (patient && (N.settled !== C.at || performance.now() - N.since < REST)) return;
    if (C.at >= C.shown.tokens.length - 1) { stop(); askTrace(); } else select(C.at + 1);
  }, waits ? 100 : 350);
  patient = waits;
  steps('.play', n => { n.textContent = 'Pause'; });
  if (C.at === C.shown.tokens.length - 1) select(0);
  else askTrace();
}));

// ---- Neurons: loading ------------------------------------------------------

const N = { data: null, points: [], sel: 0, hover: -1, busy: false, wait: 0, settled: -1, since: 0 };    // settled: the token whose neurons are shown, or cannot be

function clearSpace(message = '') {
  N.data = null;
  N.settled = C.at;
  N.since = performance.now();
  $('spaceBody').hidden = true;
  $('spaceBar').hidden = true;
  $('spaceState').textContent = message;
}

// Show the neurons of the selected token. A trace takes a moment, so it waits
// until the selection rests, and only one runs at a time.
function askTrace() {
  clearTimeout(N.wait);
  const reply = C.shown;
  if (!reply || C.at < 0) return;
  const cached = reply.traces.get(C.at);
  if (cached) { showTrace(cached); return; }
  N.settled = -1;
  $('stage').classList.add('stale');
  if (!reply.finished) { clearSpace('The neurons can be traced once the reply is finished.'); return; }
  if (!timer || patient) N.wait = setTimeout(loadTrace, patient ? 0 : 300);
}

async function loadTrace() {
  if (N.busy) return;           // when that one is back, it looks at the selection again
  const reply = C.shown, at = C.at;
  if (!reply?.finished) return;
  if (C.writing) { clearSpace('The neurons can be traced once the model has finished writing.'); return; }
  N.busy = true;
  $('spaceState').textContent = 'Tracing the neurons behind this token…';
  $('spaceBar').hidden = false;
  $('spaceBar').removeAttribute('value');
  let error = '';
  try {
    await stream('/api/trace', { reply: reply.id, index: at }, undefined, event => {
      if (event.trace) reply.traces.set(at, event.trace);
      else if (event.progress[1]) { $('spaceBar').max = event.progress[1]; $('spaceBar').value = event.progress[0]; }
    });
  } catch (err) { error = err.message; }
  N.busy = false;
  if (C.shown !== reply || C.at !== at) { askTrace(); return; }
  if (error) clearSpace(error); else showTrace(reply.traces.get(at));
}

function showTrace(data) {
  N.settled = C.at;
  N.since = performance.now();
  $('spaceState').textContent = '';
  $('spaceBar').hidden = true;
  $('spaceBody').hidden = false;
  $('stage').classList.remove('stale');
  if (N.data === data) return;
  N.data = data;
  N.sel = 0;
  N.hover = -1;
  $('tip').hidden = true;
  renderPanel();
  $('foot').textContent = `Influence is an estimate of how far the token's score would move without that neuron. In tests on the real model the direction was right for over 90% of the neurons drawn, `
    + `and for roughly 80 to 90% of the strongest links. Neurons work in crowds: these ${data.neurons.length} hold only ${pct(data.drawn_total)} of the estimated influence of all neurons, `
    + `so this is the tip of the iceberg. A single neuron often does several unrelated jobs, so the tokens listed for it are a hint, not a meaning. The first position is left out.`;
  draw();
}

// ---- Neurons: the graph ----------------------------------------------------

const canvas = $('space'), ctx = canvas.getContext('2d');
let colours = {};
function readColours() {
  const style = getComputedStyle(document.documentElement);
  for (const name of ['surface', 'text', 'text-2', 'axis', 'grid', 'wash', 'up', 'down', 'idle']) colours[name] = style.getPropertyValue('--' + name).trim();
}

// Across: a column for each token, in the order of the text and as wide as its
// neurons need. Up: the layer, exactly. Neurons of one token and layer stand
// side by side, the strongest in the middle.
// Nodes are numbered as in the links: 0 is the answer, then the neurons, then the input tokens.
function layout(w, h) {
  const { neurons, tokens, layers, last } = N.data;
  const left = 46, top = 50, floor = h - 74, y = layer => floor - (floor - top) * layer / (layers - 1);
  const biggest = Math.max(...neurons.map(n => Math.abs(n.total)));
  const pitch = (floor - top) / (layers - 1), gap = 0.35 * pitch;      // dots grow with the room between layers
  const radius = neurons.map(n => pitch * (0.2 + 0.32 * Math.sqrt(Math.abs(n.total) / biggest)));
  const used = [...new Set([...neurons, ...tokens].map(n => n.pos).concat(last))].sort((a, b) => a - b);
  const columns = new Map(used.map(pos => [pos, { pos, need: 9, rows: new Map() }]));
  for (const i of [...neurons.keys()].sort((a, b) => radius[b] - radius[a])) {
    const { rows } = columns.get(neurons[i].pos), layer = neurons[i].layer, row = rows.get(layer) ?? [];
    if (row.length % 2) row.push(i); else row.unshift(i);
    rows.set(layer, row);
  }
  const width = row => row.reduce((sum, i) => sum + 2 * radius[i] + gap, 0);
  for (const c of columns.values()) if (c.rows.size) c.need = Math.max(30, 12 + Math.max(...[...c.rows.values()].map(width)));
  const fit = (w - left - 8) / [...columns.values()].reduce((sum, c) => sum + c.need, 0), tight = Math.min(1.8, fit);      // spare width goes between the dots
  const points = [];
  let x = left;
  for (const c of columns.values()) {
    c.from = x;
    x = c.to = x + c.need * fit;
    c.x = (c.from + c.to) / 2;
    for (const [layer, row] of c.rows) {
      let at = c.x - width(row) * tight / 2;
      for (const i of row) {
        const step = (2 * radius[i] + gap) * tight;
        points[i + 1] = { x: at + step / 2, y: y(layer), r: radius[i], kind: 'neuron', up: neurons[i].total > 0 };
        at += step;
      }
    }
  }
  points[0] = { x: columns.get(last).x, y: top - 22, r: 6, kind: 'answer', up: true };
  tokens.forEach((t, i) => { points[neurons.length + 1 + i] = { x: columns.get(t.pos).x, y: floor + 20, r: 4, kind: 'token', up: t.total > 0 }; });
  N.points = points;
  return { left, top, floor, y, columns: [...columns.values()] };
}

let pending = 0;
function draw() { pending ||= requestAnimationFrame(paint); }

function paint() {
  pending = 0;
  const w = canvas.clientWidth, h = canvas.clientHeight, ratio = devicePixelRatio || 1;
  if (!N.data || !w) return;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const { left, top, floor, y, columns } = layout(w, h), at = N.points, layers = N.data.layers;

  // Every other token shaded, a line for every fifth layer, and what the axes are
  ctx.fillStyle = colours.wash;
  ctx.globalAlpha = 0.5;
  columns.forEach((c, i) => { if ((columns.length - i) % 2) ctx.fillRect(c.from, top - 8, c.to - c.from, floor - top + 38); });
  ctx.globalAlpha = 1;
  ctx.font = '12px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  ctx.strokeStyle = colours.grid;
  ctx.lineWidth = 1;
  for (let l = 0; l < layers; l += 5) {
    ctx.beginPath();
    ctx.moveTo(left, y(l));
    ctx.lineTo(w - 8, y(l));
    ctx.stroke();
    ctx.fillStyle = colours['text-2'];
    ctx.fillText(l, left - 8, y(l));
  }
  ctx.textAlign = 'left';
  ctx.fillText('Layer ↑', 8, top - 22);
  ctx.fillText('Input', 8, floor + 20);
  ctx.textAlign = 'center';
  ctx.fillText('Text, in reading order →', (left + w - 8) / 2, h - 12);

  // Links: the strongest faintly, those of the selected node in full
  const mine = ([s, t]) => s === N.sel || t === N.sel;
  const line = ([s, t, share], alpha, width) => {
    ctx.globalAlpha = alpha;
    ctx.lineWidth = width;
    ctx.strokeStyle = share > 0 ? colours.up : colours.down;
    ctx.beginPath();
    ctx.moveTo(at[s].x, at[s].y);
    ctx.lineTo(at[t].x, at[t].y);
    ctx.stroke();
  };
  for (const edge of N.data.edges.slice(0, 350)) if (!mine(edge)) line(edge, 0.12, 1);
  const own = N.data.edges.filter(mine), most = Math.max(...own.map(e => Math.abs(e[2])), 1e-9);
  for (const edge of own) line(edge, 0.35 + 0.55 * Math.abs(edge[2]) / most, 1 + 3 * Math.abs(edge[2]) / most);

  // Nodes, the big ones first so that they never hide a small one
  const linked = new Set(own.flatMap(([s, t]) => [s, t]));
  for (const i of [...at.keys()].sort((a, b) => at[b].r - at[a].r)) {
    const { x, y, r, kind, up } = at[i], marked = i === N.sel || i === N.hover;
    ctx.globalAlpha = i === N.sel || linked.has(i) ? 1 : 0.6;
    ctx.beginPath();
    if (kind === 'neuron') ctx.arc(x, y, r, 0, 7); else ctx.rect(x - r, y - r, 2 * r, 2 * r);
    ctx.fillStyle = kind === 'answer' ? colours.text : up ? colours.up : colours.down;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.lineWidth = marked ? 2.5 : 1;
    ctx.strokeStyle = marked ? colours.text : colours.surface;
    ctx.stroke();
  }

  // The tokens below, those with neurons first, skipping any that would overlap; and the pick on top
  const taken = [];
  for (const c of [...columns].reverse().sort((a, b) => !!b.rows.size - !!a.rows.size)) {
    const text = plain(N.data.words[c.pos]).slice(0, 14), half = ctx.measureText(text).width / 2 + 3;
    const x = Math.min(c.x, w - half);
    if (taken.some(([a, b]) => x + half > a && x - half < b)) continue;
    taken.push([x - half, x + half]);
    ctx.fillStyle = c.rows.size ? colours.text : colours['text-2'];
    ctx.fillText(text, x, floor + 38);
  }
  ctx.fillStyle = colours.text;
  ctx.font = '600 14px system-ui, sans-serif';
  const pick = plain(N.data.token), half = ctx.measureText(pick).width / 2 + 4;
  ctx.fillText(pick, Math.min(at[0].x, w - half), at[0].y - 17);
}

function nearest(x, y) {
  let best = -1, gap = 8;
  N.points.forEach((p, i) => {
    const d = Math.hypot(p.x - x, p.y - y) - p.r;
    if (d < gap) { gap = d; best = i; }
  });
  return best;
}

canvas.addEventListener('pointermove', e => {
  const i = nearest(e.offsetX, e.offsetY);
  if (i !== N.hover) {
    N.hover = i;
    canvas.style.cursor = i < 0 ? '' : 'pointer';
    $('tip').hidden = i < 0;
    if (i >= 0) $('tip').replaceChildren(...describe(i));
    draw();
  }
  if (i >= 0) {
    $('tip').style.left = Math.min(e.offsetX + 14, canvas.clientWidth - $('tip').offsetWidth - 4) + 'px';
    $('tip').style.top = e.offsetY + 16 + 'px';
  }
});
canvas.addEventListener('pointerleave', () => { N.hover = -1; $('tip').hidden = true; draw(); });
canvas.addEventListener('click', e => {
  const i = nearest(e.offsetX, e.offsetY);
  if (i >= 0) choose(i);
});
new ResizeObserver(draw).observe(canvas);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { readColours(); draw(); });

// ---- Neurons: the panel ----------------------------------------------------

const word = pos => pill(N.data.words[pos]);
function name(i) {
  const { neurons, tokens, token } = N.data;
  if (i === 0) return ['The pick ', pill(token)];
  if (i <= neurons.length) return [`L${neurons[i - 1].layer} neuron ${neurons[i - 1].neuron} at `, word(neurons[i - 1].pos)];
  return ['Input token ', word(tokens[i - 1 - neurons.length].pos)];
}
const amount = v => (v < 0 ? '−' : '+') + (Math.abs(v) < 0.005 ? '0.00' : Math.abs(v).toFixed(2));
const total = i => (i <= N.data.neurons.length ? N.data.neurons[i - 1] : N.data.tokens[i - 1 - N.data.neurons.length]).total;

function describe(i) {
  const out = [el('div', null, ...name(i))];
  if (i > 0) out.push(el('div', null, `Influence ${amount(total(i))}`));
  return out;
}

function choose(i) {
  N.sel = i;
  renderPanel();
  draw();
}

function list(title, rows) {
  if (!rows.length) return [];
  return [el('h4', null, title), el('div', 'links', ...rows.map(([i, text, up]) => {
    const b = el('button', null, el('span', 'num ' + (up ? 'up' : 'down'), text), el('span', null, ...name(i)));
    b.type = 'button';
    b.addEventListener('click', () => { choose(i); $('panel').querySelector('button')?.focus({ preventScroll: true }); });
    return b;
  }))];
}

// Running text reads better with real spaces than with dots.
const flow = s => s.replace(/\s*\n\s*/g, ' ↵ ');

// The places in a varied text where this neuron was strongest, to judge what it reacts to.
function triggers({ act, examples = [] }) {
  if (!examples.length) return [];
  return [el('h4', null, 'What triggers it most'),
    el('p', null, `Here it is at ${Math.round(100 * act / examples[0][0])}% of the strongest one.`),
    el('ul', 'triggers', ...examples.map(([, before, token, after]) => el('li', null, flow(before), el('mark', null, flow(token) || '∅'), flow(after))))];
}

function renderPanel() {
  const { neurons, edges, score, p } = N.data, i = N.sel, out = [];
  const share = w => (w < 0 ? '−' : '+') + (Math.abs(w) * 100).toFixed(2) + '%';
  const byShare = (a, b) => Math.abs(b[2]) - Math.abs(a[2]);
  const inputs = edges.filter(e => e[1] === i).sort(byShare).slice(0, 10).map(([s, , w]) => [s, share(w), w > 0]);
  const outputs = edges.filter(e => e[0] === i).sort(byShare).slice(0, 10).map(([, t, w]) => [t, share(w), w > 0]);
  if (i) {
    const back = el('button', 'plain', '← All neurons');
    back.type = 'button';
    back.addEventListener('click', () => { choose(0); $('panel').querySelector('button')?.focus({ preventScroll: true }); });
    out.push(back);
  }
  const head = el('h3', null, ...name(i));
  head.style.marginTop = i ? '10px' : 0;
  out.push(head);
  if (i === 0) {
    out.push(el('p', null, `Probability ${pct(p)}. Its score is ${score.toFixed(1)} above the average token.`));
    const top = neurons.map((n, k) => [k + 1, amount(n.total), n.total > 0]).sort((a, b) => Math.abs(total(b[0])) - Math.abs(total(a[0]))).slice(0, 20);
    out.push(...list('Strongest neurons, by influence on the score', top));
  } else {
    out.push(el('p', null, `Without it, the score would ${total(i) > 0 ? 'drop' : 'rise'} by about ${Math.abs(total(i)).toFixed(2)}.`));
    if (i <= neurons.length) {
      for (const [lead, words] of [['Pushes these words up: ', neurons[i - 1].promotes], ['Pushes these down: ', neurons[i - 1].demotes ?? []]]) {
        if (words.length) out.push(el('p', null, lead, ...words.flatMap(t => [pill(t), ' '])));
      }
      out.push(...triggers(neurons[i - 1]));
      out.push(...list('Fed by (share of its input)', inputs));
    }
    out.push(...list('Feeds (share of their input)', outputs));
    if (!inputs.length && !outputs.length) out.push(el('p', null, 'None of its links are strong enough to be drawn.'));
  }
  $('panel').replaceChildren(...out);
}

readColours();
buttons();
fetch('/api/info').then(r => r.json()).then(info => {
  $('model').textContent = `${info.model} · ${info.layers} layers × ${info.neurons.toLocaleString('en')} neurons · running on this computer (${info.device === 'cuda' ? 'GPU' : 'CPU'})`;
}).catch(() => { $('model').textContent = 'The server is not answering.'; });
