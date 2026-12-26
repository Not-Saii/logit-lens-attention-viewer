'use strict';

// Draws the Markdown and LaTeX a model writes, and remembers which part of the
// source every piece of text came from, so that a token can be found again.
//
//   renderMarkdown(box, source)   call it again as the source grows
//   locate(box, from, to)         -> { ranges, formulas } showing source[from, to)
//
// Only text nodes and known elements are made: HTML in a reply stays text, and
// images become links, so a reply cannot run or load anything. Maths becomes
// MathML, which browsers draw themselves. A formula with an unknown command
// stays source text.

// ---- LaTeX -> MathML -------------------------------------------------------

const pairs = s => new Map(s.trim().split(/\s+/).map((x, i, all) => [x, all[i + 1]]).filter((_, i) => i % 2 === 0));
const LETTERS = pairs(`alpha α beta β gamma γ delta δ epsilon ϵ varepsilon ε zeta ζ eta η theta θ vartheta ϑ iota ι kappa κ
  lambda λ mu μ nu ν xi ξ omicron ο pi π varpi ϖ rho ρ varrho ϱ sigma σ varsigma ς tau τ upsilon υ phi ϕ varphi φ chi χ psi ψ omega ω
  Gamma Γ Delta Δ Theta Θ Lambda Λ Xi Ξ Pi Π Sigma Σ Upsilon Υ Phi Φ Psi Ψ Omega Ω
  infty ∞ partial ∂ nabla ∇ ell ℓ hbar ℏ Re ℜ Im ℑ aleph ℵ emptyset ∅ varnothing ∅ angle ∠ triangle △ degree ° top ⊤ bot ⊥
  ldots … dots … dotsc … cdots ⋯ dotsb ⋯ vdots ⋮ ddots ⋱ checkmark ✓ square □ Box □ blacksquare ■ prime ′ imath ı jmath ȷ`);
const SIGNS = pairs(`times × cdot ⋅ div ÷ pm ± mp ∓ ast ∗ star ⋆ circ ∘ bullet ∙ oplus ⊕ ominus ⊖ otimes ⊗ odot ⊙ wedge ∧ land ∧ vee ∨ lor ∨
  neg ¬ lnot ¬ cap ∩ cup ∪ setminus ∖ le ≤ leq ≤ leqslant ⩽ ge ≥ geq ≥ geqslant ⩾ lt < gt > ne ≠ neq ≠ ll ≪ gg ≫ equiv ≡ approx ≈ cong ≅
  sim ∼ simeq ≃ propto ∝ in ∈ notin ∉ ni ∋ subset ⊂ subseteq ⊆ supset ⊃ supseteq ⊇ subsetneq ⊊ mid ∣ nmid ∤ parallel ∥ perp ⊥
  forall ∀ exists ∃ nexists ∄ therefore ∴ because ∵ to → rightarrow → longrightarrow ⟶ leftarrow ← gets ← longleftarrow ⟵
  leftrightarrow ↔ Rightarrow ⇒ Longrightarrow ⟹ implies ⟹ impliedby ⟸ Leftarrow ⇐ Leftrightarrow ⇔ iff ⟺ Longleftrightarrow ⟺
  mapsto ↦ uparrow ↑ downarrow ↓ hookrightarrow ↪ rightharpoonup ⇀ rightleftharpoons ⇌ models ⊨ vdash ⊢ triangleq ≜ coloneqq ≔
  sum ∑ prod ∏ coprod ∐ int ∫ iint ∬ iiint ∭ oint ∮ bigcup ⋃ bigcap ⋂ bigoplus ⨁ bigotimes ⨂ bigvee ⋁ bigwedge ⋀
  colon : lbrace { rbrace } lbrack [ rbrack ] langle ⟨ rangle ⟩ lfloor ⌊ rfloor ⌋ lceil ⌈ rceil ⌉ vert | lvert | rvert | Vert ‖ lVert ‖ rVert ‖
  { { } } | ‖ % % $ $ # # & & _ _ backslash \\`);
const ACCENTS = pairs('hat ^ widehat ^ bar ¯ overline ¯ tilde ~ widetilde ~ vec → overrightarrow → dot ˙ ddot ¨ check ˇ breve ˘ overbrace ⏞');
const SPACES = pairs(', 0.17em : 0.22em > 0.22em ; 0.28em ! -0.17em quad 1em qquad 2em');
SPACES.set(' ', '0.25em');
const FENCES = { matrix: ['', ''], smallmatrix: ['', ''], pmatrix: ['(', ')'], bmatrix: ['[', ']'], Bmatrix: ['{', '}'], vmatrix: ['|', '|'], Vmatrix: ['‖', '‖'], cases: ['{', ''], array: ['', ''] };
const ALIGNED = new Set(['aligned', 'align', 'alignat', 'split', 'eqnarray', 'gathered', 'gather', 'equation']);
const NAMED = new Set('sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh coth log ln lg exp deg dim ker hom arg'.split(' '));
const LIMITS = new Set('lim max min sup inf gcd lcm det Pr limsup liminf argmax argmin'.split(' '));
const IGNORED = new Set('displaystyle textstyle scriptstyle limits nolimits nonumber notag hline'.split(' '));
const BIG = new Set([...'∑∏∐⋃⋂⨁⨂⋁⋀']);
const ODD = { bb: pairs('C ℂ H ℍ N ℕ P ℙ Q ℚ R ℝ Z ℤ'), cal: pairs('B ℬ E ℰ F ℱ H ℋ I ℐ L ℒ M ℳ R ℛ e ℯ g ℊ o ℴ') };
const STYLES = { bb: [0x1d538, 0x1d552, 0x1d7d8], cal: [0x1d49c, 0x1d4b6], bold: [0x1d400, 0x1d41a, 0x1d7ce] };
const STYLED = { mathbb: 'bb', mathcal: 'cal', mathscr: 'cal', mathbf: 'bold', boldsymbol: 'bold', bm: 'bold' };

// MathML has no styled letters of its own; Unicode does.
function restyle(node, style) {
  if (!node.children.length) {
    node.textContent = [...node.textContent].map(c => {
      const kind = /[A-Z]/.test(c) ? 0 : /[a-z]/.test(c) ? 1 : /[0-9]/.test(c) ? 2 : -1, base = STYLES[style][kind];
      return ODD[style]?.get(c) ?? (base ? String.fromCodePoint(base + c.charCodeAt(0) - [65, 97, 48][kind]) : c);
    }).join('');
  }
  for (const child of node.children) restyle(child, style);
  return node;
}

function mml(tag, attrs, ...content) {
  const node = document.createElementNS('http://www.w3.org/1998/Math/MathML', tag);
  for (const name in attrs) node.setAttribute(name, attrs[name]);
  node.append(...content);
  return node;
}

/** A <math> element. Throws on anything it does not know. */
function tex(source, display) {
  const T = source.match(/\\[a-zA-Z]+|\\[\s\S]|\s+|[\s\S]/gu) ?? [];
  let at = 0;
  const blank = () => { while (/^\s/.test(T[at] ?? '')) at++; };
  const peek = () => { blank(); return T[at]; };
  const next = () => { blank(); if (at >= T.length) throw new Error('ends too early'); return T[at++]; };
  const expect = t => { if (next() !== t) throw new Error('expected ' + t); };
  const mo = (s, attrs) => mml('mo', attrs, s);
  const rowOf = nodes => nodes.length === 1 ? nodes[0] : mml('mrow', null, ...nodes);

  // The text between braces, as written.
  function raw() {
    expect('{');
    let depth = 1, out = '';
    for (;;) {
      if (at >= T.length) throw new Error('unclosed brace');
      const t = T[at++];
      if (t === '{') depth++;
      if (t === '}' && !--depth) return out;
      out += /^\\[^a-zA-Z]$/.test(t) ? t[1] : t;
    }
  }
  function until(...stops) {
    const out = [];
    while (peek() !== undefined && !stops.includes(T[at])) out.push(item());
    return out;
  }
  function group() {
    if (peek() !== '{') return atom(true);
    at++;
    const inner = until('}');
    expect('}');
    return rowOf(inner);
  }
  function fence() {
    const t = next();
    if (t === '.') return null;
    const s = t[0] === '\\' ? SIGNS.get(t.slice(1)) : t === '<' ? '⟨' : t === '>' ? '⟩' : t;
    if (!s) throw new Error('unknown bracket ' + t);
    return s;
  }
  function table(kind, end) {
    const rows = [[]];
    for (;;) {
      rows.at(-1).push(mml('mtd', null, ...until('&', '\\\\', '\\end')));
      const t = peek();
      if (t === '&') { at++; continue; }
      if (t === '\\\\') {
        at++;
        if (T[at] === '[') while (next() !== ']');      // extra space between rows
        rows.push([]);
        continue;
      }
      if (end) { expect('\\end'); if (raw() !== end) throw new Error('wrong end'); }
      break;
    }
    if (rows.length > 1 && rows.at(-1).length === 1 && !rows.at(-1)[0].childNodes.length) rows.pop();
    if (!end && rows.length === 1 && rows[0].length === 1) return mml('mrow', null, ...rows[0][0].childNodes);
    return mml('mtable', { class: kind, ...(kind === 'aligned' && { displaystyle: 'true' }) }, ...rows.map(r => mml('mtr', null, ...r)));
  }

  function atom(single) {
    const t = next();
    if (t === '{') { at--; return group(); }
    if (/\d/.test(t)) {
      let s = t;
      while (!single) {
        const ahead = T.slice(at, at + 5).join('');
        const more = /^\d/.test(ahead) ? 1 : /^\.\d/.test(ahead) ? 2 : /^,\d{3}(?!\d)/.test(ahead) ? 4 : 0;
        if (!more) break;
        for (let i = 0; i < more; i++) s += T[at++];
      }
      return mml('mn', null, s);
    }
    if (/\p{L}/u.test(t) && t[0] !== '\\') return mml('mi', null, t);
    if (t === '~') return mml('mspace', { width: '0.25em' });
    if (t === '-') return mo('−');
    if (t === '*') return mo('∗');
    if (t === '^' || t === '_') { at--; return mml('mrow'); }       // a script on nothing
    if ('}&'.includes(t)) throw new Error('unexpected ' + t);
    if (t[0] !== '\\') return mo(t, '()[]|/'.includes(t) ? { stretchy: 'false' } : null);

    const name = t.slice(1);
    if (LETTERS.has(name)) return mml('mi', /^[A-Z]/.test(name) ? { mathvariant: 'normal' } : null, LETTERS.get(name));
    if (SIGNS.has(name)) {
      const s = SIGNS.get(name), node = mo(s, /[{}[\]⟨⟩⌊⌋⌈⌉|‖]/.test(s) ? { stretchy: 'false' } : null);
      node.limits = BIG.has(s);
      return node;
    }
    if (SPACES.has(name)) return mml('mspace', { width: SPACES.get(name) });
    if (NAMED.has(name)) return mml('mrow', null, mml('mi', null, name), mml('mspace', { width: '0.12em' }));
    if (LIMITS.has(name)) {
      const node = mo(name, { movablelimits: 'true', rspace: '0.17em', lspace: '0.17em' });
      node.limits = true;
      return node;
    }
    if (IGNORED.has(name)) return mml('mrow');
    if (STYLED[name]) return restyle(group(), STYLED[name]);
    switch (name) {
      case 'frac': case 'dfrac': case 'tfrac': case 'cfrac': return mml('mfrac', name === 'dfrac' || name === 'cfrac' ? { displaystyle: 'true' } : null, group(), group());
      case 'binom': return mml('mrow', null, mo('('), mml('mfrac', { linethickness: '0' }, group(), group()), mo(')'));
      case 'sqrt': {
        if (peek() !== '[') return mml('msqrt', null, group());
        at++;
        const index = until(']');
        expect(']');
        return mml('mroot', null, group(), rowOf(index));
      }
      case 'text': case 'textrm': case 'textit': case 'textbf': case 'mbox': case 'textsf': case 'texttt':
        return mml('mtext', name === 'textbf' ? { class: 'strong' } : null, raw().replace(/\$/g, '').replace(/\s/g, '\u00a0'));
      case 'mathrm': case 'operatorname': case 'mathit': case 'mathsf': case 'mathtt': {
        if (T[at] === '*') at++;
        if (peek() !== '{') return group();
        const from = at, s = raw();
        if (/^[\w\s.-]*$/.test(s)) return mml('mi', { mathvariant: 'normal' }, s.replace(/\s+/g, '\u00a0'));
        at = from;
        return group();
      }
      case 'boxed': case 'fbox': return mml('mrow', { class: 'boxed' }, group());
      case 'cancel': return mml('mrow', { class: 'cancel' }, group());
      case 'underline': return mml('munder', null, group(), mo('_', { stretchy: 'true' }));
      case 'underbrace': case 'overbrace': {
        const over = name === 'overbrace', node = mml(over ? 'mover' : 'munder', null, group(), mo(over ? '⏞' : '⏟', { stretchy: 'true' }));
        node.limits = true;
        return node;
      }
      case 'overset': case 'stackrel': { const top = group(); return mml('mover', null, group(), top); }
      case 'underset': { const below = group(); return mml('munder', null, group(), below); }
      case 'xrightarrow': return mml('mover', null, mo('→', { stretchy: 'true' }), mml('mpadded', { width: '+1em', lspace: '0.5em' }, group()));
      case 'not': { const node = group(); node.append('\u0338'); return node; }
      case 'bmod': return mo('mod', { lspace: '0.28em', rspace: '0.28em' });
      case 'pmod': return mml('mrow', null, mml('mspace', { width: '0.6em' }), mo('('), mml('mtext', null, 'mod\u00a0'), group(), mo(')'));
      case 'tag': return mml('mtext', null, '\u00a0\u00a0(' + raw() + ')');
      case 'left': {
        const open = fence(), inner = until('\\right');
        expect('\\right');
        const close = fence(), big = s => s ? [mo(s, { stretchy: 'true', fence: 'true' })] : [];
        return mml('mrow', null, ...big(open), ...inner, ...big(close));
      }
      case 'middle': return mo(fence() ?? '', { stretchy: 'true' });
      case 'begin': {
        const env = raw(), kind = env.replace(/\*$/, '');
        if (ALIGNED.has(kind)) {
          if (kind === 'alignat') raw();
          return table(/^(gather|equation)/.test(kind) ? 'centred' : 'aligned', env);
        }
        if (!FENCES[kind]) throw new Error('unknown environment ' + env);
        if (kind === 'array') raw();
        const [open, close] = FENCES[kind], big = s => s ? [mo(s, { stretchy: 'true', fence: 'true' })] : [];
        return mml('mrow', null, ...big(open), table(kind === 'cases' ? 'cases' : 'centred', env), ...big(close));
      }
    }
    if (/^(big|Big|bigg|Bigg)[lrm]?$/.test(name)) return mo(fence() ?? '', { stretchy: 'true', minsize: { b: '1.2em', B: '1.8em' }[name[0]] });
    if (ACCENTS.has(name)) return mml('mover', { accent: 'true' }, group(), mo(ACCENTS.get(name), { stretchy: String(/^(over|wide)/.test(name)) }));
    throw new Error('unknown command ' + t);
  }

  function item() {
    const base = atom();
    let low = null, high = null;
    for (;;) {
      const t = peek();
      if (t === '_' && !low) { at++; low = group(); }
      else if (t === '^' && !high) { at++; high = group(); }
      else if (t === "'" && !high) {
        let marks = '';
        while (peek() === "'") { at++; marks += '′'; }
        high = mo(marks);
        if (peek() === '^') { at++; high = mml('mrow', null, high, group()); }
      } else if (t === '\\limits' || t === '\\nolimits') { at++; base.limits = t === '\\limits'; }
      else break;
    }
    const [sub, sup, both] = base.limits ? ['munder', 'mover', 'munderover'] : ['msub', 'msup', 'msubsup'];
    return low && high ? mml(both, null, base, low, high) : low ? mml(sub, null, base, low) : high ? mml(sup, null, base, high) : base;
  }

  const body = table('aligned', null);
  if (peek() !== undefined) throw new Error('unexpected ' + T[at]);
  return mml('math', { display: display ? 'block' : 'inline' }, body);
}

// ---- Markdown --------------------------------------------------------------

// Text travels as { s, at }: the characters, and where in the source each one is.
let spots = [];     // of the block being built: { node, at } for text, { node, from, to } for formulas

const cut = (t, a, b) => ({ s: t.s.slice(a, b), at: t.at.slice(a, b) });
function make(tag, ...content) {
  const node = document.createElement(tag);
  node.append(...content);
  return node;
}
function words(t) {
  const node = document.createTextNode(t.s);
  if (t.s) spots.push({ node, at: t.at });
  return node;
}

/** The code span or formula starting at i: { kind, a, b, end } with its content at [a, b). */
function solid(s, i) {
  if (s[i] === '`') {
    const ticks = /^`+/.exec(s.slice(i))[0].length, close = new RegExp('(?<!`)`{' + ticks + '}(?!`)', 'g');
    close.lastIndex = i + ticks;
    const m = close.exec(s);
    return m && { kind: 'code', a: i + ticks, b: m.index, end: m.index + ticks };
  }
  for (const [open, close, kind] of [['\\(', '\\)', 'inline'], ['\\[', '\\]', 'display'], ['$$', '$$', 'display']]) {
    if (!s.startsWith(open, i)) continue;
    const b = s.indexOf(close, i + 2);
    return b > i + 2 ? { kind, a: i + 2, b, end: b + 2 } : null;
  }
  // Not a price: no digit after the dollars, and spaces just inside them only
  // on both sides (Qwen writes $ x $) around a single word or something with an operator.
  const ahead = s[i] === '$' ? s.slice(i, i + 1000) : '';
  const m = /^\$(?![\s$])((?:\\.|[^$\\\n])*?[^\s\\$]|\\.)\$(?!\d)/.exec(ahead)
    ?? /^\$ +(?:[^\s$]+|(?=[^$\n]*[\\^_=+<>])(?:\\.|[^$\\\n])+?) +\$(?!\d)/.exec(ahead);
  return m ? { kind: 'inline', a: i + 1, b: i + m[0].length - 1, end: i + m[0].length } : null;
}

function closing(s, from, mark) {
  for (let i = from; i < s.length;) {
    const span = solid(s, i);
    if (span) { i = span.end; continue; }
    if (s[i] === '\\') { i += 2; continue; }
    if (s.startsWith(mark, i)) {
      let run = 0;
      while (s[i + run] === mark[0]) run++;
      const fits = mark.length === 1 ? run !== 2 : true;
      if (fits && i > from && !/\s/.test(s[i - 1]) && !(mark[0] === '_' && /\w/.test(s[i + run] ?? ''))) return i + run - mark.length;
      i += run;
      continue;
    }
    i++;
  }
  return -1;
}

function inline(t) {
  const { s, at } = t, out = [];
  let from = 0, i = 0;
  const flush = to => { if (to > from) out.push(words(cut(t, from, to))); };
  const put = (node, end) => { out.push(node); from = i = end; };
  while (i < s.length) {
    const c = s[i];
    if (!'\\`$*_~[!<'.includes(c)) { i++; continue; }
    const span = solid(s, i);
    if (span) {
      flush(i);
      const inner = cut(t, span.a, span.b);
      let node;
      if (span.kind === 'code') node = make('code', words(inner));
      else {
        try {
          node = tex(inner.s, span.kind === 'display');
          if (span.kind === 'display') { node = make('span', node); node.className = 'eq'; }
          spots.push({ node, from: at[i], to: at[span.end - 1] + 1 });
        } catch {
          node = make('code', words(cut(t, i, span.end)));
        }
      }
      put(node, span.end);
      continue;
    }
    if (c === '\\' && /[!-/:-@[-`{-~]/.test(s[i + 1] ?? '')) {
      flush(i);
      from = i + 1;
      i += 2;
      continue;
    }
    if ('*_~'.includes(c)) {
      const run = new RegExp('^\\' + c + '+').exec(s.slice(i))[0].length;
      const size = c === '~' ? (run === 2 ? 2 : 0) : Math.min(run, 2), inside = i + size;
      if (size && run <= 3 && /\S/.test(s[i + run] ?? ' ') && !(c === '_' && /\w/.test(s[i - 1] ?? ''))) {
        const end = closing(s, inside, c.repeat(size));
        if (end > 0) {
          flush(i);
          put(make(c === '~' ? 's' : size === 2 ? 'strong' : 'em', ...inline(cut(t, inside, end))), end + size);
          continue;
        }
      }
      i += run;
      continue;
    }
    const link = '[!'.includes(c) && /^(!?\[)((?:\\.|[^\]\\])*)\]\(\s*<?((?:\([^()\s]*\)|[^\s()<>])+)>?(?:\s+"[^"]*")?\s*\)/.exec(s.slice(i));
    if (link) {
      flush(i);
      const a = i + link[1].length, node = make('a', ...inline(cut(t, a, a + link[2].length)));
      if (/^(https?|mailto):/i.test(link[3])) {
        node.href = link[3];
        node.target = '_blank';
        node.rel = 'noopener noreferrer';
      }
      put(node, i + link[0].length);
      continue;
    }
    const br = c === '<' && /^<br\s*\/?>/i.exec(s.slice(i));
    if (br) { flush(i); put(make('br'), i + br[0].length); continue; }
    i++;
  }
  flush(s.length);
  return out;
}

const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+|$)/, FENCE = /^\s*(`{3,}|~{3,})([^`]*)$/, HEAD = /^\s{0,3}(#{1,6})\s+/, RULE = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/, QUOTE = /^\s{0,3}>\s?/;
const DASHES = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const empty = l => !l.s.trim();
const starts = l => [ITEM, FENCE, HEAD, RULE, QUOTE].some(r => r.test(l.s));
const after = (l, n) => cut(l, n);
const indent = l => /^\s*/.exec(l.s)[0].length;
const joined = lines => ({ s: lines.map(l => l.s).join('\n'), at: lines.flatMap((l, i) => i ? [l.start - 1, ...l.at] : l.at) });

function openFormula(s) {
  return s.lastIndexOf('\\[') > s.lastIndexOf('\\]') ? '\\]' : s.split('$$').length % 2 === 0 ? '$$' : null;
}

function cells(l) {
  const out = [];
  let from = 0, code = false;
  for (let i = 0; i <= l.s.length; i++) {
    if (l.s[i] === '\\') { i++; continue; }
    if (l.s[i] === '`') code = !code;
    if (i < l.s.length && (l.s[i] !== '|' || code)) continue;
    const text = l.s.slice(from, i), lead = text.length - text.trimStart().length;
    out.push(cut(l, from + lead, from + lead + text.trim().length));
    from = i + 1;
  }
  if (out.length && !out[0].s && l.s.trimStart()[0] === '|') out.shift();
  if (out.length && !out.at(-1).s && l.s.trimEnd().at(-1) === '|') out.pop();
  return out;
}

/** Split lines into blocks: { from, to, build } with to exclusive. Building is left for later, so unchanged blocks can be kept. */
function blocks(L) {
  const out = [];
  let i = 0;
  const add = (to, build) => { out.push({ from: i, to, build }); i = to; };
  while (i < L.length) {
    const l = L[i];
    let j = i + 1, m;
    if (empty(l)) { i++; continue; }
    if ((m = FENCE.exec(l.s))) {
      const shift = indent(l), close = new RegExp('^\\s*' + m[1][0] + '{' + m[1].length + ',}\\s*$');
      while (j < L.length && !close.test(L[j].s)) j++;
      const body = L.slice(i + 1, j).map(x => ({ ...after(x, Math.min(shift, indent(x))), start: x.start }));
      add(Math.min(j + 1, L.length), () => make('pre', make('code', words(joined(body)))));
    } else if ((m = HEAD.exec(l.s))) {
      const text = after(l, m[0].length), keep = text.s.replace(/\s+#+\s*$/, '').length;
      add(j, () => make('h' + Math.min(6, m[1].length + 2), ...inline(cut(text, 0, keep))));     // h1 and h2 belong to the page
    } else if (RULE.test(l.s)) {
      add(j, () => make('hr'));
    } else if (QUOTE.test(l.s)) {
      while (j < L.length && !empty(L[j]) && (QUOTE.test(L[j].s) || !starts(L[j]))) j++;
      const body = L.slice(i, j).map(x => ({ ...after(x, QUOTE.exec(x.s)?.[0].length ?? 0), start: x.start }));
      add(j, () => make('blockquote', ...build(body)));
    } else if ((m = ITEM.exec(l.s))) {
      const numbered = /\d/.test(m[2]), items = [];
      j = i;
      while (j < L.length && (m = ITEM.exec(L[j].s)) && /\d/.test(m[2]) === numbered && !RULE.test(L[j].s)) {
        const width = m[1].length + 2, full = m[3].length > 4 ? m[0].length - m[3].length + 1 : m[0].length;
        const body = [{ ...after(L[j], full), start: L[j].start }];
        for (j++; j < L.length; j++) {
          const x = L[j];
          if (empty(x)) {
            const k = L.findIndex((y, n) => n > j && !empty(y));
            if (k < 0 || indent(L[k]) < width) break;
          } else if (indent(x) < width && (empty(L[j - 1]) || starts(x))) break;
          body.push({ ...after(x, Math.min(full, indent(x))), start: x.start });
        }
        items.push(body);
        const k = L.findIndex((y, n) => n >= j && !empty(y));       // blank lines between items
        if (k > j && ITEM.test(L[k].s) && /\d/.test(ITEM.exec(L[k].s)[2]) === numbered) j = k;
      }
      const first = parseInt(l.s.trim(), 10);
      add(j, () => {
        const list = make(numbered ? 'ol' : 'ul', ...items.map(body => make('li', ...build(body))));
        if (numbered) list.start = first;
        return list;
      });
    } else if (l.s.includes('|') && L[j]?.s.includes('|') && DASHES.test(L[j].s)) {
      const sides = cells(L[j]).map(c => c.s.endsWith(':') ? (c.s.startsWith(':') ? 'center' : 'right') : '');
      j++;
      while (j < L.length && !empty(L[j]) && L[j].s.includes('|')) j++;
      const rows = [l, ...L.slice(i + 2, j)];
      add(j, () => {
        const line = (x, tag) => make('tr', ...cells(x).map((c, n) => {
          const cell = make(tag, ...inline(c));
          if (sides[n]) cell.style.textAlign = sides[n];
          return cell;
        }));
        const box = make('div', make('table', make('thead', line(rows[0], 'th')), make('tbody', ...rows.slice(1).map(r => line(r, 'td')))));
        box.className = 'wide';
        return box;
      });
    } else {
      // A formula may hold lines that look like lists or are blank.
      let text = l.s;
      for (; j < L.length; j++) {
        const close = openFormula(text);
        const inside = close && L.slice(j).some(x => x.s.includes(close));
        if (!inside && (empty(L[j]) || starts(L[j]) || (L[j].s.includes('|') && L[j + 1]?.s.includes('|') && DASHES.test(L[j + 1].s)))) break;
        text += '\n' + L[j].s;
      }
      const body = L.slice(i, j);
      add(j, () => make('p', ...inline(joined(body))));
    }
  }
  return out;
}
const build = lines => blocks(lines).map(b => b.build());

function renderMarkdown(box, source) {
  let at = 0;
  const lines = source.split('\n').map(s => {
    const start = at, line = { s, start, at: Array.from({ length: s.length }, (_, i) => start + i) };
    at += s.length + 1;
    return line;
  });
  const old = box.blocks ?? [];
  let same = true;
  box.blocks = blocks(lines).map((b, i) => {
    const start = lines[b.from].start, raw = lines.slice(b.from, b.to).map(l => l.s).join('\n');
    same &&= old[i]?.start === start && old[i].raw === raw;
    if (same) return old[i];                // keeps what the reader may have selected
    spots = [];
    return { start, raw, node: b.build(), spots };
  });
  old.forEach((b, i) => { if (box.blocks[i] !== b) b.node.remove(); });
  box.blocks.forEach((b, i) => { if (old[i] !== b) box.append(b.node); });
}

function locate(box, from, to) {
  const ranges = [], formulas = [];
  for (const b of box.blocks ?? []) {
    if (b.start >= to || b.start + b.raw.length <= from) continue;
    for (const spot of b.spots) {
      if (!spot.at) {
        if (spot.from < to && spot.to > from) formulas.push(spot.node);
        continue;
      }
      const a = spot.at.findIndex(x => x >= from && x < to);
      if (a < 0) continue;
      const range = new Range();
      range.setStart(spot.node, a);
      range.setEnd(spot.node, spot.at.findLastIndex(x => x < to) + 1);
      ranges.push(range);
    }
  }
  return { ranges, formulas };
}
