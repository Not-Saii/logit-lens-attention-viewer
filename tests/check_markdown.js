// Checks markdown.js without a browser:  node tests/check_markdown.js
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');

// Just enough of a document to build into.
class Node {
  constructor(tag) { this.tag = tag; this.childNodes = []; this.attrs = {}; this.style = {}; }
  get children() { return this.childNodes.filter(n => n.tag); }
  append(...nodes) { for (const n of nodes) { const node = typeof n === 'string' ? text(n) : n; node.parent?.childNodes.splice(node.parent.childNodes.indexOf(node), 1); node.parent = this; this.childNodes.push(node); } }
  remove() { this.parent.childNodes.splice(this.parent.childNodes.indexOf(this), 1); this.parent = null; }
  setAttribute(k, v) { this.attrs[k] = v; }
  get textContent() { return this.data ?? this.childNodes.map(n => n.textContent).join(''); }
  set textContent(s) { this.childNodes = []; this.append(s); }
  get html() { return this.data ?? `<${this.tag}>${this.childNodes.map(n => n.html).join('')}</${this.tag}>`; }
}
const text = data => Object.assign(new Node(null), { data });
class Range { setStart(n, a) { this.n = n; this.a = a; } setEnd(n, b) { this.b = b; } toString() { return this.n.data.slice(this.a, this.b); } }
const page = vm.createContext({ Range, document: { createElement: t => new Node(t), createElementNS: (_, t) => new Node(t), createTextNode: text } });
vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'markdown.js'), 'utf8') + '\nthis.api = { renderMarkdown, locate };', page);
const { renderMarkdown, locate } = page.api;
const draw = s => { const box = new Node('div'); renderMarkdown(box, s); return box; };
const html = s => draw(s).childNodes.map(n => n.html).join('');
let count = 0;
const is = (source, want) => { assert.strictEqual(html(source), want, source); count++; };
const has = (source, ...wants) => { const got = html(source); for (const w of wants) assert(got.includes(w), `${source}\n  lacks ${w}\n  got ${got}`); count++; };

// Markdown
is('a **b** and *c* and `d*e*`', '<p>a <strong>b</strong> and <em>c</em> and <code>d*e*</code></p>');
is('2 * 3 * 4 and snake_case_name and __init__', '<p>2 * 3 * 4 and snake_case_name and <strong>init</strong></p>');
is('***both***', '<p><strong><em>both</em></strong></p>');
is('### Title ###\ntext', '<h5>Title</h5><p>text</p>');
is('1. one\n   - a\n   - b\n\n2. two', '<ol><li><p>one</p><ul><li><p>a</p></li><li><p>b</p></li></ul></li><li><p>two</p></li></ol>');
is('- one\n\ntext', '<ul><li><p>one</p></li></ul><p>text</p>');
is('```py\nx = 1\n\n# not a title\n```\nafter', '<pre><code>x = 1\n\n# not a title</code></pre><p>after</p>');
is('```\nstill being writ', '<pre><code>still being writ</code></pre>');
is('| a | b |\n|---|:-:|\n| 1 | `x|y` |', '<div><table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td><code>x|y</code></td></tr></tbody></table></div>');
is('> quoted\n> more\n\n---', '<blockquote><p>quoted\nmore</p></blockquote><hr></hr>');
is('**still being writ', '<p>**still being writ</p>');
is('<img src=x onerror=alert(1)> \\*plain\\*', '<p><img src=x onerror=alert(1)> *plain*</p>');
assert.strictEqual(draw('<b>x</b>').childNodes[0].childNodes.length, 1);        // one text node, no element
const [good, bad] = draw('[x](https://a.b/c_(d)) [y](javascript:alert(1))').childNodes[0].children;
assert(good.href === 'https://a.b/c_(d)' && good.rel.includes('noopener') && bad.href === undefined);
is('![pic](https://a.b/c.png)', '<p><a>pic</a></p>');                          // never loaded

// LaTeX
is('It costs $5 and $10.', '<p>It costs $5 and $10.</p>');
is('It costs $ 5 and $ 10, or $ 5 in all.', '<p>It costs $ 5 and $ 10, or $ 5 in all.</p>');
has('| $ x_1 $ | **$ a = 1 $, $ b $** |\n|---|---|', '<msub><mi>x</mi><mn>1</mn></msub>', '<strong><math><mrow><mi>a</mi><mo>=</mo><mn>1</mn></mrow></math>, <math><mrow><mi>b</mi></mrow></math></strong>');
has('$x^2 + 10.5$', '<msup><mi>x</mi><mn>2</mn></msup>', '<mn>10.5</mn>');
has('\\(\\frac12\\)', '<mfrac><mn>1</mn><mn>2</mn></mfrac>');
has('so\n\\[\n\\sum_{i=1}^{n} i\n\n- 1 = \\boxed{42}\n\\]\nend', '<munderover><mo>∑</mo>', '<mn>42</mn>', 'end');
has('$$\\begin{aligned} a &= b \\\\ c &= d \\end{aligned}$$', '<mtable><mtr><mtd><mi>a</mi></mtd><mtd><mo>=</mo><mi>b</mi></mtd></mtr>');
has('$f(x) = \\begin{cases} 1 & \\text{if } x > 0 \\\\ 0 & \\text{otherwise} \\end{cases}$', '<mo>{</mo>', '<mtext>if\u00a0</mtext>');
has('$\\left( \\frac{a}{b} \\right)^{n}, \\sqrt[3]{x}, \\mathbb{R}, \\lim_{x \\to 0}, f\'(x), \\vec{v}, a \\equiv b \\pmod{7}$', '<mroot><mi>x</mi><mn>3</mn></mroot>', 'ℝ', '<munder><mo>lim</mo>', '′', '≡');
has('$17 \\times 25 = 425 \\text{ m}^2, 1,000$', '×', '<mn>1,000</mn>');
for (const s of ['$\\unknowncommand{x}$', '$\\frac{1}$', '$a}$', '$\\begin{odd} x \\end{odd}$', '$' + '{'.repeat(900) + '$']) { is(s, `<p><code>${s}</code></p>`); }

// Every token is found again, whatever the pieces, and growing the text gives the same page as drawing it at once.
const long = '## Sum\nWe **add** *it* up:\n\n1. First `a+b`, then \\(x^2\\)\n   - sub **bold**\n2. Second\n\n$$\ny = 1\n$$\n\n| a | b |\n|---|---|\n| 1 | **2** |\n\n```\ncode here\n```\nDone, $5.';
const box = new Node('div'), kept = [];
for (let n = 0; n <= long.length; n += 3) { renderMarkdown(box, long.slice(0, n)); kept.push(box.childNodes[0]); }
renderMarkdown(box, long);
assert.strictEqual(box.html, draw(long).html);
assert.strictEqual(kept[10], kept.at(-1));                                       // finished blocks are not redrawn
for (const word of ['Sum', 'add', 'it', 'a+b', 'bold', 'Second', '1 ', '2', 'code', 'Done']) {
  const at = long.indexOf(word === '1 ' ? '1 |' : word === '2' ? '2** |' : word), found = locate(box, at, at + word.trim().length);
  assert.strictEqual(found.ranges.join(''), word.trim(), word);
}
assert.strictEqual(locate(box, long.indexOf('x^2'), long.indexOf('x^2') + 1).formulas.length, 1);
assert.strictEqual(locate(box, long.indexOf('y ='), long.indexOf('y =') + 1).formulas.length, 1);
assert.strictEqual(locate(box, long.indexOf('**add'), long.indexOf('**add') + 2).ranges.length, 0);
console.log(`ALL CHECKS PASSED (${count} drawings, and finding tokens again)`);
