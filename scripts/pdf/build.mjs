// Compile docs/book/*.md (plus the notation table) into one PDF. Chapters are printed in parallel and
// merged; links between chapters, bookmarks and page numbers are rebuilt during the merge.
//   npm ci && node build.mjs [--out FILE] [--only 05,07]
// Needs a Chromium that Playwright can launch and a CJK font (Noto Serif/Sans CJK SC).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { execSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import MarkdownIt from 'markdown-it';
import katex from 'katex';
import hljs from 'highlight.js';
import { chromium } from 'playwright';
import { PDFDocument, PDFName, PDFArray, PDFDict, PDFHexString, PDFNull, PDFNumber, PDFString, StandardFonts, rgb } from 'pdf-lib';
import { shrink } from './shrink.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const bookDir = path.join(root, 'docs/book');
const REPO = 'https://github.com/fengyee/genai_study/blob/main/';
const arg = (name) => { const i = process.argv.indexOf(name); return i > 0 ? process.argv[i + 1] : undefined; };
// Placeholder address for links inside the book; the merge step turns it into a page destination.
const CROSS = 'https://book.invalid/#';
const out = path.resolve(arg('--out') ?? path.join(root, 'artifacts/pdf/genai-study-book.pdf'));
const only = arg('--only')?.split(',');

const PARTS = [
  ['导论', ['00']],
  ['一 · 基础', ['01', '02', '03']],
  ['二 · 扩散与流', ['04', '05', '06', '07', '08', '09', '10']],
  ['三 · 表示与架构', ['11', '12', '13', '14']],
  ['四 · 少步生成', ['15', '16']],
  ['五 · 视频', ['17', '18']],
  ['六 · 离散与自回归', ['19']],
  ['七 · 3D', ['20', '21', '22', '23']],
  ['八 · 专题', ['24', '25', '26']],
  ['九 · 研究', ['27']],
  ['附录', ['notation']],
];

function loadChapters() {
  const files = new Map(fs.readdirSync(bookDir).filter((f) => /^\d\d-.*\.md$/.test(f))
    .map((f) => [f.slice(0, 2), path.join(bookDir, f)]));
  files.set('notation', path.join(root, 'docs/notation.md'));
  const listed = PARTS.flatMap(([, ids]) => ids);
  for (const id of files.keys()) if (!listed.includes(id)) throw new Error(`chapter ${id} is missing from PARTS`);
  for (const id of listed) if (!files.has(id)) throw new Error(`PARTS lists ${id}, but there is no such file`);
  return listed.filter((id) => !only || only.includes(id)).map((id) => ({ id, file: files.get(id) }));
}

const problems = [];
function tex(source, displayMode, where) {
  try {
    return katex.renderToString(source, { displayMode, throwOnError: true, strict: false, output: 'html' });
  } catch (error) {
    problems.push(`${where}: ${error.message}`);
    return `<code class="tex-error">${escape(source)}</code>`;
  }
}
const escape = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// Same slug rule as scripts/check_docs.py.
const slugOf = (raw) => raw.replace(/<[^>]*>/g, '').toLowerCase()
  .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1').replace(/[^\p{L}\p{N}\p{M}_\- ]/gu, '').replaceAll(' ', '-');

// PDF names are limited to 127 bytes and Chromium percent-encodes them, so hash the Chinese slugs.
const anchor = (id, slug) => `ch${id}-${createHash('sha1').update(slug).digest('hex').slice(0, 10)}`;

const chapters = loadChapters();
const idOf = new Map(chapters.map((c) => [c.file, c.id]));

function makeRenderer() {
  const md = new MarkdownIt({
    html: true, linkify: false,
    highlight: (code, lang) => (lang && hljs.getLanguage(lang) ? hljs.highlight(code, { language: lang }).value : ''),
  });
  md.inline.ruler.before('backticks', 'gh_math', (state, silent) => {
    if (!state.src.startsWith('$`', state.pos)) return false;
    const end = state.src.indexOf('`$', state.pos + 2);
    if (end < 0) return false;
    const [tail] = state.src.slice(end + 2).match(/^[，。、；：！？）」』”’,.;:!?)]*/);
    if (!silent) Object.assign(state.push('gh_math', '', 0), { content: state.src.slice(state.pos + 2, end), meta: tail });
    state.pos = end + 2 + tail.length;
    return true;
  });
  md.renderer.rules.gh_math = (tokens, i, _o, env) => {
    // Put closing punctuation inside KaTeX's last unbreakable box, so that it never starts a line.
    const html = tex(tokens[i].content, false, env.id);
    const tail = tokens[i].meta && `<span class="tail">${escape(tokens[i].meta)}</span>`;
    return tail ? html.replace(/((?:<\/span>){3})?$/, (close) => tail + close) : html;
  };
  const fence = md.renderer.rules.fence;
  md.renderer.rules.fence = (tokens, i, options, env, self) => {
    const lang = tokens[i].info.trim().split(/\s+/)[0];
    if (lang === 'math') return `<div class="eq">${tex(tokens[i].content, true, env.id)}</div>\n`;
    if (lang === 'mermaid') return `<pre class="mermaid">${escape(tokens[i].content)}</pre>\n`;
    const html = fence(tokens, i, options, env, self);
    return tokens[i].content.split('\n').length <= 36 ? html.replace('<pre', '<pre class="keep"') : html;
  };
  md.core.ruler.push('book_links', (state) => {
    const { env } = state;
    const seen = new Map();
    state.tokens.forEach((token, i) => {
      if (token.type === 'heading_open') {
        const base = slugOf(state.tokens[i + 1].content.trim());
        const n = seen.get(base) ?? 0;
        seen.set(base, n + 1);
        const level = Number(token.tag.slice(1));
        const id = level === 1 ? `ch${env.id}` : anchor(env.id, n ? `${base}-${n}` : base);
        token.attrSet('id', id);
        if (level <= 2) env.headings.push({ level, id, inline: state.tokens[i + 1] });
      }
      for (const child of token.children ?? []) {
        if (child.type === 'link_open') child.attrSet('href', resolveLink(child.attrGet('href'), env));
        if (child.type === 'image') {
          const file = path.resolve(path.dirname(env.file), decodeURI(child.attrGet('src')));
          if (!fs.existsSync(file)) problems.push(`${env.id}: missing image ${file}`);
          child.attrSet('src', pathToFileURL(file).href);
        }
      }
    });
  });
  return md;
}

function resolveLink(href, env) {
  if (/^[a-z][a-z0-9+.-]*:/i.test(href)) return href;
  const [target, hash] = decodeURI(href).split('#');
  const file = target ? path.resolve(path.dirname(env.file), target) : env.file;
  if (idOf.has(file)) return CROSS + (hash ? anchor(idOf.get(file), hash) : `ch${idOf.get(file)}`);
  return REPO + path.relative(root, file).split(path.sep).map(encodeURIComponent).join('/') + (hash ? `#${encodeURIComponent(hash)}` : '');
}

const md = makeRenderer();
const css = (p) => pathToFileURL(path.join(here, 'node_modules', p)).href;
const htmlPage = (body, extra = '') => `<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>GenAI Study</title>
<link rel="stylesheet" href="${css('katex/dist/katex.min.css')}">
<link rel="stylesheet" href="${css('highlight.js/styles/github.css')}">
<link rel="stylesheet" href="${pathToFileURL(path.join(here, 'book.css')).href}"></head><body>${body}${extra}</body></html>`;

function renderChapter(chapter) {
  const env = { ...chapter, headings: [] };
  const source = fs.readFileSync(chapter.file, 'utf8').replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<details[^>]*>/g, '<div class="answer">').replaceAll('</details>', '</div>')
    .replaceAll('<summary>', '<div class="answer-title">').replaceAll('</summary>', '</div>');
  const body = md.render(source, env);
  const headings = env.headings.map(({ level, id, inline }) => ({
    level, id,
    html: md.renderer.renderInline(inline.children.filter((t) => !t.type.startsWith('link_')), md.options, env),
    text: inline.children.map((t) => (t.type === 'gh_math' ? plainMath(t.content) : t.content)).join(''),
  }));
  // Chromium only writes a destination for ids that something links to, so link to every heading and
  // every id used by other chapters.
  const ids = [...body.matchAll(/ id="(ch[^"]+)"/g)].map((m) => m[1]);
  const probes = `<div class="probes">${ids.map((id) => `<a href="#${id}">.</a>`).join('')}</div>`;
  const script = body.includes('class="mermaid"') ? `<script src="${css('mermaid/dist/mermaid.min.js')}"></script>` : '';
  return { ...chapter, headings, html: htmlPage(`<section class="chapter">${body}</section>`, probes + script) };
}
// Bookmarks are plain text.
const plainMath = (s) => s.replace(/\\(?:mathrm|mathbb|mathbf|mathcal|bar|hat|tilde|sqrt|text)\b/g, '')
  .replaceAll('\\epsilon', 'ε').replaceAll('\\sigma', 'σ').replaceAll('\\alpha', 'α').replaceAll('\\to', '→').replaceAll('\\Delta', 'Δ')
  .replace(/\\([a-zA-Z]+)/g, '$1').replace(/[{}\\]/g, '');

function tocHtml(rendered, pageOf) {
  const rows = [];
  for (const [part, ids] of PARTS) {
    const group = rendered.filter((c) => ids.includes(c.id));
    if (group.length) rows.push(`<div class="toc-part">${part}</div>`);
    for (const h of group.flatMap((c) => c.headings)) {
      rows.push(`<a class="toc-${h.level}" href="${CROSS}${h.id}"><span class="t">${h.html}</span><span class="dots"></span><span class="p">${pageOf.get(h.id) ?? '000'}</span></a>`);
    }
  }
  let commit = 'unknown';
  try { commit = execSync('git rev-parse --short HEAD', { cwd: root }).toString().trim(); } catch { /* not a git checkout */ }
  return htmlPage(`<div class="cover"><div class="cover-title">GenAI Study</div><div class="cover-sub">从概率建模到图像、视频与 3D 生成</div>
<div class="cover-meta">${new Date().toISOString().slice(0, 10)} · 版本 ${commit}</div></div>
<nav class="toc"><div class="toc-title">目录</div>${rows.join('\n')}</nav>`);
}

async function print(browser, name, html) {
  const file = path.join(work, `${name}.html`);
  fs.writeFileSync(file, html);
  // 174 mm text width at 96 dpi, so that the fit-to-width pass below sees the printed layout.
  const page = await browser.newPage({ viewport: { width: 658, height: 1000 } });
  page.setDefaultTimeout(300000);
  await page.emulateMedia({ media: 'print' });
  await page.goto(pathToFileURL(file).href, { waitUntil: 'load' });
  const overflow = await page.evaluate(async () => {
    await document.fonts.ready;
    if (window.mermaid) {
      mermaid.initialize({ startOnLoad: false, theme: 'neutral' });
      await mermaid.run({ querySelector: 'pre.mermaid' });
    }
    const width = document.body.clientWidth;
    const plan = [];
    for (const box of document.querySelectorAll('.eq, table')) {
      const need = box.scrollWidth;
      if (need > width + 1) plan.push([box, width / need]);
    }
    for (const [box, scale] of plan) box.style.fontSize = `${Math.max(0.45, scale * 0.98).toFixed(3)}em`;
    return plan.filter(([box]) => box.scrollWidth > width + 2).map(([box]) => box.textContent.slice(0, 60));
  });
  for (const text of overflow) problems.push(`${name}: still too wide after shrinking: ${text}`);
  const bytes = await page.pdf({
    format: 'A4', margin: { top: '18mm', bottom: '18mm', left: '18mm', right: '18mm' }, printBackground: true, tagged: false, timeout: 300000,
  });
  await page.close();
  return PDFDocument.load(bytes, { updateMetadata: false });
}

// name -> { page index, y } for every named destination of one printed chapter.
function destinations(pdf) {
  const pageIndex = new Map(pdf.getPages().map((page, i) => [page.ref.toString(), i]));
  const result = new Map();
  const record = (key, value) => {
    let dest = pdf.context.lookup(value);
    if (dest instanceof PDFDict) dest = pdf.context.lookup(dest.get(PDFName.of('D')));
    if (dest instanceof PDFArray) result.set(key, { page: pageIndex.get(dest.get(0).toString()), y: dest.lookup(3)?.asNumber?.() ?? 842 });
  };
  const flat = pdf.catalog.lookupMaybe(PDFName.of('Dests'), PDFDict);
  if (flat) for (const [key, value] of flat.entries()) record(key.decodeText(), value);
  const walk = (node) => {
    const names = node.lookupMaybe(PDFName.of('Names'), PDFArray);
    if (names) for (let i = 0; i < names.size(); i += 2) record(names.lookup(i).decodeText(), names.get(i + 1));
    const kids = node.lookupMaybe(PDFName.of('Kids'), PDFArray);
    if (kids) for (let i = 0; i < kids.size(); i++) walk(kids.lookup(i, PDFDict));
  };
  const tree = pdf.catalog.lookupMaybe(PDFName.of('Names'), PDFDict)?.lookupMaybe(PDFName.of('Dests'), PDFDict);
  if (tree) walk(tree);
  return result;
}

function rewriteLinks(pdf, target) {
  const name = (s) => PDFName.of(s);
  for (const page of pdf.getPages()) {
    const annots = page.node.lookupMaybe(name('Annots'), PDFArray);
    for (let i = (annots?.size() ?? 0) - 1; i >= 0; i--) {
      const annot = annots.lookup(i, PDFDict);
      const uri = annot.lookupMaybe(name('A'), PDFDict)?.lookup(name('URI'));
      const link = uri?.decodeText?.() ?? uri?.asString?.();
      if (annot.has(name('Dest'))) { annots.remove(i); continue; }        // the probe links
      if (!link?.startsWith(CROSS)) continue;
      const dest = target(link.slice(CROSS.length));
      if (!dest) { problems.push(`link target not found: ${link}`); continue; }
      annot.delete(name('A'));
      annot.set(name('Dest'), dest);
    }
  }
}

function addOutline(pdf, rendered, target) {
  const { context } = pdf;
  const name = (s) => PDFName.of(s);
  const build = (items, parentRef) => {
    const refs = items.map(() => context.nextRef());
    items.forEach((item, i) => {
      const dict = context.obj({ Title: PDFHexString.fromText(item.text), Parent: parentRef, Dest: target(item.id) });
      if (i > 0) dict.set(name('Prev'), refs[i - 1]);
      if (i < refs.length - 1) dict.set(name('Next'), refs[i + 1]);
      if (item.children?.length) {
        const kids = build(item.children, refs[i]);
        dict.set(name('First'), kids[0]); dict.set(name('Last'), kids.at(-1));
        dict.set(name('Count'), PDFNumber.of(-kids.length));
      }
      context.assign(refs[i], dict);
    });
    return refs;
  };
  const rootRef = context.nextRef();
  const tops = build(rendered.map(({ headings: [first, ...rest] }) => ({ ...first, children: rest })), rootRef);
  context.assign(rootRef, context.obj({ Type: 'Outlines', First: tops[0], Last: tops.at(-1), Count: tops.length }));
  pdf.catalog.set(name('Outlines'), rootRef);
  pdf.catalog.set(name('PageMode'), name('UseOutlines'));
}

const work = path.join(root, 'artifacts/pdf/html');
fs.mkdirSync(work, { recursive: true });
const rendered = chapters.map(renderChapter);
const browser = await chromium.launch();
const printed = new Map();
let front;
try {
  const queue = [...rendered].sort((a, b) => b.html.length - a.html.length);
  await Promise.all(Array.from({ length: Math.min(4, os.availableParallelism()) }, async () => {
    for (let c = queue.shift(); c; c = queue.shift()) printed.set(c.id, await print(browser, c.id, c.html));
  }));
  // The table of contents has the same length whatever the numbers in it are.
  const frontPages = (await print(browser, 'toc', tocHtml(rendered, new Map()))).getPageCount();
  const where = new Map();
  let offset = frontPages;
  for (const { id, headings } of rendered) {
    const local = destinations(printed.get(id));
    for (const [key, d] of local) where.set(key, { page: d.page + offset, y: d.y });
    for (const h of headings) if (!local.has(h.id)) problems.push(`${id}: no destination for heading ${h.text}`);
    offset += printed.get(id).getPageCount();
  }
  front = { where, pdf: await print(browser, 'toc', tocHtml(rendered, new Map([...where].map(([k, d]) => [k, d.page + 1])))) };
  if (front.pdf.getPageCount() !== frontPages) problems.push('table of contents changed length: its page numbers are off');
} finally {
  await browser.close();
}

const book = await PDFDocument.create();
for (const part of [front.pdf, ...rendered.map((c) => printed.get(c.id))]) {
  for (const page of await book.copyPages(part, part.getPageIndices())) book.addPage(page);
}
const pages = book.getPages();
const target = (id) => {
  const d = front.where.get(id);
  return d && book.context.obj([pages[d.page].ref, PDFName.of('XYZ'), PDFNumber.of(0), PDFNumber.of(d.y), PDFNull]);
};
rewriteLinks(book, target);
addOutline(book, rendered, target);
const font = await book.embedFont(StandardFonts.Helvetica);
pages.forEach((page, i) => {
  if (i) page.drawText(String(i + 1), { x: page.getWidth() / 2 - 6, y: 24, size: 8, font, color: rgb(0.45, 0.45, 0.45) });
});
book.setTitle('GenAI Study · 从概率建模到图像、视频与 3D 生成', { showInWindowTitleBar: true });
book.setLanguage('zh-CN');
shrink(book);
const bytes = await book.save();
fs.writeFileSync(out, bytes);
console.log(`${out}: ${pages.length} pages, ${(bytes.length / 2 ** 20).toFixed(1)} MiB`);
for (const problem of problems) console.error(problem);
process.exit(problems.length ? 1 : 0);
