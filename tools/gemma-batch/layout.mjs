// Precompute everything the map shows for the EmbeddingGemma 2 mode (after embed.mjs and clip.mjs), with the same
// code as the browser (js/pca.js, js/tsne.js, js/tags.js, js/popularity.js), so the map only displays it:
//   layout: {
//     ids:  [...]                              newest MAX_LAYOUT videos (t-SNE is O(N²) per step)
//     tsne: [x0, y0, x1, y1, ...]              768-D → PCA 48-D → t-SNE 2-D (1000 steps)
//     pca:  [x0, y0, ...]                      first two principal components
//     tags: { [name]: { pos, neg, p: base64 uint8 (0–255 ≙ 0–1), anchor: index | -1 } }   default tags (CLIP)
//     pop:  { p: base64 uint8, auc, shrink, known }   popularity estimate from the current rankings
//     perplexity, iters, at }
import { readFile, writeFile } from 'node:fs/promises';
import { pcaProject } from '../../js/pca.js';
import { TSNE } from '../../js/tsne.js';
import { DEFAULT_TAGS, scoreTags } from '../../js/tags.js';
import { POP_PERIODS, rankScore, popularityScores } from '../../js/popularity.js';

const OUT = process.env.OUT_DIR || 'data';
const MAX_LAYOUT = Number(process.env.MAX_LAYOUT) || 1500;
const ITERS = 1000;
const started = Date.now();

const file = `${OUT}/gemma.json`;
const data = JSON.parse(await readFile(file, 'utf8'));
const items = data.items || {};
const ids = Object.keys(items).sort((a, b) => items[b][0] - items[a][0]).slice(0, MAX_LAYOUT);

function dequantize(scale, b64) {
  const vec = Float32Array.from(new Int8Array(Buffer.from(b64, 'base64')), x => x * scale);
  let n = 0; for (const x of vec) n += x * x; n = Math.sqrt(n) || 1;
  return vec.map(x => x / n);
}
const bytes = arr => Buffer.from(Uint8Array.from(arr, x => Math.max(0, Math.min(255, Math.round(x * 255))))).toString('base64');
const round2 = x => Math.round(x * 100) / 100;
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/** Same as js/viz.js representative(): centre of the densest group of high scorers (cosine in the Gemma space). */
function representative(p, sim, n, threshold = 0.5, tau = 0.05) {
  const w = Array.from(p, v => Math.max(0, v - threshold) / (1 - threshold));
  let best = -1, bestScore = 0;
  for (let i = 0; i < n; i++) {
    if (!(p[i] >= threshold)) continue;
    let s = 0;
    for (let j = 0; j < n; j++) if (w[j]) s += w[j] * Math.exp((sim[i * n + j] - 1) / tau);
    s *= Math.max(w[i], 1e-3);
    if (s > bestScore) { bestScore = s; best = i; }
  }
  return best;
}

if (ids.length >= 3) {
  const n = ids.length;
  const vecs = ids.map(id => dequantize(items[id][2], items[id][3]));
  const pca48 = pcaProject(vecs, 48);
  const perplexity = Math.min(30, Math.max(5, Math.floor(n / 4)));   // same rule as js/viz.js
  const tsne = new TSNE(pca48, { perplexity });
  while (tsne.iter < ITERS) tsne.step(50);
  const pca2 = pcaProject(pca48, 2);

  // tags: CLIP thumbnail vectors × the precomputed caption vectors (clip.mjs), as the browser does
  const clipText = data.clipText || {};
  const embedTexts = async texts => texts.map(t => (clipText[t] ? dequantize(...clipText[t]) : null));
  const clipVecs = ids.map(id => (data.clip?.[id] ? dequantize(...data.clip[id]) : null));
  const zero = new Float32Array(512);
  const scored = await scoreTags(DEFAULT_TAGS, clipVecs.map(v => v ?? zero), async texts => {
    const v = await embedTexts(texts);
    if (v.some(x => !x)) throw new Error('caption missing from clipText (run clip.mjs first)');
    return v;
  });
  const sim = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) { const c = dot(vecs[i], vecs[j]); sim[i * n + j] = c; sim[j * n + i] = c; }
  const tags = {};
  DEFAULT_TAGS.forEach((t, k) => {
    if (!scored[k]) return;
    const p = Array.from(scored[k], (x, i) => (clipVecs[i] ? x : 0));
    tags[t.name] = { pos: t.pos, neg: t.neg, p: bytes(p), anchor: representative(p, sim, n) };
  });

  // popularity: best score each video has in the current rankings, spread by the logistic model on PCA-48
  const known = new Map();
  for (const { period } of POP_PERIODS) {
    const list = data.ranking?.[period] || [];
    list.forEach((id, rank) => { const s = rankScore(period, rank, list.length); if (!known.has(id) || known.get(id) < s) known.set(id, s); });
  }
  const pop = popularityScores(ids, new Map(ids.map((id, i) => [id, pca48[i]])), known);

  data.layout = {
    ids, perplexity, iters: ITERS, at: new Date().toISOString(),
    tsne: tsne.Y.flatMap(([x, y]) => [round2(x), round2(y)]),
    pca: pca2.flatMap(p => [round2(p[0]), round2(p[1] ?? 0)]),
    tags,
    pop: pop && { p: bytes(ids.map(id => pop.score.get(id) ?? 0)), auc: pop.auc, shrink: pop.shrink, known: pop.known },
  };
  delete data.tsne;   // superseded by layout
  await writeFile(file, JSON.stringify(data));
  try {
    const status = JSON.parse(await readFile(`${OUT}/gemma-status.json`, 'utf8'));
    status.layout = { count: n, tags: Object.keys(tags).length, elapsedMin: +((Date.now() - started) / 60e3).toFixed(1) };
    delete status.tsne;
    await writeFile(`${OUT}/gemma-status.json`, JSON.stringify(status, null, 1));
  } catch { /* no status file */ }
}
console.log(`layout: ${ids.length} videos in ${((Date.now() - started) / 1e3).toFixed(0)} s`);
