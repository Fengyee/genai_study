// Lossless size reduction for the merged book: better image coding, and one copy of identical streams.
import { createHash } from 'node:crypto';
import zlib from 'node:zlib';
import { PDFArray, PDFDict, PDFHexString, PDFName, PDFNumber, PDFRawStream, PDFRef } from 'pdf-lib';

const name = (s) => PDFName.of(s);
const deflate = (data) => zlib.deflateSync(data, { level: 9, memLevel: 9 });

// Rows of 8-bit samples -> PNG-filtered rows; each row takes the filter with the smallest absolute sum.
function pngFilter(raw, stride, bpp) {
  const rows = raw.length / stride;
  const out = Buffer.alloc(raw.length + rows);
  const trial = Array.from({ length: 5 }, () => Buffer.alloc(stride));
  for (let y = 0; y < rows; y++) {
    const at = y * stride;
    const cost = [0, 0, 0, 0, 0];
    for (let i = 0; i < stride; i++) {
      const x = raw[at + i];
      const a = i >= bpp ? raw[at + i - bpp] : 0;
      const b = y ? raw[at + i - stride] : 0;
      const c = y && i >= bpp ? raw[at + i - stride - bpp] : 0;
      const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
      const paeth = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      const v = [x, x - a, x - b, x - ((a + b) >> 1), x - paeth];
      for (let f = 0; f < 5; f++) {
        const byte = v[f] & 255;
        trial[f][i] = byte;
        cost[f] += byte < 128 ? byte : 256 - byte;
      }
    }
    const best = cost.indexOf(Math.min(...cost));
    out[y * (stride + 1)] = best;
    trial[best].copy(out, y * (stride + 1) + 1);
  }
  return out;
}

function shrinkImage(stream, context) {
  const { dict } = stream;
  const [w, h, bits] = ['Width', 'Height', 'BitsPerComponent'].map((k) => dict.lookupMaybe(name(k), PDFNumber)?.asNumber());
  if (bits !== 8 || dict.get(name('Filter')) !== name('FlateDecode') || dict.has(name('DecodeParms'))) return null;
  const raw = zlib.inflateSync(stream.contents);
  const n = raw.length / (w * h);
  if (n !== 1 && n !== 3) return null;
  const next = dict.clone(context);
  const candidates = [];
  const predictor = (colors) => context.obj({ Predictor: 15, Colors: colors, BitsPerComponent: 8, Columns: w });
  candidates.push({ data: deflate(pngFilter(raw, w * n, n)), parms: predictor(n) });
  if (n === 3 && !dict.has(name('Mask')) && !dict.has(name('Decode'))) {
    const index = new Map();
    const small = Buffer.alloc(w * h);
    let i = 0;
    for (; i < small.length; i++) {
      const rgb = (raw[3 * i] << 16) | (raw[3 * i + 1] << 8) | raw[3 * i + 2];
      let k = index.get(rgb);
      if (k === undefined) { if (index.size === 256) break; k = index.size; index.set(rgb, k); }
      small[i] = k;
    }
    if (i === small.length) {
      const table = [...index.keys()].map((c) => c.toString(16).padStart(6, '0')).join('');
      const space = context.obj([name('Indexed'), dict.get(name('ColorSpace')), index.size - 1, PDFHexString.of(table)]);
      candidates.push({ data: deflate(small), space }, { data: deflate(pngFilter(small, w, 1)), space, parms: predictor(1) });
    }
  }
  const best = candidates.reduce((a, b) => (b.data.length < a.data.length ? b : a));
  if (best.data.length >= stream.contents.length) return null;
  if (best.parms) next.set(name('DecodeParms'), best.parms);
  if (best.space) next.set(name('ColorSpace'), best.space);
  next.set(name('Length'), PDFNumber.of(best.data.length));
  return PDFRawStream.of(next, best.data);
}

// Streams with equal bytes and equal dictionaries mean the same thing, so every reference can share one.
function dedupe(context) {
  const first = new Map();
  const moved = new Map();
  for (const [ref, object] of context.enumerateIndirectObjects()) {
    if (!(object instanceof PDFRawStream)) continue;
    const key = createHash('sha256').update(object.dict.toString()).update('\0').update(object.contents).digest('hex');
    if (first.has(key)) moved.set(ref, first.get(key)); else first.set(key, ref);
  }
  const visit = (object) => {
    if (object instanceof PDFRawStream) visit(object.dict);
    else if (object instanceof PDFDict) {
      for (const [k, v] of object.entries()) if (moved.has(v)) object.set(k, moved.get(v)); else if (!(v instanceof PDFRef)) visit(v);
    } else if (object instanceof PDFArray) {
      for (let i = 0; i < object.size(); i++) {
        const v = object.get(i);
        if (moved.has(v)) object.set(i, moved.get(v)); else if (!(v instanceof PDFRef)) visit(v);
      }
    }
  };
  if (moved.size) for (const [, object] of context.enumerateIndirectObjects()) visit(object);
  for (const ref of moved.keys()) context.delete(ref);
  return moved.size;
}

export function shrink(pdf) {
  const { context } = pdf;
  for (const [ref, object] of context.enumerateIndirectObjects()) {
    if (!(object instanceof PDFRawStream) || object.dict.get(name('Subtype')) !== name('Image')) continue;
    const smaller = shrinkImage(object, context);
    if (smaller) context.assign(ref, smaller);
  }
  while (dedupe(context));                             // a shared colour profile can make two images equal
}
