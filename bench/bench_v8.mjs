#!/usr/bin/env node
/**
 * Local Node V8 latency & accuracy benchmark for TapePulse W7A8 Relaxed-SIMD Wasm.
 *
 * Usage:
 *   node bench/bench_v8.mjs
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const WASM_PATH = path.join(ROOT, "worker", "src", "finbert_l6_w7.wasm");
const WEIGHTS_PATH = path.join(ROOT, "worker", "public", "weights", "finbert_l6_w7.bin");
const VOCAB_PATH = path.join(ROOT, "worker", "public", "weights", "vocab.json");

const LABELS = ["negative", "neutral", "positive"];

function tokenizeWordPiece(text, vocab, maxTokens = 28) {
  const clean = text
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/([!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~])/g, " $1 ")
    .trim();
  const words = clean ? clean.split(/\s+/) : [];
  const ids = [101]; // [CLS]
  for (const w of words) {
    if (ids.length >= maxTokens - 1) break;
    if (vocab[w] !== undefined) {
      ids.push(vocab[w]);
      continue;
    }
    let start = 0;
    const sub = [];
    let ok = true;
    while (start < w.length) {
      let end = w.length;
      let found = -1;
      while (start < end) {
        const piece = (start > 0 ? "##" : "") + w.slice(start, end);
        if (vocab[piece] !== undefined) {
          found = vocab[piece];
          break;
        }
        end--;
      }
      if (found < 0) {
        ok = false;
        break;
      }
      sub.push(found);
      start = end;
    }
    if (!ok) {
      ids.push(100); // [UNK]
    } else {
      for (const s of sub) {
        if (ids.length >= maxTokens - 1) break;
        ids.push(s);
      }
    }
  }
  ids.push(102); // [SEP]
  return ids;
}

function loadEngine() {
  const wasmBytes = fs.readFileSync(WASM_PATH);
  const binBuf = fs.readFileSync(WEIGHTS_PATH);
  const vocab = JSON.parse(fs.readFileSync(VOCAB_PATH, "utf8"));

  const magic = binBuf.subarray(0, 4).toString("ascii");
  if (magic !== "TPW7") throw new Error(`Invalid weight magic: ${magic}`);
  const hdrLen = binBuf.readUInt32LE(4);
  const meta = JSON.parse(binBuf.subarray(8, 8 + hdrLen).toString("utf8"));
  const payloadOffset = (8 + hdrLen + 15) & ~15;
  const payload = binBuf.subarray(payloadOffset);

  const mod = new WebAssembly.Module(wasmBytes);
  const inst = new WebAssembly.Instance(mod);
  const mem = inst.exports.memory;

  const [nLayers, dim, hidden] = meta.cfg;
  const maxT = 64;
  const baseOff = 65536;
  const need = baseOff + payload.byteLength + 2 * 1024 * 1024;
  if (need > mem.buffer.byteLength) {
    mem.grow(Math.ceil((need - mem.buffer.byteLength) / 65536));
  }
  new Uint8Array(mem.buffer, baseOff, payload.byteLength).set(payload);

  let cur = (baseOff + payload.byteLength + 15) & ~15;
  const alloc = (b) => {
    cur = (cur + 15) & ~15;
    const p = cur;
    cur += b;
    return p;
  };

  const cfgPtr = alloc(32);
  new Int32Array(mem.buffer, cfgPtr, 8).set(meta.cfg);
  const layersPtr = alloc(nLayers * 16 * 4);
  const lView = new Int32Array(mem.buffer, layersPtr, nLayers * 16);
  for (let li = 0; li < nLayers; li++) {
    for (let k = 0; k < 16; k++) lView[li * 16 + k] = baseOff + meta.layers[li][k];
  }
  const wsPtr = alloc(32 * 4);
  const tokPtr = alloc(maxT * 4);
  const logitsPtr = alloc(16);
  const probsPtr = alloc(16);
  const ws = new Int32Array(mem.buffer, wsPtr, 32);
  ws[0] = baseOff + meta.we_q;
  ws[1] = baseOff + meta.we_s;
  ws[2] = baseOff + meta.pos_emb;
  ws[3] = baseOff + meta.tok_type0;
  ws[4] = baseOff + meta.eln_w;
  ws[5] = baseOff + meta.eln_b;
  ws[6] = alloc(maxT * dim * 4);
  ws[7] = alloc(maxT * dim * 4);
  ws[8] = alloc(maxT * 3 * dim * 4);
  ws[9] = alloc(maxT * dim * 4);
  ws[10] = alloc(maxT * dim * 4);
  ws[11] = alloc(maxT * hidden * 4);
  ws[12] = alloc(maxT * hidden);
  ws[13] = alloc(maxT * 4);
  ws[14] = alloc(maxT * 4);
  ws[15] = alloc(hidden * 4);
  ws[16] = alloc(64 * 4);
  ws[17] = baseOff + meta.pool_wu7;
  ws[18] = baseOff + meta.pool_ws;
  ws[19] = baseOff + meta.pool_b;
  ws[20] = baseOff + meta.cls_w;
  ws[21] = baseOff + meta.cls_b;
  ws[22] = alloc(dim * 4);
  ws[23] = alloc(dim * 4);
  ws[24] = alloc(64);
  ws[25] = logitsPtr;
  ws[26] = probsPtr;

  function score(headline) {
    const ids = tokenizeWordPiece(headline, vocab, 28);
    const T = ids.length;
    const pruneLayer = T > 16 ? 2 : -1;
    const pruneKeep = T > 22 ? 14 : T > 16 ? 16 : 0;
    new Int32Array(mem.buffer, tokPtr, T).set(ids);
    inst.exports.classify_finbert_w7(
      tokPtr,
      T,
      nLayers,
      pruneLayer,
      pruneKeep,
      -1,
      0,
      cfgPtr,
      meta.ln_eps,
      wsPtr,
      layersPtr
    );
    const probs = Array.from(new Float32Array(mem.buffer, probsPtr, 3));
    let best = 0;
    if (probs[1] > probs[best]) best = 1;
    if (probs[2] > probs[best]) best = 2;
    return {
      headline,
      tokens: T,
      pruned_to: pruneKeep || T,
      label: LABELS[best],
      score: Math.round(100 * (probs[2] - probs[0])),
      probs: {
        negative: +probs[0].toFixed(4),
        neutral: +probs[1].toFixed(4),
        positive: +probs[2].toFixed(4),
      },
    };
  }

  return { score, memBytes: mem.buffer.byteLength, wasmBytes: wasmBytes.length, weightBytes: binBuf.length };
}

const eng = loadEngine();
const samples = [
  "NVIDIA beats Q4 revenue expectations by 18% and raises full-year guidance sharply.",
  "Regional bank warns of surging commercial real estate defaults and slashes dividend.",
  "The Fed is rethinking how it signals interest rates. What could replace the dot plot?",
  "Microsoft announces record cloud growth and $60B share buyback program.",
  "Perella Weinberg's stock plunge exposes Wall Street's run-on-the-rainmaker risk",
];

console.log(
  `TapePulse V8 Engine | wasm=${(eng.wasmBytes / 1024).toFixed(2)} KiB | weights=${(
    eng.weightBytes / 1048576
  ).toFixed(2)} MiB | linear_mem=${(eng.memBytes / 1048576).toFixed(2)} MiB`
);

for (const s of samples) {
  const res = eng.score(s);
  console.log(
    `  T=${String(res.tokens).padStart(2)} (kept ${String(res.pruned_to).padStart(2)}) | ${res.label.padEnd(8)} (${String(res.score).padStart(4)}) | ${res.headline}`
  );
}

// Warm latency sweep
for (let i = 0; i < 8; i++) eng.score(samples[0]);
const iters = 30;
for (const s of [samples[0], samples[2], samples[4]]) {
  const t0 = performance.now();
  let last;
  for (let i = 0; i < iters; i++) last = eng.score(s);
  const dt = (performance.now() - t0) / iters;
  console.log(`  Latency T=${last.tokens} (pruned ${last.pruned_to}): ${dt.toFixed(2)} ms/headline`);
}
