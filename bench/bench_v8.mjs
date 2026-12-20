#!/usr/bin/env node
/**
 * Local Node V8 latency & accuracy benchmark for TapePulse's 100% Loopty-generated
 * zero-glue W7A8 Relaxed-SIMD Wasm binary.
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
const LAYOUT_PATH = path.join(ROOT, "worker", "src", "finbert_l6_w7.layout.json");
const WEIGHTS_PATH = path.join(ROOT, "worker", "public", "weights", "finbert_l6_w7.bin");
const VOCAB_PATH = path.join(ROOT, "worker", "public", "weights", "vocab.json");

const LABELS = ["negative", "neutral", "positive"];
const MAX_TOKENS = 28;
const KEEP_K = 14;

function tokenizeWordPiece(text, vocab, maxTokens = MAX_TOKENS) {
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
  const layout = JSON.parse(fs.readFileSync(LAYOUT_PATH, "utf8"));
  const binBuf = fs.readFileSync(WEIGHTS_PATH);
  const vocab = JSON.parse(fs.readFileSync(VOCAB_PATH, "utf8"));

  const magic = binBuf.subarray(0, 4).toString("ascii");
  if (magic !== "TPW7") throw new Error(`Invalid weight magic: ${magic}`);
  const hdrLen = binBuf.readUInt32LE(4);
  const meta = JSON.parse(binBuf.subarray(8, 8 + hdrLen).toString("utf8"));
  const payloadOffset = (8 + hdrLen + 15) & ~15;
  const payload = binBuf.subarray(payloadOffset);

  const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes));
  const mem = inst.exports.memory;
  const align = layout.alignment || 16;
  const alignUp = (x) => (x + align - 1) & ~(align - 1);
  const heapBase = inst.exports.__heap_base ? Number(inst.exports.__heap_base.value) : 65536;
  const arenaPtr = alignUp(heapBase);
  const need = arenaPtr + layout.total_bytes + 65536;
  if (need > mem.buffer.byteLength) {
    mem.grow(Math.ceil((need - mem.buffer.byteLength) / 65536));
  }

  const memU8 = new Uint8Array(mem.buffer);
  memU8.fill(0, arenaPtr, arenaPtr + layout.total_bytes);
  for (const w of meta.weights) {
    const off = layout.offsets[w.name];
    if (off === undefined) throw new Error(`Weight ${w.name} missing in arena layout`);
    memU8.set(payload.subarray(w.src, w.src + w.nbytes), arenaPtr + off);
  }

  const tokenIdsPtr = arenaPtr + layout.offsets.token_ids;
  const probsPtr = arenaPtr + layout.offsets.probs;
  const fn = inst.exports[layout.entry_name || "classify_finbert_w7"];

  function score(headline, keepCap = KEEP_K) {
    const ids = tokenizeWordPiece(headline, vocab, MAX_TOKENS);
    const T = ids.length;
    const keepK = Math.min(T, keepCap);
    new Int32Array(mem.buffer, tokenIdsPtr, T).set(ids);
    fn(arenaPtr, 0, T, keepK);
    const probs = Array.from(new Float32Array(mem.buffer, probsPtr, 3));
    let best = 0;
    if (probs[1] > probs[best]) best = 1;
    if (probs[2] > probs[best]) best = 2;
    return {
      headline,
      tokens: T,
      pruned_to: keepK,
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
  `TapePulse Zero-Glue V8 Engine | wasm=${(eng.wasmBytes / 1024).toFixed(2)} KiB | weights=${(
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
for (let i = 0; i < 10; i++) eng.score(samples[0]);
const iters = 30;
for (const s of [samples[0], samples[2], samples[4]]) {
  const t0 = performance.now();
  let last;
  for (let i = 0; i < iters; i++) last = eng.score(s);
  const dt = (performance.now() - t0) / iters;
  console.log(`  Latency T=${last.tokens} (pruned ${last.pruned_to}): ${dt.toFixed(2)} ms/headline`);
}
