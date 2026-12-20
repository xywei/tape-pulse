#!/usr/bin/env node
/**
 * Fetch live market-news RSS headlines, score them locally via TapePulse's exact
 * W7A8 Relaxed-SIMD Wasm binary in Node V8, and seed Cloudflare D1.
 *
 * Usage:
 *   node scripts/seed_d1.mjs --local  [--config worker/wrangler.toml] [--limit 40]
 *   node scripts/seed_d1.mjs --remote [--config worker/wrangler.deploy.toml] [--limit 40]
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const WORKER_DIR = path.join(ROOT, "worker");

const WASM_PATH = path.join(WORKER_DIR, "src", "finbert_l6_w7.wasm");
const WEIGHTS_PATH = path.join(WORKER_DIR, "public", "weights", "finbert_l6_w7.bin");
const VOCAB_PATH = path.join(WORKER_DIR, "public", "weights", "vocab.json");

const LABELS = ["negative", "neutral", "positive"];
const FEEDS = [
  "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",
  "https://feeds.bloomberg.com/markets/news.rss",
  "https://feeds.bloomberg.com/technology/news.rss",
  "https://feeds.content.dowjones.io/public/rss/mw_marketpulse",
];

function parseArgs(argv) {
  const args = { remote: false, limit: 40, config: path.join(WORKER_DIR, "wrangler.toml"), db: "tape-pulse-db" };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--remote") args.remote = true;
    else if (argv[i] === "--local") args.remote = false;
    else if (argv[i] === "--limit") args.limit = parseInt(argv[++i], 10);
    else if (argv[i] === "--config") args.config = path.resolve(argv[++i]);
    else if (argv[i] === "--db") args.db = argv[++i];
  }
  return args;
}

function decodeEntities(str) {
  return str
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/&#x([0-9a-fA-F]+);/g, (_, h) => String.fromCharCode(parseInt(h, 16)))
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function inferSource(feedUrl) {
  const u = new URL(feedUrl);
  const host = u.hostname.toLowerCase();
  const p = u.pathname.toLowerCase();
  if (host.includes("bloomberg")) return p.includes("tech") ? "Bloomberg Tech" : "Bloomberg";
  if (p.includes("wsj") || p.includes("rssmarkets")) return "WSJ Markets";
  if (host.includes("dowjones") || host.includes("marketwatch")) return "MarketWatch";
  if (host.includes("cnbc")) return "CNBC";
  return host.replace(/^www\./, "");
}

function parseRssItems(xml, feedUrl) {
  const source = inferSource(feedUrl);
  const items = [];
  const itemRe = /<item\b[^>]*>([\s\S]*?)<\/item>/gi;
  let m;
  while ((m = itemRe.exec(xml)) !== null) {
    const block = m[1];
    const tm = /<title\b[^>]*>([\s\S]*?)<\/title>/i.exec(block);
    const lm = /<link\b[^>]*>([\s\S]*?)<\/link>/i.exec(block);
    if (!tm || !lm) continue;
    const title = decodeEntities(tm[1]);
    const url = decodeEntities(lm[1]);
    if (!title || title.length < 12 || !url.startsWith("http")) continue;
    const pm = /<pubDate\b[^>]*>([\s\S]*?)<\/pubDate>/i.exec(block);
    let publishedAt = null;
    if (pm) {
      const parsed = Date.parse(decodeEntities(pm[1]));
      if (!Number.isNaN(parsed)) publishedAt = new Date(parsed).toISOString();
    }
    items.push({ url, title, source, published_at: publishedAt });
  }
  return items;
}

function tokenizeWordPiece(text, vocab, maxTokens = 28) {
  const clean = text
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/([!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~])/g, " $1 ")
    .trim();
  const words = clean ? clean.split(/\s+/) : [];
  const ids = [101];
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
      ids.push(100);
    } else {
      for (const s of sub) {
        if (ids.length >= maxTokens - 1) break;
        ids.push(s);
      }
    }
  }
  ids.push(102);
  return ids;
}

function loadWasmEngine() {
  const wasmBytes = fs.readFileSync(WASM_PATH);
  const binBuf = fs.readFileSync(WEIGHTS_PATH);
  const vocab = JSON.parse(fs.readFileSync(VOCAB_PATH, "utf8"));

  const hdrLen = binBuf.readUInt32LE(4);
  const meta = JSON.parse(binBuf.subarray(8, 8 + hdrLen).toString("utf8"));
  const payload = binBuf.subarray((8 + hdrLen + 15) & ~15);

  const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes));
  const mem = inst.exports.memory;
  const [nLayers, dim, hidden] = meta.cfg;
  const maxT = 64;
  const baseOff = 65536;
  const need = baseOff + payload.byteLength + 2 * 1024 * 1024;
  if (need > mem.buffer.byteLength) mem.grow(Math.ceil((need - mem.buffer.byteLength) / 65536));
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

  return (headline) => {
    const ids = tokenizeWordPiece(headline, vocab, 28);
    const T = ids.length;
    const pruneLayer = T > 16 ? 2 : -1;
    const pruneKeep = T > 22 ? 14 : T > 16 ? 16 : 0;
    new Int32Array(mem.buffer, tokPtr, T).set(ids);
    inst.exports.classify_finbert_w7(
      tokPtr, T, nLayers, pruneLayer, pruneKeep, -1, 0, cfgPtr, meta.ln_eps, wsPtr, layersPtr
    );
    const p = Array.from(new Float32Array(mem.buffer, probsPtr, 3));
    let best = 0;
    if (p[1] > p[best]) best = 1;
    if (p[2] > p[best]) best = 2;
    return {
      label: LABELS[best],
      score: Math.round(100 * (p[2] - p[0])),
      p_pos: +p[2].toFixed(4),
      p_neg: +p[0].toFixed(4),
      p_neu: +p[1].toFixed(4),
      tokens: T,
      pruned_to: pruneKeep || T,
    };
  };
}

function sqlStr(v) {
  if (v === null || v === undefined) return "NULL";
  return `'${String(v).replace(/'/g, "''")}'`;
}

async function main() {
  const args = parseArgs(process.argv);
  const seen = new Set();
  const items = [];

  for (const feedUrl of FEEDS) {
    try {
      const resp = await fetch(feedUrl, {
        headers: { "User-Agent": "TapePulseSeed/1.0", Accept: "application/rss+xml, text/xml" },
        signal: AbortSignal.timeout(8000),
      });
      if (!resp.ok) continue;
      const xml = await resp.text();
      for (const it of parseRssItems(xml, feedUrl)) {
        if (seen.has(it.url)) continue;
        seen.add(it.url);
        items.push(it);
      }
    } catch (err) {
      console.warn(`Feed fetch skipped (${feedUrl}): ${err.message}`);
    }
  }

  items.sort((a, b) => Date.parse(b.published_at || 0) - Date.parse(a.published_at || 0));
  const selected = items.slice(0, args.limit);
  if (selected.length === 0) {
    throw new Error("No RSS headlines fetched to seed D1");
  }

  const scoreFn = loadWasmEngine();
  const fetchedAt = new Date().toISOString();
  const sqlLines = [];
  for (const it of selected) {
    const r = scoreFn(it.title);
    sqlLines.push(
      `INSERT OR IGNORE INTO headlines (url, title, source, published_at, fetched_at, label, score, p_pos, p_neg, p_neu, tokens, pruned_to, status) VALUES (${sqlStr(it.url)}, ${sqlStr(it.title)}, ${sqlStr(it.source)}, ${sqlStr(it.published_at)}, ${sqlStr(fetchedAt)}, ${sqlStr(r.label)}, ${r.score}, ${r.p_pos}, ${r.p_neg}, ${r.p_neu}, ${r.tokens}, ${r.pruned_to}, 'scored');`
    );
  }

  const tmpSql = path.join(os.tmpdir(), `tape_pulse_seed_${Date.now()}.sql`);
  fs.writeFileSync(tmpSql, sqlLines.join("\n") + "\n", "utf8");
  try {
    const wArgs = [
      "d1",
      "execute",
      args.db,
      args.remote ? "--remote" : "--local",
      ...(args.remote ? ["--yes"] : []),
      "--config",
      args.config,
      "--file",
      tmpSql,
    ];
    execFileSync("wrangler", wArgs, {
      cwd: WORKER_DIR,
      stdio: "inherit",
      env: { ...process.env, WRANGLER_HIDE_BANNER: "true" },
    });
    console.log(`Seeded ${selected.length} scored market headlines into ${args.db} (${args.remote ? "remote" : "local"}).`);
  } finally {
    fs.rmSync(tmpSql, { force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
