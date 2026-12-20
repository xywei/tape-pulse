import finbertWasm from "./finbert_l6_w7.wasm";

const LABELS = ["negative", "neutral", "positive"];
const MODEL_TAG = "distilled-minilm-l6-w7a8";
const MAX_TOKENS = 28;
const MAX_T_BUF = 64;

const DEFAULT_FEEDS = [
  "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",
  "https://feeds.bloomberg.com/markets/news.rss",
  "https://feeds.bloomberg.com/technology/news.rss",
  "https://feeds.content.dowjones.io/public/rss/mw_marketpulse",
];

let enginePromise = null;

// {{{ 1. Wasm Relaxed-SIMD Engine + WordPiece Tokenizer

function tokenizeWordPiece(text, vocab, maxTokens = MAX_TOKENS) {
  const clean = text
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/([!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~])/g, " $1 ")
    .trim();
  const words = clean ? clean.split(/\s+/) : [];
  const ids = [101]; // [CLS]
  for (let wi = 0; wi < words.length; wi++) {
    if (ids.length >= maxTokens - 1) break;
    const w = words[wi];
    const direct = vocab[w];
    if (direct !== undefined) {
      ids.push(direct);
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
        const tid = vocab[piece];
        if (tid !== undefined) {
          found = tid;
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
      for (let si = 0; si < sub.length; si++) {
        if (ids.length >= maxTokens - 1) break;
        ids.push(sub[si]);
      }
    }
  }
  ids.push(102); // [SEP]
  return ids;
}

async function initEngine(env) {
  const [binResp, vocabResp] = await Promise.all([
    env.ASSETS.fetch(new Request("https://assets.local/weights/finbert_l6_w7.bin")),
    env.ASSETS.fetch(new Request("https://assets.local/weights/vocab.json")),
  ]);
  if (!binResp.ok) throw new Error(`Failed to load weights (${binResp.status})`);
  if (!vocabResp.ok) throw new Error(`Failed to load vocab (${vocabResp.status})`);

  const [binAb, vocab] = await Promise.all([binResp.arrayBuffer(), vocabResp.json()]);
  const binU8 = new Uint8Array(binAb);
  const dv = new DataView(binAb);
  if (
    binU8[0] !== 0x54 || // 'T'
    binU8[1] !== 0x50 || // 'P'
    binU8[2] !== 0x57 || // 'W'
    binU8[3] !== 0x37 // '7'
  ) {
    throw new Error("Invalid TPW7 weight binary header");
  }
  const hdrLen = dv.getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(binU8.subarray(8, 8 + hdrLen)));
  const payloadOff = (8 + hdrLen + 15) & ~15;
  const payload = binU8.subarray(payloadOff);

  const inst = new WebAssembly.Instance(finbertWasm);
  const mem = inst.exports.memory;
  const [nLayers, dim, hidden] = meta.cfg;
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
  const tokPtr = alloc(MAX_T_BUF * 4);
  const logitsPtr = alloc(16);
  const probsPtr = alloc(16);
  const ws = new Int32Array(mem.buffer, wsPtr, 32);
  ws[0] = baseOff + meta.we_q;
  ws[1] = baseOff + meta.we_s;
  ws[2] = baseOff + meta.pos_emb;
  ws[3] = baseOff + meta.tok_type0;
  ws[4] = baseOff + meta.eln_w;
  ws[5] = baseOff + meta.eln_b;
  ws[6] = alloc(MAX_T_BUF * dim * 4);
  ws[7] = alloc(MAX_T_BUF * dim * 4);
  ws[8] = alloc(MAX_T_BUF * 3 * dim * 4);
  ws[9] = alloc(MAX_T_BUF * dim * 4);
  ws[10] = alloc(MAX_T_BUF * dim * 4);
  ws[11] = alloc(MAX_T_BUF * hidden * 4);
  ws[12] = alloc(MAX_T_BUF * hidden);
  ws[13] = alloc(MAX_T_BUF * 4);
  ws[14] = alloc(MAX_T_BUF * 4);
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

  return {
    inst,
    mem,
    vocab,
    nLayers,
    lnEps: meta.ln_eps,
    cfgPtr,
    layersPtr,
    wsPtr,
    tokPtr,
    probsPtr,
    memMb: +(mem.buffer.byteLength / 1048576).toFixed(2),
  };
}

function getEngine(env) {
  if (!enginePromise) {
    enginePromise = initEngine(env).catch((err) => {
      enginePromise = null;
      throw err;
    });
  }
  return enginePromise;
}

function scoreHeadline(eng, headline) {
  const ids = tokenizeWordPiece(headline, eng.vocab, MAX_TOKENS);
  const T = ids.length;
  // Adaptive pruning for strict <= 10 ms Cloudflare Free Plan CPU across edge PoPs
  const pruneLayer = T > 14 ? 2 : -1;
  const pruneKeep = T > 14 ? 14 : 0;

  new Int32Array(eng.mem.buffer, eng.tokPtr, T).set(ids);
  eng.inst.exports.classify_finbert_w7(
    eng.tokPtr,
    T,
    eng.nLayers,
    pruneLayer,
    pruneKeep,
    -1,
    0,
    eng.cfgPtr,
    eng.lnEps,
    eng.wsPtr,
    eng.layersPtr
  );
  const p = new Float32Array(eng.mem.buffer, eng.probsPtr, 3);
  const pNeg = p[0],
    pNeu = p[1],
    pPos = p[2];
  let best = 0;
  if (pNeu > p[best]) best = 1;
  if (pPos > p[best]) best = 2;
  const score = Math.round(100 * (pPos - pNeg));
  return {
    headline,
    label: LABELS[best],
    score,
    probs: {
      positive: +pPos.toFixed(4),
      neutral: +pNeu.toFixed(4),
      negative: +pNeg.toFixed(4),
    },
    tokens: T,
    pruned_to: pruneKeep || T,
    model: MODEL_TAG,
  };
}

// }}}

// {{{ 2. Lightweight RSS Feed Parser (Zero External Dependencies)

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
  try {
    const u = new URL(feedUrl);
    const host = u.hostname.toLowerCase();
    const path = u.pathname.toLowerCase();
    if (host.includes("bloomberg")) return path.includes("tech") ? "Bloomberg Tech" : "Bloomberg";
    if (path.includes("wsj") || path.includes("rssmarkets")) return "WSJ Markets";
    if (host.includes("dowjones") || host.includes("marketwatch")) return "MarketWatch";
    if (host.includes("cnbc")) return "CNBC";
    if (host.includes("reuters")) return "Reuters";
    return host.replace(/^www\./, "");
  } catch {
    return "Market News";
  }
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

function getConfiguredFeeds(env) {
  const raw = env.NEWS_FEED_URLS || "";
  const list = raw
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.startsWith("http"));
  return list.length > 0 ? list : DEFAULT_FEEDS;
}

// }}}

// {{{ 3. D1 Read/Write Helpers

async function handleGetHeadlines(request, env) {
  const url = new URL(request.url);
  const limit = Math.max(1, Math.min(200, parseInt(url.searchParams.get("limit") || "100", 10) || 100));
  const rawLabel = (url.searchParams.get("label") || "").toLowerCase();
  const labelMap = { bullish: "positive", bearish: "negative", positive: "positive", negative: "negative", neutral: "neutral" };
  const label = labelMap[rawLabel] || null;

  const listQuery = label
    ? env.DB.prepare(
        `SELECT id, url, title, source, published_at, fetched_at, label, score, p_pos, p_neg, p_neu, tokens, pruned_to
         FROM headlines
         WHERE status = 'scored' AND label = ?
         ORDER BY COALESCE(published_at, fetched_at) DESC, id DESC
         LIMIT ?`
      ).bind(label, limit)
    : env.DB.prepare(
        `SELECT id, url, title, source, published_at, fetched_at, label, score, p_pos, p_neg, p_neu, tokens, pruned_to
         FROM headlines
         WHERE status = 'scored'
         ORDER BY COALESCE(published_at, fetched_at) DESC, id DESC
         LIMIT ?`
      ).bind(limit);

  const statsQuery = env.DB.prepare(
    `SELECT
       SUM(CASE WHEN status = 'scored' THEN 1 ELSE 0 END) AS total_scored,
       SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending_count,
       SUM(CASE WHEN status = 'scored' AND label = 'positive' THEN 1 ELSE 0 END) AS bullish,
       SUM(CASE WHEN status = 'scored' AND label = 'neutral' THEN 1 ELSE 0 END) AS neutral,
       SUM(CASE WHEN status = 'scored' AND label = 'negative' THEN 1 ELSE 0 END) AS bearish,
       AVG(CASE WHEN status = 'scored' THEN score END) AS avg_score,
       MAX(fetched_at) AS last_updated
     FROM headlines`
  );

  const [listRes, statsRow] = await Promise.all([listQuery.all(), statsQuery.first()]);
  const totalScored = Number(statsRow?.total_scored || 0);
  return Response.json(
    {
      stats: {
        avg_score: totalScored > 0 ? Math.round(Number(statsRow.avg_score || 0)) : 0,
        bullish: Number(statsRow?.bullish || 0),
        neutral: Number(statsRow?.neutral || 0),
        bearish: Number(statsRow?.bearish || 0),
        total_scored: totalScored,
        pending_count: Number(statsRow?.pending_count || 0),
        last_updated: statsRow?.last_updated || null,
      },
      headlines: listRes.results || [],
    },
    {
      headers: {
        "Cache-Control": "public, max-age=15",
      },
    }
  );
}

async function handlePostScore(request, env) {
  let body;
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Expected JSON body { headline: string }" }, { status: 400 });
  }
  const headline = typeof body?.headline === "string" ? body.headline.trim() : "";
  if (!headline) {
    return Response.json({ error: "Field 'headline' must be a non-empty string" }, { status: 400 });
  }
  if (headline.length > 512) {
    return Response.json({ error: "Headline too long (max 512 characters)" }, { status: 400 });
  }
  // Strictly stateless in-memory Wasm scoring — ZERO D1 writes!
  const eng = await getEngine(env);
  const result = scoreHeadline(eng, headline);
  return Response.json({
    ...result,
    persisted: false,
    colo: (request.cf && request.cf.colo) || "EDGE",
  });
}

async function runScheduledTick(env) {
  const feeds = getConfiguredFeeds(env);
  const minuteBucket = Math.floor(Date.now() / 60000);
  const selectedFeeds =
    feeds.length <= 2
      ? feeds
      : [feeds[minuteBucket % feeds.length], feeds[(minuteBucket + 1) % feeds.length]];

  const fetchedAt = new Date().toISOString();
  const seen = new Set();
  const candidates = [];
  const feedStats = [];

  await Promise.all(
    selectedFeeds.map(async (feedUrl) => {
      try {
        const resp = await fetch(feedUrl, {
          headers: {
            "User-Agent": "Mozilla/5.0 (compatible; TapePulse/1.0; +https://developers.cloudflare.com/workers/)",
            Accept: "application/rss+xml, application/xml, text/xml",
          },
          signal: AbortSignal.timeout(4000),
        });
        if (!resp.ok) {
          feedStats.push({ src: inferSource(feedUrl), status: resp.status, n: 0 });
          return;
        }
        const xml = await resp.text();
        const parsed = parseRssItems(xml, feedUrl);
        feedStats.push({ src: inferSource(feedUrl), status: resp.status, n: parsed.length });
        for (const item of parsed) {
          if (seen.has(item.url)) continue;
          seen.add(item.url);
          candidates.push(item);
        }
      } catch (err) {
        feedStats.push({ src: inferSource(feedUrl), err: String(err?.message || err) });
      }
    })
  );

  // Filter out recently seen URLs before capping batch insert to 25 rows (< 0.5 ms CPU)
  let inserted = 0;
  if (candidates.length > 0) {
    const existingRes = await env.DB.prepare(
      `SELECT url FROM headlines ORDER BY id DESC LIMIT 250`
    ).all();
    const existing = new Set((existingRes.results || []).map((r) => r.url));
    const fresh = candidates.filter((c) => !existing.has(c.url)).slice(0, 25);
    if (fresh.length > 0) {
      const insertStmt = env.DB.prepare(
        `INSERT OR IGNORE INTO headlines (url, title, source, published_at, fetched_at, status)
         VALUES (?, ?, ?, ?, ?, 'pending')`
      );
      await env.DB.batch(
        fresh.map((c) => insertStmt.bind(c.url, c.title, c.source, c.published_at, fetchedAt))
      );
      inserted = fresh.length;
    }
  }

  // Pop at most 1 newest pending headline and score via Wasm (<= 10 ms Free Plan budget)
  const pending = await env.DB.prepare(
    `SELECT id, title FROM headlines WHERE status = 'pending' ORDER BY id DESC LIMIT 1`
  ).first();

  let scoredId = null;
  if (pending) {
    const eng = await getEngine(env);
    const res = scoreHeadline(eng, pending.title);
    await env.DB.prepare(
      `UPDATE headlines
       SET label = ?, score = ?, p_pos = ?, p_neg = ?, p_neu = ?, tokens = ?, pruned_to = ?, status = 'scored'
       WHERE id = ?`
    )
      .bind(
        res.label,
        res.score,
        res.probs.positive,
        res.probs.negative,
        res.probs.neutral,
        res.tokens,
        res.pruned_to,
        pending.id
      )
      .run();
    scoredId = pending.id;
  }
  console.log(JSON.stringify({ cron_tick: true, feeds: feedStats, inserted, scored_id: scoredId }));
}

// }}}

// {{{ 4. Editorial Dark-Slate TapePulse UI (Zero Framework Bloat)

const UI_HTML = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TapePulse — Sub-10ms Edge Market Headline Sentiment</title>
  <style>
    :root {
      --bg: #0b1018;
      --surface: #121926;
      --surface-2: #172030;
      --border: #243044;
      --text: #e6edf6;
      --muted: #8b9bb4;
      --bull: #10b981;
      --bull-bg: rgba(16, 185, 129, 0.14);
      --neu: #94a3b8;
      --neu-bg: rgba(148, 163, 184, 0.14);
      --bear: #f43f5e;
      --bear-bg: rgba(244, 63, 94, 0.14);
      --accent: #38bdf8;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: radial-gradient(1200px 600px at 15% -10%, rgba(56, 189, 248, 0.08), transparent),
                  radial-gradient(900px 500px at 85% -15%, rgba(16, 185, 129, 0.06), transparent),
                  var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.5;
      min-height: 100vh;
    }
    .wrap { max-width: 1120px; margin: 0 auto; padding: 24px 18px 48px; }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 14px; padding-bottom: 18px; border-bottom: 1px solid var(--border);
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .logo {
      width: 38px; height: 38px; border-radius: 10px;
      background: linear-gradient(135deg, #0ea5e9, #10b981);
      display: grid; place-items: center; font-weight: 800; font-family: var(--mono);
      color: #061018; font-size: 16px; letter-spacing: -0.5px;
      box-shadow: 0 4px 18px rgba(14, 165, 233, 0.25);
    }
    h1 { margin: 0; font-size: 21px; font-weight: 700; letter-spacing: -0.02em; }
    .subtitle { margin: 2px 0 0; font-size: 12.5px; color: var(--muted); }
    .live-pill {
      display: inline-flex; align-items: center; gap: 8px;
      font-size: 12px; color: var(--muted); font-family: var(--mono);
      background: var(--surface); border: 1px solid var(--border);
      padding: 6px 12px; border-radius: 999px;
    }
    .dot {
      width: 8px; height: 8px; border-radius: 50%; background: var(--bull);
      box-shadow: 0 0 10px var(--bull); animation: pulse 2.2s infinite;
    }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }

    .kpi-grid {
      display: grid; grid-template-columns: 1.35fr 1.35fr 0.75fr 0.75fr;
      gap: 14px; margin-top: 20px;
    }
    @media (max-width: 860px) { .kpi-grid { grid-template-columns: 1fr 1fr; } }
    @media (max-width: 520px) { .kpi-grid { grid-template-columns: 1fr; } }

    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 14px; padding: 16px 18px;
    }
    .kpi-label {
      font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;
      color: var(--muted); font-weight: 600;
    }
    .pulse-row { display: flex; align-items: baseline; gap: 10px; margin-top: 6px; }
    .pulse-val { font-size: 30px; font-weight: 800; font-family: var(--mono); letter-spacing: -0.03em; }
    .gauge-track {
      position: relative; height: 8px; border-radius: 999px; margin-top: 10px;
      background: linear-gradient(90deg, var(--bear) 0%, #334155 50%, var(--bull) 100%);
    }
    .gauge-thumb {
      position: absolute; top: -4px; width: 4px; height: 16px; border-radius: 3px;
      background: #fff; box-shadow: 0 0 8px rgba(255,255,255,0.85);
      transform: translateX(-50%); transition: left 0.4s ease;
    }
    .gauge-ticks {
      display: flex; justify-content: space-between; font-size: 10px;
      font-family: var(--mono); color: var(--muted); margin-top: 4px;
    }
    .ratio-bar {
      display: flex; height: 10px; border-radius: 999px; overflow: hidden;
      background: #1e293b; margin-top: 12px; gap: 2px;
    }
    .ratio-legend {
      display: flex; justify-content: space-between; gap: 8px; margin-top: 10px;
      font-size: 12px; font-family: var(--mono);
    }
    .kpi-big { font-size: 28px; font-weight: 800; font-family: var(--mono); margin-top: 8px; }
    .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 4px; }

    .scorer { margin-top: 18px; }
    .scorer-head {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 8px; margin-bottom: 12px;
    }
    .scorer-head h2 { margin: 0; font-size: 15px; font-weight: 700; }
    .stateless-tag {
      font-size: 11px; font-family: var(--mono); color: var(--accent);
      background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.25);
      padding: 3px 9px; border-radius: 999px;
    }
    .input-row { display: flex; gap: 10px; }
    @media (max-width: 600px) { .input-row { flex-direction: column; } }
    input[type="text"] {
      flex: 1; background: var(--bg); color: var(--text);
      border: 1px solid var(--border); border-radius: 10px;
      padding: 11px 14px; font-size: 14px; outline: none; transition: border-color 0.15s;
    }
    input[type="text"]:focus { border-color: var(--accent); }
    button.primary {
      background: linear-gradient(135deg, #0ea5e9, #10b981); color: #051018;
      border: 0; border-radius: 10px; padding: 11px 20px;
      font-weight: 700; font-size: 13.5px; cursor: pointer; white-space: nowrap;
      transition: transform 0.1s, opacity 0.15s;
    }
    button.primary:hover { opacity: 0.92; }
    button.primary:disabled { opacity: 0.5; cursor: wait; }
    .samples { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .sample-btn {
      background: var(--surface-2); color: var(--muted);
      border: 1px solid var(--border); border-radius: 8px;
      padding: 5px 10px; font-size: 12px; cursor: pointer; text-align: left;
      transition: border-color 0.15s, color 0.15s;
    }
    .sample-btn:hover { border-color: var(--accent); color: var(--text); }

    .score-result {
      margin-top: 14px; padding: 14px 16px; border-radius: 12px;
      background: var(--bg); border: 1px solid var(--border);
      display: none; grid-template-columns: auto 1fr; gap: 18px; align-items: center;
    }
    .score-result.show { display: grid; }
    @media (max-width: 640px) { .score-result { grid-template-columns: 1fr; } }
    .dial-box { text-align: center; min-width: 116px; }
    .dial-score { font-size: 32px; font-weight: 800; font-family: var(--mono); line-height: 1.1; }
    .prob-rows { display: grid; gap: 7px; }
    .prob-row { display: grid; grid-template-columns: 68px 1fr 48px; gap: 10px; align-items: center; font-size: 12px; font-family: var(--mono); }
    .prob-track { height: 7px; border-radius: 999px; background: #1e293b; overflow: hidden; }
    .prob-fill { height: 100%; border-radius: 999px; transition: width 0.35s ease; }
    .meta-note { margin-top: 8px; font-size: 11.5px; font-family: var(--mono); color: var(--muted); }

    .badge {
      display: inline-block; padding: 2px 9px; border-radius: 999px;
      font-size: 11px; font-weight: 700; font-family: var(--mono);
      letter-spacing: 0.04em; text-transform: uppercase;
    }
    .badge.positive { color: var(--bull); background: var(--bull-bg); border: 1px solid rgba(16,185,129,0.3); }
    .badge.neutral  { color: var(--neu);  background: var(--neu-bg);  border: 1px solid rgba(148,163,184,0.28); }
    .badge.negative { color: var(--bear); background: var(--bear-bg); border: 1px solid rgba(244,63,94,0.3); }

    .feed-controls {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; margin: 22px 0 12px;
    }
    .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
    .tab {
      background: var(--surface); color: var(--muted); border: 1px solid var(--border);
      padding: 6px 13px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
      cursor: pointer; transition: all 0.15s;
    }
    .tab.active { background: var(--text); color: var(--bg); border-color: var(--text); }
    .search-box { max-width: 280px; width: 100%; }

    .feed { display: grid; gap: 10px; }
    .item {
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
      padding: 13px 16px; display: grid; grid-template-columns: 76px 1fr auto;
      gap: 14px; align-items: center; transition: border-color 0.15s;
    }
    .item:hover { border-color: #364764; }
    @media (max-width: 640px) { .item { grid-template-columns: 64px 1fr; } .item-right { grid-column: 1 / -1; } }
    .score-chip {
      text-align: center; padding: 7px 6px; border-radius: 10px;
      font-family: var(--mono); font-weight: 800; font-size: 16px;
    }
    .score-chip.positive { color: var(--bull); background: var(--bull-bg); }
    .score-chip.neutral  { color: var(--neu);  background: var(--neu-bg); }
    .score-chip.negative { color: var(--bear); background: var(--bear-bg); }
    .item-title {
      color: var(--text); text-decoration: none; font-weight: 600; font-size: 14.5px;
      display: block;
    }
    .item-title:hover { color: var(--accent); }
    .item-meta {
      display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
      margin-top: 5px; font-size: 11.5px; color: var(--muted); font-family: var(--mono);
    }
    .mini-probs { display: flex; width: 88px; height: 5px; border-radius: 999px; overflow: hidden; background: #1e293b; }
    .empty { text-align: center; padding: 36px; color: var(--muted); font-size: 14px; }
    footer {
      margin-top: 34px; padding-top: 16px; border-top: 1px solid var(--border);
      text-align: center; font-size: 12px; color: var(--muted); font-family: var(--mono);
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <div class="logo">TP</div>
        <div>
          <h1>TapePulse</h1>
          <p class="subtitle">Sub-10ms Edge Market Headline Sentiment · Powered by Loopty Wasm Relaxed SIMD</p>
        </div>
      </div>
      <div class="live-pill">
        <span class="dot"></span>
        <span id="refresh-status">Live feed · auto-refresh 60s</span>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="card">
        <div class="kpi-label">Live Market Sentiment Pulse</div>
        <div class="pulse-row">
          <span class="pulse-val" id="kpi-pulse">--</span>
          <span class="badge neutral" id="kpi-pulse-badge">LOADING</span>
        </div>
        <div class="gauge-track"><div class="gauge-thumb" id="gauge-thumb" style="left:50%"></div></div>
        <div class="gauge-ticks"><span>-100 Bearish</span><span>0 Neutral</span><span>+100 Bullish</span></div>
      </div>

      <div class="card">
        <div class="kpi-label">Sentiment Split</div>
        <div class="ratio-bar">
          <div id="bar-bull" style="background:var(--bull);width:33%"></div>
          <div id="bar-neu"  style="background:var(--neu);width:34%"></div>
          <div id="bar-bear" style="background:var(--bear);width:33%"></div>
        </div>
        <div class="ratio-legend">
          <span style="color:var(--bull)">Bull <strong id="cnt-bull">0</strong></span>
          <span style="color:var(--neu)">Neu <strong id="cnt-neu">0</strong></span>
          <span style="color:var(--bear)">Bear <strong id="cnt-bear">0</strong></span>
        </div>
      </div>

      <div class="card">
        <div class="kpi-label">Scored / Queue</div>
        <div class="kpi-big"><span id="cnt-scored">0</span></div>
        <div class="kpi-sub"><span id="cnt-pending">0</span> pending in cron queue</div>
      </div>

      <div class="card">
        <div class="kpi-label">Last Updated</div>
        <div class="kpi-big" id="kpi-updated" style="font-size:19px;margin-top:12px">--</div>
        <div class="kpi-sub">1-min edge worker cron</div>
      </div>
    </section>

    <section class="card scorer">
      <div class="scorer-head">
        <h2>Score Any Headline</h2>
        <span class="stateless-tag">POST /api/score · Stateless · Zero DB writes</span>
      </div>
      <form id="score-form" class="input-row">
        <input id="headline-input" type="text" maxlength="512" placeholder="Paste any market headline to score live on the edge..." required />
        <button id="score-btn" class="primary" type="submit">Score Headline</button>
      </form>
      <div class="samples">
        <button type="button" class="sample-btn" data-text="NVIDIA beats Q4 revenue expectations by 18% and raises full-year guidance sharply.">Sample: Earnings Beat</button>
        <button type="button" class="sample-btn" data-text="Regional bank warns of surging commercial real estate defaults and slashes dividend.">Sample: Credit Warning</button>
        <button type="button" class="sample-btn" data-text="The Fed is rethinking how it signals interest rates ahead of next month's policy meeting.">Sample: Macro Policy</button>
      </div>
      <div id="score-result" class="score-result">
        <div class="dial-box">
          <div id="res-score" class="dial-score">+0</div>
          <div style="margin-top:6px"><span id="res-badge" class="badge neutral">NEUTRAL</span></div>
        </div>
        <div>
          <div class="prob-rows">
            <div class="prob-row">
              <span style="color:var(--bull)">Bullish</span>
              <div class="prob-track"><div id="p-pos-bar" class="prob-fill" style="background:var(--bull);width:0%"></div></div>
              <span id="p-pos-val">0.0%</span>
            </div>
            <div class="prob-row">
              <span style="color:var(--neu)">Neutral</span>
              <div class="prob-track"><div id="p-neu-bar" class="prob-fill" style="background:var(--neu);width:0%"></div></div>
              <span id="p-neu-val">0.0%</span>
            </div>
            <div class="prob-row">
              <span style="color:var(--bear)">Bearish</span>
              <div class="prob-track"><div id="p-neg-bar" class="prob-fill" style="background:var(--bear);width:0%"></div></div>
              <span id="p-neg-val">0.0%</span>
            </div>
          </div>
          <div id="res-meta" class="meta-note"></div>
        </div>
      </div>
    </section>

    <section>
      <div class="feed-controls">
        <div class="tabs" id="filter-tabs">
          <button class="tab active" data-filter="all">All</button>
          <button class="tab" data-filter="positive">Bullish</button>
          <button class="tab" data-filter="neutral">Neutral</button>
          <button class="tab" data-filter="negative">Bearish</button>
        </div>
        <input id="search-input" class="search-box" type="text" placeholder="Filter headlines..." />
      </div>
      <div id="feed" class="feed"><div class="empty">Loading live scored market headlines...</div></div>
    </section>

    <footer>
      Loopty Wasm Relaxed SIMD (6.05 KiB gz) · Distilled 6L FinBERT (86.44% FPB) · 100% Cloudflare Free Plan
    </footer>
  </div>

  <script>
    const labelText = { positive: "BULLISH", neutral: "NEUTRAL", negative: "BEARISH" };
    let allItems = [];
    let activeFilter = "all";

    function fmtScore(n) { return n > 0 ? "+" + n : String(n); }
    function esc(s) {
      return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    }
    function relTime(iso) {
      if (!iso) return "--";
      const sec = Math.max(0, Math.floor((Date.now() - Date.parse(iso)) / 1000));
      if (sec < 60) return sec + "s ago";
      if (sec < 3600) return Math.floor(sec / 60) + "m ago";
      if (sec < 86400) return Math.floor(sec / 3600) + "h ago";
      return Math.floor(sec / 86400) + "d ago";
    }

    function renderFeed() {
      const q = document.getElementById("search-input").value.trim().toLowerCase();
      const filtered = allItems.filter((it) => {
        if (activeFilter !== "all" && it.label !== activeFilter) return false;
        if (q && !it.title.toLowerCase().includes(q) && !(it.source || "").toLowerCase().includes(q)) return false;
        return true;
      });
      const el = document.getElementById("feed");
      if (filtered.length === 0) {
        el.innerHTML = '<div class="empty">No matching scored headlines yet.</div>';
        return;
      }
      el.innerHTML = filtered.map((it) => {
        const lbl = it.label || "neutral";
        const sc = Number(it.score || 0);
        const pp = Math.round((it.p_pos || 0) * 100);
        const pn = Math.round((it.p_neu || 0) * 100);
        const pb = Math.round((it.p_neg || 0) * 100);
        return \`
          <article class="item">
            <div class="score-chip \${lbl}">\${fmtScore(sc)}</div>
            <div>
              <a class="item-title" href="\${esc(it.url)}" target="_blank" rel="noopener noreferrer">\${esc(it.title)}</a>
              <div class="item-meta">
                <span class="badge \${lbl}">\${labelText[lbl] || lbl}</span>
                <span>\${esc(it.source || "Market News")}</span>
                <span>·</span>
                <span>\${relTime(it.published_at || it.fetched_at)}</span>
                <span>·</span>
                <span>T=\${it.tokens || "?"}\${it.pruned_to && it.pruned_to < it.tokens ? "→" + it.pruned_to : ""}</span>
              </div>
            </div>
            <div class="item-right" title="Bullish \${pp}% · Neutral \${pn}% · Bearish \${pb}%">
              <div class="mini-probs">
                <div style="background:var(--bull);width:\${pp}%"></div>
                <div style="background:var(--neu);width:\${pn}%"></div>
                <div style="background:var(--bear);width:\${pb}%"></div>
              </div>
            </div>
          </article>\`;
      }).join("");
    }

    async function loadHeadlines() {
      try {
        const res = await fetch("/api/headlines?limit=100");
        const data = await res.json();
        const s = data.stats;
        allItems = data.headlines || [];

        const avg = s.avg_score || 0;
        const pulseEl = document.getElementById("kpi-pulse");
        const badgeEl = document.getElementById("kpi-pulse-badge");
        pulseEl.textContent = fmtScore(avg);
        const mood = avg >= 8 ? "positive" : avg <= -8 ? "negative" : "neutral";
        pulseEl.style.color = mood === "positive" ? "var(--bull)" : mood === "negative" ? "var(--bear)" : "var(--text)";
        badgeEl.className = "badge " + mood;
        badgeEl.textContent = labelText[mood];
        const pct = Math.max(0, Math.min(100, (avg + 100) / 2));
        document.getElementById("gauge-thumb").style.left = pct + "%";

        const tot = Math.max(1, s.total_scored);
        document.getElementById("bar-bull").style.width = ((s.bullish / tot) * 100) + "%";
        document.getElementById("bar-neu").style.width = ((s.neutral / tot) * 100) + "%";
        document.getElementById("bar-bear").style.width = ((s.bearish / tot) * 100) + "%";
        document.getElementById("cnt-bull").textContent = s.bullish;
        document.getElementById("cnt-neu").textContent = s.neutral;
        document.getElementById("cnt-bear").textContent = s.bearish;
        document.getElementById("cnt-scored").textContent = s.total_scored;
        document.getElementById("cnt-pending").textContent = s.pending_count;
        document.getElementById("kpi-updated").textContent = relTime(s.last_updated);
        renderFeed();
      } catch (err) {
        document.getElementById("feed").innerHTML = '<div class="empty">Unable to fetch headlines right now.</div>';
      }
    }

    async function submitScore(headline) {
      const btn = document.getElementById("score-btn");
      btn.disabled = true;
      btn.textContent = "Scoring...";
      const t0 = performance.now();
      try {
        const resp = await fetch("/api/score", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ headline }),
        });
        const data = await resp.json();
        const rtt = Math.round(performance.now() - t0);
        if (!resp.ok) throw new Error(data.error || "Scoring error");
        const box = document.getElementById("score-result");
        box.classList.add("show");
        const scEl = document.getElementById("res-score");
        scEl.textContent = fmtScore(data.score);
        scEl.style.color = data.label === "positive" ? "var(--bull)" : data.label === "negative" ? "var(--bear)" : "var(--text)";
        const bEl = document.getElementById("res-badge");
        bEl.className = "badge " + data.label;
        bEl.textContent = labelText[data.label] || data.label;

        const pPos = (data.probs.positive * 100).toFixed(1);
        const pNeu = (data.probs.neutral * 100).toFixed(1);
        const pNeg = (data.probs.negative * 100).toFixed(1);
        document.getElementById("p-pos-bar").style.width = pPos + "%";
        document.getElementById("p-neu-bar").style.width = pNeu + "%";
        document.getElementById("p-neg-bar").style.width = pNeg + "%";
        document.getElementById("p-pos-val").textContent = pPos + "%";
        document.getElementById("p-neu-val").textContent = pNeu + "%";
        document.getElementById("p-neg-val").textContent = pNeg + "%";
        document.getElementById("res-meta").textContent =
          "Tokens: " + data.tokens + (data.pruned_to < data.tokens ? " (pruned L2→" + data.pruned_to + ")" : "") +
          " · Edge PoP: " + (data.colo || "EDGE") +
          " · Round-trip: " + rtt + " ms · Stateless (not written to D1)";
      } catch (err) {
        alert(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Score Headline";
      }
    }

    document.getElementById("score-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const val = document.getElementById("headline-input").value.trim();
      if (val) submitScore(val);
    });
    document.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const text = btn.getAttribute("data-text");
        document.getElementById("headline-input").value = text;
        submitScore(text);
      });
    });
    document.querySelectorAll("#filter-tabs .tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll("#filter-tabs .tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        activeFilter = tab.getAttribute("data-filter");
        renderFeed();
      });
    });
    document.getElementById("search-input").addEventListener("input", renderFeed);

    loadHeadlines();
    setInterval(loadHeadlines, 60000);
  </script>
</body>
</html>`;

// }}}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/") {
      return new Response(UI_HTML, {
        headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "public, max-age=60" },
      });
    }
    if (request.method === "GET" && url.pathname === "/api/headlines") {
      return handleGetHeadlines(request, env);
    }
    if (request.method === "POST" && url.pathname === "/api/score") {
      return handlePostScore(request, env);
    }
    if (request.method === "GET" && url.pathname === "/health") {
      return Response.json({
        ok: true,
        service: "tape-pulse",
        model: MODEL_TAG,
        colo: (request.cf && request.cf.colo) || "EDGE",
      });
    }
    return new Response("Not Found", { status: 404 });
  },

  async scheduled(event, env, ctx) {
    ctx.waitUntil(runScheduledTick(env));
  },
};
