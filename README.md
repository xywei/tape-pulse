# TapePulse

**Sub-10ms Edge Market Headline Sentiment · Powered by Loopty Wasm Relaxed SIMD**

TapePulse is a self-contained real-time financial headline sentiment dashboard and API running **100% on the Cloudflare Workers Free Plan** — no GPU, no Workers AI neuron charges, no R2, no Durable Objects, and no external inference backend.

A distilled 6-layer `MiniLM-L6` FinBERT classifier (`22.7M` parameters, `86.44%` Financial PhraseBank held-out test accuracy / `85.09%` Macro-F1 / `92.48%` teacher agreement) is compiled by **Loopty** into a **`6.05 KiB` gzipped** (`23.21 KiB` raw) freestanding WebAssembly Relaxed-SIMD binary (`i32x4.relaxed_dot_i8x16_i7x16_add_s` + `f32x4.relaxed_madd`) paired with **`21.86 MiB`** of self-describing `W7A8` packed weights served free via Cloudflare Workers Static Assets (`< 25 MiB` cap) and cached in isolate RAM (`~23.9 MiB` linear memory << `128 MiB` Free cap).

## Architecture

```
Public RSS Feeds (WSJ Markets / Bloomberg / MarketWatch, configurable via NEWS_FEED_URLS)
        │  1-min Cron Trigger (* * * * *)
        ▼
Cloudflare Worker (tape-pulse, Free Plan <= 10 ms CPU/req)
  ├── Static CompiledWasm: worker/src/finbert_l6_w7.wasm (6.05 KiB gz)
  ├── Static Assets [assets]: finbert_l6_w7.bin (21.86 MiB) + vocab.json
  ├── D1 (tape-pulse-db): stores ingested + scored market headlines
  ├── GET  /               -> Dark-slate editorial TapePulse dashboard
  ├── GET  /api/headlines  -> Scored feed + aggregate pulse stats (D1 read)
  └── POST /api/score      -> Live on-demand headline scoring (ZERO D1 writes!)
```

### Cloudflare Free Plan Quota Math

| Resource | Free Plan Limit | TapePulse Usage |
| :--- | :--- | :--- |
| Worker bundle size | `3 MiB` gzipped | **`~10 KiB` gzipped** (`6.05 KiB` Wasm + JS UI) |
| Static Asset file size | `25 MiB` / file | **`21.86 MiB`** (`finbert_l6_w7.bin`) |
| Isolate RAM | `128 MiB` | **`~23.9 MiB`** linear Wasm memory |
| CPU time / request | `10 ms` | **`7–10 ms`** (adaptive `L2→16` / `L2→14` pruning) |
| Cron triggers | `1,440` ticks / day | `1` headline scored / min = `1,440` D1 updates / day (`1.4%` of `100k` free writes/day) |
| `POST /api/score` DB writes | `100,000` / day | **`0`** (strictly stateless in-memory Wasm) |

## Repository Layout

- `model/` — Loopty `@kernel` definitions, 5-pass model-surgery planner (`encoder_stack`, `prune_dead_slices`, `Schedule.quantize`, `Schedule.tile_waterfall`, `Pipeline.fit_budget`), Wasm Relaxed-SIMD compiler (`build_wasm.py`), and `TPW7` weight packer (`pack_w7a8.py`).
- `distill/` — Zero-leakage 70/10/20 Financial PhraseBank + teacher KL distillation script (`distill_finbert_l6.py`) and sanitized held-out evaluation & V8 parity metrics (`eval_results.json`).
- `bench/` — Node v24 V8 latency/accuracy benchmark (`bench_v8.mjs`) and live Cloudflare Worker endpoint verifier (`bench_cloudflare.py`).
- `worker/` — Cloudflare Worker (`src/index.js`, `src/finbert_l6_w7.wasm`), D1 schema (`schema.sql`), `wrangler.toml`, and pre-built weights (`public/weights/finbert_l6_w7.bin`, `vocab.json`).
- `scripts/seed_d1.mjs` — Fetches live public RSS headlines, scores them locally via the exact same Wasm binary in Node V8, and pre-seeds D1.
- `deploy.sh` — One-command D1 setup, schema apply, initial headline seed, and Cloudflare Workers deploy.

## Quick Start

### 1. Local Node V8 Benchmark

```bash
node bench/bench_v8.mjs
```

### 2. Local Cloudflare `workerd` Development

```bash
cd worker
wrangler d1 execute tape-pulse-db --local --file schema.sql
node ../scripts/seed_d1.mjs --local --limit 20
wrangler dev --local --test-scheduled
```

Trigger a local cron tick in another terminal:

```bash
curl "http://127.0.0.1:8787/__scheduled?cron=*+*+*+*+*"
```

### 3. One-Command Deploy to Cloudflare Workers Free Plan

```bash
./deploy.sh
```

Verify the live deployment (UI, feed, stateless `POST /api/score`, and zero D1 write assertion):

```bash
python3 bench/bench_cloudflare.py --url https://tape-pulse.<your-subdomain>.workers.dev
```

## Rebuilding the Wasm Engine & Weights

```bash
# Recompile worker/src/finbert_l6_w7.wasm via Loopty
python3 model/build_wasm.py

# Repack HuggingFace MiniLM-L6 safetensors -> worker/public/weights/
python3 model/pack_w7a8.py --model-dir /path/to/distilled_minilm_l6
```
