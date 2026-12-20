# TapePulse

**Sub-10ms Edge Market Headline Sentiment · 100% Loopty Zero-Glue Wasm Relaxed SIMD**

TapePulse is a self-contained real-time financial headline sentiment dashboard and API running **100% on the Cloudflare Workers Free Plan** — no GPU, no Workers AI neuron charges, no R2, no Durable Objects, no external inference backend, and **0 lines of hand-written C**.

A distilled 6-layer `MiniLM-L6` FinBERT classifier (`22.7M` parameters, `86.44%` Financial PhraseBank held-out test accuracy / `85.09%` Macro-F1 / `92.48%` teacher agreement) is authored entirely as **10 formally verified Loopty `@kernel`s** using body-level `name: Arr[...]` locals (**716 ISL obligations, 0 REFUTED**, zero `Scratch[...]`, zero `ScratchBuffer`, zero `DeprecationWarning`s) and compiled end-to-end by `Pipeline.compile_wasm(...)` into a **`13.73 KiB` gzipped** (`42.40 KiB` raw) freestanding WebAssembly Relaxed-SIMD binary (`2,833` SIMD128 opcodes including deduplicated 4×2 `i32x4.relaxed_dot_i8x16_i7x16_add_s` + `f32x4.relaxed_madd` + vectorized `v128` Padé-GELU) with a statically verified 16-byte-aligned liveness-colored arena (`656 KiB` scratch vs `1,395 KiB` naive — 53% reduction).

Paired with **`21.81 MiB`** of self-describing `TPW7` packed weights served free via Cloudflare Workers Static Assets (`< 25 MiB` cap) and cached lazily in isolate RAM (`22.56 MiB` Wasm linear memory << `128 MiB` Free cap), every live `POST /api/score` request completes in **`6–9 ms` server-side `cpuTime`** (`wrangler tail`) on Cloudflare's Free Plan.

## Architecture

```
Public RSS Feeds (WSJ Markets / Bloomberg / MarketWatch, configurable via NEWS_FEED_URLS)
        │  1-min Cron Trigger (* * * * *)
        ▼
Cloudflare Worker (tape-pulse, Free Plan <= 10 ms CPU/req)
  ├── Static CompiledWasm: worker/src/finbert_l6_w7.wasm (13.73 KiB gz, 0 lines C glue)
  ├── Static Arena Layout: worker/src/finbert_l6_w7.layout.json (22.43 MiB, 16B-aligned)
  ├── Static Assets [assets]: finbert_l6_w7.bin (21.81 MiB) + vocab.json (460 KiB)
  ├── D1 (tape-pulse-db): stores ingested + scored market headlines
  ├── GET  /               -> Dark-slate editorial TapePulse dashboard (0 ms CPU)
  ├── GET  /api/headlines  -> Scored feed + aggregate pulse stats (D1 read, 2 ms CPU)
  └── POST /api/score      -> Live on-demand headline scoring (6–9 ms CPU, ZERO D1 writes!)
```

### Cloudflare Free Plan Quota & Live `wrangler tail` Measurements

| Metric / Resource | Free Plan Limit | TapePulse Measured |
| :--- | :--- | :--- |
| Worker bundle upload | `3,072 KiB` gzipped | **`29.71 KiB` gzipped** (`124.84 KiB` raw, `0.97%` of cap) |
| Wasm binary (`finbert_l6_w7.wasm`) | — | **`13.73 KiB` gzipped** (`42.40 KiB` raw · `2,833` SIMD128 ops · `0` lines C glue) |
| Static Asset file size | `25.00 MiB` / file | **`21.81 MiB`** (`finbert_l6_w7.bin`) |
| Isolate Wasm RAM | `128 MiB` | **`22.56 MiB`** linear memory (`17.6%` of cap) |
| `GET /` & `GET /api/headlines` | `10 ms` CPU | **`0 ms`** / **`2 ms`** (`wrangler tail`) |
| `POST /api/score` (`T=19..28`, `L2→14`) | `10 ms` CPU | **`6–9 ms`** (`wrangler tail`, `HTTP 200`, `outcome: "ok"`) |
| 1-min Cron (`* * * * *`) | `1,440` ticks / day | **`5 ms` CPU** (`wrangler tail`, `outcome: "ok"`), `1` headline scored/min |
| `POST /api/score` D1 writes | `100,000` / day | **`0`** (strictly stateless in-memory Wasm) |

### Parity vs FP32 6-Layer Distilled Student (Live Node V8)

| Benchmark Set | Agreement | Mean Score Diff | Local V8 Latency (`T=21..25`) |
| :--- | :--- | :--- | :--- |
| Canonical 15 headlines (`keep<=14`) | **15/15 (100.0%)** | `1.80 pt` | `14.3 ms` |
| Long market headlines 20 (`T=14..28`, `keep<=14`) | **19/20 (95.0%)** | `1.55 pt` | `14.7–16.4 ms` |

## Repository Layout

- `model/` — 100% glue-free Loopty `@kernel` definitions (`finbert_loopty.py`), `Pipeline.compile_wasm` builder (`build_wasm.py` → `finbert_l6_w7.wasm` + `finbert_l6_w7.layout.json`), and `TPW7` v2 weight packer (`pack_w7a8.py`).
- `distill/` — Zero-leakage 70/10/20 Financial PhraseBank + teacher KL distillation script (`distill_finbert_l6.py`) and sanitized evaluation & live latency metrics (`eval_results.json`).
- `bench/` — Node v24 V8 latency/accuracy benchmark (`bench_v8.mjs`) and live Cloudflare Worker endpoint verifier (`bench_cloudflare.py`).
- `worker/` — Cloudflare Worker (`src/index.js`, `src/finbert_l6_w7.wasm`, `src/finbert_l6_w7.layout.json`), D1 schema (`schema.sql`), `wrangler.toml`, and pre-built weights (`public/weights/finbert_l6_w7.bin`, `vocab.json`).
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

## Rebuilding the Zero-Glue Wasm Engine & Weights

```bash
# Verify all 10 Loopty @kernels (716 obligations, 0 REFUTED) & recompile with zero DeprecationWarnings
PYTHONWARNINGS=error::DeprecationWarning python3 model/build_wasm.py

# Repack HuggingFace MiniLM-L6 safetensors -> worker/public/weights/
python3 model/pack_w7a8.py --model-dir /path/to/distilled_minilm_l6
```
