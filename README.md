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

## Comparison with Competitors & Alternatives

### 1. In-Worker Wasm Inference Engines (Measured on V8 + Live Cloudflare Workers)

General-purpose Wasm ML runtimes ship multi-megabyte interpreter/kernel-dispatch binaries and rely on dynamic `WebAssembly.compile` (disallowed in `workerd`) or large heap allocations that exceed Cloudflare's **3 MiB gzipped bundle**, **128 MiB isolate RAM**, and **10 ms Free CPU** ceilings. Loopty AOT-compiles only the exact model kernels needed into a freestanding **`6.05 KiB` gzipped** Relaxed-SIMD module.

| Engine | Wasm Size (gzip) | Cold Start | Memory Footprint | V8 / CF Edge Speed | Fits CF Workers Free Plan? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Loopty Wasm (TapePulse / Relaxed-SIMD)** | **`4.5–6.1 KiB`** | **`0.4–0.9 ms`** | **`23.9–30.3 MiB`** | **`8–9 ms` full 6L FinBERT (`T=28`); `1,250–1,538 tok/s` (`0.65–0.80 ms/tok`) on CF edge** | **Yes** (`0.56%` bundle, `18.7%` RAM, `<= 10 ms` CPU) |
| **HuggingFace Candle** (Rust Wasm `+simd128`) | `301 KiB` (`~50×` larger) | `3.9 ms` | `93.2 MiB` (15M) | `500 tok/s` on CF edge (**`2.5–3.1×` slower**) | Small models only (exceeds `128 MiB` RAM on larger models) |
| **`llama2.c`** (`runq.c` Wasm SIMD128) | `3.7 KiB` | `0.8 ms` | `28.4 MiB` (15M) | `533 tok/s` on CF edge (**`2.3–2.9×` slower**) | Decoder-only `Q8_0` (no encoder/BERT or model surgery) |
| **`@wllama/wllama`** (`llama.cpp` Wasm) | `2.97 MiB` (`~490×` larger) | `653 ms` | `368 MiB` RSS | `98.7 tok/s` on V8 (**`4.0×` slower**) | **No** (exceeds `3 MiB` cap w/ JS, `128 MiB` RAM, dynamic compile blocked) |
| **`onnxruntime-web` / Transformers.js** (INT8 Wasm) | `3.79 MiB` (`~627×` larger) | `487 ms` | `266 MiB` RSS | `55.6 tok/s` on V8 (**`7.1×` slower**) | **No** (exceeds `3 MiB` cap, `128 MiB` RAM, dynamic compile blocked) |

*(5-engine cross-framework measurements taken on identical `Q8_0` Stories-15M weights in Node v24 V8 and live Cloudflare Workers `wrangler tail`; TapePulse measurements taken on live Cloudflare Workers Free Plan `wrangler tail` with the distilled 6-layer `MiniLM-L6` FinBERT `W7A8` model.)*

### 2. Deployment Architecture Comparison (Edge Sentiment Services)

| Dimension | **TapePulse (Loopty Wasm on CF Free)** | Cloudflare Workers AI | External GPU / Serverless API |
| :--- | :--- | :--- | :--- |
| **Free-tier cost** | **`$0`** (`100k` req/day, `5 GB` D1, `1,440` cron ticks/day) | `10k` neurons/day free, then metered | Paid GPU / per-token billing |
| **Inference latency** | **`8–9 ms` CPU in-isolate** (zero extra network hop) | Remote inference hop (`~50–250 ms`) | Remote API / container cold start (`150 ms – 10 s`) |
| **Custom fine-tuned weights** | **Any HuggingFace checkpoint** (`distill/` + `pack_w7a8.py`) | Limited to provider model catalog | Full control (higher ops burden) |
| **Data privacy / egress** | **Headline never leaves the Worker** | Sent to Workers AI backend | Sent to third-party API |
| **Binary footprint** | **`17.25 KiB` gz total Worker** (`6.05 KiB` gz Wasm) | Thin JS stub | Full Python/CUDA container (`GB`s) |

### Unique Strengths
- **Freestanding micro-binary**: `6.05 KiB` gzipped Wasm with zero runtime framework, zero allocator bloat, and static `CompiledWasm` import compatible with `workerd`'s security sandbox.
- **`W7A8` Relaxed-SIMD (`0x113`)**: Shifted 7-bit weights (`[0, 127]`) unlock `i32x4.relaxed_dot_i8x16_i7x16_add_s` with a single `acc - 64 * sum(x_q)` correction — `2.4×–2.9×` faster than `Q4_0` at `99%+` FP32 parity.
- **Model-surgery & ISL demand slicing**: Loopty's backward demand analysis prunes dead non-`[CLS]` tokens in the final encoder layer (`14.09%` exact FLOP cut), paired with adaptive attention-guided token pruning (`L2→14`) to keep real `T = 28` headlines under `10 ms` CPU.
- **Zero-cost weight hosting**: `21.86 MiB` packed `W7A8` weights fit cleanly inside Cloudflare Workers Static Assets (`< 25 MiB` file cap, free without R2) and stay resident in isolate RAM (`~23.9 MiB`).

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
