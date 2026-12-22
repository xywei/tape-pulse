# TapePulse

**A 22.7M-parameter FinBERT sentiment classifier running in 6–10 ms on Cloudflare’s Free Plan — compiled to an 11.5 KiB gzipped WebAssembly binary with [Loopty](https://github.com/xywei/loopty), zero custom kernels, zero runtime framework, and zero hand-written C.**

- **Live Demo**: **[tape-pulse.cf-worker-bench.workers.dev](https://tape-pulse.cf-worker-bench.workers.dev)** (live 1-minute RSS market feed + interactive headline scorer)
- **Compiler**: **[Loopty](https://github.com/xywei/loopty)** · **[Step 7 Walkthrough](https://xywei.github.io/loopty/step-7.html)** (build the Wasm compiler pipeline from scratch)
- **Technical Write-up**: **[Sub-10ms Transformer Inference on Cloudflare’s Free Plan](https://www.shuhari.me/posts/sub-10ms-transformer-cloudflare-free-plan)**
- **License**: [MIT](LICENSE)

Try the live stateless scorer directly from your terminal (runs the 6-layer transformer in-isolate on the Cloudflare edge, zero database writes):

```bash
curl -s https://tape-pulse.cf-worker-bench.workers.dev/api/score \
  -H 'content-type: application/json' \
  -d '{"headline":"Regional bank warns of surging commercial real estate defaults and slashes dividend."}'
```

---

## Why This Is Interesting

Cloudflare’s Workers Free Plan leaves very little margin for ML inference:

- **10 ms** server-side CPU budget per request
- **128 MiB** isolate memory ceiling
- **3 MiB** gzipped Worker bundle cap (with dynamic `WebAssembly.compile` disabled in `workerd`)
- **25 MiB** per-file limit on free Workers Static Assets (no R2, no Workers AI, no GPU)

Conventional WebAssembly ML runtimes (`onnxruntime-web`, `Transformers.js`, `llama.cpp` / `@wllama/wllama`) exceed the bundle cap, the memory cap, or the `workerd` sandbox before executing a single layer. TapePulse takes the opposite approach: instead of shipping an interpreter or operator library, it composes textbook math primitives from `loopty.stdlib.ml` with checked [Loopty](https://github.com/xywei/loopty) transforms (`Schedule.quantize("w", "W7A8", k_tile=16)`, `Pipeline.fuse_stages(...)`, and `Pipeline.prune_dead_slices(...)`) and **ahead-of-time compiles** the 6-layer `MiniLM-L6` FinBERT into a freestanding **`11.49 KiB` gzipped** Wasm binary — with **711 formal polyhedral obligations checked (0 refuted)**, **0 custom `@kernel` definitions**, and **0 lines of hand-written C**.

| Metric / Resource | Cloudflare Free Cap | TapePulse (Live `wrangler tail`) |
| :--- | :---: | :--- |
| Total Worker upload | `3,072 KiB` gz | **`27.49 KiB` gz** (`0.89%` of cap; `11.49 KiB` gz Wasm) |
| Packed model weights (`[assets]`) | `25.00 MiB` / file | **`21.81 MiB`** (`finbert_l6_w7.bin`, free static asset) |
| Wasm linear memory | `128 MiB` | **`22.69 MiB`** (`17.7%` of cap; `736 KiB` scratch vs `2,057 KiB` naive) |
| `GET /` · `GET /api/headlines` | `10 ms` CPU | **`0 ms`** · **`2–6 ms`** CPU |
| `POST /api/score` (`T=19..25`) | `10 ms` CPU | **`6–10 ms` CPU** (warm isolate, **0 D1 writes**) |
| 1-min Cron (`* * * * *`) | `1,440` ticks/day | **`3–5 ms` CPU** (`outcome: "ok"`, 1 headline scored/min = `1.4%` of free D1 write cap) |

---

## How It Works (and Why It Fits in 11.5 KiB & <= 10 ms)

Five compiler and numerical techniques stack together to bring a real 22.7M-parameter encoder inside the 10 ms Free Plan ceiling:

### 1. Pure Idiomatic [Loopty](https://github.com/xywei/loopty) — Textbook Math + Checked Transforms
[`model/finbert_loopty.py`](model/finbert_loopty.py) defines **zero custom `@kernel` functions** and **zero hand-written C**. Every operation is imported verbatim as a 3-to-15-line shape- and dtype-polymorphic `Real` math kernel from `loopty.stdlib.ml` (`linear`, `embedding_lookup_i8`, `layernorm`, `residual_layernorm`, `gelu`, `quant_row_i8`, `multi_head_attention`, `top_k_compact_rows`, `pooler_tanh_classifier`), wired with zero-copy `IndexView`/`ReshapeView`/`SubView` tensor views, and lowered mechanically via checked precision/quantization and fusion transforms:

```python
lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
mha_imp = ml.schedule_mha(ml.multi_head_attention_with_importance, target="wasm")

fused = (
    pipe.fuse_stages(["emb", "emb_ln", "emb_q"], name="emb_ln_q", keep_intermediates=True)
        .fuse_stages(["pre_gelu", "pre_qffn"], name="pre_gelu_q")
        .fuse_stages(["post_gelu", "post_qffn"], name="post_gelu_q")
        ...
)
pruned, report = fused.prune_dead_slices({"probs": {0: (0, N_CLASSES)}})
mod = pruned.compile_wasm(
    entry_name="classify_finbert_w7",
    simd128=True, relaxed_simd=True, fast_math=True,
    weight_table_arg=True, deduplicate_layers=True,
)
```

Before emitting a single byte of Wasm, Loopty uses the Integer Set Library (ISL) to verify bounds, aliasing, loop fusion, quantization bijections, storage contraction, and backward demand slicing (**711 obligations discharged, 0 refuted**). `pruned.compile_wasm(...)` deduplicates shared layer kernels into compact loops and synthesizes the entire freestanding **`11.49 KiB` gzipped** `.wasm` binary (1,447 SIMD128 opcodes including 16 `0x113` relaxed dots and 103 `f32x4.relaxed_madd`). See **[The Zen of Loopty](https://xywei.github.io/loopty/zen.html)** and **[Loopty Step 7](https://xywei.github.io/loopty/step-7.html)** for a runnable walkthrough.

### 2. Shifted 7-Bit Quantization (`W7A8`) for Wasm Relaxed SIMD (`0x113`)
4-bit quantization (`Q4_0`) shrinks weights but burns instructions unpacking nibbles inside inner loops on single-threaded Wasm. Full signed 8-bit weights cannot directly use Wasm Relaxed SIMD’s fastest integer dot-product instruction — opcode `0x113` (`i32x4.relaxed_dot_i8x16_i7x16_add_s`, which lowers to `VPDPBUSD` on x86-64 and `SDOT` on ARM64) requires the second operand to sit in unsigned `[0, 127]`.

Storing symmetric 7-bit weights `w_s7 ∈ [-64, 63]` shifted by `+64` into `w_u7 = w_s7 + 64 ∈ [0, 127]` unlocks `0x113` directly with an exact algebraic identity:

```text
sum_k x_q[k] * w_s7[k]  =  sum_k x_q[k] * (w_u7[k] - 64)
                        =  relaxed_dot(x_q, w_u7)  -  64 * sum_k x_q[k]
```

Because `sum_k x_q[k]` depends only on the activation row, Loopty computes it once during per-row INT8 quantization and hoists `- 64 * x_sum` completely out of the inner `K`-loop. Weights are packed into 64-byte `[M/4, K/16, 4, 16]` cache lines and lowered by Loopty’s TCB-gated `wasm.py` backend into a spill-free `4×2` register-tiled microkernel — running **2.4×–2.9× faster than `Q4_0`** while fitting all 22.7M parameters into **`21.81 MiB` (< 25 MiB free Static Assets cap)**.

### 3. Exact ISL Backward Demand Slicing (`[CLS]` Row 0)
A BERT sequence classifier only reads token `0` (`[CLS]`) out of the final encoder layer. Loopty’s `pipe.prune_dead_slices({out: {0: (0, 1)}})` propagates that demand backward through the polyhedral access maps and proves Layer 5 only needs row `0` of `Q`, attention output, residual LayerNorm, and FFN — an exact **14.09% FLOP reduction** with bit-identical output.

### 4. Attention-Guided Token Compaction (`L2 → 14`) & Vectorized Padé-GELU
Real market headlines run 18–28 WordPiece tokens. Accumulating attention mass in Layer 2 and compacting to `[CLS]` plus the top 13 tokens halves Layers 3–4 compute while holding **15/15 (100%)** canonical and **19/20 (95%)** long real-headline label agreement vs. the FP32 student. Under `fast_math=True`, Loopty lowers GELU’s `tanh` to a vectorized `v128` Padé rational approximation, avoiding scalar `libm` calls.

### 5. Static 16-Byte-Aligned Liveness-Colored Arena
`Pipeline.compile_wasm(...)` computes exact buffer lifetimes across all stages and packs intermediate activations into a single 16-byte-aligned static arena (**`736 KiB` scratch vs. `2,057 KiB` naive — 64% reduction**), exporting [`worker/src/finbert_l6_w7.layout.json`](worker/src/finbert_l6_w7.layout.json). The Cloudflare Worker JS loads those byte offsets once and calls the entire 6-layer model in two lines.

---

## Benchmarks & Comparison

### 1. In-Worker Wasm Inference Engines (Measured on Node v24 V8 + Live Cloudflare Workers)

Cross-engine comparison on identical `Q8_0` 6-layer weights (`Stories-15M`, Node v24 V8 and live Cloudflare Workers `wrangler tail`) alongside TapePulse’s live 6-layer FinBERT `W7A8` build:

| Engine | Wasm Size (gz) | Cold Start | Memory Footprint | Measured Speed (V8 / Live CF Edge) | Fits CF Free Plan? |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **[Loopty](https://github.com/xywei/loopty) Wasm (Relaxed SIMD)** | **`4.5–11.5 KiB`** | **`0.4–0.9 ms`** | **`22.7–30.3 MiB`** | **`6–10 ms`** 6L FinBERT (`T=19..25`); **`1,250–1,538 tok/s`** CF edge | **Yes** (`0.89%` bundle, `17.7%` RAM) |
| **HuggingFace Candle** (Rust Wasm `+simd128`) | `301 KiB` (`~22–66×`) | `3.9 ms` | `93.2 MiB` (15M) | `500 tok/s` CF edge (**`2.5–3.1×` slower**) | 15M only (exceeds `128 MiB` on larger models) |
| **`llama2.c`** (`runq.c` Wasm SIMD128) | `3.7 KiB` | `0.8 ms` | `28.4 MiB` (15M) | `533 tok/s` CF edge (**`2.3–2.9×` slower**) | Decoder-only `Q8_0` (no encoder/slicing) |
| **`@wllama/wllama`** (`llama.cpp` Wasm) | `2.97 MiB` (`~220×`) | `653 ms` | `368 MiB` RSS | `98.7 tok/s` V8 (**`4.0×` slower**) | **No** (`> 3 MiB` w/ JS, `> 128 MiB`, dynamic compile) |
| **`onnxruntime-web` / Transformers.js** (INT8) | `3.79 MiB` (`~280×`) | `487 ms` | `266 MiB` RSS | `55.6 tok/s` V8 (**`7.1×` slower**) | **No** (`> 3 MiB`, `> 128 MiB`, dynamic compile) |

### 2. Deployment Architecture Trade-offs

| Dimension | **TapePulse (Loopty Wasm on CF Free)** | Cloudflare Workers AI | External GPU / Serverless API |
| :--- | :--- | :--- | :--- |
| **Free-tier cost** | **`$0`** (`100k` req/day, `5 GB` D1, `1,440` cron/day) | `10k` neurons/day free, then metered | Paid GPU / per-token billing |
| **Inference latency** | **`6–10 ms` CPU in-isolate** (no extra network hop) | Remote inference hop (`~50–250 ms`) | Remote API / cold start (`150 ms – 10 s`) |
| **Custom weights** | **Any distilled HF checkpoint** (`distill/` + `pack_w7a8.py`) | Fixed provider model catalog | Full control (higher ops cost) |
| **Data egress** | **Headline never leaves the Worker** | Sent to Workers AI backend | Sent to third-party API |

### 3. Model Accuracy & Quantization Parity

- **Distillation (zero-leakage 70/10/20 Financial PhraseBank split)**: 6-layer `MiniLM-L6` student reaches **`86.44%`** held-out test accuracy / **`85.09%`** Macro-F1 / **`92.48%`** teacher agreement (vs. 12-layer teacher `88.12%` / `86.29%`).
- **`W7A8` + `L2 → 14` Wasm Parity vs. FP32 Student (Node v24 V8)**:
  - Canonical 15 headlines: **`15/15` (100.0%)**, mean score difference `1.80 pt`
  - Long real market headlines (`T=14..28`): **`19/20` (95.0%)**, mean score difference `1.55 pt`

### Honest Limitations
The 10 ms Free Plan CPU cap is comfortable for single headlines (`T ≤ 28`, compacted to `14` after Layer 2) and 1-headline-per-minute background ingestion, but long multi-paragraph filings or high-batch throughput still belong on paid Workers (up to 5 minutes CPU) or GPUs.

---

## System Architecture

```text
Public RSS Feeds (WSJ Markets / Bloomberg / MarketWatch, configurable via NEWS_FEED_URLS)
        │  1-min Cron Trigger (* * * * *)
        ▼
Cloudflare Worker (tape-pulse, Free Plan <= 10 ms CPU/req)
  ├── Static CompiledWasm: worker/src/finbert_l6_w7.wasm (11.49 KiB gz, 0 custom kernels, 0 lines C glue)
  ├── Static Arena Layout: worker/src/finbert_l6_w7.layout.json (22.52 MiB, 16B-aligned)
  ├── Static Assets [assets]: finbert_l6_w7.bin (21.81 MiB) + vocab.json (460 KiB)
  ├── D1 (tape-pulse-db): stores ingested + scored market headlines
  ├── GET  /               -> Dark-slate editorial TapePulse dashboard (0 ms CPU)
  ├── GET  /api/headlines  -> Scored feed + aggregate pulse stats (D1 read, 2–6 ms CPU)
  └── POST /api/score      -> Live on-demand headline scoring (6–10 ms CPU, ZERO D1 writes)
```

## Repository Layout

- `model/` — Pure idiomatic Loopty pipeline (`finbert_loopty.py`: `0` custom `@kernel`s, `loopty.stdlib.ml` + checked transforms), `Pipeline.compile_wasm` builder (`build_wasm.py` → `finbert_l6_w7.wasm` + `finbert_l6_w7.layout.json`), and `TPW7` v2 weight packer (`pack_w7a8.py`).
- `distill/` — Reproducible zero-leakage 70/10/20 Financial PhraseBank + teacher KL distillation script (`distill_finbert_l6.py`) and evaluation metrics (`eval_results.json`).
- `bench/` — Node v24 V8 parity/latency benchmark (`bench_v8.mjs`) and live Cloudflare Worker endpoint verifier (`bench_cloudflare.py`).
- `worker/` — Cloudflare Worker (`src/index.js`, `src/finbert_l6_w7.wasm`, `src/finbert_l6_w7.layout.json`), D1 schema (`schema.sql`), `wrangler.toml`, and pre-built weights (`public/weights/finbert_l6_w7.bin`, `vocab.json`).
- `scripts/seed_d1.mjs` — Fetches live public RSS headlines, scores them locally via the exact same Wasm binary in Node V8, and pre-seeds D1.
- `deploy.sh` — One-command D1 setup, schema apply, initial headline seed, and Cloudflare Workers deploy.

## Quick Start

### 1. Local Node V8 Benchmark (No Cloudflare Account Needed)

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

### 3. One-Command Deploy to Your Cloudflare Workers Free Plan

```bash
./deploy.sh
```

Verify your live deployment (UI, feed, stateless `POST /api/score`, and zero-DB-write check):

```bash
python3 bench/bench_cloudflare.py --url https://tape-pulse.<your-subdomain>.workers.dev
```

### 4. Rebuilding the Wasm Binary & Weights from Source

```bash
# Verify all 20 unique lowered Wasm schedules + ISL demand slice (711 obligations, 0 REFUTED) & recompile
PYTHONWARNINGS=error::DeprecationWarning python3 model/build_wasm.py

# Repack distilled MiniLM-L6 safetensors -> worker/public/weights/
python3 model/pack_w7a8.py --model-dir /path/to/distilled_minilm_l6
```

---

## Credits & Acknowledgments

TapePulse stands on open-source research, datasets, compilers, and runtime tooling:

- **FinBERT**: Dogu Araci, [*FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*](https://arxiv.org/abs/1908.10063) (2019) and [ProsusAI/finBERT](https://github.com/ProsusAI/finBERT).
- **MiniLM**: Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou, [*MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*](https://arxiv.org/abs/2002.10957) (NeurIPS 2020, Microsoft Research).
- **Teacher Checkpoint**: [`9mark9/finbert-minilm-sentiment`](https://huggingface.co/9mark9/finbert-minilm-sentiment) on Hugging Face (12-layer MiniLM-L12 FinBERT teacher distilled here into 6 layers).
- **Financial PhraseBank Dataset**: Pekka Malo, Ankur Sinha, Pekka Korhonen, Jyrki Wallenius, and Pyry Takala, [*Good debt or bad debt: Detecting semantic orientations in economic texts*](https://arxiv.org/abs/1307.5336) (JASIST 2014), accessed via [`nickmuchi/financial-classification`](https://huggingface.co/datasets/nickmuchi/financial-classification).
- **Compiler & Verification Stack**: [Loopty](https://github.com/xywei/loopty) (AOT polyhedral kernel and pipeline compiler), [Lanky](https://github.com/xywei/lanky) (formal verification ledger), [ISL (Integer Set Library)](https://libisl.sourceforge.io/), [LLVM / Clang](https://llvm.org/) (`wasm32` Relaxed SIMD backend), [PyTorch](https://pytorch.org/), and [Hugging Face Transformers](https://github.com/huggingface/transformers).
- **Edge Runtime**: [Cloudflare Workers](https://workers.cloudflare.com/) (`workerd`), [Cloudflare D1](https://developers.cloudflare.com/d1/), and [Workers Static Assets](https://developers.cloudflare.com/workers/static-assets/).
- **News Feeds**: Public RSS feeds from WSJ Markets, Bloomberg Markets & Tech, and MarketWatch MarketPulse (configurable via `NEWS_FEED_URLS`).

## License

MIT — see [LICENSE](LICENSE). Model weights inherit the upstream licenses of their respective checkpoints and training datasets.
