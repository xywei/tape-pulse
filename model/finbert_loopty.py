"""Pure idiomatic Loopty definition of TapePulse's 6-layer MiniLM-L6 W7A8 FinBERT.

Zero custom ``@kernel`` definitions, zero hand-written C glue, zero manual
layer splitting, and zero raw stride arithmetic:

  - Every compute primitive is imported verbatim from :mod:`loopty.stdlib.ml`
    (shape- and dtype-polymorphic ``Real`` kernels: 3-line ``linear``,
    ``embedding_lookup_i8``, ``layernorm``, ``residual_layernorm``, ``gelu``,
    ``quant_row_i8``, ``multi_head_attention``,
    ``multi_head_attention_with_importance``, ``top_k_compact_rows``, and
    ``pooler_tanh_classifier``).
  - Checked precision & W7A8 weight quantization are applied in the schedule:
    ``Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)``
    lowers directly to Wasm Relaxed-SIMD ``i32x4.relaxed_dot_i8x16_i7x16_add_s``
    (``0x113``), while the remaining ``Real`` stdlib kernels specialize cleanly
    to FP32 under fixed-point ``Pipeline`` dtype unification.
  - Multi-head attention uses ``ml.schedule_mha(..., target="wasm")`` (checked
    loop fusion + ISL-verified storage contraction + vectorization).
  - Epilogue quantizers are composed via ``Pipeline.fuse_stages(...)`` with
    zero-copy ``IndexView``, ``ReshapeView``, and ``SubView`` bindings.
  - ``Pipeline.prune_dead_slices({"probs": {0: (0, N_CLASSES)}})`` automatically
    peels Layer 5 (narrowing Q, MHA, O, LayerNorm, FFN, and Pooler to ``[CLS]``
    row 0 while preserving full-sequence K/V) and peels Layer 2 to elide the
    dead pre-compaction quantization pass — all formally verified by ISL.
  - ``Pipeline.compile_wasm(...)`` synthesizes the freestanding ``wasm32``
    driver and 16-byte-aligned static arena automatically.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from lanky.ledger import Status

from loopty import IslOracle, Schedule, facts_for
from loopty.blocks import encoder_stack
from loopty.pipeline import (
    BufferSpec,
    IndexView,
    LoopStage,
    Pipeline,
    ReshapeView,
    SliceReport,
    Stage,
    SubView,
    WasmPipelineModule,
)
from loopty.stdlib import ml

# Model geometry (distilled 6-layer MiniLM-L6 FinBERT; kernels are polymorphic)
VOCAB_SIZE = 30522
MAX_TOKENS = 28
KEEP_K_DEFAULT = 16
N_LAYERS = 6
N_PRE_LAYERS = 3
N_POST_LAYERS = 3
DIM = 384
FFN_DIM = 1536
N_HEADS = 12
HEAD_DIM = DIM // N_HEADS  # 32
N_CLASSES = 3


def _encoder_layer_stages(
    *,
    lin_q: Any,
    mha_sched: Any,
    qrow_sched: Schedule,
    rln_sched: Schedule,
    gelu_sched: Schedule,
    layer_expr: str,
    seq_sym: str,
    h_buf: str,
    prefix: str,
    with_importance: bool,
) -> list[Stage]:
    """One uniform Transformer encoder layer wired solely with stdlib.ml + Views."""
    d4, f4 = DIM // 4, FFN_DIM // 4
    dk, fk = DIM // 16, FFN_DIM // 16
    xq_view = ReshapeView(f"{prefix}_x_q", (seq_sym, dk, 16))
    inv_d = np.float32(1.0 / DIM)
    eps = np.float32(1e-12)

    mha_args: dict[str, Any] = {
        "q": ReshapeView(f"{prefix}_q_flat", (seq_sym, N_HEADS, HEAD_DIM)),
        "k": ReshapeView(f"{prefix}_k_flat", (seq_sym, N_HEADS, HEAD_DIM)),
        "v": ReshapeView(f"{prefix}_v_flat", (seq_sym, N_HEADS, HEAD_DIM)),
        "inv_sqrt_d": np.float32(1.0 / np.sqrt(HEAD_DIM)),
        "out": f"{prefix}_attn_3d",
    }
    if with_importance:
        mha_args["tok_imp"] = "tok_imp"

    return [
        Stage(
            lin_q,
            name=f"{prefix}_q",
            args={
                "w_u7": IndexView("wq_u7", layer_expr),
                "w_scale": IndexView("wq_s", layer_expr),
                "b": IndexView("wq_b", layer_expr),
                "x_q": xq_view,
                "x_scale": f"{prefix}_x_s",
                "x_sum": f"{prefix}_x_sum",
                "out": ReshapeView(f"{prefix}_q_flat", (seq_sym, d4, 4)),
            },
        ),
        Stage(
            lin_q,
            name=f"{prefix}_k",
            args={
                "w_u7": IndexView("wk_u7", layer_expr),
                "w_scale": IndexView("wk_s", layer_expr),
                "b": IndexView("wk_b", layer_expr),
                "x_q": xq_view,
                "x_scale": f"{prefix}_x_s",
                "x_sum": f"{prefix}_x_sum",
                "out": ReshapeView(f"{prefix}_k_flat", (seq_sym, d4, 4)),
            },
        ),
        Stage(
            lin_q,
            name=f"{prefix}_v",
            args={
                "w_u7": IndexView("wv_u7", layer_expr),
                "w_scale": IndexView("wv_s", layer_expr),
                "b": IndexView("wv_b", layer_expr),
                "x_q": xq_view,
                "x_scale": f"{prefix}_x_s",
                "x_sum": f"{prefix}_x_sum",
                "out": ReshapeView(f"{prefix}_v_flat", (seq_sym, d4, 4)),
            },
        ),
        Stage(mha_sched, name=f"{prefix}_mha", args=mha_args),
        Stage(
            qrow_sched,
            name=f"{prefix}_qattn",
            args={
                "x": ReshapeView(f"{prefix}_attn_3d", (seq_sym, DIM)),
                "x_q": f"{prefix}_a_q",
                "x_scale": f"{prefix}_a_s",
                "x_sum": f"{prefix}_a_sum",
            },
        ),
        Stage(
            lin_q,
            name=f"{prefix}_o",
            args={
                "w_u7": IndexView("wo_u7", layer_expr),
                "w_scale": IndexView("wo_s", layer_expr),
                "b": IndexView("wo_b", layer_expr),
                "x_q": ReshapeView(f"{prefix}_a_q", (seq_sym, dk, 16)),
                "x_scale": f"{prefix}_a_s",
                "x_sum": f"{prefix}_a_sum",
                "out": ReshapeView(f"{prefix}_o_proj", (seq_sym, d4, 4)),
            },
        ),
        Stage(
            rln_sched,
            name=f"{prefix}_rln1",
            args={
                "x": h_buf,
                "residual": ReshapeView(f"{prefix}_o_proj", (seq_sym, DIM)),
                "weight": IndexView("ln1_g", layer_expr),
                "bias": IndexView("ln1_b", layer_expr),
                "inv_d": inv_d,
                "eps": eps,
                "out": f"{prefix}_h_mid",
            },
        ),
        Stage(
            qrow_sched,
            name=f"{prefix}_qrln1",
            args={
                "x": f"{prefix}_h_mid",
                "x_q": f"{prefix}_x_q",
                "x_scale": f"{prefix}_x_s",
                "x_sum": f"{prefix}_x_sum",
            },
        ),
        Stage(
            lin_q,
            name=f"{prefix}_fc1",
            args={
                "w_u7": IndexView("w1_u7", layer_expr),
                "w_scale": IndexView("w1_s", layer_expr),
                "b": IndexView("w1_b", layer_expr),
                "x_q": xq_view,
                "x_scale": f"{prefix}_x_s",
                "x_sum": f"{prefix}_x_sum",
                "out": ReshapeView(f"{prefix}_ffn_h", (seq_sym, f4, 4)),
            },
        ),
        Stage(
            gelu_sched,
            name=f"{prefix}_gelu",
            args={
                "x": ReshapeView(f"{prefix}_ffn_h", (seq_sym, FFN_DIM)),
                "out": f"{prefix}_ffn_act",
            },
        ),
        Stage(
            qrow_sched,
            name=f"{prefix}_qffn",
            args={
                "x": f"{prefix}_ffn_act",
                "x_q": f"{prefix}_ffn_q",
                "x_scale": f"{prefix}_ffn_s",
                "x_sum": f"{prefix}_ffn_sum",
            },
        ),
        Stage(
            lin_q,
            name=f"{prefix}_fc2",
            args={
                "w_u7": IndexView("w2_u7", layer_expr),
                "w_scale": IndexView("w2_s", layer_expr),
                "b": IndexView("w2_b", layer_expr),
                "x_q": ReshapeView(f"{prefix}_ffn_q", (seq_sym, fk, 16)),
                "x_scale": f"{prefix}_ffn_s",
                "x_sum": f"{prefix}_ffn_sum",
                "out": ReshapeView(f"{prefix}_ffn_out", (seq_sym, d4, 4)),
            },
        ),
        Stage(
            rln_sched,
            name=f"{prefix}_rln2",
            args={
                "x": f"{prefix}_h_mid",
                "residual": ReshapeView(f"{prefix}_ffn_out", (seq_sym, DIM)),
                "weight": IndexView("ln2_g", layer_expr),
                "bias": IndexView("ln2_b", layer_expr),
                "inv_d": inv_d,
                "eps": eps,
                "out": h_buf,
            },
        ),
        Stage(
            qrow_sched,
            name=f"{prefix}_qrln2",
            args={
                "x": h_buf,
                "x_q": f"{prefix}_x_q",
                "x_scale": f"{prefix}_x_s",
                "x_sum": f"{prefix}_x_sum",
            },
        ),
    ]


def build_finbert_pipeline() -> tuple[Pipeline, SliceReport]:
    """Build, fuse, and ISL-slice the full 6-layer MiniLM-L6 W7A8 pipeline."""
    d4, f4 = DIM // 4, FFN_DIM // 4
    dk, fk = DIM // 16, FFN_DIM // 16

    lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    mha_imp = ml.schedule_mha(
        ml.multi_head_attention_with_importance, target="wasm"
    )
    mha_plain = ml.schedule_mha(ml.multi_head_attention, target="wasm")
    emb_w = Schedule(ml.embedding_lookup_i8, target="wasm")
    ln_w = Schedule(ml.layernorm, target="wasm")
    rln_w = Schedule(ml.residual_layernorm, target="wasm")
    gelu_w = Schedule(ml.gelu, target="wasm")
    qrow_w = Schedule(ml.quant_row_i8, target="wasm")
    topk_w = Schedule(ml.top_k_compact_rows, target="wasm")
    cls_w = Schedule(ml.pooler_tanh_classifier, target="wasm")

    pre_stages = _encoder_layer_stages(
        lin_q=lin_q,
        mha_sched=mha_imp,
        qrow_sched=qrow_w,
        rln_sched=rln_w,
        gelu_sched=gelu_w,
        layer_expr="l0",
        seq_sym="T",
        h_buf="h_pre",
        prefix="pre",
        with_importance=True,
    )
    post_stages = _encoder_layer_stages(
        lin_q=lin_q,
        mha_sched=mha_plain,
        qrow_sched=qrow_w,
        rln_sched=rln_w,
        gelu_sched=gelu_w,
        layer_expr=f"l1 + {N_PRE_LAYERS}",
        seq_sym="K",
        h_buf="h_post",
        prefix="post",
        with_importance=False,
    )

    pipe = Pipeline(
        "tapepulse_minilm_l6_w7a8",
        [
            Stage(
                emb_w,
                name="emb",
                args={
                    "token_ids": "token_ids",
                    "we_q": "emb_w_q",
                    "we_scale": "emb_w_s",
                    "pos_emb": SubView("pos_emb", 0, ("T", DIM)),
                    "tok_type_emb": "emb_type0",
                    "out": "emb_raw",
                },
            ),
            Stage(
                ln_w,
                name="emb_ln",
                args={
                    "x": "emb_raw",
                    "weight": "emb_ln_g",
                    "bias": "emb_ln_b",
                    "inv_d": np.float32(1.0 / DIM),
                    "eps": np.float32(1e-12),
                    "out": "h_pre",
                },
            ),
            Stage(
                qrow_w,
                name="emb_q",
                args={
                    "x": "h_pre",
                    "x_q": "pre_x_q",
                    "x_scale": "pre_x_s",
                    "x_sum": "pre_x_sum",
                },
            ),
            LoopStage("l0", N_PRE_LAYERS, pre_stages, name="layers_0_2"),
            Stage(
                topk_w,
                name="prune_tokens",
                args={"x_in": "h_pre", "scores": "tok_imp", "x_out": "h_post"},
            ),
            Stage(
                qrow_w,
                name="post_prune_q",
                args={
                    "x": "h_post",
                    "x_q": "post_x_q",
                    "x_scale": "post_x_s",
                    "x_sum": "post_x_sum",
                },
            ),
            LoopStage("l1", N_POST_LAYERS, post_stages, name="layers_3_5"),
            Stage(
                lin_q,
                name="pooler",
                args={
                    "w_u7": "pool_u7",
                    "w_scale": "pool_s",
                    "b": "pool_b",
                    "x_q": ReshapeView("post_x_q", ("K", dk, 16)),
                    "x_scale": "post_x_s",
                    "x_sum": "post_x_sum",
                    "out": ReshapeView("pool_pre", ("K", d4, 4)),
                },
            ),
            Stage(
                cls_w,
                name="classifier",
                args={
                    "pool_pre": IndexView("pool_pre", 0),
                    "cls_w": "cls_w",
                    "cls_b": "cls_b",
                    "logits": "logits",
                    "probs": "probs",
                },
            ),
        ],
        inputs={
            "token_ids": BufferSpec(np.int32, ("T",)),
            "emb_w_q": BufferSpec(np.int8, (VOCAB_SIZE, DIM)),
            "emb_w_s": BufferSpec(np.float32, (VOCAB_SIZE,)),
            "pos_emb": BufferSpec(np.float32, (MAX_TOKENS, DIM)),
            "emb_type0": BufferSpec(np.float32, (DIM,)),
            "emb_ln_g": BufferSpec(np.float32, (DIM,)),
            "emb_ln_b": BufferSpec(np.float32, (DIM,)),
            "wq_u7": BufferSpec(np.uint8, (N_LAYERS, d4, dk, 4, 16)),
            "wq_s": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "wq_b": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "wk_u7": BufferSpec(np.uint8, (N_LAYERS, d4, dk, 4, 16)),
            "wk_s": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "wk_b": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "wv_u7": BufferSpec(np.uint8, (N_LAYERS, d4, dk, 4, 16)),
            "wv_s": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "wv_b": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "wo_u7": BufferSpec(np.uint8, (N_LAYERS, d4, dk, 4, 16)),
            "wo_s": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "wo_b": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "ln1_g": BufferSpec(np.float32, (N_LAYERS, DIM)),
            "ln1_b": BufferSpec(np.float32, (N_LAYERS, DIM)),
            "w1_u7": BufferSpec(np.uint8, (N_LAYERS, f4, dk, 4, 16)),
            "w1_s": BufferSpec(np.float32, (N_LAYERS, f4, 4)),
            "w1_b": BufferSpec(np.float32, (N_LAYERS, f4, 4)),
            "w2_u7": BufferSpec(np.uint8, (N_LAYERS, d4, fk, 4, 16)),
            "w2_s": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "w2_b": BufferSpec(np.float32, (N_LAYERS, d4, 4)),
            "ln2_g": BufferSpec(np.float32, (N_LAYERS, DIM)),
            "ln2_b": BufferSpec(np.float32, (N_LAYERS, DIM)),
            "pool_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "pool_s": BufferSpec(np.float32, (d4, 4)),
            "pool_b": BufferSpec(np.float32, (d4, 4)),
            "cls_w": BufferSpec(np.float32, (N_CLASSES, DIM)),
            "cls_b": BufferSpec(np.float32, (N_CLASSES,)),
        },
        outputs={
            "logits": BufferSpec(np.float32, (N_CLASSES,)),
            "probs": BufferSpec(np.float32, (N_CLASSES,)),
        },
        buffers={
            "h_post": BufferSpec(np.float32, ("K", DIM)),
            "pool_pre": BufferSpec(np.float32, ("K", DIM)),
        },
        size_hints={"T": MAX_TOKENS, "K": KEEP_K_DEFAULT},
    )

    fused = (
        pipe.fuse_stages(
            ["emb", "emb_ln", "emb_q"],
            name="emb_ln_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
        .fuse_stages(
            ["pre_gelu", "pre_qffn"],
            name="pre_gelu_q",
            contract_intermediates=False,
        )
        .fuse_stages(
            ["post_gelu", "post_qffn"],
            name="post_gelu_q",
            contract_intermediates=False,
        )
        .fuse_stages(
            ["pre_rln1", "pre_qrln1"],
            name="pre_rln1_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
        .fuse_stages(
            ["pre_rln2", "pre_qrln2"],
            name="pre_rln2_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
        .fuse_stages(
            ["post_rln1", "post_qrln1"],
            name="post_rln1_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
        .fuse_stages(
            ["post_rln2", "post_qrln2"],
            name="post_rln2_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
    )
    return fused.prune_dead_slices({"probs": {0: (0, N_CLASSES)}})


def run_model_surgery_plan(seq_len: int = MAX_TOKENS) -> dict[str, Any]:
    """Run Loopty's budget solver on the 6-layer encoder_stack architecture."""
    pipe = encoder_stack(
        "tapepulse_minilm_l6",
        n_layers=N_LAYERS,
        d_model=DIM,
        d_ff=FFN_DIM,
        seq_len=seq_len,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
        eps=1e-12,
    )
    out_name = pipe.outputs[-1]
    pruned_pipe, slice_report = pipe.prune_dead_slices(
        {out_name: {0: (0, 1)}},
        size_hints={"T": seq_len},
    )
    plan = pruned_pipe.fit_budget(
        max_ms=10.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        shape_hints={"T": seq_len},
        precision_candidates=("W7A8", "Q8_0", "Q4_0"),
    )
    return {
        "fits": plan.fits,
        "estimated_ms": round(plan.est_ms, 2),
        "estimated_mem_mb": round(plan.est_mem_mb, 2),
        "precision_map": dict(plan.precision_map),
        "pruned_stages": list(plan.pruned_stages),
        "arena_bytes": plan.arena_bytes,
        "weight_bytes": plan.weight_bytes,
        "slice_verified": slice_report.verified,
        "slice_pruned_stages": list(slice_report.pruned_stages),
    }


def verify_all_kernels(mod: WasmPipelineModule | None = None) -> dict[str, int]:
    """Discharge all formal kernel, schedule, and slicing obligations under IslOracle."""
    pruned, rep = build_finbert_pipeline()
    if not rep.verified:
        raise RuntimeError(f"ISL demand slicing failed verification: {rep.summary()}")

    if mod is None:
        mod = pruned.compile_wasm(
            entry_name="classify_finbert_w7",
            simd128=True,
            relaxed_simd=True,
            fast_math=True,
            weight_table_arg=True,
            deduplicate_layers=True,
        )
    oracle = IslOracle()
    counts: dict[str, int] = {"demand_slice": len(rep.facts)}
    for name, sched in mod.unique_schedules.items():
        term_facts = list(facts_for(sched.term, oracle))
        sched_facts = list(sched.facts())
        all_facts = term_facts + sched_facts
        refuted = [f for f in all_facts if f.status is Status.REFUTED]
        if refuted:
            raise RuntimeError(f"Kernel {name} has REFUTED obligations: {refuted}")
        counts[name] = len(all_facts)
    return counts


def build_wasm_module() -> WasmPipelineModule:
    """Compile TapePulse's pure-idiomatic W7A8 Relaxed-SIMD Wasm binary."""
    pruned, rep = build_finbert_pipeline()
    if not rep.verified:
        raise RuntimeError(f"ISL demand slicing failed verification: {rep.summary()}")
    return pruned.compile_wasm(
        entry_name="classify_finbert_w7",
        simd128=True,
        relaxed_simd=True,
        fast_math=True,
        weight_table_arg=True,
        deduplicate_layers=True,
    )
