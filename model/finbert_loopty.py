# ruff: noqa: F821
"""100% Glue-Free Loopty Wasm Relaxed-SIMD Engine for TapePulse.

Defines the complete distilled 6-layer MiniLM-L6 financial sentiment classifier
(22.7M parameters: 6 layers, d_model=384, d_ff=1536, 12 attention heads,
head_dim=32, Post-LN LayerNorm, GELU, [CLS] pooler + 3-class sentiment head)
purely as formally verified Loopty ``@kernel``s with body-level ``name: Arr[...]``
local arrays (0 REFUTED obligations under IslOracle, zero ``Scratch[...]``,
zero ``ScratchBuffer``, zero hand-written C), compiled end-to-end via
``Pipeline.compile_wasm(...)`` into a single freestanding Wasm Relaxed-SIMD
binary with static 16-byte-aligned liveness-colored arena allocation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from lanky.ledger import Status
from lanky.terms import dims

from loopty import (
    Arr,
    Fin,
    IslOracle,
    Pipeline,
    Schedule,
    facts_for,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.blocks import encoder_stack
from loopty.math import abs as l_abs
from loopty.math import exp, fmax, fmin, rint, sqrt, tanh, where
from loopty.pipeline import BufferSpec, LoopStage, SliceRef, Stage, WasmPipelineModule

#: Model hyperparameters (distilled 6-layer MiniLM-L6 financial sentiment model).
N_LAYERS = 6
N_FULL_LAYERS = 3   # Layers 0..2 run at full seq_len T (<= 28)
N_PRUNED_LAYERS = 2 # Layers 3..4 run at pruned keep_k = min(T, 14)
DIM = 384
HIDDEN = 1536
N_HEADS = 12
HEAD_DIM = 32
VOCAB_SIZE = 30522
N_CLASSES = 3
MAX_TOKENS = 28
DEFAULT_KEEP_K = 14
LN_EPS = 1e-12
INV_DIM = 1.0 / float(DIM)
INV_SQRT_HD = 1.0 / float(np.sqrt(float(HEAD_DIM)))
SENTIMENT_LABELS = ("negative", "neutral", "positive")

M4_DIM = DIM // 4          # 96
M4_HIDDEN = HIDDEN // 4    # 384
M4_QKV = (3 * DIM) // 4    # 288
M4_KV = (2 * DIM) // 4     # 192
NK_DIM = DIM // 16         # 24
NK_HIDDEN = HIDDEN // 16   # 96


# {{{ 1. Formally verified zero-glue Loopty @kernel definitions (body-local Arr[...])

m4, nk, nt, k, d, vocab, seq, nh, hd, keep_k, nc = dims(
    "m4 nk nt k d vocab seq nh hd keep_k nc"
)


@kernel
def embedding_lookup_i8_layernorm_quant(
    token_ids: Arr[Fin[nt], Fin[vocab]],
    we_q: Arr[Fin[vocab], Fin[d], np.int8],
    we_scale: Arr[Fin[vocab], np.float32],
    pos_emb: Arr[Fin[nt], Fin[d], np.float32],
    tok_type_emb: Arr[Fin[d], np.float32],
    ln_w: Arr[Fin[d], np.float32],
    ln_b: Arr[Fin[d], np.float32],
    inv_d: np.float32,
    eps: np.float32,
    y_out: Arr[Fin[nt], Fin[d], np.float32],
    x_q: Arr[Fin[nt], Fin[d], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
):
    """Fused int8 embedding gather + pos/token-type add + LayerNorm + int8 quant."""
    emb_tmp: Arr[Fin[nt], Fin[d], np.float32]
    mu: Arr[Fin[nt], np.float32]
    inv_std: Arr[Fin[nt], np.float32]
    amax: Arr[Fin[nt], np.float32]
    inv_s: Arr[Fin[nt], np.float32]
    for p in y_out.dom:
        for i0 in emb_tmp.dom[p]:
            emb_tmp[p, i0] = (
                (np.float32(0.0) + we_q[token_ids[p], i0]) * we_scale[token_ids[p]]
                + pos_emb[p, i0]
                + tok_type_emb[i0]
            )
        mu[p] = reduce_sum(emb_tmp[p, i1] for i1 in emb_tmp.dom[p]) * inv_d
        inv_std[p] = np.float32(1.0) / sqrt(
            reduce_sum(
                (emb_tmp[p, i2] - mu[p]) * (emb_tmp[p, i2] - mu[p])
                for i2 in emb_tmp.dom[p]
            )
            * inv_d
            + eps
        )
        amax[p] = np.float32(0.0)
        for i3 in y_out.dom[p]:
            y_out[p, i3] = (emb_tmp[p, i3] - mu[p]) * inv_std[p] * ln_w[i3] + ln_b[i3]
            amax[p] = fmax(amax[p], l_abs(y_out[p, i3]))
        x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
        inv_s[p] = np.float32(1.0) / x_scale[p]
        for i4 in x_q.dom[p]:
            x_q[p, i4] = np.int8(0) + rint(
                fmin(
                    fmax(y_out[p, i4] * inv_s[p], np.float32(-127.0)),
                    np.float32(127.0),
                )
            )
        x_sum[p] = reduce_sum(np.int32(0) + x_q[p, i5] for i5 in x_q.dom[p])


@kernel
def w7a8_gemm_2d(
    w_u7: Arr[Fin[m4], Fin[nk], Fin[4], Fin[16], np.uint8],
    w_scale: Arr[Fin[m4], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nt], Fin[16 * nk], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
    out: Arr[Fin[nt], Fin[4 * m4], np.float32],
):
    """Zero-hsum W7A8 shifted-7-bit GEMM lowered directly to 4x2 0x113 Relaxed-SIMD."""
    for t in w_scale.dom:
        for p in x_scale.dom:
            for r in w_scale.dom[t]:
                out[p, 4 * t + r] = bias[t, r] + (
                    w_scale[t, r]
                    * x_scale[p]
                    * (
                        reduce_sum(
                            (np.int32(0) + w_u7[t, kb, r, j])
                            * (np.int32(0) + x_q[p, 16 * kb + j])
                            for kb in w_u7.dom[t]
                            for j in w_u7.dom[t, kb, r]
                        )
                        - np.int32(64) * x_sum[p]
                    )
                )


@kernel
def quant_row_i8(
    x: Arr[Fin[nt], Fin[k], np.float32],
    x_q: Arr[Fin[nt], Fin[k], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
):
    """Per-row dynamic symmetric int8 quantization + int32 row sum."""
    amax: Arr[Fin[nt], np.float32]
    inv_s: Arr[Fin[nt], np.float32]
    for p in x_scale.dom:
        amax[p] = np.float32(0.0)
        for j1 in x.dom[p]:
            amax[p] = fmax(amax[p], l_abs(x[p, j1]))
        x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
        inv_s[p] = np.float32(1.0) / x_scale[p]
        for j2 in x_q.dom[p]:
            x_q[p, j2] = np.int8(0) + rint(
                fmin(
                    fmax(x[p, j2] * inv_s[p], np.float32(-127.0)),
                    np.float32(127.0),
                )
            )
        x_sum[p] = reduce_sum(np.int32(0) + x_q[p, j3] for j3 in x_q.dom[p])


@kernel
def residual_layernorm_quant_row(
    x: Arr[Fin[nt], Fin[d], np.float32],
    residual: Arr[Fin[nt], Fin[d], np.float32],
    weight: Arr[Fin[d], np.float32],
    bias: Arr[Fin[d], np.float32],
    inv_d: np.float32,
    eps: np.float32,
    y_out: Arr[Fin[nt], Fin[d], np.float32],
    x_q: Arr[Fin[nt], Fin[d], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
):
    """Fused Residual Add + LayerNorm + per-row int8 quantization + int32 sum."""
    res_buf: Arr[Fin[nt], Fin[d], np.float32]
    mu: Arr[Fin[nt], np.float32]
    inv_std: Arr[Fin[nt], np.float32]
    amax: Arr[Fin[nt], np.float32]
    inv_s: Arr[Fin[nt], np.float32]
    for p in y_out.dom:
        for i0 in res_buf.dom[p]:
            res_buf[p, i0] = x[p, i0] + residual[p, i0]
        mu[p] = reduce_sum(res_buf[p, i1] for i1 in res_buf.dom[p]) * inv_d
        inv_std[p] = np.float32(1.0) / sqrt(
            reduce_sum(
                (res_buf[p, i2] - mu[p]) * (res_buf[p, i2] - mu[p])
                for i2 in res_buf.dom[p]
            )
            * inv_d
            + eps
        )
        amax[p] = np.float32(0.0)
        for i3 in y_out.dom[p]:
            y_out[p, i3] = (res_buf[p, i3] - mu[p]) * inv_std[p] * weight[i3] + bias[i3]
            amax[p] = fmax(amax[p], l_abs(y_out[p, i3]))
        x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
        inv_s[p] = np.float32(1.0) / x_scale[p]
        for i4 in x_q.dom[p]:
            x_q[p, i4] = np.int8(0) + rint(
                fmin(
                    fmax(y_out[p, i4] * inv_s[p], np.float32(-127.0)),
                    np.float32(127.0),
                )
            )
        x_sum[p] = reduce_sum(np.int32(0) + x_q[p, i5] for i5 in x_q.dom[p])


@kernel
def gelu_quant_row(
    x: Arr[Fin[nt], Fin[k], np.float32],
    x_q: Arr[Fin[nt], Fin[k], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
):
    """Fused tanh-GELU (v128 Pade under fast_math) + per-row int8 quantization."""
    tmp: Arr[Fin[nt], Fin[k], np.float32]
    amax: Arr[Fin[nt], np.float32]
    inv_s: Arr[Fin[nt], np.float32]
    for p in x_scale.dom:
        amax[p] = np.float32(0.0)
        for j0 in tmp.dom[p]:
            tmp[p, j0] = (
                np.float32(0.5)
                * x[p, j0]
                * (
                    np.float32(1.0)
                    + tanh(
                        np.float32(0.7978845608)
                        * (
                            x[p, j0]
                            + np.float32(0.044715) * x[p, j0] * x[p, j0] * x[p, j0]
                        )
                    )
                )
            )
            amax[p] = fmax(amax[p], l_abs(tmp[p, j0]))
        x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
        inv_s[p] = np.float32(1.0) / x_scale[p]
        for j2 in x_q.dom[p]:
            x_q[p, j2] = np.int8(0) + rint(
                fmin(
                    fmax(tmp[p, j2] * inv_s[p], np.float32(-127.0)),
                    np.float32(127.0),
                )
            )
        x_sum[p] = reduce_sum(np.int32(0) + x_q[p, j3] for j3 in x_q.dom[p])


@kernel
def mha_with_importance_2d(
    qkv: Arr[Fin[seq], Fin[3 * DIM], np.float32],
    inv_sqrt_d: np.float32,
    out: Arr[Fin[seq], Fin[DIM], np.float32],
    tok_imp: Arr[Fin[seq], np.float32],
):
    """Bidirectional 12-head MHA returning context out[seq, 384] and tok_imp[seq]."""
    scores: Arr[Fin[N_HEADS], Fin[seq], Fin[seq], np.float32]
    m_buf: Arr[Fin[N_HEADS], Fin[seq], np.float32]
    probs: Arr[Fin[N_HEADS], Fin[seq], Fin[seq], np.float32]
    inv_l: Arr[Fin[N_HEADS], Fin[seq], np.float32]
    for j in tok_imp.dom:
        tok_imp[j] = np.float32(0.0)
    for h, i, j in scores.dom:
        scores[h, i, j] = inv_sqrt_d * reduce_sum(
            qkv[i, h * HEAD_DIM + e] * qkv[j, DIM + h * HEAD_DIM + e]
            for e in Fin[HEAD_DIM]
        )
    for h, i in m_buf.dom:
        if scores.dom[h, i].size > 0:
            m_buf[h, i] = reduce_max(scores[h, i, j1] for j1 in scores.dom[h, i])
    for h, i, j in probs.dom:
        probs[h, i, j] = exp(scores[h, i, j] - m_buf[h, i])
    for h, i in inv_l.dom:
        if probs.dom[h, i].size > 0:
            inv_l[h, i] = np.float32(1.0) / reduce_sum(
                probs[h, i, j2] for j2 in probs.dom[h, i]
            )
    for h, i in inv_l.dom:
        for e in Fin[HEAD_DIM]:
            out[i, h * HEAD_DIM + e] = np.float32(0.0)
    for h, i, j in probs.dom:
        if probs.dom[h, i].size > 0:
            tok_imp[j] += probs[h, i, j] * inv_l[h, i]
            for e in Fin[HEAD_DIM]:
                out[i, h * HEAD_DIM + e] += (
                    probs[h, i, j] * inv_l[h, i]
                ) * qkv[j, 2 * DIM + h * HEAD_DIM + e]


@kernel
def top_k_compact_rows(
    h_in: Arr[Fin[seq], Fin[d], np.float32],
    tok_imp: Arr[Fin[seq], np.float32],
    h_out: Arr[Fin[keep_k], Fin[d], np.float32],
):
    """Preserve token 0 ([CLS]) + top (keep_k - 1) rows in ascending order."""
    keep_mask: Arr[Fin[seq], np.int32]
    dst_pos: Arr[Fin[seq], np.int32]
    for i in keep_mask.dom:
        better = reduce_sum(
            where(
                j > np.int32(0),
                where(
                    tok_imp[j] > tok_imp[i],
                    np.int32(1),
                    where(
                        tok_imp[j] == tok_imp[i],
                        where(j < i, np.int32(1), np.int32(0)),
                        np.int32(0),
                    ),
                ),
                np.int32(0),
            )
            for j in tok_imp.dom
        )
        keep_mask[i] = where(
            i == np.int32(0),
            np.int32(1),
            where(better < h_out.dom.size - np.int32(1), np.int32(1), np.int32(0)),
        )
    for i in dst_pos.dom:
        dst_pos[i] = reduce_sum(
            where(j < i, keep_mask[j], np.int32(0)) for j in keep_mask.dom
        )
    for dst, c in h_out.dom:
        h_out[dst, c] = reduce_sum(
            where(
                keep_mask[i] != np.int32(0),
                where(dst_pos[i] == dst, h_in[i, c], np.float32(0.0)),
                np.float32(0.0),
            )
            for i in h_in.dom
        )


@kernel
def take_cls_row(
    h_in: Arr[Fin[seq], Fin[d], np.float32],
    h_cls: Arr[Fin[1], Fin[d], np.float32],
):
    """Extract token 0 ([CLS]) row for the exact [CLS]-only final layer."""
    for p, j in h_cls.dom:
        if h_in.dom.size > 0:
            h_cls[p, j] = h_in[0, j]


@kernel
def cls_only_mha(
    q0: Arr[Fin[1], Fin[DIM], np.float32],
    kv: Arr[Fin[seq], Fin[2 * DIM], np.float32],
    inv_sqrt_d: np.float32,
    out0: Arr[Fin[1], Fin[DIM], np.float32],
):
    """Exact [CLS]-only 12-head attention (row 0 of [seq, seq])."""
    s: Arr[Fin[N_HEADS], Fin[seq], np.float32]
    m_buf: Arr[Fin[N_HEADS], np.float32]
    p: Arr[Fin[N_HEADS], Fin[seq], np.float32]
    l_buf: Arr[Fin[N_HEADS], np.float32]
    for h, j in s.dom:
        s[h, j] = inv_sqrt_d * reduce_sum(
            q0[0, h * HEAD_DIM + e] * kv[j, h * HEAD_DIM + e] for e in Fin[HEAD_DIM]
        )
    for h in m_buf.dom:
        if s.dom[h].size > 0:
            m_buf[h] = reduce_max(s[h, j] for j in s.dom[h])
    for h, j in p.dom:
        p[h, j] = exp(s[h, j] - m_buf[h])
    for h in l_buf.dom:
        if p.dom[h].size > 0:
            l_buf[h] = np.float32(1.0) / reduce_sum(p[h, j] for j in p.dom[h])
    for h in l_buf.dom:
        for e in Fin[HEAD_DIM]:
            out0[0, h * HEAD_DIM + e] = np.float32(0.0)
    for h, j in p.dom:
        for e in Fin[HEAD_DIM]:
            if p.dom[h].size > 0:
                out0[0, h * HEAD_DIM + e] += (p[h, j] * l_buf[h]) * kv[
                    j, DIM + h * HEAD_DIM + e
                ]


@kernel
def pooler_tanh_classifier(
    pool_pre: Arr[Fin[1], Fin[d], np.float32],
    cls_w: Arr[Fin[nc], Fin[d], np.float32],
    cls_b: Arr[Fin[nc], np.float32],
    logits: Arr[Fin[nc], np.float32],
    probs: Arr[Fin[nc], np.float32],
):
    """Fused BERT pooler tanh + sequence-classification head + softmax."""
    pooled: Arr[Fin[d], np.float32]
    max_l: Arr[Fin[1], np.float32]
    exps: Arr[Fin[nc], np.float32]
    inv_s: Arr[Fin[1], np.float32]
    for e in pooled.dom:
        pooled[e] = tanh(pool_pre[0, e])
    for c in logits.dom:
        logits[c] = (
            reduce_sum(pooled[e] * cls_w[c, e] for e in pooled.dom) + cls_b[c]
        )
    for k0 in max_l.dom:
        if logits.dom.size > 0:
            max_l[k0] = reduce_max(logits[c] for c in logits.dom)
    for c in exps.dom:
        exps[c] = exp(logits[c] - max_l[0])
    for k0 in inv_s.dom:
        if exps.dom.size > 0:
            inv_s[k0] = np.float32(1.0) / reduce_sum(exps[c] for c in exps.dom)
    for c in probs.dom:
        probs[c] = exps[c] * inv_s[0]


ALL_KERNELS = (
    embedding_lookup_i8_layernorm_quant,
    w7a8_gemm_2d,
    quant_row_i8,
    residual_layernorm_quant_row,
    gelu_quant_row,
    mha_with_importance_2d,
    top_k_compact_rows,
    take_cls_row,
    cls_only_mha,
    pooler_tanh_classifier,
)


def verify_all_kernels() -> dict[str, int]:
    """Discharge all formal obligations under IslOracle (must be 0 REFUTED)."""
    summary: dict[str, int] = {}
    for knl in ALL_KERNELS:
        facts = facts_for(knl.term, IslOracle())
        refuted = [f for f in facts if f.status is Status.REFUTED]
        if refuted:
            raise AssertionError(
                f"Kernel {knl.term.name!r} has REFUTED obligations: {refuted}"
            )
        summary[knl.term.name] = len(facts)
    return summary


# }}}


# {{{ 2. Loopty 5-Pass Model-Surgery Analysis


def run_model_surgery_plan(seq_len: int = MAX_TOKENS) -> dict[str, Any]:
    """Execute Loopty's 5 model-surgery passes on the 6-layer MiniLM-L6 stack."""
    pipe = encoder_stack(
        "tapepulse_minilm_l6",
        n_layers=N_LAYERS,
        d_model=DIM,
        d_ff=HIDDEN,
        seq_len=seq_len,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
        eps=LN_EPS,
    )
    out_name = pipe.outputs[-1]
    pruned_pipe, slice_report = pipe.prune_dead_slices(
        {out_name: {0: (0, 1)}},
        size_hints={"T": seq_len, "D": DIM, "D_ff": HIDDEN},
    )

    linear_stages = [s for s in pruned_pipe.stages if "k_proj" in s.name]
    quant_verified = False
    waterfall_verified = False
    if linear_stages:
        raw_s = linear_stages[0].schedule
        sched0 = raw_s if isinstance(raw_s, Schedule) else Schedule(raw_s, target="wasm")
        quant_verified = sched0.quantize("w", scheme="W7A8") is not None
        waterfall_verified = sched0.tile_waterfall("t", widths=(8, 4, 1)) is not None

    budget = pruned_pipe.fit_budget(
        max_ms=10.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        shape_hints={"T": seq_len, "D": DIM, "D_ff": HIDDEN},
        precision_candidates=("Q8_0", "Q4_0"),
        output_demand={out_name: {0: (0, 1)}},
    )
    return {
        "pipeline_name": "tapepulse_minilm_l6",
        "n_layers": N_LAYERS,
        "seq_len": seq_len,
        "pruned_stages": len(slice_report.pruned_stages),
        "isl_flop_reduction_pct": round(100.0 * float(slice_report.flop_reduction_ratio), 2),
        "pass2_quantize_ok": quant_verified,
        "pass3_waterfall_ok": waterfall_verified,
        "budget_fits": bool(budget.fits),
        "budget_est_ms": round(float(budget.est_ms), 3),
        "budget_est_mem_mb": round(float(budget.est_mem_mb), 2),
        "budget_tile_widths": list(budget.tile_widths),
    }


# }}}


# {{{ 3. Zero-Glue 6-Layer W7A8 FinBERT Pipeline & Wasm Compilation


def _scheduled_kernels() -> dict[str, Any]:
    """Return checked target='wasm' schedules for attention & classifier kernels."""
    km = mha_with_importance_2d
    s_mha = (
        Schedule(km, target="wasm")
        .fuse(km.h[0], km.h[1], km.h[2], km.h[3], km.h[4], km.h[5])
        .fuse(km.i[0], km.i[1], km.i[2], km.i[3], km.i[4], km.i[5])
        .contract(km.scores, lambda h, i, j: j)
        .contract(km.m_buf, lambda h, i: 0)
        .contract(km.probs, lambda h, i, j: j)
        .contract(km.inv_l, lambda h, i: 0)
        .vectorize(km.probs.j)
    )
    kc = cls_only_mha
    s_cls_mha = (
        Schedule(kc, target="wasm")
        .fuse(kc.h[0], kc.h[1], kc.h[2], kc.h[3], kc.h[4], kc.h[5])
        .contract(kc.s, lambda h, j: j)
        .contract(kc.m_buf, lambda h: 0)
        .contract(kc.p, lambda h, j: j)
        .contract(kc.l_buf, lambda h: 0)
        .vectorize(kc.p.j)
    )
    kp = pooler_tanh_classifier
    s_pool = Schedule(kp, target="wasm").vectorize(kp.pooled.e)
    return {
        "mha": s_mha,
        "cls_mha": s_cls_mha,
        "pool": s_pool,
    }


def _encoder_layer_stages(
    *,
    prefix: str,
    layer_expr: str,
    h_buf: str,
    xq_d: str,
    xs: str,
    xsum: str,
    qkv_buf: str,
    ctx_buf: str,
    proj_buf: str,
    mid_buf: str,
    inter_buf: str,
    xq_h: str,
    tok_imp_buf: str,
    s_mha: Schedule,
) -> list[Stage]:
    """One full Transformer encoder layer (W7A8 QKV -> MHA -> O -> LN -> FFN -> LN)."""
    qkv_u7_stride = M4_QKV * NK_DIM * 4 * 16
    qkv_s_stride = M4_QKV * 4
    wo_u7_stride = M4_DIM * NK_DIM * 4 * 16
    wo_s_stride = M4_DIM * 4
    fc1_u7_stride = M4_HIDDEN * NK_DIM * 4 * 16
    fc1_s_stride = M4_HIDDEN * 4
    fc2_u7_stride = M4_DIM * NK_HIDDEN * 4 * 16
    fc2_s_stride = M4_DIM * 4

    return [
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": SliceRef("qkv_u7", f"({layer_expr}) * {qkv_u7_stride}"),
                "w_scale": SliceRef("qkv_s", f"({layer_expr}) * {qkv_s_stride}"),
                "bias": SliceRef("qkv_b", f"({layer_expr}) * {qkv_s_stride}"),
                "x_q": xq_d,
                "x_scale": xs,
                "x_sum": xsum,
                "out": qkv_buf,
            },
            name=f"{prefix}_qkv",
        ),
        Stage(
            s_mha,
            args={
                "qkv": qkv_buf,
                "inv_sqrt_d": INV_SQRT_HD,
                "out": ctx_buf,
                "tok_imp": tok_imp_buf,
            },
            name=f"{prefix}_mha",
        ),
        Stage(
            quant_row_i8,
            args={"x": ctx_buf, "x_q": xq_d, "x_scale": xs, "x_sum": xsum},
            name=f"{prefix}_q_ctx",
        ),
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": SliceRef("wo_u7", f"({layer_expr}) * {wo_u7_stride}"),
                "w_scale": SliceRef("wo_s", f"({layer_expr}) * {wo_s_stride}"),
                "bias": SliceRef("wo_b", f"({layer_expr}) * {wo_s_stride}"),
                "x_q": xq_d,
                "x_scale": xs,
                "x_sum": xsum,
                "out": proj_buf,
            },
            name=f"{prefix}_wo",
        ),
        Stage(
            residual_layernorm_quant_row,
            args={
                "x": h_buf,
                "residual": proj_buf,
                "weight": SliceRef("ln1_w", f"({layer_expr}) * {DIM}"),
                "bias": SliceRef("ln1_b", f"({layer_expr}) * {DIM}"),
                "inv_d": INV_DIM,
                "eps": LN_EPS,
                "y_out": mid_buf,
                "x_q": xq_d,
                "x_scale": xs,
                "x_sum": xsum,
            },
            name=f"{prefix}_ln1",
        ),
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": SliceRef("fc1_u7", f"({layer_expr}) * {fc1_u7_stride}"),
                "w_scale": SliceRef("fc1_s", f"({layer_expr}) * {fc1_s_stride}"),
                "bias": SliceRef("fc1_b", f"({layer_expr}) * {fc1_s_stride}"),
                "x_q": xq_d,
                "x_scale": xs,
                "x_sum": xsum,
                "out": inter_buf,
            },
            name=f"{prefix}_fc1",
        ),
        Stage(
            gelu_quant_row,
            args={"x": inter_buf, "x_q": xq_h, "x_scale": xs, "x_sum": xsum},
            name=f"{prefix}_gelu",
        ),
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": SliceRef("fc2_u7", f"({layer_expr}) * {fc2_u7_stride}"),
                "w_scale": SliceRef("fc2_s", f"({layer_expr}) * {fc2_s_stride}"),
                "bias": SliceRef("fc2_b", f"({layer_expr}) * {fc2_s_stride}"),
                "x_q": xq_h,
                "x_scale": xs,
                "x_sum": xsum,
                "out": proj_buf,
            },
            name=f"{prefix}_fc2",
        ),
        Stage(
            residual_layernorm_quant_row,
            args={
                "x": mid_buf,
                "residual": proj_buf,
                "weight": SliceRef("ln2_w", f"({layer_expr}) * {DIM}"),
                "bias": SliceRef("ln2_b", f"({layer_expr}) * {DIM}"),
                "inv_d": INV_DIM,
                "eps": LN_EPS,
                "y_out": h_buf,
                "x_q": xq_d,
                "x_scale": xs,
                "x_sum": xsum,
            },
            name=f"{prefix}_ln2",
        ),
    ]


def build_finbert_pipeline() -> Pipeline:
    """Build the complete 6-layer MiniLM-L6 W7A8 FinBERT Pipeline (zero C glue)."""
    scheds = _scheduled_kernels()
    n_stack = N_FULL_LAYERS + N_PRUNED_LAYERS  # 5 stacked full layers (0..4)

    stages: list[Any] = [
        # 1. Embeddings + Embedding LayerNorm + per-token int8 quant [T, 384]
        Stage(
            embedding_lookup_i8_layernorm_quant,
            args={
                "token_ids": "token_ids",
                "we_q": "we_q",
                "we_scale": "we_s",
                "pos_emb": "pos_emb",
                "tok_type_emb": "tok_type0",
                "ln_w": "eln_w",
                "ln_b": "eln_b",
                "inv_d": INV_DIM,
                "eps": LN_EPS,
                "y_out": "h_full",
                "x_q": "xq_full",
                "x_scale": "xs_full",
                "x_sum": "xsum_full",
            },
            name="embed_ln",
        ),
        # 2. Layers 0..2 at full sequence length T
        LoopStage(
            "l0",
            N_FULL_LAYERS,
            _encoder_layer_stages(
                prefix="l0",
                layer_expr="l0",
                h_buf="h_full",
                xq_d="xq_full",
                xs="xs_full",
                xsum="xsum_full",
                qkv_buf="qkv_full",
                ctx_buf="ctx_full",
                proj_buf="proj_full",
                mid_buf="mid_full",
                inter_buf="inter_full",
                xq_h="xq_h_full",
                tok_imp_buf="tok_imp_full",
                s_mha=scheds["mha"],
            ),
            name="layers_full",
        ),
        # 3. Attention-guided token pruning after Layer 2: [T, 384] -> [K, 384]
        Stage(
            top_k_compact_rows,
            args={
                "h_in": "h_full",
                "tok_imp": "tok_imp_full",
                "h_out": "h_pruned",
            },
            name="prune_l2",
        ),
        Stage(
            quant_row_i8,
            args={
                "x": "h_pruned",
                "x_q": "xq_p",
                "x_scale": "xs_p",
                "x_sum": "xsum_p",
            },
            name="quant_pruned",
        ),
        # 4. Layers 3..4 at compacted sequence length K = min(T, 14)
        LoopStage(
            "l1",
            N_PRUNED_LAYERS,
            _encoder_layer_stages(
                prefix="l1",
                layer_expr=f"l1 + {N_FULL_LAYERS}",
                h_buf="h_pruned",
                xq_d="xq_p",
                xs="xs_p",
                xsum="xsum_p",
                qkv_buf="qkv_p",
                ctx_buf="ctx_p",
                proj_buf="proj_p",
                mid_buf="mid_p",
                inter_buf="inter_p",
                xq_h="xq_h_p",
                tok_imp_buf="tok_imp_p",
                s_mha=scheds["mha"],
            ),
            name="layers_pruned",
        ),
        # 5. Layer 5: Exact [CLS]-only final encoder layer (0.000000 accuracy loss)
        Stage(
            take_cls_row,
            args={"h_in": "h_pruned", "h_cls": "h_cls"},
            name="l5_take_cls",
        ),
        Stage(
            quant_row_i8,
            args={
                "x": "h_cls",
                "x_q": "xq_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
            },
            name="l5_quant_cls",
        ),
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": "l5_q_u7",
                "w_scale": "l5_q_s",
                "bias": "l5_q_b",
                "x_q": "xq_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
                "out": "l5_q0",
            },
            name="l5_q",
        ),
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": "l5_kv_u7",
                "w_scale": "l5_kv_s",
                "bias": "l5_kv_b",
                "x_q": "xq_p",
                "x_scale": "xs_p",
                "x_sum": "xsum_p",
                "out": "l5_kv",
            },
            name="l5_kv",
        ),
        Stage(
            scheds["cls_mha"],
            args={
                "q0": "l5_q0",
                "kv": "l5_kv",
                "inv_sqrt_d": INV_SQRT_HD,
                "out0": "l5_ctx",
            },
            name="l5_cls_mha",
        ),
        Stage(
            quant_row_i8,
            args={
                "x": "l5_ctx",
                "x_q": "xq_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
            },
            name="l5_q_ctx",
        ),
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": "l5_wo_u7",
                "w_scale": "l5_wo_s",
                "bias": "l5_wo_b",
                "x_q": "xq_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
                "out": "l5_proj",
            },
            name="l5_wo",
        ),
        Stage(
            residual_layernorm_quant_row,
            args={
                "x": "h_cls",
                "residual": "l5_proj",
                "weight": "l5_ln1_w",
                "bias": "l5_ln1_b",
                "inv_d": INV_DIM,
                "eps": LN_EPS,
                "y_out": "l5_mid",
                "x_q": "xq_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
            },
            name="l5_ln1",
        ),
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": "l5_fc1_u7",
                "w_scale": "l5_fc1_s",
                "bias": "l5_fc1_b",
                "x_q": "xq_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
                "out": "l5_inter",
            },
            name="l5_fc1",
        ),
        Stage(
            gelu_quant_row,
            args={
                "x": "l5_inter",
                "x_q": "xq_h_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
            },
            name="l5_gelu",
        ),
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": "l5_fc2_u7",
                "w_scale": "l5_fc2_s",
                "bias": "l5_fc2_b",
                "x_q": "xq_h_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
                "out": "l5_proj",
            },
            name="l5_fc2",
        ),
        Stage(
            residual_layernorm_quant_row,
            args={
                "x": "l5_mid",
                "residual": "l5_proj",
                "weight": "l5_ln2_w",
                "bias": "l5_ln2_b",
                "inv_d": INV_DIM,
                "eps": LN_EPS,
                "y_out": "h_cls",
                "x_q": "xq_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
            },
            name="l5_ln2",
        ),
        # 6. Pooler (W7A8) + tanh + 3-class sentiment head + softmax
        Stage(
            w7a8_gemm_2d,
            args={
                "w_u7": "pool_u7",
                "w_scale": "pool_s",
                "bias": "pool_b",
                "x_q": "xq_cls",
                "x_scale": "xs_cls",
                "x_sum": "xsum_cls",
                "out": "pool_pre",
            },
            name="pooler_dense",
        ),
        Stage(
            scheds["pool"],
            args={
                "pool_pre": "pool_pre",
                "cls_w": "cls_w",
                "cls_b": "cls_b",
                "logits": "logits",
                "probs": "probs",
            },
            name="classifier_head",
        ),
    ]

    weight_specs: dict[str, BufferSpec] = {
        "we_q": BufferSpec("we_q", shape=(VOCAB_SIZE, DIM), dtype=np.int8),
        "we_s": BufferSpec("we_s", shape=(VOCAB_SIZE,), dtype=np.float32),
        "pos_emb": BufferSpec("pos_emb", shape=("T", DIM), dtype=np.float32),
        "tok_type0": BufferSpec("tok_type0", shape=(DIM,), dtype=np.float32),
        "eln_w": BufferSpec("eln_w", shape=(DIM,), dtype=np.float32),
        "eln_b": BufferSpec("eln_b", shape=(DIM,), dtype=np.float32),
        # Stacked layers 0..4
        "qkv_u7": BufferSpec("qkv_u7", shape=(n_stack, M4_QKV, NK_DIM, 4, 16), dtype=np.uint8),
        "qkv_s": BufferSpec("qkv_s", shape=(n_stack, M4_QKV, 4), dtype=np.float32),
        "qkv_b": BufferSpec("qkv_b", shape=(n_stack, M4_QKV, 4), dtype=np.float32),
        "wo_u7": BufferSpec("wo_u7", shape=(n_stack, M4_DIM, NK_DIM, 4, 16), dtype=np.uint8),
        "wo_s": BufferSpec("wo_s", shape=(n_stack, M4_DIM, 4), dtype=np.float32),
        "wo_b": BufferSpec("wo_b", shape=(n_stack, M4_DIM, 4), dtype=np.float32),
        "ln1_w": BufferSpec("ln1_w", shape=(n_stack, DIM), dtype=np.float32),
        "ln1_b": BufferSpec("ln1_b", shape=(n_stack, DIM), dtype=np.float32),
        "fc1_u7": BufferSpec("fc1_u7", shape=(n_stack, M4_HIDDEN, NK_DIM, 4, 16), dtype=np.uint8),
        "fc1_s": BufferSpec("fc1_s", shape=(n_stack, M4_HIDDEN, 4), dtype=np.float32),
        "fc1_b": BufferSpec("fc1_b", shape=(n_stack, M4_HIDDEN, 4), dtype=np.float32),
        "fc2_u7": BufferSpec("fc2_u7", shape=(n_stack, M4_DIM, NK_HIDDEN, 4, 16), dtype=np.uint8),
        "fc2_s": BufferSpec("fc2_s", shape=(n_stack, M4_DIM, 4), dtype=np.float32),
        "fc2_b": BufferSpec("fc2_b", shape=(n_stack, M4_DIM, 4), dtype=np.float32),
        "ln2_w": BufferSpec("ln2_w", shape=(n_stack, DIM), dtype=np.float32),
        "ln2_b": BufferSpec("ln2_b", shape=(n_stack, DIM), dtype=np.float32),
        # Final [CLS]-only layer 5
        "l5_q_u7": BufferSpec("l5_q_u7", shape=(M4_DIM, NK_DIM, 4, 16), dtype=np.uint8),
        "l5_q_s": BufferSpec("l5_q_s", shape=(M4_DIM, 4), dtype=np.float32),
        "l5_q_b": BufferSpec("l5_q_b", shape=(M4_DIM, 4), dtype=np.float32),
        "l5_kv_u7": BufferSpec("l5_kv_u7", shape=(M4_KV, NK_DIM, 4, 16), dtype=np.uint8),
        "l5_kv_s": BufferSpec("l5_kv_s", shape=(M4_KV, 4), dtype=np.float32),
        "l5_kv_b": BufferSpec("l5_kv_b", shape=(M4_KV, 4), dtype=np.float32),
        "l5_wo_u7": BufferSpec("l5_wo_u7", shape=(M4_DIM, NK_DIM, 4, 16), dtype=np.uint8),
        "l5_wo_s": BufferSpec("l5_wo_s", shape=(M4_DIM, 4), dtype=np.float32),
        "l5_wo_b": BufferSpec("l5_wo_b", shape=(M4_DIM, 4), dtype=np.float32),
        "l5_ln1_w": BufferSpec("l5_ln1_w", shape=(DIM,), dtype=np.float32),
        "l5_ln1_b": BufferSpec("l5_ln1_b", shape=(DIM,), dtype=np.float32),
        "l5_fc1_u7": BufferSpec("l5_fc1_u7", shape=(M4_HIDDEN, NK_DIM, 4, 16), dtype=np.uint8),
        "l5_fc1_s": BufferSpec("l5_fc1_s", shape=(M4_HIDDEN, 4), dtype=np.float32),
        "l5_fc1_b": BufferSpec("l5_fc1_b", shape=(M4_HIDDEN, 4), dtype=np.float32),
        "l5_fc2_u7": BufferSpec("l5_fc2_u7", shape=(M4_DIM, NK_HIDDEN, 4, 16), dtype=np.uint8),
        "l5_fc2_s": BufferSpec("l5_fc2_s", shape=(M4_DIM, 4), dtype=np.float32),
        "l5_fc2_b": BufferSpec("l5_fc2_b", shape=(M4_DIM, 4), dtype=np.float32),
        "l5_ln2_w": BufferSpec("l5_ln2_w", shape=(DIM,), dtype=np.float32),
        "l5_ln2_b": BufferSpec("l5_ln2_b", shape=(DIM,), dtype=np.float32),
        # Pooler + classifier
        "pool_u7": BufferSpec("pool_u7", shape=(M4_DIM, NK_DIM, 4, 16), dtype=np.uint8),
        "pool_s": BufferSpec("pool_s", shape=(M4_DIM, 4), dtype=np.float32),
        "pool_b": BufferSpec("pool_b", shape=(M4_DIM, 4), dtype=np.float32),
        "cls_w": BufferSpec("cls_w", shape=(N_CLASSES, DIM), dtype=np.float32),
        "cls_b": BufferSpec("cls_b", shape=(N_CLASSES,), dtype=np.float32),
    }

    inputs: dict[str, BufferSpec] = {
        "token_ids": BufferSpec("token_ids", shape=("T",), dtype=np.int64),
        **weight_specs,
    }
    outputs: dict[str, BufferSpec] = {
        "logits": BufferSpec("logits", shape=(N_CLASSES,), dtype=np.float32),
        "probs": BufferSpec("probs", shape=(N_CLASSES,), dtype=np.float32),
    }

    # Explicit shapes only for W7A8 GEMM output buffers (whose kernel extent is 4*m4);
    # all other ~25 internal arena buffers are auto-inferred by Pipeline.
    gemm_out_buffers: dict[str, BufferSpec] = {
        "qkv_full": BufferSpec("qkv_full", shape=("T", 3 * DIM), dtype=np.float32),
        "proj_full": BufferSpec("proj_full", shape=("T", DIM), dtype=np.float32),
        "inter_full": BufferSpec("inter_full", shape=("T", HIDDEN), dtype=np.float32),
        "qkv_p": BufferSpec("qkv_p", shape=("keep_k", 3 * DIM), dtype=np.float32),
        "proj_p": BufferSpec("proj_p", shape=("keep_k", DIM), dtype=np.float32),
        "inter_p": BufferSpec("inter_p", shape=("keep_k", HIDDEN), dtype=np.float32),
        "l5_q0": BufferSpec("l5_q0", shape=(1, DIM), dtype=np.float32),
        "l5_kv": BufferSpec("l5_kv", shape=("keep_k", 2 * DIM), dtype=np.float32),
        "l5_proj": BufferSpec("l5_proj", shape=(1, DIM), dtype=np.float32),
        "l5_inter": BufferSpec("l5_inter", shape=(1, HIDDEN), dtype=np.float32),
        "pool_pre": BufferSpec("pool_pre", shape=(1, DIM), dtype=np.float32),
    }

    return Pipeline(
        "tapepulse_finbert_l6_w7",
        stages,
        inputs=inputs,
        outputs=outputs,
        buffers=gemm_out_buffers,
        alignment=16,
        size_hints={
            "T": MAX_TOKENS,
            "keep_k": DEFAULT_KEEP_K,
            "vocab": VOCAB_SIZE,
            "d": DIM,
            "k": HIDDEN,
            "nh": N_HEADS,
            "hd": HEAD_DIM,
            "nc": N_CLASSES,
        },
    )


def build_wasm_module() -> WasmPipelineModule:
    """Compile the 100% Loopty-generated freestanding Wasm Relaxed-SIMD module."""
    pipe = build_finbert_pipeline()
    weight_names = tuple(k for k in pipe.inputs if k != "token_ids")
    return pipe.compile_wasm(
        entry_name="classify_finbert_w7",
        shape_hints={
            "T": MAX_TOKENS,
            "keep_k": DEFAULT_KEEP_K,
            "vocab": VOCAB_SIZE,
            "d": DIM,
            "k": HIDDEN,
            "nh": N_HEADS,
            "hd": HEAD_DIM,
            "nc": N_CLASSES,
        },
        alignment=16,
        weights=weight_names,
        weight_table_arg=True,
        deduplicate_layers=True,
        simd128=True,
        relaxed_simd=True,
        relaxed_dot_mode="i16x8",
        fast_math=True,
    )


# }}}
