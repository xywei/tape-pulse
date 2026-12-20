"""Pack HuggingFace MiniLM-L6 safetensors into TapePulse TPW7 weight binary.

Produces a self-describing 16-byte-aligned binary (``finbert_l6_w7.bin``, ~21.86 MiB
< 25 MiB Cloudflare Workers Static Assets limit) whose named weight tensors map
directly onto Loopty's ``Pipeline.compile_wasm`` static ``arena_layout``:

  - Bytes 0..4:    ASCII magic ``b"TPW7"``
  - Bytes 4..8:    uint32 little-endian JSON header length ``H``
  - Bytes 8..8+H:  UTF-8 JSON metadata ``{"format":"TPW7","version":2,"weights":[{"name", "src", "nbytes"}, ...]}``
  - Zero-padding up to the next 16-byte boundary (``payload_offset``)
  - 16-byte-aligned tensor payload
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from finbert_loopty import MAX_TOKENS, N_FULL_LAYERS, N_PRUNED_LAYERS


def quantize_pack_w7_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [M, K] to u7 in [0, 127] (= s7 + 64), packed as [M//4, K//16, 4, 16]."""
    m, k = w.shape
    sc = np.maximum(np.max(np.abs(w), axis=-1) / 63.0, 1e-30).astype(np.float32)
    q_s7 = np.clip(np.round(w / sc[:, None]), -64, 63).astype(np.int32)
    q_u7 = (q_s7 + 64).astype(np.uint8)
    packed = np.ascontiguousarray(
        q_u7.reshape(m // 4, 4, k // 16, 16).transpose(0, 2, 1, 3)
    )
    return packed, np.ascontiguousarray(sc.reshape(m // 4, 4))


def quantize_embed_row_q8(we: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 embedding quantization."""
    sc = np.maximum(np.max(np.abs(we), axis=-1) / 127.0, 1e-30).astype(np.float32)
    q = np.clip(np.round(we / sc[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(sc)


def pack_safetensors_w7a8(safetensors_path: Path) -> tuple[bytes, dict[str, Any]]:
    """Convert HuggingFace FP32 6-layer MiniLM-L6 safetensors into TPW7 v2 binary."""
    with open(safetensors_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        raw = f.read()

    def get_t(name: str) -> np.ndarray:
        info = hdr[name]
        s, e = info["data_offsets"]
        return np.frombuffer(raw[s:e], dtype=np.float32).reshape(info["shape"]).copy()

    n_stack = N_FULL_LAYERS + N_PRUNED_LAYERS  # Layers 0..4 stacked

    we = get_t("bert.embeddings.word_embeddings.weight")
    we_q, we_s = quantize_embed_row_q8(we)
    pos_emb = np.ascontiguousarray(
        get_t("bert.embeddings.position_embeddings.weight")[:MAX_TOKENS],
        dtype=np.float32,
    )
    tok_type0 = np.ascontiguousarray(
        get_t("bert.embeddings.token_type_embeddings.weight")[0], dtype=np.float32
    )
    eln_w = np.ascontiguousarray(get_t("bert.embeddings.LayerNorm.weight"), dtype=np.float32)
    eln_b = np.ascontiguousarray(get_t("bert.embeddings.LayerNorm.bias"), dtype=np.float32)

    qkv_u7_list, qkv_s_list, qkv_b_list = [], [], []
    wo_u7_list, wo_s_list, wo_b_list = [], [], []
    ln1_w_list, ln1_b_list = [], []
    fc1_u7_list, fc1_s_list, fc1_b_list = [], [], []
    fc2_u7_list, fc2_s_list, fc2_b_list = [], [], []
    ln2_w_list, ln2_b_list = [], []

    for li in range(n_stack):
        p = f"bert.encoder.layer.{li}"
        qkv_w = np.concatenate(
            [
                get_t(f"{p}.attention.self.query.weight"),
                get_t(f"{p}.attention.self.key.weight"),
                get_t(f"{p}.attention.self.value.weight"),
            ],
            axis=0,
        )
        qkv_b = np.concatenate(
            [
                get_t(f"{p}.attention.self.query.bias"),
                get_t(f"{p}.attention.self.key.bias"),
                get_t(f"{p}.attention.self.value.bias"),
            ],
            axis=0,
        )
        u, s = quantize_pack_w7_row(qkv_w)
        qkv_u7_list.append(u)
        qkv_s_list.append(s)
        qkv_b_list.append(qkv_b.reshape(-1, 4))

        u, s = quantize_pack_w7_row(get_t(f"{p}.attention.output.dense.weight"))
        wo_u7_list.append(u)
        wo_s_list.append(s)
        wo_b_list.append(get_t(f"{p}.attention.output.dense.bias").reshape(-1, 4))

        ln1_w_list.append(get_t(f"{p}.attention.output.LayerNorm.weight"))
        ln1_b_list.append(get_t(f"{p}.attention.output.LayerNorm.bias"))

        u, s = quantize_pack_w7_row(get_t(f"{p}.intermediate.dense.weight"))
        fc1_u7_list.append(u)
        fc1_s_list.append(s)
        fc1_b_list.append(get_t(f"{p}.intermediate.dense.bias").reshape(-1, 4))

        u, s = quantize_pack_w7_row(get_t(f"{p}.output.dense.weight"))
        fc2_u7_list.append(u)
        fc2_s_list.append(s)
        fc2_b_list.append(get_t(f"{p}.output.dense.bias").reshape(-1, 4))

        ln2_w_list.append(get_t(f"{p}.output.LayerNorm.weight"))
        ln2_b_list.append(get_t(f"{p}.output.LayerNorm.bias"))

    # Final [CLS]-only Layer 5 (split Q and KV cleanly)
    p5 = f"bert.encoder.layer.{n_stack}"
    l5_q_u7, l5_q_s = quantize_pack_w7_row(get_t(f"{p5}.attention.self.query.weight"))
    l5_q_b = get_t(f"{p5}.attention.self.query.bias").reshape(-1, 4)
    l5_kv_w = np.concatenate(
        [
            get_t(f"{p5}.attention.self.key.weight"),
            get_t(f"{p5}.attention.self.value.weight"),
        ],
        axis=0,
    )
    l5_kv_b = np.concatenate(
        [
            get_t(f"{p5}.attention.self.key.bias"),
            get_t(f"{p5}.attention.self.value.bias"),
        ],
        axis=0,
    ).reshape(-1, 4)
    l5_kv_u7, l5_kv_s = quantize_pack_w7_row(l5_kv_w)
    l5_wo_u7, l5_wo_s = quantize_pack_w7_row(get_t(f"{p5}.attention.output.dense.weight"))
    l5_wo_b = get_t(f"{p5}.attention.output.dense.bias").reshape(-1, 4)
    l5_ln1_w = get_t(f"{p5}.attention.output.LayerNorm.weight")
    l5_ln1_b = get_t(f"{p5}.attention.output.LayerNorm.bias")
    l5_fc1_u7, l5_fc1_s = quantize_pack_w7_row(get_t(f"{p5}.intermediate.dense.weight"))
    l5_fc1_b = get_t(f"{p5}.intermediate.dense.bias").reshape(-1, 4)
    l5_fc2_u7, l5_fc2_s = quantize_pack_w7_row(get_t(f"{p5}.output.dense.weight"))
    l5_fc2_b = get_t(f"{p5}.output.dense.bias").reshape(-1, 4)
    l5_ln2_w = get_t(f"{p5}.output.LayerNorm.weight")
    l5_ln2_b = get_t(f"{p5}.output.LayerNorm.bias")

    pool_u7, pool_s = quantize_pack_w7_row(get_t("bert.pooler.dense.weight"))
    pool_b = get_t("bert.pooler.dense.bias").reshape(-1, 4)
    cls_w = get_t("classifier.weight")
    cls_b = get_t("classifier.bias")

    named_tensors: list[tuple[str, np.ndarray]] = [
        ("we_q", we_q),
        ("we_s", we_s),
        ("pos_emb", pos_emb),
        ("tok_type0", tok_type0),
        ("eln_w", eln_w),
        ("eln_b", eln_b),
        ("qkv_u7", np.stack(qkv_u7_list, axis=0)),
        ("qkv_s", np.stack(qkv_s_list, axis=0)),
        ("qkv_b", np.stack(qkv_b_list, axis=0)),
        ("wo_u7", np.stack(wo_u7_list, axis=0)),
        ("wo_s", np.stack(wo_s_list, axis=0)),
        ("wo_b", np.stack(wo_b_list, axis=0)),
        ("ln1_w", np.stack(ln1_w_list, axis=0)),
        ("ln1_b", np.stack(ln1_b_list, axis=0)),
        ("fc1_u7", np.stack(fc1_u7_list, axis=0)),
        ("fc1_s", np.stack(fc1_s_list, axis=0)),
        ("fc1_b", np.stack(fc1_b_list, axis=0)),
        ("fc2_u7", np.stack(fc2_u7_list, axis=0)),
        ("fc2_s", np.stack(fc2_s_list, axis=0)),
        ("fc2_b", np.stack(fc2_b_list, axis=0)),
        ("ln2_w", np.stack(ln2_w_list, axis=0)),
        ("ln2_b", np.stack(ln2_b_list, axis=0)),
        ("l5_q_u7", l5_q_u7),
        ("l5_q_s", l5_q_s),
        ("l5_q_b", l5_q_b),
        ("l5_kv_u7", l5_kv_u7),
        ("l5_kv_s", l5_kv_s),
        ("l5_kv_b", l5_kv_b),
        ("l5_wo_u7", l5_wo_u7),
        ("l5_wo_s", l5_wo_s),
        ("l5_wo_b", l5_wo_b),
        ("l5_ln1_w", l5_ln1_w),
        ("l5_ln1_b", l5_ln1_b),
        ("l5_fc1_u7", l5_fc1_u7),
        ("l5_fc1_s", l5_fc1_s),
        ("l5_fc1_b", l5_fc1_b),
        ("l5_fc2_u7", l5_fc2_u7),
        ("l5_fc2_s", l5_fc2_s),
        ("l5_fc2_b", l5_fc2_b),
        ("l5_ln2_w", l5_ln2_w),
        ("l5_ln2_b", l5_ln2_b),
        ("pool_u7", pool_u7),
        ("pool_s", pool_s),
        ("pool_b", pool_b),
        ("cls_w", cls_w),
        ("cls_b", cls_b),
    ]

    chunks: list[bytes] = []
    weights_meta: list[dict[str, Any]] = []
    offset = 0
    for name, arr in named_tensors:
        pad = (-offset) & 15
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        b = np.ascontiguousarray(arr).tobytes(order="C")
        weights_meta.append({"name": name, "src": offset, "nbytes": len(b)})
        chunks.append(b)
        offset += len(b)

    meta: dict[str, Any] = {
        "format": "TPW7",
        "version": 2,
        "labels": ["negative", "neutral", "positive"],
        "weight_bytes": offset,
        "weights": weights_meta,
    }
    hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    prefix_len = 8 + len(hdr_bytes)
    pad_len = (-prefix_len) & 15
    blob = (
        b"TPW7"
        + struct.pack("<I", len(hdr_bytes))
        + hdr_bytes
        + (b"\x00" * pad_len)
        + b"".join(chunks)
    )
    return blob, meta


def export_compact_vocab(tokenizer_json_path: Path, out_vocab_path: Path) -> int:
    """Extract compact {token: id} WordPiece map from HuggingFace tokenizer.json."""
    tok = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    out_vocab_path.parent.mkdir(parents=True, exist_ok=True)
    out_vocab_path.write_text(json.dumps(vocab, separators=(",", ":")), encoding="utf-8")
    return len(vocab)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory with model.safetensors and tokenizer.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "worker" / "public" / "weights",
        help="Output directory for finbert_l6_w7.bin and vocab.json",
    )
    args = parser.parse_args()

    blob, meta = pack_safetensors_w7a8(args.model_dir / "model.safetensors")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "finbert_l6_w7.bin"
    bin_path.write_bytes(blob)

    n_vocab = export_compact_vocab(
        args.model_dir / "tokenizer.json", args.out_dir / "vocab.json"
    )
    print(
        f"Packed {bin_path}: {len(blob):,} bytes ({len(blob) / 1048576:.2f} MiB, limit 25.00 MiB) | "
        f"{len(meta['weights'])} named tensors"
    )
    print(
        f"Exported {args.out_dir / 'vocab.json'}: {n_vocab:,} tokens "
        f"({(args.out_dir / 'vocab.json').stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
