"""Pack HuggingFace MiniLM-L6 safetensors into TapePulse self-describing W7A8 binary.

Binary format (``finbert_l6_w7.bin``, ~21.86 MB < 25 MiB Cloudflare Static Assets cap):
  - Bytes 0..4:    ASCII magic ``b"TPW7"``
  - Bytes 4..8:    uint32 little-endian JSON header length ``H``
  - Bytes 8..8+H:  UTF-8 JSON metadata (cfg, ln_eps, tensor byte offsets relative to payload start)
  - Zero-padding up to the next 16-byte boundary (``payload_offset``)
  - Aligned tensor payload (every tensor 16-byte aligned for direct v128.load)
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np


def quantize_pack_w7_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [M, K] to u7 in [0, 127] (= s7 + 64), packed as [M//4, K//16, 4, 16]."""
    m, k = w.shape
    sc = np.maximum(np.max(np.abs(w), axis=-1) / 63.0, 1e-30).astype(np.float32)
    q_s7 = np.clip(np.round(w / sc[:, None]), -64, 63).astype(np.int32)
    q_u7 = (q_s7 + 64).astype(np.uint8)
    packed = np.ascontiguousarray(
        q_u7.reshape(m // 4, 4, k // 16, 16).transpose(0, 2, 1, 3)
    )
    return packed, np.ascontiguousarray(sc)


def quantize_embed_row_q8(we: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 embedding quantization."""
    sc = np.maximum(np.max(np.abs(we), axis=-1) / 127.0, 1e-30).astype(np.float32)
    q = np.clip(np.round(we / sc[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(sc)


def pack_safetensors_w7a8(safetensors_path: Path, n_layers: int = 6) -> tuple[bytes, dict[str, Any]]:
    """Convert HuggingFace FP32 safetensors into a single self-describing TPW7 binary."""
    with open(safetensors_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        raw = f.read()

    def get_t(name: str) -> np.ndarray:
        info = hdr[name]
        s, e = info["data_offsets"]
        return np.frombuffer(raw[s:e], dtype=np.float32).reshape(info["shape"]).copy()

    chunks: list[bytes] = []
    offset = 0

    def push(arr: np.ndarray) -> int:
        nonlocal offset
        pad = (-offset) & 15
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        b = np.ascontiguousarray(arr).tobytes()
        ptr = offset
        chunks.append(b)
        offset += len(b)
        return ptr

    we = get_t("bert.embeddings.word_embeddings.weight")
    we_q, we_s = quantize_embed_row_q8(we)
    pool_wu7, pool_ws = quantize_pack_w7_row(get_t("bert.pooler.dense.weight"))
    dim = int(we.shape[1])
    hidden = int(get_t("bert.encoder.layer.0.intermediate.dense.weight").shape[0])
    n_heads = dim // 32

    meta: dict[str, Any] = {
        "format": "TPW7",
        "cfg": [n_layers, dim, hidden, n_heads, dim // n_heads, int(we.shape[0]), 1, 3],
        "ln_eps": 1e-12,
        "labels": ["negative", "neutral", "positive"],
        "we_q": push(we_q),
        "we_s": push(we_s),
        "pos_emb": push(get_t("bert.embeddings.position_embeddings.weight")[:64]),
        "tok_type0": push(get_t("bert.embeddings.token_type_embeddings.weight")[0]),
        "eln_w": push(get_t("bert.embeddings.LayerNorm.weight")),
        "eln_b": push(get_t("bert.embeddings.LayerNorm.bias")),
        "pool_wu7": push(pool_wu7),
        "pool_ws": push(pool_ws),
        "pool_b": push(get_t("bert.pooler.dense.bias")),
        "cls_w": push(get_t("classifier.weight")),
        "cls_b": push(get_t("classifier.bias")),
        "layers": [],
    }

    for li in range(n_layers):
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
        qkv_u7, qkv_s = quantize_pack_w7_row(qkv_w)
        wo_u7, wo_s = quantize_pack_w7_row(get_t(f"{p}.attention.output.dense.weight"))
        fc1_u7, fc1_s = quantize_pack_w7_row(get_t(f"{p}.intermediate.dense.weight"))
        fc2_u7, fc2_s = quantize_pack_w7_row(get_t(f"{p}.output.dense.weight"))
        meta["layers"].append(
            [
                push(qkv_u7),
                push(qkv_s),
                push(qkv_b),
                push(wo_u7),
                push(wo_s),
                push(get_t(f"{p}.attention.output.dense.bias")),
                push(get_t(f"{p}.attention.output.LayerNorm.weight")),
                push(get_t(f"{p}.attention.output.LayerNorm.bias")),
                push(fc1_u7),
                push(fc1_s),
                push(get_t(f"{p}.intermediate.dense.bias")),
                push(fc2_u7),
                push(fc2_s),
                push(get_t(f"{p}.output.dense.bias")),
                push(get_t(f"{p}.output.LayerNorm.weight")),
                push(get_t(f"{p}.output.LayerNorm.bias")),
            ]
        )

    meta["weight_bytes"] = offset
    hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    prefix_len = 8 + len(hdr_bytes)
    pad_len = (-prefix_len) & 15
    blob = b"TPW7" + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + (b"\x00" * pad_len) + b"".join(chunks)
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
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory with model.safetensors and tokenizer.json")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "worker" / "public" / "weights",
        help="Output directory for finbert_l6_w7.bin and vocab.json",
    )
    parser.add_argument("--n-layers", type=int, default=6)
    args = parser.parse_args()

    blob, meta = pack_safetensors_w7a8(args.model_dir / "model.safetensors", n_layers=args.n_layers)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "finbert_l6_w7.bin"
    bin_path.write_bytes(blob)

    n_vocab = export_compact_vocab(args.model_dir / "tokenizer.json", args.out_dir / "vocab.json")
    print(f"Packed {bin_path}: {len(blob):,} bytes ({len(blob) / 1048576:.2f} MiB, limit 25.00 MiB)")
    print(f"Exported {args.out_dir / 'vocab.json'}: {n_vocab:,} tokens ({(args.out_dir / 'vocab.json').stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
