"""Pack HuggingFace MiniLM-L6 safetensors into TapePulse TPW7 weight binary.

Produces a self-describing 16-byte-aligned binary (``finbert_l6_w7.bin``, ~21.81 MiB
< 25 MiB Cloudflare Workers Static Assets limit) whose named weight tensors map
directly onto Loopty's ``Pipeline.compile_wasm`` static ``arena_layout``.

Because Loopty's ``Pipeline.prune_dead_slices`` automatically peels Layer 5 at
compile time, all 6 encoder layers stack uniformly as ``(6, ...)`` tensors with
zero manual layer splitting.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from finbert_loopty import MAX_TOKENS, N_LAYERS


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
    """Convert HuggingFace FP32 6-layer MiniLM-L6 safetensors into TPW7 v3 binary."""
    with open(safetensors_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        raw = f.read()

    def get_t(name: str) -> np.ndarray:
        info = hdr[name]
        s, e = info["data_offsets"]
        return np.frombuffer(raw[s:e], dtype=np.float32).reshape(info["shape"]).copy()

    emb_w_q, emb_w_s = quantize_embed_row_q8(
        get_t("bert.embeddings.word_embeddings.weight")
    )
    pos_emb = np.ascontiguousarray(
        get_t("bert.embeddings.position_embeddings.weight")[:MAX_TOKENS],
        dtype=np.float32,
    )
    emb_type0 = np.ascontiguousarray(
        get_t("bert.embeddings.token_type_embeddings.weight")[0], dtype=np.float32
    )
    emb_ln_g = np.ascontiguousarray(
        get_t("bert.embeddings.LayerNorm.weight"), dtype=np.float32
    )
    emb_ln_b = np.ascontiguousarray(
        get_t("bert.embeddings.LayerNorm.bias"), dtype=np.float32
    )

    named_tensors: list[tuple[str, np.ndarray]] = [
        ("emb_w_q", emb_w_q),
        ("emb_w_s", emb_w_s),
        ("pos_emb", pos_emb),
        ("emb_type0", emb_type0),
        ("emb_ln_g", emb_ln_g),
        ("emb_ln_b", emb_ln_b),
    ]

    for prefix, sub in (
        ("wq", "attention.self.query"),
        ("wk", "attention.self.key"),
        ("wv", "attention.self.value"),
        ("wo", "attention.output.dense"),
        ("w1", "intermediate.dense"),
        ("w2", "output.dense"),
    ):
        u7_list, s_list, b_list = [], [], []
        for li in range(N_LAYERS):
            u, s = quantize_pack_w7_row(
                get_t(f"bert.encoder.layer.{li}.{sub}.weight")
            )
            b = get_t(f"bert.encoder.layer.{li}.{sub}.bias").reshape(-1, 4)
            u7_list.append(u)
            s_list.append(s)
            b_list.append(b)
        named_tensors.extend(
            [
                (f"{prefix}_u7", np.stack(u7_list, axis=0)),
                (f"{prefix}_s", np.stack(s_list, axis=0)),
                (f"{prefix}_b", np.stack(b_list, axis=0)),
            ]
        )

    for prefix, sub in (
        ("ln1", "attention.output.LayerNorm"),
        ("ln2", "output.LayerNorm"),
    ):
        named_tensors.extend(
            [
                (
                    f"{prefix}_g",
                    np.stack(
                        [get_t(f"bert.encoder.layer.{li}.{sub}.weight") for li in range(N_LAYERS)],
                        axis=0,
                    ),
                ),
                (
                    f"{prefix}_b",
                    np.stack(
                        [get_t(f"bert.encoder.layer.{li}.{sub}.bias") for li in range(N_LAYERS)],
                        axis=0,
                    ),
                ),
            ]
        )

    pool_u7, pool_s = quantize_pack_w7_row(get_t("bert.pooler.dense.weight"))
    pool_b = get_t("bert.pooler.dense.bias").reshape(-1, 4)
    cls_w = get_t("classifier.weight")
    cls_b = get_t("classifier.bias")

    named_tensors.extend(
        [
            ("pool_u7", pool_u7),
            ("pool_s", pool_s),
            ("pool_b", pool_b),
            ("cls_w", cls_w),
            ("cls_b", cls_b),
        ]
    )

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
        "version": 3,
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
