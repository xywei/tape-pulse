"""Compile TapePulse's freestanding Loopty Wasm Relaxed-SIMD binary."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from finbert_loopty import build_wasm_module, run_model_surgery_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "worker" / "src" / "finbert_l6_w7.wasm",
        help="Output .wasm binary path",
    )
    parser.add_argument(
        "--skip-surgery",
        action="store_true",
        help="Skip running the 5-pass Pipeline.fit_budget surgery report",
    )
    args = parser.parse_args()

    if not args.skip_surgery:
        plan = run_model_surgery_plan(seq_len=28)
        print("Loopty 5-Pass Model-Surgery Report:")
        print(json.dumps(plan, indent=2))

    mod = build_wasm_module()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(mod.wasm_bytes)
    gz = len(gzip.compress(mod.wasm_bytes, 9))
    print(
        f"Compiled {args.out}: {mod.size_bytes} B ({mod.size_bytes / 1024:.2f} KiB) raw / "
        f"{gz} B ({gz / 1024:.2f} KiB) gzip"
    )
    print(
        f"SIMD128 opcodes: {mod.simd_opcode_count} total | "
        f"i32x4.relaxed_dot_i8x16_i7x16_add_s={mod.simd_opcode_breakdown.get('i32x4.relaxed_dot_i8x16_i7x16_add_s', 0)} | "
        f"f32x4.relaxed_madd={mod.simd_opcode_breakdown.get('f32x4.relaxed_madd', 0)}"
    )


if __name__ == "__main__":
    main()
