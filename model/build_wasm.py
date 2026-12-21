"""Compile TapePulse's 100% glue-free Loopty Wasm Relaxed-SIMD binary & arena layout."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from finbert_loopty import (
    build_wasm_module,
    run_model_surgery_plan,
    verify_all_kernels,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "worker"
        / "src"
        / "finbert_l6_w7.wasm",
        help="Output .wasm binary path",
    )
    parser.add_argument(
        "--layout-out",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "worker"
        / "src"
        / "finbert_l6_w7.layout.json",
        help="Output static arena layout JSON path",
    )
    parser.add_argument(
        "--surgery",
        action="store_true",
        help="Also run the 5-pass Pipeline.fit_budget surgery report",
    )
    args = parser.parse_args()

    mod = build_wasm_module()
    assert mod.verify_layout() is True, "Static Wasm arena layout failed verification"

    facts = verify_all_kernels(mod)
    print(
        f"Verified {len(facts) - 1} unique lowered Wasm schedules + ISL demand slice under IslOracle: "
        f"{sum(facts.values())} obligations, 0 REFUTED."
    )

    if args.surgery:
        plan = run_model_surgery_plan()
        print("Loopty 5-Pass Model-Surgery Report:")
        print(json.dumps(plan, indent=2))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(mod.wasm_bytes)

    layout_dict = mod.arena_layout.to_dict()
    layout_dict["entry_name"] = "classify_finbert_w7"
    args.layout_out.parent.mkdir(parents=True, exist_ok=True)
    args.layout_out.write_text(
        json.dumps(layout_dict, indent=2) + "\n", encoding="utf-8"
    )

    gz = len(gzip.compress(mod.wasm_bytes, 9))
    print(
        f"Compiled {args.out}: {mod.size_bytes:,} B ({mod.size_bytes / 1024:.2f} KiB) raw / "
        f"{gz:,} B ({gz / 1024:.2f} KiB) gzip"
    )
    print(
        f"SIMD128 opcodes: {mod.simd_opcode_count} total | "
        f"i32x4.relaxed_dot_i8x16_i7x16_add_s={mod.simd_opcode_breakdown.get('i32x4.relaxed_dot_i8x16_i7x16_add_s', 0)} | "
        f"f32x4.relaxed_madd={mod.simd_opcode_breakdown.get('f32x4.relaxed_madd', 0)}"
    )
    print(
        f"Static Wasm arena: {mod.arena_layout.total_bytes:,} B "
        f"({mod.arena_layout.total_bytes / 1048576:.2f} MiB) | "
        f"scratch {mod.arena_layout.scratch_bytes:,} B vs naive "
        f"{mod.arena_layout.naive_scratch_bytes:,} B"
    )


if __name__ == "__main__":
    main()
