"""Live Cloudflare Workers endpoint & latency verifier for TapePulse.

Usage:
    python3 bench/bench_cloudflare.py --url https://your-worker.workers.dev
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request


SAMPLE_HEADLINES = [
    "NVIDIA beats Q4 revenue expectations by 18% and raises full-year guidance sharply.",
    "Regional bank warns of surging commercial real estate defaults and slashes dividend.",
    "The Fed is rethinking how it signals interest rates. What could replace the dot plot?",
    "Perella Weinberg's stock plunge exposes Wall Street's run-on-the-rainmaker risk in a volatile quarter",
]


def http_json(url: str, *, payload: dict | None = None) -> tuple[int, dict, float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", "User-Agent": "TapePulseBench/1.0"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=20) as resp:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status, json.loads(resp.read().decode("utf-8")), dt_ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Base URL of deployed TapePulse Worker")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    # 1. Verify UI HTML
    req_ui = urllib.request.Request(f"{base}/", headers={"User-Agent": "TapePulseBench/1.0"})
    with urllib.request.urlopen(req_ui, timeout=20) as resp:
        html = resp.read().decode("utf-8")
        print(f"GET /              -> HTTP {resp.status} ({len(html):,} bytes)")

    # 2. Verify headlines feed before POST /api/score
    st, before, dt = http_json(f"{base}/api/headlines?limit=50")
    before_total = before["stats"]["total_scored"] + before["stats"]["pending_count"]
    print(
        f"GET /api/headlines -> HTTP {st} ({dt:.1f} ms) | "
        f"scored={before['stats']['total_scored']} pending={before['stats']['pending_count']} "
        f"avg_score={before['stats']['avg_score']}"
    )

    # 3. Verify POST /api/score (warm + zero D1 writes)
    for headline in SAMPLE_HEADLINES:
        st, res, dt = http_json(f"{base}/api/score", payload={"headline": headline})
        print(
            f"POST /api/score    -> HTTP {st} ({dt:.1f} ms wall) | "
            f"T={res['tokens']} (kept {res['pruned_to']}) | {res['label']:8s} ({res['score']:+4d}) | "
            f"{headline[:52]}"
        )

    # 4. Verify ZERO D1 writes occurred from POST /api/score
    _, after, _ = http_json(f"{base}/api/headlines?limit=50")
    after_total = after["stats"]["total_scored"] + after["stats"]["pending_count"]
    assert after_total == before_total, f"Expected zero D1 writes, row count changed {before_total} -> {after_total}"
    print(f"Zero-DB-write check PASSED: total rows unchanged ({before_total} == {after_total})")


if __name__ == "__main__":
    main()
