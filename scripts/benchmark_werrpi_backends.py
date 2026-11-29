#!/usr/bin/env python3
"""
4-Way WERR-Pi Backend Showdown: Python (32-Thread) vs C11/OpenMP vs Rust vs NVIDIA CUDA (RTX 4060).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from werrpi import available_backends, bellard_k_end, extract_pi_hex  # noqa: E402


def bench_backend(backend: str, hex_pos: int) -> tuple[str, float, float]:
    # Warmup small call for GPU/pool init
    extract_pi_hex(1000, num_digits=8, algo="bellard", backend=backend)
    t0 = time.perf_counter()
    hx, _, _ = extract_pi_hex(hex_pos, num_digits=10, algo="bellard", backend=backend)
    dt = time.perf_counter() - t0
    rate = bellard_k_end(hex_pos) / max(dt, 1e-9)
    return hx, dt, rate


def main() -> None:
    avail = available_backends()
    print("=" * 78)
    print("  WERR-Pi 4-Way Native Backend Showdown (O(1) RAM Bellard Hex Extractor)")
    print(f"  CPU Threads: {os.cpu_count()} | Backends: {avail}")
    print("=" * 78)

    for hex_pos in (100_000, 1_000_000, 10_000_000):
        print(f"\n--- Target: hex #{hex_pos:,} (bit #{hex_pos * 4:,}) ---")
        base_dt = None
        for be in ("python_mp", "c", "rust", "cuda"):
            if not avail.get(be):
                print(f"  {be:10s} : NOT AVAILABLE")
                continue
            if be == "python_mp" and hex_pos > 1_000_000:
                print(f"  {be:10s} : skipped (>60s projected)")
                continue
            hx, dt, rate = bench_backend(be, hex_pos)
            if base_dt is None:
                base_dt = dt
            speedup = (base_dt / dt) if base_dt and dt > 0 else 1.0
            print(f"  {be:10s} : {hx} | {dt:8.4f}s | {rate:13,.0f} terms/s | {speedup:7.1f}x")


if __name__ == "__main__":
    main()
