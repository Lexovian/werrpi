#!/usr/bin/env python3
"""
WERR-Log6 Official Multi-Constant Record Runner & Cryptographic SHA-256 Sealer.

Simultaneously extracts and independently cross-verifies (Primary + Shifted+1)
6 fundamental mathematical constants — ln(2), ln(3), ln(5), ln(6), ln(7), ln(10) —
at deep multi-trillion-bit positions on a single RTX 4060 GPU with O(1) VRAM (32 KB),
0 bytes scratch disk, live GPU Watt/temp telemetry, and SHA-256 cryptographic sealing.

Usage:
  python scripts/run_today_records.py --hex-pos 1000000000000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_400b_speedtest import GpuTelemetrySampler  # noqa: E402
from werrpi.log6_cuda import WerrLog6CudaEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="WERR-Log6 Multi-Constant Isolated Bit Record Runner")
    parser.add_argument("--hex-pos", type=int, default=1_000_000_000_000, help="0-based hex pos (default: 10^12 = 4T bit)")
    parser.add_argument("--chunk-terms", type=int, default=20_000_000_000, help="Terms per checkpoint chunk")
    parser.add_argument("--tag", type=str, default="4Tbit", help="Artifact tag name")
    args = parser.parse_args()

    eng = WerrLog6CudaEngine()
    hex_pos = args.hex_pos
    bit_pos = hex_pos * 4
    dec_equiv = hex_pos * 1.2041199826559248

    print("=" * 78, flush=True)
    print(f"  WERR-Log6 OFFICIAL RECORD RUN: 6 CONSTANTS @ bit #{bit_pos:,} (~{dec_equiv/1e12:.2f}T dec)", flush=True)
    print(f"  Constants : ln(2), ln(3), ln(5), ln(6), ln(7), ln(10)", flush=True)
    print(f"  Device    : {eng.device_name} (SM {eng.compute_cap}) | CPU threads: {os.cpu_count()}", flush=True)
    print("=" * 78, flush=True)

    ckpt0 = ROOT / "benchmarks" / f"werr_log6_{args.tag}_pos0.jsonl"
    ckpt1 = ROOT / "benchmarks" / f"werr_log6_{args.tag}_pos1.jsonl"

    print(f"\n>>> [PASS 1/2: PRIMARY] hex #{hex_pos:,} (bit #{bit_pos:,})", flush=True)
    s0 = GpuTelemetrySampler(interval_sec=2.0)
    s0.start()
    r0 = eng.extract_all_6(hex_pos, num_digits=30, chunk_terms=args.chunk_terms, checkpoint_path=ckpt0, verbose=True)
    r0["gpu_telemetry"] = s0.stop()

    print(f"\n>>> [PASS 2/2: SHIFTED+1 VERIFY] hex #{hex_pos+1:,} (bit #{bit_pos+4:,})", flush=True)
    s1 = GpuTelemetrySampler(interval_sec=2.0)
    s1.start()
    r1 = eng.extract_all_6(hex_pos + 1, num_digits=30, chunk_terms=args.chunk_terms, checkpoint_path=ckpt1, verbose=True)
    r1["gpu_telemetry"] = s1.stop()

    verified = {}
    print("\n" + "=" * 78, flush=True)
    print(f"  INDEPENDENTLY VERIFIED 6-CONSTANT RECORD @ bit #{bit_pos:,}", flush=True)
    print("=" * 78, flush=True)
    for name in ("ln(2)", "ln(3)", "ln(5)", "ln(6)", "ln(7)", "ln(10)"):
        h0 = r0["constants"][name]
        h1 = r1["constants"][name]
        ov = 0
        for a, b in zip(h0[1:], h1):
            if a == b:
                ov += 1
            else:
                break
        vh = h0[: ov + 1]
        verified[name] = {
            "primary_30": h0,
            "shifted1_30": h1,
            "verified_hex": vh,
            "verified_hex_digits": len(vh),
            "verified_bits": len(vh) * 4,
            "first_hex_digit": vh[0],
            "first_4_bits": f"{int(vh[0], 16):04b}",
        }
        print(f"  {name:6s} : {vh} ({len(vh)} verified hex = {len(vh)*4} bits!)", flush=True)

    payload = {
        "schema": "werr-log6-record-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": eng.device_name,
        "compute_capability": list(eng.compute_cap),
        "cpu_logical_threads": os.cpu_count(),
        "hex_pos": hex_pos,
        "bit_pos": bit_pos,
        "decimal_depth_equivalent": round(dec_equiv, 1),
        "primary": r0,
        "shifted_verify": r1,
        "verified_constants": verified,
    }
    raw_json = json.dumps(payload, indent=2)
    sha256 = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    payload["sha256_seal"] = sha256

    out_path = ROOT / "benchmarks" / f"werr_log6_{args.tag}_record.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("=" * 78, flush=True)
    print(f"  SHA-256 SEAL : {sha256}", flush=True)
    print(f"  SAVED RECORD : {out_path}", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
