"""
CLI entry point for WERR-Pi (`python -m werrpi`).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from werrpi.bellard import available_backends, bellard_k_end, extract_pi_hex
from werrpi.orchestrator import WerrPiOrchestrator
from werrpi.verifier import verify_hex_position


def _format_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} sec"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} hours"
    if seconds < 86400 * 365:
        return f"{seconds / 86400:.1f} days"
    return f"{seconds / (86400 * 365):.2f} years"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WERR-Pi: O(1)-Memory Bellard/BBP Pi Hex Digit Extractor (C/Rust/CUDA + WERR System-1)"
    )
    parser.add_argument("--hex-pos", type=int, default=10000, help="0-based hex digit position (default: 10000)")
    parser.add_argument("--digits", type=int, default=20, help="Number of hex digits to extract (1-32 on 128-bit CUDA)")
    parser.add_argument("--algo", choices=["bellard", "bbp"], default="bellard", help="Formula (default: bellard)")
    parser.add_argument("--backend", choices=["auto", "hybrid", "cuda", "rust", "c", "python_mp"], default="auto")
    parser.add_argument("--threads", type=int, default=0, help="Worker threads/processes (0 = auto)")
    parser.add_argument("--chunk-size", type=int, default=50000, help="Chunk size for orchestrated mode")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional JSONL checkpoint file path")
    parser.add_argument("--verify", action="store_true", help="Run dual-formula (Bellard+BBP) & shifted cross-check")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark throughput & estimate ETA to 10^15/10^16")
    args = parser.parse_args()

    print("=" * 72)
    print("  WERR-Pi: Constant-Storage O(1)-RAM Pi Hex Digit Extraction Engine")
    print("=" * 72)
    print(f"  CPU Threads : {os.cpu_count()} | Backends: {available_backends()}")

    if args.verify:
        rep = verify_hex_position(
            hex_pos=args.hex_pos,
            num_digits=args.digits,
            backend=args.backend,
            num_threads=args.threads,
        )
        print(f"  Position    : hex #{rep.hex_pos:,} (bit #{rep.bit_pos:,}) | Backend: {rep.backend}")
        print(f"  Bellard     : {rep.bellard_hex} ({rep.bellard_sec:.4f}s)")
        print(f"  BBP         : {rep.bbp_hex} ({rep.bbp_sec:.4f}s)")
        print(f"  Shifted +1  :  {rep.shifted_hex}")
        print(
            f"  Audit       : dual_match={rep.dual_formula_match} | "
            f"shifted_match={rep.shifted_overlap_match} | "
            f"known_ref={rep.known_ref_match} | verified_digits={rep.verified_digits}"
        )
        return

    orch = WerrPiOrchestrator(
        backend=args.backend,
        num_threads=args.threads,
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
    )
    res = orch.run_chunked(
        hex_pos=args.hex_pos,
        num_digits=args.digits,
        algo=args.algo,
        chunk_size=args.chunk_size,
    )
    print(f"  Position    : hex #{res['hex_pos']:,} (bit #{res['bit_pos']:,})")
    print(f"  Formula     : {res['algo']} | Backend: {res['backend']} | GAP-0331: {res['modular_audit']}")
    print(f"  Hex Digits  : {res['hex_digits']}")
    print(f"  Chunks      : {res['chunks_total']} (resumed: {res['chunks_resumed']})")
    print(f"  Elapsed     : {res['elapsed_sec']:.4f}s ({res['terms_per_sec']:,.0f} terms/s)")

    if args.benchmark:
        rate = max(float(res["terms_per_sec"]), 1.0)
        print("\n  --- Honest Scaling Projection (Current Backend Speed) ---")
        for target_exp in (6, 9, 12, 15, 16):
            target_hex = 10**target_exp
            k_terms = bellard_k_end(target_hex)
            # Complexity scales as O(n log n) due to modular exponentiation bit-length
            log_factor = max(1.0, (target_hex.bit_length()) / max(1, args.hex_pos.bit_length()))
            eta_sec = (k_terms / rate) * log_factor
            print(f"    hex 10^{target_exp:2d} (bit {4*target_hex:>19,d}) -> ETA: {_format_eta(eta_sec)}")


if __name__ == "__main__":
    main()
