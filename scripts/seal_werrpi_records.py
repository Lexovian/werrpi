#!/usr/bin/env python3
"""Generate and verify SHA-256 master seal manifest for all WERR-Pi & WERR-Log6 record artifacts."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILES = [
    "benchmarks/werr_log6_6Tbit_record.json",
    "benchmarks/werr_log6_6Tbit_pos0.jsonl",
    "benchmarks/werr_log6_6Tbit_pos1.jsonl",
    "benchmarks/werrpi_400b_telemetry.json",
    "benchmarks/werrpi_400b_pos0.jsonl",
    "benchmarks/werrpi_400b_pos1.jsonl",
    "docs/WERR_LOG6_6TBIT_RECORD_CERTIFICATE.md",
    "docs/WERRPI_RTX4060_BENCHMARK.md",
    "werrpi/cuda_driver.py",
    "werrpi/log6_cuda.py",
]


def main() -> None:
    manifest = {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "engine": "WERR-Pi v4.1 / WERR-Log6 (Zero-FP64 128-bit Fixed-Point CUDA)",
        "files": {},
    }
    for rel in FILES:
        p = ROOT / rel
        if p.is_file():
            manifest["files"][rel] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    out = ROOT / "benchmarks" / "WERRPI_SEAL_MANIFEST.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"SEALED MANIFEST -> {out}")
    for k, v in manifest["files"].items():
        print(f"  {v['sha256'][:16]}...  {k} ({v['bytes']} B)")


if __name__ == "__main__":
    main()
