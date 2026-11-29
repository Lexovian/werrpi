#!/usr/bin/env python3
"""
WERR-Pi v4.1 Full-Power 400-Billionth-Bit Speed Test & Telemetry Collector.

Runs:
  1. Primary extraction at hex #100,000,000,000 (bit #400,000,000,000) in Zero-FP64 128-bit CUDA v4.1
  2. Independent Shifted+1 cross-verification at hex #100,000,000,001 (bit #400,000,000,004)
  3. Continuous background NVIDIA GPU telemetry (power W, temp C, SM clock MHz, utilization %, VRAM MiB)
  4. Saves full JSON telemetry artifact to `benchmarks/werrpi_400b_telemetry.json`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from werrpi import WerrPiOrchestrator, bellard_k_end  # noqa: E402
from werrpi.cuda_driver import get_cuda_backend  # noqa: E402


class GpuTelemetrySampler:
    def __init__(self, interval_sec: float = 1.0) -> None:
        self.interval_sec = interval_sec
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _query(self) -> dict | None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=power.draw,temperature.gpu,clocks.sm,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            return {
                "t": round(time.time(), 2),
                "power_w": float(parts[0]),
                "temp_c": float(parts[1]),
                "sm_mhz": float(parts[2]),
                "gpu_util_pct": float(parts[3]),
                "vram_mib": float(parts[4]),
            }
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._query()
            if s:
                self.samples.append(s)
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=3.0)
        if not self.samples:
            return {}
        n = len(self.samples)
        return {
            "sample_count": n,
            "avg_power_w": round(sum(s["power_w"] for s in self.samples) / n, 2),
            "peak_power_w": round(max(s["power_w"] for s in self.samples), 2),
            "avg_temp_c": round(sum(s["temp_c"] for s in self.samples) / n, 1),
            "peak_temp_c": round(max(s["temp_c"] for s in self.samples), 1),
            "avg_sm_mhz": round(sum(s["sm_mhz"] for s in self.samples) / n, 1),
            "peak_sm_mhz": round(max(s["sm_mhz"] for s in self.samples), 1),
            "avg_gpu_util_pct": round(sum(s["gpu_util_pct"] for s in self.samples) / n, 1),
        }


def run_pass(hex_pos: int, chunk_size: int, ckpt_path: Path, label: str) -> dict:
    print(f"\n>>> [{label}] Target: hex #{hex_pos:,} (bit #{hex_pos * 4:,}) | k_total={bellard_k_end(hex_pos):,}", flush=True)
    sampler = GpuTelemetrySampler(interval_sec=1.0)
    sampler.start()
    orch = WerrPiOrchestrator(backend="cuda", checkpoint_path=ckpt_path)
    res = orch.run_chunked(hex_pos=hex_pos, num_digits=30, algo="bellard", chunk_size=chunk_size)
    telemetry = sampler.stop()
    res["gpu_telemetry"] = telemetry

    rate = float(res["terms_per_sec"])
    modexps_per_sec = rate * 7.0
    avg_w = telemetry.get("avg_power_w", 0.0)
    terms_per_watt = (rate / avg_w) if avg_w > 0 else 0.0
    res["modexps_per_sec"] = round(modexps_per_sec, 1)
    res["terms_per_sec_per_watt"] = round(terms_per_watt, 1)

    print(
        f"    DONE in {res['elapsed_sec']:.3f}s | {rate:,.0f} terms/s ({modexps_per_sec/1e9:.3f}B modexp+div128/s)",
        flush=True,
    )
    print(f"    Hex (30) : {res['hex_digits']}", flush=True)
    if telemetry:
        print(
            f"    GPU      : avg {telemetry['avg_power_w']}W (peak {telemetry['peak_power_w']}W) | "
            f"avg {telemetry['avg_temp_c']}C (peak {telemetry['peak_temp_c']}C) | "
            f"SM {telemetry['avg_sm_mhz']} MHz | util {telemetry['avg_gpu_util_pct']}% | "
            f"{terms_per_watt/1e6:.2f}M terms/s/W",
            flush=True,
        )
    return res


def main() -> None:
    cu = get_cuda_backend()
    print("=" * 78, flush=True)
    print("  WERR-Pi v4.1 FULL-POWER 400-BILLIONTH-BIT SPEED TEST (Zero-FP64 128-bit)", flush=True)
    print(f"  GPU: {cu.device_name if cu else 'N/A'} (SM {cu.compute_cap if cu else 'N/A'}) | CPU threads: {os.cpu_count()}", flush=True)
    print("=" * 78, flush=True)

    # Warmup JIT + GPU clocks
    cu.bellard_chunk_u128(1_000_000, 0, 500_000)

    ckpt1 = ROOT / "benchmarks" / "werrpi_400b_pos0.jsonl"
    ckpt2 = ROOT / "benchmarks" / "werrpi_400b_pos1.jsonl"
    if ckpt1.exists():
        ckpt1.unlink()
    if ckpt2.exists():
        ckpt2.unlink()

    # Pass 1: hex #100,000,000,000 (bit #400,000,000,000)
    r0 = run_pass(100_000_000_000, chunk_size=2_000_000_000, ckpt_path=ckpt1, label="PRIMARY 400B-BIT")
    # Pass 2: Shifted +1 cross-verification at hex #100,000,000,001 (bit #400,000,000,004)
    r1 = run_pass(100_000_000_001, chunk_size=2_000_000_000, ckpt_path=ckpt2, label="SHIFTED+1 VERIFY")

    h0 = str(r0["hex_digits"])
    h1 = str(r1["hex_digits"])
    overlap_match = 0
    for a, b in zip(h0[1:], h1):
        if a == b:
            overlap_match += 1
        else:
            break

    verified_hex = h0[: overlap_match + 1]
    print("\n" + "=" * 78, flush=True)
    print(f"  PRIMARY   hex #100,000,000,000 : {h0}", flush=True)
    print(f"  SHIFTED+1 hex #100,000,000,001 :  {h1}", flush=True)
    print(f"  VERIFIED EXACT HEX DIGITS      : {verified_hex} ({len(verified_hex)} hex digits = {len(verified_hex)*4} bits!)", flush=True)
    print("=" * 78, flush=True)

    out_path = ROOT / "benchmarks" / "werrpi_400b_telemetry.json"
    out_path.write_text(
        json.dumps(
            {
                "device": cu.device_name if cu else "N/A",
                "compute_capability": list(cu.compute_cap) if cu else [],
                "cpu_logical_threads": os.cpu_count(),
                "primary": r0,
                "shifted_verify": r1,
                "verified_overlap_digits": overlap_match,
                "verified_hex": verified_hex,
                "verified_bits": len(verified_hex) * 4,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  Saved telemetry artifact -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
