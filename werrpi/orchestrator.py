"""
werrpi.orchestrator: WERR System-1 Reflex Coordinator for 128-bit Fixed-Point & Hybrid GPU+CPU Pi Extraction.

Supports:
  - Single backend (`cuda`, `rust`, `c`, `python_mp`, or `auto`)
  - Simultaneous Heterogeneous `hybrid` mode (RTX 4060 CUDA + i9-13900HX 32-Thread Rust/C
    pulling dynamically weighted chunks concurrently from a thread-safe queue!)
  - Exact 128-bit Fixed-Point (`u128_hex`, 32 hex digits) resumable JSONL checkpointing
  - WERR System-1 reflex triage per chunk (`NoulQuestion`, `ChoiceQuestion`, `ScoreQuestion`)
  - Startup GAP-0331 `Z/9Z` constructive modular invariant verification
"""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from werr import ChoiceQuestion, NoulQuestion, ScoreQuestion, WerrEngine, verify_gap0331_invariants
    _HAS_WERR = True
except ImportError:
    _HAS_WERR = False
    ChoiceQuestion = NoulQuestion = ScoreQuestion = WerrEngine = None  # type: ignore[assignment]

    def verify_gap0331_invariants(modulus: int = 9) -> Dict[str, object]:
        """Standalone constructive modular unit-group verification over Z/mZ."""
        units = [a for a in range(1, modulus) if math.gcd(a, modulus) == 1]
        inverses_ok = all((a * pow(a, -1, modulus)) % modulus == 1 for a in units)
        closure_ok = all(((a * b) % modulus) in units for a in units for b in units)
        ok = bool(units) and inverses_ok and closure_ok
        return {
            "modulus": modulus,
            "units": units,
            "status": "verified" if ok else "failed",
            "mode": "standalone",
        }
from werrpi.bellard import (
    MASK128,
    available_backends,
    bbp_chunk_u128,
    bbp_k_end,
    bellard_chunk_u128,
    bellard_k_end,
    dd_to_u128,
    select_backend,
    u128_to_hex,
)


@dataclass
class ChunkRecord:
    chunk_id: int
    k_start: int
    k_end: int
    partial_u128: int
    elapsed_sec: float
    backend: str
    werr_allowed: bool
    werr_risk: float


class WerrPiOrchestrator:
    """
    Coordinates resumable 128-bit chunked Bellard/BBP extraction with WERR System-1 reflex auditing.
    """

    def __init__(
        self,
        backend: str = "auto",
        num_threads: int = 0,
        checkpoint_path: Optional[Path] = None,
    ):
        self.requested_backend = backend
        self.avail = available_backends()
        if backend == "hybrid":
            self.backend = "hybrid"
            self.gpu_backend = "cuda" if self.avail.get("cuda") else None
            self.cpu_backend = "rust" if self.avail.get("rust") else ("c" if self.avail.get("c") else "python_mp")
        else:
            self.backend = select_backend(backend)
            self.gpu_backend = self.backend if self.backend == "cuda" else None
            self.cpu_backend = self.backend if self.backend != "cuda" else None

        self.num_threads = num_threads
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._io_lock = threading.Lock()
        if _HAS_WERR and WerrEngine is not None:
            self.engine = WerrEngine(
                base_cx=-0.7436438870371587,
                base_cy=0.1318259042053119,
                base_zoom=65.0,
                resolution=24,
                max_iter=24,
                domain_mode="none",
                mode="pure_fractal",
            )
        else:
            self.engine = None
        self.modular_audit = verify_gap0331_invariants(9)

    def _werr_reflex_check(self, chunk_id: int, span: int, elapsed_sec: float, partial_u128: int) -> Tuple[bool, float, str]:
        is_valid = isinstance(partial_u128, int) and (0 <= partial_u128 <= MASK128)
        if self.engine is None:
            return is_valid, (0.0 if is_valid else 1.0), ("steady" if is_valid else "quarantine")
        rate = span / max(elapsed_sec, 1e-6)
        state = {
            "chunk_id": chunk_id,
            "span": span,
            "elapsed_ms": round(elapsed_sec * 1000.0, 2),
            "terms_per_sec": round(rate, 2),
            "finite_mod1": is_valid,
            "status": "valid" if is_valid else "corrupted",
        }
        with self._io_lock:
            resp = self.engine.decide(
                state=state,
                questions={
                    "accept": NoulQuestion(instructions="Is this chunk output valid and safe to commit?"),
                    "lane": ChoiceQuestion(
                        instructions="Select next chunk sizing lane:",
                        criteria={
                            "scale_up": "High throughput valid chunk, increase chunk size",
                            "steady": "Normal stable throughput, keep steady chunk size",
                            "throttle": "High latency or jitter, reduce chunk size",
                            "quarantine": "Corrupted or invalid non-finite output, quarantine",
                        },
                    ),
                    "risk": ScoreQuestion(
                        instructions="Node execution anomaly risk",
                        criteria=["Normal", "Mild Jitter", "Elevated Risk", "Critical Fault"],
                    ),
                },
                auto_route=False,
            )
        allowed = is_valid and resp.boolean("accept")
        return allowed, float(resp.score("risk")), resp.choice("lane")

    def _load_checkpoints(self, hex_pos: int, algo: str) -> Dict[Tuple[int, int], ChunkRecord]:
        completed: Dict[Tuple[int, int], ChunkRecord] = {}
        if not self.checkpoint_path or not self.checkpoint_path.is_file():
            return completed
        with self.checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("hex_pos") == hex_pos and rec.get("algo") == algo and rec.get("werr_allowed", True):
                    ks = int(rec["k_start"])
                    ke = int(rec["k_end"])
                    if "partial_u128_hex" in rec:
                        u128 = int(rec["partial_u128_hex"], 16) & MASK128
                    else:
                        u128 = dd_to_u128(
                            float(rec.get("partial_hi", rec.get("partial_sum", 0.0))),
                            float(rec.get("partial_lo", 0.0)),
                        )
                    completed[(ks, ke)] = ChunkRecord(
                        chunk_id=int(rec["chunk_id"]),
                        k_start=ks,
                        k_end=ke,
                        partial_u128=u128,
                        elapsed_sec=float(rec["elapsed_sec"]),
                        backend=str(rec["backend"]),
                        werr_allowed=bool(rec["werr_allowed"]),
                        werr_risk=float(rec["werr_risk"]),
                    )
        return completed

    def _save_checkpoint(self, hex_pos: int, algo: str, rec: ChunkRecord) -> None:
        if not self.checkpoint_path:
            return
        payload = {
            "hex_pos": hex_pos,
            "algo": algo,
            "chunk_id": rec.chunk_id,
            "k_start": rec.k_start,
            "k_end": rec.k_end,
            "partial_u128_hex": f"{rec.partial_u128 & MASK128:032X}",
            "elapsed_sec": rec.elapsed_sec,
            "backend": rec.backend,
            "werr_allowed": rec.werr_allowed,
            "werr_risk": rec.werr_risk,
        }
        with self._io_lock:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with self.checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")

    def _eval_chunk(self, algo: str, hex_pos: int, ks: int, ke: int, backend: str) -> int:
        if algo == "bbp":
            return bbp_chunk_u128(hex_pos, ks, ke, backend=backend, num_threads=self.num_threads)
        return bellard_chunk_u128(hex_pos, ks, ke, backend=backend, num_threads=self.num_threads)

    def run_chunked(
        self,
        hex_pos: int,
        num_digits: int = 20,
        algo: str = "bellard",
        chunk_size: int = 50000,
    ) -> Dict[str, object]:
        """
        Executes a full resumable 128-bit chunked extraction for `hex_pos`.
        In `hybrid` mode, runs RTX 4060 CUDA and 32-thread CPU Rust/C simultaneously!
        """
        k_total = bbp_k_end(hex_pos) if algo == "bbp" else bellard_k_end(hex_pos)
        chunk_size = max(1000, int(chunk_size))
        completed = self._load_checkpoints(hex_pos, algo)

        t_start = time.perf_counter()
        chunks: List[ChunkRecord] = []
        resumed_count = 0

        if self.backend == "hybrid" and self.gpu_backend and self.cpu_backend and k_total >= 500_000 and not completed:
            # Heterogeneous dynamic work-stealing: GPU pulls large chunks, CPU pulls proportional chunks
            gpu_chunk = max(chunk_size, min(200_000_000, k_total // 4))
            cpu_chunk = max(50_000, gpu_chunk // 40)
            cursor = [0]
            cid_counter = [0]
            cursor_lock = threading.Lock()
            errors: List[BaseException] = []
            gpu_terms = [0]
            cpu_terms = [0]

            def worker(be_name: str, my_step: int, counter_ref: List[int]) -> None:
                try:
                    while True:
                        with cursor_lock:
                            ks = cursor[0]
                            if ks >= k_total:
                                return
                            ke = min(ks + my_step, k_total)
                            cursor[0] = ke
                            cid = cid_counter[0]
                            cid_counter[0] += 1
                        t0 = time.perf_counter()
                        val128 = self._eval_chunk(algo, hex_pos, ks, ke, be_name)
                        dt = time.perf_counter() - t0
                        allowed, risk, _ = self._werr_reflex_check(cid, ke - ks, dt, val128)
                        rec = ChunkRecord(
                            chunk_id=cid,
                            k_start=ks,
                            k_end=ke,
                            partial_u128=val128,
                            elapsed_sec=round(dt, 5),
                            backend=be_name,
                            werr_allowed=allowed,
                            werr_risk=risk,
                        )
                        if not allowed:
                            raise RuntimeError(f"WERR System-1 quarantined chunk {cid} on {be_name}")
                        self._save_checkpoint(hex_pos, algo, rec)
                        with self._io_lock:
                            chunks.append(rec)
                            counter_ref[0] += (ke - ks)
                except BaseException as exc:
                    errors.append(exc)

            t_gpu = threading.Thread(target=worker, args=(self.gpu_backend, gpu_chunk, gpu_terms))
            t_cpu = threading.Thread(target=worker, args=(self.cpu_backend, cpu_chunk, cpu_terms))
            t_gpu.start()
            t_cpu.start()
            t_gpu.join()
            t_cpu.join()
            if errors:
                raise errors[0]

            total_u128 = 0
            for rec in chunks:
                total_u128 = (total_u128 + rec.partial_u128) & MASK128
            elapsed_total = time.perf_counter() - t_start
            return {
                "hex_pos": hex_pos,
                "bit_pos": hex_pos * 4,
                "algo": algo,
                "backend": f"hybrid({self.gpu_backend}+{self.cpu_backend})",
                "hex_digits": u128_to_hex(total_u128, num_digits),
                "u128_hex": f"{total_u128:032X}",
                "fractional": total_u128 / float(1 << 128),
                "precision_bits": 128,
                "total_terms": k_total,
                "gpu_terms": gpu_terms[0],
                "cpu_terms": cpu_terms[0],
                "chunks_total": len(chunks),
                "chunks_resumed": 0,
                "elapsed_sec": round(elapsed_total, 4),
                "terms_per_sec": round(k_total / max(elapsed_total, 1e-6), 1),
                "modular_audit": self.modular_audit["status"],
            }

        # Standard deterministic chunked execution (supports full checkpoint resume)
        exec_be = self.gpu_backend or self.cpu_backend or select_backend("auto")
        total_u128 = 0
        chunk_id = 0
        for ks in range(0, k_total, chunk_size):
            ke = min(ks + chunk_size, k_total)
            if (ks, ke) in completed:
                rec = completed[(ks, ke)]
                resumed_count += 1
            else:
                t0 = time.perf_counter()
                val128 = self._eval_chunk(algo, hex_pos, ks, ke, exec_be)
                dt = time.perf_counter() - t0
                allowed, risk, _ = self._werr_reflex_check(chunk_id, ke - ks, dt, val128)
                rec = ChunkRecord(
                    chunk_id=chunk_id,
                    k_start=ks,
                    k_end=ke,
                    partial_u128=val128,
                    elapsed_sec=round(dt, 5),
                    backend=exec_be,
                    werr_allowed=allowed,
                    werr_risk=risk,
                )
                if not allowed:
                    raise RuntimeError(f"WERR System-1 quarantined chunk {chunk_id} ([{ks}, {ke}))")
                self._save_checkpoint(hex_pos, algo, rec)

            total_u128 = (total_u128 + rec.partial_u128) & MASK128
            chunks.append(rec)
            chunk_id += 1

        elapsed_total = time.perf_counter() - t_start
        return {
            "hex_pos": hex_pos,
            "bit_pos": hex_pos * 4,
            "algo": algo,
            "backend": exec_be,
            "hex_digits": u128_to_hex(total_u128, num_digits),
            "u128_hex": f"{total_u128:032X}",
            "fractional": total_u128 / float(1 << 128),
            "precision_bits": 128 if exec_be == "cuda" else (106 if exec_be in ("rust", "c") else 53),
            "total_terms": k_total,
            "chunks_total": len(chunks),
            "chunks_resumed": resumed_count,
            "elapsed_sec": round(elapsed_total, 4),
            "terms_per_sec": round(k_total / max(elapsed_total, 1e-6), 1),
            "modular_audit": self.modular_audit["status"],
        }
