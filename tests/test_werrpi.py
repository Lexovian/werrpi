"""
Unit and mathematical verification tests for WERR-Pi (Bellard + BBP + WERR Orchestrator).
"""
import tempfile
import unittest
from pathlib import Path

from werrpi import (
    KNOWN_PI_HEX,
    WerrPiOrchestrator,
    bellard_chunk,
    bellard_k_end,
    extract_pi_hex,
    frac_to_hex,
    verify_hex_position,
)


class TestWerrPi(unittest.TestCase):
    def test_known_hex_positions_dual_formula(self):
        """Verify Bellard == BBP == Shifted+1 == Mathematical Ground Truth."""
        for pos, expected in KNOWN_PI_HEX.items():
            rep = verify_hex_position(hex_pos=pos, num_digits=10, check_digits=8, num_threads=1)
            self.assertTrue(rep.dual_formula_match, f"Bellard != BBP at pos={pos}: {rep}")
            self.assertTrue(rep.shifted_overlap_match, f"Shifted overlap failed at pos={pos}: {rep}")
            self.assertTrue(rep.known_ref_match, f"Ref mismatch at pos={pos}: got {rep.bellard_hex}, expected {expected}")
            self.assertGreaterEqual(rep.verified_digits, 8)

    def test_chunk_splitting_invariance(self):
        """Splitting Bellard into arbitrary chunks must match monolithic evaluation."""
        pos = 2500
        full_hex, full_frac, _ = extract_pi_hex(pos, num_digits=10, algo="bellard", num_threads=1)
        k_end = bellard_k_end(pos)
        mid = k_end // 2
        p1 = bellard_chunk(pos, 0, mid, num_threads=1)
        p2 = bellard_chunk(pos, mid, k_end, num_threads=1)
        combined_hex = frac_to_hex((p1 + p2) % 1.0, 10)
        self.assertEqual(full_hex[:9], combined_hex[:9])
        self.assertAlmostEqual(full_frac, (p1 + p2) % 1.0, places=10)

    def test_orchestrator_checkpoint_resume(self):
        """Verify WERR System-1 orchestrator writes and resumes JSONL checkpoints cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "werrpi_ckpt.jsonl"
            orch = WerrPiOrchestrator(num_threads=1, checkpoint_path=ckpt)
            res1 = orch.run_chunked(hex_pos=1000, num_digits=10, algo="bellard", chunk_size=1000)
            self.assertEqual(res1["hex_digits"][:8], KNOWN_PI_HEX[1000][:8])
            self.assertEqual(res1["chunks_resumed"], 0)
            self.assertEqual(res1["modular_audit"], "verified")

            # Second run should resume 100% of chunks from checkpoint
            res2 = orch.run_chunked(hex_pos=1000, num_digits=10, algo="bellard", chunk_size=1000)
            self.assertEqual(res2["hex_digits"], res1["hex_digits"])
            self.assertEqual(res2["chunks_resumed"], res1["chunks_total"])

    def test_106bit_double_double_20_hex_digits(self):
        """Verify 106-bit Double-Double backends agree to >=20 hex digits with ground truth."""
        from werrpi import available_backends, dd_to_hex, bellard_chunk_dd, bbp_chunk_dd, bbp_k_end
        true_10 = "A308D313198A2E03707344A4"
        avail = available_backends()
        for be in ("cuda", "rust", "c"):
            if not avail.get(be):
                continue
            b_hex = dd_to_hex(bellard_chunk_dd(10, 0, bellard_k_end(10), backend=be), 24)
            p_hex = dd_to_hex(bbp_chunk_dd(10, 0, bbp_k_end(10), backend=be), 24)
            self.assertEqual(b_hex[:22], true_10[:22], f"{be} Bellard 106-bit mismatch: {b_hex}")
            self.assertEqual(p_hex[:22], true_10[:22], f"{be} BBP 106-bit mismatch: {p_hex}")

    def test_zero_fp64_128bit_cuda_and_hybrid(self):
        """Verify Zero-FP64 128-bit CUDA achieves >=30 exact hex digits and Hybrid GPU+CPU matches."""
        from werrpi import available_backends, bellard_chunk_u128, u128_to_hex
        avail = available_backends()
        if not avail.get("cuda"):
            return
        true_32 = "243F6A8885A308D313198A2E03707344"
        got = u128_to_hex(bellard_chunk_u128(0, 0, 20, backend="cuda"), 32)
        self.assertEqual(got[:30], true_32[:30], f"128-bit CUDA mismatch: {got}")

        # Hybrid GPU+CPU test at hex #2,000,000 (8,000,000th bit)
        orch_hyb = WerrPiOrchestrator(backend="hybrid")
        res_hyb = orch_hyb.run_chunked(hex_pos=2_000_000, num_digits=20, algo="bellard", chunk_size=200_000)
        orch_gpu = WerrPiOrchestrator(backend="cuda")
        res_gpu = orch_gpu.run_chunked(hex_pos=2_000_000, num_digits=20, algo="bellard", chunk_size=500_000)
        self.assertEqual(res_hyb["hex_digits"][:18], res_gpu["hex_digits"][:18])


if __name__ == "__main__":
    unittest.main()
