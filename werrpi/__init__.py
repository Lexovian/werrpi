"""
werrpi: Constant-Storage (O(1) RAM) Isolated Pi Hexadecimal Digit Extraction Engine
combining Bellard (1997) & BBP (1995) native C/Rust/CUDA kernels with WERR System-1
reflex orchestration and dual-formula cross-verification.
"""
from werrpi.bellard import (
    available_backends,
    bbp_chunk,
    bbp_chunk_dd,
    bbp_chunk_u128,
    bbp_k_end,
    bellard_chunk,
    bellard_chunk_dd,
    bellard_chunk_u128,
    bellard_k_end,
    dd_to_hex,
    extract_pi_hex,
    frac_to_hex,
    select_backend,
    u128_to_hex,
)
from werrpi.orchestrator import WerrPiOrchestrator
from werrpi.verifier import KNOWN_PI_HEX, VerificationReport, verify_hex_position
from werrpi.log6_cuda import WerrLog6CudaEngine

__version__ = "0.2.0"
__all__ = [
    "available_backends",
    "select_backend",
    "bellard_chunk",
    "bbp_chunk",
    "bellard_k_end",
    "bbp_k_end",
    "frac_to_hex",
    "extract_pi_hex",
    "KNOWN_PI_HEX",
    "VerificationReport",
    "verify_hex_position",
    "WerrPiOrchestrator",
]
