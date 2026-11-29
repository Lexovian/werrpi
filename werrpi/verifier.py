"""
werrpi.verifier: Dual-Formula & Shifted-Offset Cross-Verification for Pi Hex Digits.

A record-grade isolated digit claim is ONLY scientifically valid if independently
verified by:
  1. Two distinct digit-extraction formulas (Bellard vs. BBP), AND/OR
  2. Shifted-offset overlap (computing at position d and d+1 and verifying digits[1:] match).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

from werrpi.bellard import extract_pi_hex

# Verified mathematical reference hex digits of pi (0-based after radix point):
# pi = 3.243F6A8885A308D313198A2E03707344A4093822... (base 16)
KNOWN_PI_HEX: Dict[int, str] = {
    0: "243F6A8885",
    10: "A308D31319",
    100: "29B7C97C50",
    1000: "49F1C09B07",
    10000: "8AC8FCFB80",
}


@dataclass
class VerificationReport:
    hex_pos: int
    bit_pos: int
    bellard_hex: str
    bbp_hex: Optional[str]
    shifted_hex: Optional[str]
    verified_digits: int
    dual_formula_match: bool
    shifted_overlap_match: bool
    known_ref_match: Optional[bool]
    bellard_sec: float
    bbp_sec: float
    backend: str


def verify_hex_position(
    hex_pos: int,
    num_digits: int = 10,
    check_digits: int = 8,
    backend: str = "auto",
    num_threads: int = 0,
    run_bbp: bool = True,
    run_shifted: bool = True,
) -> VerificationReport:
    """
    Runs independent cross-verification at 0-based hexadecimal position `hex_pos`.
    """
    t0 = time.perf_counter()
    bellard_hex, _, be_used = extract_pi_hex(
        hex_pos=hex_pos,
        num_digits=num_digits,
        algo="bellard",
        backend=backend,
        num_threads=num_threads,
    )
    bellard_sec = time.perf_counter() - t0

    bbp_hex = None
    bbp_sec = 0.0
    dual_match = True
    if run_bbp:
        t1 = time.perf_counter()
        bbp_hex, _, _ = extract_pi_hex(
            hex_pos=hex_pos,
            num_digits=num_digits,
            algo="bbp",
            backend=backend,
            num_threads=num_threads,
        )
        bbp_sec = time.perf_counter() - t1
        dual_match = bellard_hex[:check_digits] == bbp_hex[:check_digits]

    shifted_hex = None
    shifted_match = True
    if run_shifted:
        shifted_hex, _, _ = extract_pi_hex(
            hex_pos=hex_pos + 1,
            num_digits=max(1, num_digits - 1),
            algo="bellard",
            backend=backend,
            num_threads=num_threads,
        )
        overlap = min(check_digits - 1, len(shifted_hex))
        shifted_match = bellard_hex[1 : 1 + overlap] == shifted_hex[:overlap]

    known_match: Optional[bool] = None
    if hex_pos in KNOWN_PI_HEX:
        ref = KNOWN_PI_HEX[hex_pos]
        cmp_len = min(check_digits, len(ref), len(bellard_hex))
        known_match = bellard_hex[:cmp_len] == ref[:cmp_len]

    verified_count = 0
    for i in range(min(num_digits, len(bellard_hex))):
        ok_b = (bbp_hex is None) or (i < len(bbp_hex) and bellard_hex[i] == bbp_hex[i])
        ok_s = (shifted_hex is None) or (i == 0) or ((i - 1) < len(shifted_hex) and bellard_hex[i] == shifted_hex[i - 1])
        if ok_b and ok_s:
            verified_count += 1
        else:
            break

    return VerificationReport(
        hex_pos=hex_pos,
        bit_pos=hex_pos * 4,
        bellard_hex=bellard_hex,
        bbp_hex=bbp_hex,
        shifted_hex=shifted_hex,
        verified_digits=verified_count,
        dual_formula_match=dual_match,
        shifted_overlap_match=shifted_match,
        known_ref_match=known_match,
        bellard_sec=round(bellard_sec, 4),
        bbp_sec=round(bbp_sec, 4),
        backend=be_used,
    )
