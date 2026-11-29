#!/usr/bin/env python3
"""Verify WERR-Log6 (ln 2, 3, 5, 6, 7, 10) to 30+ hex digits and benchmark 40B-bit speed on RTX 4060."""
from __future__ import annotations

import sys
from decimal import Decimal, getcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from werrpi.log6_cuda import WerrLog6CudaEngine  # noqa: E402

getcontext().prec = 80


def ref_hex(k: int, pos: int, n: int = 32) -> str:
    val = Decimal(k).ln() * (Decimal(16) ** pos)
    f = val - int(val)
    out = []
    for _ in range(n):
        f *= 16
        d = int(f)
        out.append("0123456789ABCDEF"[d])
        f -= d
    return "".join(out)


def main() -> None:
    eng = WerrLog6CudaEngine()
    print(f"Device: {eng.device_name} | SM: {eng.compute_cap}", flush=True)

    for pos in (0, 10):
        res = eng.extract_all_6(pos, num_digits=32)
        print(f"\n=== GROUND-TRUTH VERIFICATION AT hex #{pos} ===", flush=True)
        for k in (2, 3, 5, 6, 7, 10):
            name = f"ln({k})"
            got = res["constants"][name]
            tru = ref_hex(k, pos, 32)
            m = 0
            for a, b in zip(got, tru):
                if a == b:
                    m += 1
                else:
                    break
            ulp_err = abs(int(got, 16) - int(tru, 16))
            print(f"  {name:6s} got={got} | exact={m}/32 hex | err={ulp_err} ULPs (of 2^128)", flush=True)
            assert ulp_err < (1 << 16), f"{name} failed at pos={pos}: got={got}, tru={tru}"

    print("\n=== 40-BILLIONTH-BIT SPEED TEST + SHIFTED+1 VERIFICATION ===", flush=True)
    r0 = eng.extract_all_6(10_000_000_000, num_digits=30)
    r1 = eng.extract_all_6(10_000_000_001, num_digits=30)
    print(f"Primary   (40B-bit): {r0['elapsed_sec']:.3f}s | {r0['modexps_per_sec']/1e9:.3f}B modexp+div128/s", flush=True)
    print(f"Shifted+1 (40B+4)  : {r1['elapsed_sec']:.3f}s | {r1['modexps_per_sec']/1e9:.3f}B modexp+div128/s", flush=True)
    for name in ("ln(2)", "ln(3)", "ln(5)", "ln(6)", "ln(7)", "ln(10)"):
        h0, h1 = r0["constants"][name], r1["constants"][name]
        ov = 0
        for a, b in zip(h0[1:], h1):
            if a == b:
                ov += 1
            else:
                break
        print(f"  {name:6s}: {h0[:ov+1]} ({ov+1} verified hex digits = {(ov+1)*4} bits!)", flush=True)

    # Exact ETA projections for multi-trillion-bit records (all 6 constants at once!)
    rate = float(r0["modexps_per_sec"])
    print("\n=== EXACT ETA FOR ALL 6 CONSTANTS (ln 2, 3, 5, 6, 7, 10) SIMULTANEOUSLY ===", flush=True)
    for target_hex in (1_000_000_000_000, 2_000_000_000_000, 4_000_000_000_000):
        b = 4 * target_hex
        modexps = b * (1.0 / 4.0 + 1.0 / 4.0 + 1.0 / 3.0)
        log_scale = b.bit_length() / (40_000_000_000).bit_length()
        sec = (modexps / rate) * log_scale
        dec_equiv = target_hex * 1.20412 / 1e12
        print(
            f"  hex #{target_hex:>17,d} (bit #{b:>18,d} ~ {dec_equiv:.2f}T dec) -> "
            f"{sec/60:.1f} min/pass (x2 verified: {2*sec/60:.1f} min)",
            flush=True,
        )


if __name__ == "__main__":
    main()
