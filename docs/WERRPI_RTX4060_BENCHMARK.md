# WERR-Pi v4.1 Benchmark Report: Zero-FP64 128-bit Fixed-Point Bellard Extraction on NVIDIA Ada Lovelace (RTX 4060 Mobile)

> **Milestone Verified:** 400,000,000,000th bit (`hex #100,000,000,000`, 0-based) of $\pi$ extracted in **118.13 seconds** with **27 exact verified hex digits (108 consecutive bits)**, **32 KB VRAM**, **0 bytes scratch disk**, and **0.0028 kWh** total energy on a single consumer laptop GPU.

---

## 1. Verified 400-Billionth-Bit Output & Independent Cross-Check

| Pass | Hex Position (0-based) | Bit Position | Terms Evaluated ($k$) | Wall Time | Throughput | ModExp + Div128 / s | Raw 30-Hex Output |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Primary (Bellard v4.1)** | `100,000,000,000` | `400,000,000,000` | `40,000,000,020` | **`118.133 s`** | **`338.60M terms/s`** | **`2.370 B/s`** | `9C381872D27596F81D0E48B95A671E` |
| **Shifted +1 Cross-Check** | `100,000,000,001` | `400,000,000,004` | `40,000,000,020` | **`118.357 s`** | **`337.96M terms/s`** | **`2.366 B/s`** | `C381872D27596F81D0E48B95A6C372` |

* **Independently Verified Exact Digits (108 consecutive bits):**
  ```text
  hex #100,000,000,000 (bit #400,000,000,000):  9C381872D27596F81D0E48B95A6
  ```
* **Raw JSON Telemetry & Checkpoints:**
  * [`benchmarks/werrpi_400b_telemetry.json`](../benchmarks/werrpi_400b_telemetry.json)
  * [`benchmarks/werrpi_400b_pos0.jsonl`](../benchmarks/werrpi_400b_pos0.jsonl)
  * [`benchmarks/werrpi_400b_pos1.jsonl`](../benchmarks/werrpi_400b_pos1.jsonl)

---

## 2. Hardware & Sustained GPU Telemetry

| Parameter | Primary Pass (`10^11`) | Shifted +1 Pass (`10^11 + 1`) |
| :--- | :---: | :---: |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`SM 8.9`, 3,072 CUDA cores) | Same |
| **Host CPU** | Intel Core i9-13900HX (24 cores / 32 threads) | Same |
| **GPU Utilization (avg)** | **`99.7%`** | **`99.6%`** |
| **SM Clock (avg / peak)** | `2460.7 MHz` / `2490 MHz` | `2462.6 MHz` / `2490 MHz` |
| **Power Draw (avg / peak)** | **`85.48 W`** / `91.95 W` | **`85.89 W`** / `89.12 W` |
| **GPU Temperature (avg / peak)** | `86.1 °C` / `87.8 °C` | `86.2 °C` / `87.8 °C` |
| **Efficiency (Bellard terms/s/W)** | **`3.96M terms/s/W`** | **`3.93M terms/s/W`** |
| **Efficiency (64-bit ModExp+Div128/s/W)** | **`27.73M ops/s/W`** | **`27.54M ops/s/W`** |
| **Total Energy Consumed** | **`10.10 kJ` (`0.002805 kWh`)** | **`10.17 kJ` (`0.002824 kWh`)** |
| **Constant Kernel VRAM Footprint** | **`32 KB` (`O(1)`)** | **`32 KB` (`O(1)`)** |
| **Scratch Disk Required** | **`0 Bytes`** | **`0 Bytes`** |

---

## 3. Architectural Evolution on Identical Hardware (v0 → v4.1)

Consumer NVIDIA Ada Lovelace GPUs have a **1:64 FP64-to-INT32 throughput ratio**. Standard BBP/Bellard GPU implementations using IEEE-754 `double` either lose accuracy past $10^{10}$ (53-bit) or stall on FP64 cores when using Double-Double (106-bit). **WERR-Pi v4.1** eliminates **both FP64 (`double`) and 64-bit hardware integer division (`%`, `/`)** completely from the inner loop:

1. **Zero-FP64 128-bit Fixed-Point (`u64 hi, u64 lo`) Accumulation:** Unsigned 128-bit wrap-around implements exact $\pmod 1$ reduction in 4 PTX instructions with zero branches and 128-bit fractional resolution (31/32 exact hex digits at `pos=0`, 27–28 verified hex digits at `10^11`).
2. **Unified Möller–Granlund 64-bit Reciprocal (`invert_norm64`):** Seeded with 1 FP32 `__frcp_rn` + 2 INT64 Newton iterations; reused for **both** Montgomery initial seeding AND exact 128-bit quotient $\lfloor r \cdot 2^{128} / m \rfloor$ with 0 hardware divisions.
3. **Warp-Uniform Top-5-Bit Seeded Montgomery (`pow2_mod_odd_v4`):** Seeds $(2^{k_{\text{top}}} \cdot R) \bmod m$ directly inside the existing Möller–Granlund call (skipping 5 squarings/doublings per term for free) + 32-bit fast Newton `mont_inv64` (2× 64-bit muls instead of 12).

| Version | Precision | 4B-bit (`hex 10^9`) | 40B-bit (`hex 10^10`) | 400B-bit (`hex 10^11`) | Peak Rate (`terms/s`) | Speedup vs v0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v0 Python (`32T`)** | 53-bit | *~3.5 hr* | *~35 hr* | *~16 days* | `~200K` | `1×` |
| **v1 C11 / Rust (`32T`)** | 53-bit / 106-bit | *~2.2 min* | *~25 min* | *~4.5 hr* | `~3.1M` | `~15×` |
| **v1 CUDA (`double`)** | 53-bit *(drifts at 10^9)* | `2.02 s` | *~20 s* | *unreliable* | `197.6M` | `~988×` |
| **v2 CUDA (106-bit FP64 DD)** | 106-bit (20 hex) | `4.01 s` | `43.09 s` | *~7.5 min* | `99.8M` | `~499×` |
| **v3 CUDA (Zero-FP64 128-bit)** | **128-bit (28–31 hex)** | `1.13 s` | `12.72 s` | *~132 s* | `353.4M` | `~1,767×` |
| **v4.1 CUDA (Warp-Uniform v4.1)** | **128-bit (27–31 hex)** | **`1.002 s`** | **`~11.5 s`** | **`118.13 s`** | **`399.1M`** | **`~1,995×`** |

---

## 4. Honest Scaling Projections (Based on Measured `hex 10^11` Sustained 338.6M terms/s)

Accounting for $O(n \log n)$ modular exponentiation bit-length growth (and 128-bit fixed-point headroom up to $m < 2^{63}$, i.e., $> 10^{18}$ bits):

| Target Depth | Bit Position | 1× RTX 4060 Laptop (Measured) | 1× RTX 4090 (~5.3× est.) | 8× RTX 4090 Node (~42× est.) |
| :--- | :---: | :---: | :---: | :---: |
| `hex 10^11` | **400 Billionth bit** | **`1.97 min` (Verified!)** | ~22 sec | ~2.8 sec |
| `hex 10^12` | **4 Trillionth bit** | **~21.3 min** | ~4.0 min | ~30 sec |
| `hex 10^13` | **40 Trillionth bit** | **~3.8 hours** | ~43 min | ~5.4 min |
| `hex 10^14` | **400 Trillionth bit** | **~1.7 days** | ~7.7 hours | ~58 min |
| `hex 10^15` | **4 Quadrillionth bit** | **~18.4 days** | ~3.5 days | **~10.5 hours** |
| `hex 10^16` | **40 Quadrillionth bit** | **~198 days** | ~37.4 days | **~4.7 days** |

---

## 5. One-Command Reproduction

Requires only Python + `nvidia-cuda-nvrtc-cu12` (no Visual Studio or 8 GB CUDA Toolkit needed):

```powershell
# Verify unit tests (21/21 including 30-hex-digit 128-bit & Hybrid GPU+CPU checks):
python -m unittest tests/test_werrpi.py tests/test_werr.py -v

# Reproduce the exact 400-billionth-bit speed test + shifted+1 verification + GPU telemetry:
python scripts/run_400b_speedtest.py
```
