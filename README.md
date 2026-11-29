# WERR-Pi / WERR-Log6

**Shared-Basis 128-Bit Fixed-Point GPU Extraction of Six Fundamental Logarithms at the 6-Trillionth Bit (and $\pi$ at the 400-Billionth Bit) on a Single Consumer Laptop**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![CUDA PTX sm_89](https://img.shields.io/badge/CUDA-PTX%20128--bit%20Fixed--Point-76B900.svg)](werrpi/log6_cuda.py)

> **Scientific Scope Note:** `WERR-Pi` / `WERR-Log6` performs **isolated BBP-type / Bellard hexadecimal digit extraction** in $O(1)$ memory — jumping directly to a target bit offset (such as bit $6 \times 10^{12}$, equivalent to $\approx 1.806 \times 10^{12}$ decimal depth) to extract a verified 20–21 hex-digit (80–84 bit) window without computing or storing preceding digits. It is an isolated spigot engine, not a sequential Chudnovsky full-expansion calculator.

---

## 1. Headline Sealed Results (Single Laptop: RTX 4060 Laptop GPU, ~82 W)

### A. WERR-Log6 — Six Fundamental Logarithms at Bit $6 \times 10^{12}$ (`hex_pos = 1,500,000,000,000`)

Using a **4-basis shared-sum algebraic decomposition** ($A, B, C, D$) executed via 3 fused 64-bit Montgomery + Möller–Granlund 128-bit fixed-point CUDA PTX kernels (`A_odd`, `F_D`, `B&C`), a single sweep computes all **6 fundamental natural logarithms simultaneously** at `2.104 billion modexps/sec` (`39.6 min` primary + `40.5 min` independent shifted+1 verification = `80.1 min` total, `0.109 kWh` total GPU energy):

| Constant | Algebraic Basis | Verified Hex Window @ `hex_pos = 1.5×10¹²` | Verified Precision |
| :--- | :--- | :--- | :--- |
| $\ln(2)$ | $2A + B$ | `DE88285F7D8234FF4CF79` | **21 hex (84 bits)** |
| $\ln(3)$ | $3A + 2B$ | `7DEE7C6BAD525E1C7B74` | **20 hex (80 bits)** |
| $\ln(5)$ | $5A + 2B - D$ | `CB1CE342860B2340DFF32` | **21 hex (84 bits)** |
| $\ln(6)$ | $5A + 3B$ | `5C76A4CB2AD4931BC86C8` | **21 hex (84 bits)** |
| $\ln(7)$ | $6A + 3B - C$ | `88A93D54744EB2500001` | **20 hex (80 bits)** |
| $\ln(10)$ | $7A + 3B - D$ | `A9A50BA2038D58402CEA` | **20 hex (80 bits)** |

*Basis definitions:*
$$A = \ln\!\left(\tfrac{4}{3}\right) = \sum_{j \ge 0}\frac{1}{(2j+1)4^{2j+1}} + \tfrac{1}{2}\sum_{m \ge 1}\frac{1}{m\,16^m}, \quad B = \ln\!\left(\tfrac{9}{8}\right) = \sum_{k \ge 1}\frac{(-1)^{k-1}}{k\,8^k}, \quad C = \ln\!\left(\tfrac{8}{7}\right) = \sum_{k \ge 1}\frac{1}{k\,8^k}, \quad D = \ln\!\left(\tfrac{16}{15}\right) = \sum_{m \ge 1}\frac{1}{m\,16^m}.$$

Because $B$ and $C$ share identical per-term modular exponentiations $2^{b - 3k} \bmod k$ (separated only by odd/even $k$ parity), and $D = 2 F_D$ is a free bit-shift of the even sub-sum of $A$, all 6 constants are obtained in `5.0 × 10¹²` total modular exponentiations instead of six separate runs.

### B. WERR-Pi — $\pi$ at Bit $4 \times 10^{11}$ (`hex_pos = 100,000,000,000`)

Using Bellard's 7-term formula with 128-bit fixed-point GPU accumulation (`2.370 billion modexps/sec`, `118.1 s` primary + `118.4 s` shifted+1 verification):
- **Verified Hex @ `hex_pos = 10¹¹`:** `9C381872D27596F81D0E48B95A6` (**27 hex / 108 bits**, 26-digit shifted+1 overlap)

---

## 2. Independent Zero-Trust Verification

You do **not** need an NVIDIA GPU to audit the sealed 6-trillionth-bit records. Every checkpoint chunk (`203` chunks for `pos0` + `203` chunks for `pos1`) and all 10 SHA-256 hashes are included in `benchmarks/`.

### CPU-Only Audit (Works on Any Machine / CI)
```bash
# 1. Run unit tests (Bellard, BBP, Verifier, Standalone Orchestrator)
python -m unittest discover -s tests -v

# 2. Run 4-layer CPU zero-trust audit:
#    - Exact Q-rational identity proof (Fraction)
#    - Contiguous partition & raw JSONL re-summation (pos0 & pos1)
#    - Modulo-1 linear-combination consistency (ln 2 + ln 3 == ln 6, ln 2 + ln 5 == ln 10) + shifted+1 overlap
#    - Cryptographic SHA-256 verification of all 10 sealed artifacts
python scripts/ci_verify_cpu.py
```

### Full 5-Layer GPU + Pure-Python Audit (Requires NVIDIA CUDA GPU)
```bash
# Adds Layer 2 (bit-for-bit 128/128-bit comparison between CUDA PTX kernels and pure Python pow(2, e, m)
# at start, midpoint 750B/1T, and tail 1.5T/2T) and Layer 3 (arbitrary-precision Decimal ground truth at hex #100 & #1000)
python scripts/independent_audit_6tbit.py
```

> **Note on `sha256_seal` vs. `WERRPI_SEAL_MANIFEST.json`:** Inside `benchmarks/werr_log6_6Tbit_record.json`, the field `sha256_seal` is the SHA-256 digest of the canonical JSON payload *prior* to appending the `sha256_seal` key itself. The final file-level SHA-256 of all 10 sealed artifacts (including the finalized `werr_log6_6Tbit_record.json`) is recorded in [`benchmarks/WERRPI_SEAL_MANIFEST.json`](benchmarks/WERRPI_SEAL_MANIFEST.json) and verified byte-for-byte by `scripts/ci_verify_cpu.py`.

---

## 3. Repository Layout

```text
werrpi/
├── werrpi/
│   ├── log6_cuda.py          # Shared-basis 6-logarithm 128-bit CUDA PTX engine (SEALED)
│   ├── cuda_driver.py        # Bellard/BBP 128-bit CUDA PTX driver + NVML telemetry (SEALED)
│   ├── bellard.py            # Multi-backend dispatcher (CUDA / Rust / C / Python MP)
│   ├── orchestrator.py       # Resumable 128-bit JSONL checkpoint orchestrator (standalone + optional WERR)
│   ├── verifier.py           # Shifted+1 & cross-formula overlap verifier
│   ├── build.py              # Native C / Rust / CUDA build helper
│   └── native/               # Pure C, CUDA (.cu), and Rust (Cargo) backend sources
├── benchmarks/
│   ├── WERRPI_SEAL_MANIFEST.json
│   ├── werr_log6_6Tbit_record.json
│   ├── werr_log6_6Tbit_pos0.jsonl
│   ├── werr_log6_6Tbit_pos1.jsonl
│   ├── werrpi_400b_telemetry.json
│   ├── werrpi_400b_pos0.jsonl
│   └── werrpi_400b_pos1.jsonl
├── docs/
│   ├── WERR_LOG6_6TBIT_RECORD_CERTIFICATE.md  # Official 6T-bit certificate (SEALED)
│   ├── WERRPI_RTX4060_BENCHMARK.md            # RTX 4060 benchmark report (SEALED)
│   └── WERRPI_MASTER_REPORT_TR.md             # Comprehensive Turkish engineering report
├── scripts/
│   ├── ci_verify_cpu.py                       # 4-layer CPU-only audit (runs in CI)
│   ├── independent_audit_6tbit.py             # 5-layer GPU + pure-Python audit
│   ├── run_today_records.py                   # Record runner with JSONL checkpointing
│   ├── run_400b_speedtest.py                  # 400B-bit Pi speedtest runner
│   ├── seal_werrpi_records.py                 # SHA-256 manifest generator
│   └── benchmark_werrpi_backends.py           # Backend throughput benchmark
└── tests/
    └── test_werrpi.py                         # Unit tests
```

---

## 4. Authors & Acknowledgments

* **Dağhan Dağlı** (Lead Author) — ORCID: [0009-0003-2492-8313](https://orcid.org/0009-0003-2492-8313) · Toros Science High School (MEV / Toros University), Mersin, Türkiye · [@Lexovian](https://github.com/Lexovian)
* **Volkan Dağlı** (Corresponding Author) — ORCID: [0009-0000-1587-8703](https://orcid.org/0009-0000-1587-8703) · Anadolu University & ITouch Systems, Çukurova University Technopark, Türkiye · [@pCwOrM](https://github.com/pCwOrM)
* **Zerrin Dağlı** — ORCID: [0000-0001-9490-6425](https://orcid.org/0000-0001-9490-6425) · Mersin University & Yusuf Kalkavan Anatolian High School, Mersin, Türkiye

**Acknowledgments:** Supported by **ITouch Systems** and **Bekirhan Dağlı** (Partner, ITouch Systems).

---

## 5. Citation & License

Licensed under the [Apache License 2.0](LICENSE). Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).
