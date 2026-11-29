# Security & Integrity Policy

## Cryptographic Integrity of Sealed Scientific Records

All 10 sealed benchmark artifacts in this repository are protected by SHA-256 digests recorded in [`benchmarks/WERRPI_SEAL_MANIFEST.json`](benchmarks/WERRPI_SEAL_MANIFEST.json). Before relying on any extracted digit or telemetry figure, run:

```bash
python scripts/ci_verify_cpu.py
```

This verifies:
1. Exact $\mathbb{Q}$-rational algebraic identities (`fractions.Fraction`),
2. Complete, gap-free, overlap-free checkpoint partition re-summation (`203 + 203` JSONL chunks),
3. Modulo-1 linear-combination consistency and `shifted+1` hex overlap,
4. Byte-for-byte SHA-256 integrity across all 10 sealed files.

## Reporting Security or Scientific Integrity Issues

If you discover a security vulnerability, numerical edge case, or potential discrepancy in any computation or sealed artifact, please report it responsibly to:

- **Email:** `info@itouch.com.tr` (ITouch Bilişim Sistemleri Ltd. Şti.)
- **GitHub:** Open an issue on [`Lexovian/werrpi`](https://github.com/Lexovian/werrpi/issues) for public scientific verification discussions.
