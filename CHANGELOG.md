# Changelog

All notable changes to **WERR-Pi / WERR-Log6** are documented in this file.

## [1.0.1] - 2026-11-29

### Added
- **ITouch Corporate Protection (`BSL-1.1`):** Adopted Business Source License 1.1 under **ITouch Bilişim Sistemleri Ltd. Şti.** (Çukurova Teknokent, Adana, Türkiye) with `Change Date: 2030-01-01` and `Change License: Apache-2.0`, preserving 100% free academic, educational, and scientific reproducibility rights.
- Added official [`NOTICE`](NOTICE), [`SECURITY.md`](SECURITY.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), and [`CHANGELOG.md`](CHANGELOG.md).
- Upgraded GitHub Actions CI matrix (Python 3.11 & 3.12) and live status badges in `README.md` and `README_TR.md`.

### Preserved
- All 10 cryptographically sealed artifacts in [`benchmarks/WERRPI_SEAL_MANIFEST.json`](benchmarks/WERRPI_SEAL_MANIFEST.json) remain byte-for-byte identical (10/10 SHA-256 verified).

## [1.0.0] - 2026-11-29

### Added
- Initial standalone release of **WERR-Pi / WERR-Log6** (`Lexovian/werrpi`).
- Sealed 6-trillionth-bit (`hex_pos = 1.5×10¹²`) simultaneous extraction of 6 fundamental natural logarithms ($\ln 2, \ln 3, \ln 5, \ln 6, \ln 7, \ln 10$) with 20–21 verified hex digits (80–84 bits) on a single RTX 4060 Laptop GPU (`80.1 min` total, `0.109 kWh`).
- Sealed 400-billionth-bit (`hex_pos = 10¹¹`) extraction of $\pi$ with 27 verified hex digits (108 bits) via Bellard's formula (`118.1 s` primary + `118.4 s` shifted+1).
- Multi-backend engine (`CUDA PTX 128-bit`, `Rust`, `C`, `Python MP`) and standalone resumable JSONL orchestrator.
- 4-layer CPU-only zero-trust audit (`scripts/ci_verify_cpu.py`) and 5-layer GPU + pure-Python audit (`scripts/independent_audit_6tbit.py`).
