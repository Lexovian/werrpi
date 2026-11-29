# Contributing to WERR-Pi / WERR-Log6

Thank you for your interest in contributing to **WERR-Pi / WERR-Log6**!

## Immutability Rule for Sealed Artifacts

The 10 files listed in [`benchmarks/WERRPI_SEAL_MANIFEST.json`](benchmarks/WERRPI_SEAL_MANIFEST.json) represent cryptographically sealed scientific records and **must never be modified** in pull requests. Any modification will intentionally fail CI (`scripts/ci_verify_cpu.py`).

## Verification Before Opening a Pull Request

Every pull request must pass both the unit test suite and the 4-layer CPU zero-trust audit:

```bash
python -m unittest discover -s tests -v
python scripts/ci_verify_cpu.py
```

If you have an NVIDIA CUDA GPU and modify CUDA/PTX kernels, also run:

```bash
python scripts/independent_audit_6tbit.py
```

## Licensing & Contributor Notice

Contributions to this repository are governed by the [`LICENSE`](LICENSE) (Business Source License 1.1 with Change License Apache-2.0 on `2030-01-01`) and [`NOTICE`](NOTICE) under **ITouch Bilişim Sistemleri Ltd. Şti.** corporate protection.
