"""
werrpi.build: Automatic Native Builder for C11/OpenMP, Rust, and CUDA Backends.

Detects installed compilers on Windows/Linux/macOS and compiles all available
native shared libraries into `werrpi/native/bin/`:
  - C11/OpenMP : `werrpi_c.dll` / `.so`
  - Rust       : `werrpi_rs.dll` / `.so` + `werrpi-rs` CLI
  - CUDA       : `werrpi_cuda.dll` / `.so`

Usage:
  python -m werrpi.build
"""
from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent / "native"
BIN_DIR = ROOT / "bin"
IS_WIN = platform.system() == "Windows"
EXT = ".dll" if IS_WIN else (".dylib" if platform.system() == "Darwin" else ".so")


def _run(cmd: list[str], cwd: Path | None = None) -> tuple[bool, str]:
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return True, proc.stdout.strip()
        return False, (proc.stderr or proc.stdout).strip()
    except Exception as exc:
        return False, str(exc)


def build_c() -> str:
    src = ROOT / "c" / "werrpi_bellard.c"
    out = BIN_DIR / f"werrpi_c{EXT}"
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    if shutil.which("gcc"):
        cmd = ["gcc", "-O3", "-march=native", "-fno-fast-math", "-ffp-contract=off", "-fopenmp", "-shared"]
        if IS_WIN:
            cmd += ["-static", "-static-libgcc"]
        else:
            cmd.append("-fPIC")
        cmd += [str(src), "-o", str(out), "-lm"]
        ok, msg = _run(cmd)
        return f"BUILT (gcc -> {out.name})" if ok else f"FAILED (gcc): {msg}"

    if shutil.which("clang"):
        cmd = ["clang", "-O3", "-march=native", "-shared"]
        if not IS_WIN:
            cmd.append("-fPIC")
        cmd += [str(src), "-o", str(out), "-lm"]
        ok, msg = _run(cmd)
        return f"BUILT (clang -> {out.name})" if ok else f"FAILED (clang): {msg}"

    if shutil.which("cl"):
        cmd = ["cl", "/O2", "/openmp", "/LD", str(src), f"/Fe:{out}"]
        ok, msg = _run(cmd, cwd=BIN_DIR)
        return f"BUILT (msvc -> {out.name})" if ok else f"FAILED (msvc): {msg}"

    return "SKIPPED (no gcc/clang/cl on PATH — install MinGW-w64, LLVM, or Visual Studio Build Tools)"


def build_rust() -> str:
    cargo = shutil.which("cargo")
    if not cargo:
        return "SKIPPED (no cargo/rustc on PATH — install via https://rustup.rs)"

    rust_dir = ROOT / "rust"
    ok, msg = _run([cargo, "build", "--release"], cwd=rust_dir)
    if not ok:
        return f"FAILED (cargo): {msg}"

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    target_dir = rust_dir / "target" / "release"
    lib_src = target_dir / (f"werrpi_rs{EXT}" if IS_WIN else f"libwerrpi_rs{EXT}")
    lib_dst = BIN_DIR / f"werrpi_rs{EXT}"
    if lib_src.is_file():
        shutil.copy2(lib_src, lib_dst)
    bin_src = target_dir / ("werrpi-rs.exe" if IS_WIN else "werrpi-rs")
    if bin_src.is_file():
        shutil.copy2(bin_src, BIN_DIR / bin_src.name)
    return f"BUILT (cargo -> {lib_dst.name})"


def build_cuda() -> str:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return "SKIPPED (no nvcc on PATH — install NVIDIA CUDA Toolkit for RTX 4060 / GPU acceleration)"

    src = ROOT / "cuda" / "werrpi_bellard.cu"
    out = BIN_DIR / f"werrpi_cuda{EXT}"
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [nvcc, "-O3", "-arch=sm_89", "--shared", str(src), "-o", str(out)]
    if not IS_WIN:
        cmd.insert(3, "-Xcompiler")
        cmd.insert(4, "-fPIC")
    ok, msg = _run(cmd)
    return f"BUILT (nvcc -> {out.name})" if ok else f"FAILED (nvcc): {msg}"


def build_all() -> Dict[str, str]:
    return {
        "c": build_c(),
        "rust": build_rust(),
        "cuda": build_cuda(),
    }


if __name__ == "__main__":
    print("=== WERR-Pi Native Multi-Backend Builder (C / Rust / CUDA) ===")
    results = build_all()
    for name, status in results.items():
        print(f"  [{name.upper():4s}] {status}")
