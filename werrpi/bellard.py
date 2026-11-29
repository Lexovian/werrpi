"""
werrpi.bellard: Multi-Backend O(1)-Memory 106-bit Double-Double Pi Hex Extractor (v2).

Backend priority (auto-selected unless overridden):
  1. CUDA GPU (`cuda`)   — 106-bit Double-Double + Left-to-Right 64-bit Montgomery PTX
  2. Rust Native (`rust`) — 106-bit Double-Double + Fast Montgomery + std::thread pool
  3. C11 OpenMP (`c`)    — 106-bit Double-Double + Fast Montgomery + OpenMP
  4. Python (`python_mp`) — C-accelerated pow(base, exp, mod) + ProcessPoolExecutor
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

_NATIVE_BIN_DIR = Path(__file__).resolve().parent / "native" / "bin"
_LIB_EXT = ".dll" if platform.system() == "Windows" else (".dylib" if platform.system() == "Darwin" else ".so")
MASK128 = (1 << 128) - 1

_BACKEND_LIBS: Dict[str, Optional[ctypes.CDLL]] = {}


def u128_to_hex(val128: int, num_digits: int = 28) -> str:
    """Converts exact 128-bit fixed-point fraction (val128 / 2^128) to up to 32 uppercase hex digits."""
    n = min(max(1, num_digits), 32)
    return f"{val128 & MASK128:032X}"[:n]


def dd_to_u128(hi: float, lo: float) -> int:
    """Converts a 106-bit Double-Double in [0, 1) to exact 128-bit fixed-point integer mod 2^128."""
    nh, dh = hi.as_integer_ratio()
    nl, dl = lo.as_integer_ratio()
    return (((nh << 128) // dh) + ((nl << 128) // dl)) & MASK128


def dd_two_sum(a: float, b: float) -> Tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def dd_quick_two_sum(a: float, b: float) -> Tuple[float, float]:
    s = a + b
    e = b - (s - a)
    return s, e


def dd_add(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
    s_hi, s_lo = dd_two_sum(a[0], b[0])
    t_hi, t_lo = dd_two_sum(a[1], b[1])
    s_lo += t_hi
    s_hi, s_lo = dd_two_sum(s_hi, s_lo)
    s_lo += t_lo
    return dd_two_sum(s_hi, s_lo)


def dd_mul_f(a: Tuple[float, float], k: float) -> Tuple[float, float]:
    # Exact when k is a power of 2 (such as 16.0)
    return dd_two_sum(a[0] * k, a[1] * k)


def dd_frac_mod1(x: Tuple[float, float]) -> Tuple[float, float]:
    hi, lo = x
    f = math.floor(hi)
    if f != 0.0:
        hi, lo = dd_add((hi, lo), (-f, 0.0))
    if hi < 0.0 or (hi == 0.0 and lo < 0.0):
        hi, lo = dd_add((hi, lo), (1.0, 0.0))
    elif hi >= 1.0:
        hi, lo = dd_add((hi, lo), (-1.0, 0.0))
    return hi, lo


def dd_to_hex(frac: Tuple[float, float], num_digits: int = 20) -> str:
    """Converts 106-bit Double-Double fractional value in [0, 1) to up to 24 hex digits."""
    digits = []
    f = dd_frac_mod1(frac)
    for _ in range(min(max(1, num_digits), 24)):
        f = dd_mul_f(f, 16.0)
        d = int(math.floor(f[0]))
        d = max(0, min(15, d))
        digits.append("0123456789ABCDEF"[d])
        f = dd_add(f, (-float(d), 0.0))
    return "".join(digits)


def frac_to_hex(frac: float, num_digits: int = 10) -> str:
    """Converts 53-bit float in [0, 1) to up to 12 uppercase hex digits."""
    return dd_to_hex((frac, 0.0), min(max(1, num_digits), 12))


def _load_native_lib(name: str) -> Optional[ctypes.CDLL]:
    if name in _BACKEND_LIBS:
        return _BACKEND_LIBS[name]
    lib_path = _NATIVE_BIN_DIR / f"werrpi_{name}{_LIB_EXT}"
    if not lib_path.is_file():
        _BACKEND_LIBS[name] = None
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.werrpi_bellard_chunk.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
        lib.werrpi_bellard_chunk.restype = ctypes.c_double
        lib.werrpi_bbp_chunk.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
        lib.werrpi_bbp_chunk.restype = ctypes.c_double
        if hasattr(lib, "werrpi_bellard_chunk_dd"):
            lib.werrpi_bellard_chunk_dd.argtypes = [
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ]
            lib.werrpi_bellard_chunk_dd.restype = None
            lib.werrpi_bbp_chunk_dd.argtypes = [
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ]
            lib.werrpi_bbp_chunk_dd.restype = None
        _BACKEND_LIBS[name] = lib
        return lib
    except OSError:
        _BACKEND_LIBS[name] = None
        return None


def available_backends() -> Dict[str, bool]:
    """Reports which compute backends are compiled and ready to execute."""
    from werrpi.cuda_driver import get_cuda_backend

    return {
        "cuda": (_load_native_lib("cuda") is not None) or (get_cuda_backend() is not None),
        "rust": _load_native_lib("rs") is not None,
        "c": _load_native_lib("c") is not None,
        "python_mp": True,
    }


def select_backend(preferred: str = "auto") -> str:
    """Resolves the fastest available compute backend."""
    avail = available_backends()
    if preferred != "auto":
        if not avail.get(preferred, False):
            raise RuntimeError(
                f"Backend '{preferred}' is not compiled/available. Available: {avail}. "
                f"Run `python -m werrpi.build` to compile native backends."
            )
        return preferred
    for cand in ("cuda", "rust", "c", "python_mp"):
        if avail[cand]:
            return cand
    return "python_mp"


def bellard_k_end(hex_pos: int) -> int:
    """Upper loop bound k_end for 128-bit Fixed-Point / 106-bit DD Bellard at 0-based hex_pos."""
    return (4 * hex_pos + 2) // 10 + 20


def bbp_k_end(hex_pos: int) -> int:
    """Upper loop bound k_end for 128-bit Fixed-Point / 106-bit DD BBP at 0-based hex_pos."""
    return hex_pos + 36


def _bellard_worker_py(args: Tuple[int, int, int]) -> float:
    hex_pos, k_start, k_end = args
    b4 = 4 * hex_pos
    s = 0.0
    _pow = pow
    _ldexp = math.ldexp
    for k in range(k_start, k_end):
        alt = -1.0 if (k & 1) else 1.0
        base_e = b4 - 10 * k

        e0 = base_e - 1
        d0 = 4 * k + 1
        t0 = (_pow(2, e0, d0) / d0) if e0 >= 0 else (_ldexp(1.0, e0) / d0 if e0 >= -64 else 0.0)

        e1 = base_e - 6
        d1 = 4 * k + 3
        t1 = (_pow(2, e1, d1) / d1) if e1 >= 0 else (_ldexp(1.0, e1) / d1 if e1 >= -64 else 0.0)

        e2 = base_e + 2
        d2 = 10 * k + 1
        t2 = (_pow(2, e2, d2) / d2) if e2 >= 0 else (_ldexp(1.0, e2) / d2 if e2 >= -64 else 0.0)

        e3 = base_e
        d3 = 10 * k + 3
        t3 = (_pow(2, e3, d3) / d3) if e3 >= 0 else (_ldexp(1.0, e3) / d3 if e3 >= -64 else 0.0)

        e4 = base_e - 4
        d4 = 10 * k + 5
        t4 = (_pow(2, e4, d4) / d4) if e4 >= 0 else (_ldexp(1.0, e4) / d4 if e4 >= -64 else 0.0)

        e5 = base_e - 4
        d5 = 10 * k + 7
        t5 = (_pow(2, e5, d5) / d5) if e5 >= 0 else (_ldexp(1.0, e5) / d5 if e5 >= -64 else 0.0)

        e6 = base_e - 6
        d6 = 10 * k + 9
        t6 = (_pow(2, e6, d6) / d6) if e6 >= 0 else (_ldexp(1.0, e6) / d6 if e6 >= -64 else 0.0)

        s = (s + alt * (-t0 - t1 + t2 - t3 - t4 - t5 + t6)) % 1.0
    return s


def _bbp_worker_py(args: Tuple[int, int, int]) -> float:
    hex_pos, k_start, k_end = args
    s = 0.0
    _pow = pow
    _ldexp = math.ldexp
    for k in range(k_start, k_end):
        if k <= hex_pos:
            e = hex_pos - k
            d1 = 8 * k + 1
            d4 = 8 * k + 4
            d5 = 8 * k + 5
            d6 = 8 * k + 6
            t = (
                4.0 * (_pow(16, e, d1) / d1)
                - 2.0 * (_pow(16, e, d4) / d4)
                - (_pow(16, e, d5) / d5)
                - (_pow(16, e, d6) / d6)
            )
        else:
            diff = k - hex_pos
            if diff <= 16:
                p = _ldexp(1.0, -4 * diff)
                t = p * (
                    4.0 / (8 * k + 1)
                    - 2.0 / (8 * k + 4)
                    - 1.0 / (8 * k + 5)
                    - 1.0 / (8 * k + 6)
                )
            else:
                t = 0.0
        s = (s + t) % 1.0
    return s


def bellard_chunk_dd(
    hex_pos: int,
    k_start: int,
    k_end: int,
    backend: str = "auto",
    num_threads: int = 0,
) -> Tuple[float, float]:
    """Evaluates 106-bit Double-Double Bellard fractional sum mod 1 over [k_start, k_end)."""
    if k_start >= k_end:
        return 0.0, 0.0
    be = select_backend(backend)
    if be == "cuda":
        lib = _load_native_lib("cuda")
        if lib is not None and hasattr(lib, "werrpi_bellard_chunk_dd"):
            hi, lo = ctypes.c_double(0.0), ctypes.c_double(0.0)
            lib.werrpi_bellard_chunk_dd(hex_pos, k_start, k_end, num_threads, ctypes.byref(hi), ctypes.byref(lo))
            return float(hi.value), float(lo.value)
        from werrpi.cuda_driver import get_cuda_backend
        cu_be = get_cuda_backend()
        if cu_be is not None:
            return cu_be.bellard_chunk_dd(hex_pos, k_start, k_end)
    if be in ("rust", "c"):
        lib = _load_native_lib("rs" if be == "rust" else be)
        if lib is not None and hasattr(lib, "werrpi_bellard_chunk_dd"):
            hi, lo = ctypes.c_double(0.0), ctypes.c_double(0.0)
            lib.werrpi_bellard_chunk_dd(hex_pos, k_start, k_end, num_threads, ctypes.byref(hi), ctypes.byref(lo))
            return float(hi.value), float(lo.value)
        return float(lib.werrpi_bellard_chunk(hex_pos, k_start, k_end, num_threads)), 0.0

    workers = num_threads if num_threads > 0 else (os.cpu_count() or 1)
    span = k_end - k_start
    if workers <= 1 or span < 20000:
        return _bellard_worker_py((hex_pos, k_start, k_end)), 0.0

    sub = (span + workers - 1) // workers
    tasks = []
    for i in range(workers):
        ks = k_start + i * sub
        if ks >= k_end:
            break
        tasks.append((hex_pos, ks, min(ks + sub, k_end)))
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        parts = list(pool.map(_bellard_worker_py, tasks))
    acc = (0.0, 0.0)
    for p in parts:
        acc = dd_frac_mod1(dd_add(acc, (p, 0.0)))
    return acc


def bbp_chunk_dd(
    hex_pos: int,
    k_start: int,
    k_end: int,
    backend: str = "auto",
    num_threads: int = 0,
) -> Tuple[float, float]:
    """Evaluates 106-bit Double-Double BBP fractional sum mod 1 over [k_start, k_end)."""
    if k_start >= k_end:
        return 0.0, 0.0
    be = select_backend(backend)
    if be == "cuda":
        lib = _load_native_lib("cuda")
        if lib is not None and hasattr(lib, "werrpi_bbp_chunk_dd"):
            hi, lo = ctypes.c_double(0.0), ctypes.c_double(0.0)
            lib.werrpi_bbp_chunk_dd(hex_pos, k_start, k_end, num_threads, ctypes.byref(hi), ctypes.byref(lo))
            return float(hi.value), float(lo.value)
        from werrpi.cuda_driver import get_cuda_backend
        cu_be = get_cuda_backend()
        if cu_be is not None:
            return cu_be.bbp_chunk_dd(hex_pos, k_start, k_end)
    if be in ("rust", "c"):
        lib = _load_native_lib("rs" if be == "rust" else be)
        if lib is not None and hasattr(lib, "werrpi_bbp_chunk_dd"):
            hi, lo = ctypes.c_double(0.0), ctypes.c_double(0.0)
            lib.werrpi_bbp_chunk_dd(hex_pos, k_start, k_end, num_threads, ctypes.byref(hi), ctypes.byref(lo))
            return float(hi.value), float(lo.value)
        return float(lib.werrpi_bbp_chunk(hex_pos, k_start, k_end, num_threads)), 0.0

    workers = num_threads if num_threads > 0 else (os.cpu_count() or 1)
    span = k_end - k_start
    if workers <= 1 or span < 20000:
        return _bbp_worker_py((hex_pos, k_start, k_end)), 0.0

    sub = (span + workers - 1) // workers
    tasks = []
    for i in range(workers):
        ks = k_start + i * sub
        if ks >= k_end:
            break
        tasks.append((hex_pos, ks, min(ks + sub, k_end)))
    with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        parts = list(pool.map(_bbp_worker_py, tasks))
    acc = (0.0, 0.0)
    for p in parts:
        acc = dd_frac_mod1(dd_add(acc, (p, 0.0)))
    return acc


def bellard_chunk(
    hex_pos: int,
    k_start: int,
    k_end: int,
    backend: str = "auto",
    num_threads: int = 0,
) -> float:
    return bellard_chunk_dd(hex_pos, k_start, k_end, backend=backend, num_threads=num_threads)[0]


def bbp_chunk(
    hex_pos: int,
    k_start: int,
    k_end: int,
    backend: str = "auto",
    num_threads: int = 0,
) -> float:
    return bbp_chunk_dd(hex_pos, k_start, k_end, backend=backend, num_threads=num_threads)[0]


def bellard_chunk_u128(
    hex_pos: int,
    k_start: int,
    k_end: int,
    backend: str = "auto",
    num_threads: int = 0,
) -> int:
    """Evaluates exact 128-bit fixed-point Bellard fractional sum mod 2^128 over [k_start, k_end)."""
    if k_start >= k_end:
        return 0
    be = select_backend(backend)
    if be == "cuda":
        from werrpi.cuda_driver import get_cuda_backend
        cu_be = get_cuda_backend()
        if cu_be is not None:
            return cu_be.bellard_chunk_u128(hex_pos, k_start, k_end)
    hi, lo = bellard_chunk_dd(hex_pos, k_start, k_end, backend=be, num_threads=num_threads)
    return dd_to_u128(hi, lo)


def bbp_chunk_u128(
    hex_pos: int,
    k_start: int,
    k_end: int,
    backend: str = "auto",
    num_threads: int = 0,
) -> int:
    """Evaluates exact 128-bit fixed-point BBP fractional sum mod 2^128 over [k_start, k_end)."""
    if k_start >= k_end:
        return 0
    be = select_backend(backend)
    if be == "cuda":
        from werrpi.cuda_driver import get_cuda_backend
        cu_be = get_cuda_backend()
        if cu_be is not None:
            return cu_be.bbp_chunk_u128(hex_pos, k_start, k_end)
    hi, lo = bbp_chunk_dd(hex_pos, k_start, k_end, backend=be, num_threads=num_threads)
    return dd_to_u128(hi, lo)


def extract_pi_hex(
    hex_pos: int,
    num_digits: int = 16,
    algo: str = "bellard",
    backend: str = "auto",
    num_threads: int = 0,
) -> Tuple[str, float, str]:
    """
    Computes `num_digits` (up to 32 on 128-bit CUDA, up to 24 on 106-bit Rust/C) hex digits of pi
    starting at 0-based `hex_pos`.
    """
    be = select_backend(backend)
    if algo == "bbp":
        val128 = bbp_chunk_u128(hex_pos, 0, bbp_k_end(hex_pos), backend=be, num_threads=num_threads)
    else:
        val128 = bellard_chunk_u128(hex_pos, 0, bellard_k_end(hex_pos), backend=be, num_threads=num_threads)
    return u128_to_hex(val128, num_digits), val128 / float(1 << 128), be
