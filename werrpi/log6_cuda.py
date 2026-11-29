"""
werrpi.log6_cuda: WERR-Log6 Zero-FP64 128-bit Simultaneous 6-Constant BBP CUDA Engine.

Computes isolated hexadecimal/binary digits of SIX fundamental mathematical constants
simultaneously in ONE unified O(1)-VRAM pass using only 0.833 * b modular exponentiations:
  - ln(2)  = 2*A + B
  - ln(3)  = 3*A + 2*B
  - ln(5)  = 5*A + 2*B - D
  - ln(6)  = 5*A + 3*B
  - ln(7)  = 6*A + 3*B - C
  - ln(10) = 7*A + 3*B - D

Where:
  A = ln(4/3)   = A_odd + D/2          (A_odd uses 0.25*b strictly odd terms!)
  D = ln(16/15) = sum 1 / (m * 16^m)   (0.25*b terms -> gives BOTH D/2 and D for free!)
  B = ln(9/8)   = odd_8 - even_8       (0.333*b terms -> gives BOTH B and C for free!)
  C = ln(8/7)   = odd_8 + even_8

Uses our v4.1 Zero-FP64 128-bit Fixed-Point Moller-Granlund + Warp-Uniform Montgomery kernel.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from werrpi.cuda_driver import MASK128, _find_nvrtc_dll

LOG6_CUDA_SRC = r"""
typedef unsigned long long u64;
typedef long long i64;

struct fp128 {
    u64 hi;
    u64 lo;
};

__device__ __forceinline__ fp128 make_fp128(u64 hi, u64 lo) {
    fp128 r; r.hi = hi; r.lo = lo; return r;
}

__device__ __forceinline__ fp128 fp_add(fp128 a, fp128 b) {
    u64 lo = a.lo + b.lo;
    u64 carry = (lo < a.lo) ? 1ULL : 0ULL;
    u64 hi = a.hi + b.hi + carry;
    return make_fp128(hi, lo);
}

__device__ __forceinline__ u64 invert_norm64(u64 M) {
    float mf = __ull2float_rn(M);
    float est = __frcp_rn(mf) * 3.9614081257132168796771975168e28f;
    u64 y = (u64)est;
    if (y >= (1ULL << 32)) y = (1ULL << 32) - 1ULL;
    if (y < (1ULL << 31))  y = (1ULL << 31);

    u64 my_lo = M * y, my_hi = __umul64hi(M, y);
    u64 t = (my_hi << 32) | (my_lo >> 32);
    u64 corr = 0ULL - t;
    u64 yc_lo = y * corr, yc_hi = __umul64hi(y, corr);
    u64 y1 = (yc_hi << 33) | (yc_lo >> 31);

    u64 t2 = __umul64hi(M, y1);
    u64 corr2 = 0ULL - (t2 + 1ULL);
    u64 y2_lo = y1 * corr2, y2_hi = __umul64hi(y1, corr2);
    u64 y2 = (y2_hi << 1) | (y2_lo >> 63);

    u64 v = (y2 >= (1ULL << 63)) ? (y2 << 1) : 0ULL;
    u64 p_lo = v * M, p_hi_mul = __umul64hi(v, M);
    u64 p_hi = M + p_hi_mul;
    u64 ov = (p_hi < M) ? 1ULL : 0ULL;

    while (ov != 0ULL) {
        v -= 1ULL;
        u64 borrow = (p_lo < M) ? 1ULL : 0ULL;
        p_lo -= M;
        if (p_hi < borrow) ov -= 1ULL;
        p_hi -= borrow;
    }
    while ((~p_hi) != 0ULL || (~p_lo) >= M) {
        v += 1ULL;
        u64 carry = (p_lo + M < p_lo) ? 1ULL : 0ULL;
        p_lo += M;
        p_hi += carry;
    }
    return v;
}

__device__ __forceinline__ void udiv_qr_zero_lo(u64 u1, u64 M, u64 v, u64 &q_out, u64 &r_out) {
    u64 q1 = __umul64hi(v, u1) + u1;
    u64 q0 = v * u1;
    u64 q = q1 + 1ULL;
    u64 r = 0ULL - (q * M);
    if (r >= q0) { q -= 1ULL; r += M; }
    if (r >= M)  { q += 1ULL; r -= M; }
    q_out = q;
    r_out = r;
}

__device__ __forceinline__ u64 mont_inv64(u64 m) {
    unsigned int m32 = (unsigned int)m;
    unsigned int inv32 = (3U * m32) ^ 2U;
    inv32 *= 2U - m32 * inv32;
    inv32 *= 2U - m32 * inv32;
    inv32 *= 2U - m32 * inv32;
    u64 inv = (u64)inv32;
    inv *= 2ULL - m * inv;
    return 0ULL - inv;
}

__device__ __forceinline__ u64 mont_mul_fast(u64 a, u64 b, u64 m, u64 m_inv) {
    u64 lo = a * b, hi = __umul64hi(a, b);
    u64 q = lo * m_inv;
    u64 qm_hi = __umul64hi(q, m);
    u64 res = hi + qm_hi + (lo != 0ULL ? 1ULL : 0ULL);
    if (res >= m) res -= m;
    return res;
}

__device__ __forceinline__ u64 pow2_mod_odd_v4(u64 exp, u64 m, int s, u64 M, u64 v) {
    if (exp == 0ULL) return 1ULL;
    u64 m_inv = mont_inv64(m);
    int top_bit = 63 - __clzll(exp);
    int max_k = 62 - s;
    u64 seed_u1;
    int start_bit;

    if (top_bit >= 5 && max_k >= 31) {
        int k5 = (int)(exp >> (top_bit - 4));
        seed_u1 = 1ULL << (k5 + s);
        start_bit = top_bit - 5;
    } else if (top_bit >= 4 && max_k >= 15) {
        int k4 = (int)(exp >> (top_bit - 3));
        seed_u1 = 1ULL << (k4 + s);
        start_bit = top_bit - 4;
    } else if (exp <= (u64)max_k) {
        return 1ULL << exp;
    } else {
        seed_u1 = 1ULL << s;
        start_bit = top_bit;
    }

    u64 q_tmp, rem_s;
    udiv_qr_zero_lo(seed_u1, M, v, q_tmp, rem_s);
    u64 acc = rem_s >> s;

    u64 mask = 1ULL << start_bit;
    for (int bit = start_bit; bit >= 0; --bit) {
        acc = mont_mul_fast(acc, acc, m, m_inv);
        if (exp & mask) {
            acc <<= 1;
            if (acc >= m) acc -= m;
        }
        mask >>= 1;
    }
    return mont_mul_fast(acc, 1ULL, m, m_inv);
}

__device__ __forceinline__ fp128 div128_with_v(u64 r, int s, u64 M, u64 v) {
    if (r == 0ULL) return make_fp128(0ULL, 0ULL);
    u64 q_hi, rem1, q_lo, rem2;
    udiv_qr_zero_lo(r << s, M, v, q_hi, rem1);
    udiv_qr_zero_lo(rem1, M, v, q_lo, rem2);
    return make_fp128(q_hi, q_lo);
}

/* Evaluates floor((2^exp2 / denom) * 2^128) mod 2^128 for ANY odd denom >= 1. */
__device__ __forceinline__ fp128 pow2_over_odd_u128(i64 exp2, u64 denom) {
    if (denom <= 1ULL) {
        if (exp2 >= 0 || exp2 <= -128) return make_fp128(0ULL, 0ULL);
        int e = (int)(-exp2);
        if (e < 64) return make_fp128(1ULL << (64 - e), 0ULL);
        return make_fp128(0ULL, 1ULL << (128 - e));
    }
    if (exp2 <= -128) return make_fp128(0ULL, 0ULL);

    int s = __clzll(denom);
    u64 M = denom << s;
    u64 v = invert_norm64(M);

    if (exp2 >= 0) {
        u64 r = pow2_mod_odd_v4((u64)exp2, denom, s, M, v);
        return div128_with_v(r, s, M, v);
    } else {
        int e = (int)(-exp2);
        fp128 inv_d = div128_with_v(1ULL, s, M, v);
        if (e < 64) {
            return make_fp128(inv_d.hi >> e, (inv_d.lo >> e) | (inv_d.hi << (64 - e)));
        }
        return make_fp128(0ULL, inv_d.hi >> (e - 64));
    }
}

/* Evaluates floor((2^exp2 / k) * 2^128) mod 2^128 for ANY positive integer k >= 1. */
__device__ __forceinline__ fp128 pow2_over_any_u128(i64 exp2, u64 k) {
    int tz = __ffsll((long long)k) - 1;
    u64 odd_k = k >> tz;
    return pow2_over_odd_u128(exp2 - (i64)tz, odd_k);
}

/* Kernel 1: A_odd(bit_pos) = sum_{j=j_start..j_end-1} 2^(bit_pos - 2*(2j+1)) / (2j+1) mod 1 */
extern "C" __global__ void log_aodd_u128_kernel(
    u64 bit_pos,
    u64 j_start,
    u64 j_end,
    u64 *block_hi,
    u64 *block_lo
) {
    extern __shared__ u64 smem[];
    u64 *s_hi = smem, *s_lo = smem + blockDim.x;
    const unsigned int tid = threadIdx.x;
    const u64 gid = (u64)blockIdx.x * blockDim.x + tid;
    const u64 stride = (u64)gridDim.x * blockDim.x;
    const i64 bp = (i64)bit_pos;

    fp128 acc = make_fp128(0ULL, 0ULL);
    for (u64 j = j_start + gid; j < j_end; j += stride) {
        u64 denom = (j << 1) + 1ULL;
        i64 exp2 = bp - (i64)(denom << 1);
        acc = fp_add(acc, pow2_over_odd_u128(exp2, denom));
    }

    s_hi[tid] = acc.hi; s_lo[tid] = acc.lo;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            fp128 c = fp_add(make_fp128(s_hi[tid], s_lo[tid]), make_fp128(s_hi[tid + s], s_lo[tid + s]));
            s_hi[tid] = c.hi; s_lo[tid] = c.lo;
        }
        __syncthreads();
    }
    if (tid == 0) { block_hi[blockIdx.x] = s_hi[0]; block_lo[blockIdx.x] = s_lo[0]; }
}

/* Kernel 2: F_D(bit_pos) = sum_{m=m_start..m_end-1} 2^((bit_pos-1) - 4*m) / m mod 1
 * Gives BOTH D/2 (for A = A_odd + D/2) AND D = (F_D << 1) for ln(5) and ln(10)! */
extern "C" __global__ void log_fd_u128_kernel(
    u64 bit_pos,
    u64 m_start,
    u64 m_end,
    u64 *block_hi,
    u64 *block_lo
) {
    extern __shared__ u64 smem[];
    u64 *s_hi = smem, *s_lo = smem + blockDim.x;
    const unsigned int tid = threadIdx.x;
    const u64 gid = (u64)blockIdx.x * blockDim.x + tid;
    const u64 stride = (u64)gridDim.x * blockDim.x;
    const i64 bp1 = (i64)bit_pos - 1LL;

    fp128 acc = make_fp128(0ULL, 0ULL);
    for (u64 m = m_start + gid; m < m_end; m += stride) {
        i64 exp2 = bp1 - (i64)(m << 2);
        acc = fp_add(acc, pow2_over_any_u128(exp2, m));
    }

    s_hi[tid] = acc.hi; s_lo[tid] = acc.lo;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            fp128 c = fp_add(make_fp128(s_hi[tid], s_lo[tid]), make_fp128(s_hi[tid + s], s_lo[tid + s]));
            s_hi[tid] = c.hi; s_lo[tid] = c.lo;
        }
        __syncthreads();
    }
    if (tid == 0) { block_hi[blockIdx.x] = s_hi[0]; block_lo[blockIdx.x] = s_lo[0]; }
}

/* Kernel 3: Computes BOTH odd_8 and even_8 of sum_{k=k_start..k_end-1} 2^(bit_pos - 3*k) / k mod 1
 * -> B = ln(9/8) = odd_8 - even_8, C = ln(8/7) = odd_8 + even_8! */
extern "C" __global__ void log_bc_u128_kernel(
    u64 bit_pos,
    u64 k_start,
    u64 k_end,
    u64 *odd_hi,
    u64 *odd_lo,
    u64 *even_hi,
    u64 *even_lo
) {
    extern __shared__ u64 smem[];
    u64 *so_hi = smem;
    u64 *so_lo = smem + blockDim.x;
    u64 *se_hi = smem + 2 * blockDim.x;
    u64 *se_lo = smem + 3 * blockDim.x;

    const unsigned int tid = threadIdx.x;
    const u64 gid = (u64)blockIdx.x * blockDim.x + tid;
    const u64 stride = (u64)gridDim.x * blockDim.x;
    const i64 bp = (i64)bit_pos;

    fp128 acc_odd  = make_fp128(0ULL, 0ULL);
    fp128 acc_even = make_fp128(0ULL, 0ULL);

    for (u64 k = k_start + gid; k < k_end; k += stride) {
        i64 exp2 = bp - (i64)(3ULL * k);
        fp128 term = pow2_over_any_u128(exp2, k);
        if (k & 1ULL) {
            acc_odd = fp_add(acc_odd, term);
        } else {
            acc_even = fp_add(acc_even, term);
        }
    }

    so_hi[tid] = acc_odd.hi;  so_lo[tid] = acc_odd.lo;
    se_hi[tid] = acc_even.hi; se_lo[tid] = acc_even.lo;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            fp128 co = fp_add(make_fp128(so_hi[tid], so_lo[tid]), make_fp128(so_hi[tid + s], so_lo[tid + s]));
            fp128 ce = fp_add(make_fp128(se_hi[tid], se_lo[tid]), make_fp128(se_hi[tid + s], se_lo[tid + s]));
            so_hi[tid] = co.hi; so_lo[tid] = co.lo;
            se_hi[tid] = ce.hi; se_lo[tid] = ce.lo;
        }
        __syncthreads();
    }

    if (tid == 0) {
        odd_hi[blockIdx.x]  = so_hi[0]; odd_lo[blockIdx.x]  = so_lo[0];
        even_hi[blockIdx.x] = se_hi[0]; even_lo[blockIdx.x] = se_lo[0];
    }
}
"""


class WerrLog6CudaEngine:
    """Simultaneous 6-Constant (ln 2, 3, 5, 6, 7, 10) Zero-FP64 128-bit CUDA Engine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device_name = ""
        self.compute_cap = (0, 0)
        self._cu = ctypes.WinDLL("nvcuda.dll") if platform.system() == "Windows" else ctypes.CDLL("libcuda.so.1")
        nvrtc_path = _find_nvrtc_dll()
        if nvrtc_path is None:
            raise RuntimeError("NVRTC not found. Install `nvidia-cuda-nvrtc-cu12`.")
        if platform.system() == "Windows":
            bin_dir_str = str(nvrtc_path.parent)
            os.add_dll_directory(bin_dir_str)
            os.environ["PATH"] = bin_dir_str + os.pathsep + os.environ.get("PATH", "")
            for builtin_dll in nvrtc_path.parent.glob("nvrtc-builtins*.dll"):
                self._nvrtc_builtins = ctypes.WinDLL(str(builtin_dll))
            self._nvrtc = ctypes.WinDLL(str(nvrtc_path))
        else:
            self._nvrtc = ctypes.CDLL(str(nvrtc_path))

        self._init_cuda()
        self._compile_and_load()

    def _chk_cu(self, err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"CUDA error {err} in {op}")

    def _chk_nvrtc(self, err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"NVRTC error {err} in {op}")

    def _init_cuda(self) -> None:
        cu = self._cu
        self._chk_cu(cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._chk_cu(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        name_buf = ctypes.create_string_buffer(256)
        self._chk_cu(cu.cuDeviceGetName(name_buf, 256, dev), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("utf-8", errors="replace")
        major, minor = ctypes.c_int(0), ctypes.c_int(0)
        self._chk_cu(cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev), "major")
        self._chk_cu(cu.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev), "minor")
        self.compute_cap = (major.value, minor.value)
        ctx = ctypes.c_void_p()
        self._chk_cu(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate_v2")
        self._ctx = ctx

    def _compile_and_load(self) -> None:
        nvrtc = self._nvrtc
        prog = ctypes.c_void_p()
        self._chk_nvrtc(
            nvrtc.nvrtcCreateProgram(ctypes.byref(prog), LOG6_CUDA_SRC.encode("utf-8"), b"werr_log6.cu", 0, None, None),
            "CreateProgram",
        )
        arch = f"--gpu-architecture=compute_{self.compute_cap[0]}{self.compute_cap[1]}".encode("utf-8")
        opts = (ctypes.c_char_p * 1)(arch)
        err = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if err != 0:
            sz = ctypes.c_size_t(0)
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
            buf = ctypes.create_string_buffer(max(1, sz.value))
            nvrtc.nvrtcGetProgramLog(prog, buf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile error:\n{buf.value.decode('utf-8', errors='replace')}")

        ptx_sz = ctypes.c_size_t(0)
        self._chk_nvrtc(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz)), "GetPTXSize")
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        self._chk_nvrtc(nvrtc.nvrtcGetPTX(prog, ptx_buf), "GetPTX")
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        cu = self._cu
        mod = ctypes.c_void_p()
        self._chk_cu(cu.cuModuleLoadData(ctypes.byref(mod), ptx_buf), "cuModuleLoadData")
        self._mod = mod

        self._fn_aodd = ctypes.c_void_p()
        self._fn_fd = ctypes.c_void_p()
        self._fn_bc = ctypes.c_void_p()
        self._chk_cu(cu.cuModuleGetFunction(ctypes.byref(self._fn_aodd), mod, b"log_aodd_u128_kernel"), "fn_aodd")
        self._chk_cu(cu.cuModuleGetFunction(ctypes.byref(self._fn_fd), mod, b"log_fd_u128_kernel"), "fn_fd")
        self._chk_cu(cu.cuModuleGetFunction(ctypes.byref(self._fn_bc), mod, b"log_bc_u128_kernel"), "fn_bc")

        self._max_blocks = 2048
        self._d_bufs = [ctypes.c_uint64(0) for _ in range(4)]
        for i in range(4):
            self._chk_cu(cu.cuMemAlloc_v2(ctypes.byref(self._d_bufs[i]), ctypes.c_size_t(self._max_blocks * 8)), "alloc")
        self._h_bufs = [(ctypes.c_uint64 * self._max_blocks)() for _ in range(4)]

    def _run_1out(self, fn: ctypes.c_void_p, bit_pos: int, start: int, end: int) -> int:
        if start >= end:
            return 0
        threads = 64
        blocks = min(self._max_blocks, max(1, (end - start + threads - 1) // threads))
        a0, a1, a2 = ctypes.c_uint64(bit_pos), ctypes.c_uint64(start), ctypes.c_uint64(end)
        a3, a4 = ctypes.c_uint64(self._d_bufs[0].value), ctypes.c_uint64(self._d_bufs[1].value)
        params = (ctypes.c_void_p * 5)(
            ctypes.cast(ctypes.byref(a0), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a1), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a2), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a3), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a4), ctypes.c_void_p),
        )
        cu = self._cu
        with self._lock:
            self._chk_cu(cu.cuCtxSetCurrent(self._ctx), "setctx")
            self._chk_cu(
                cu.cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, threads * 16, ctypes.c_void_p(0), params, ctypes.c_void_p(0)),
                "launch_1out",
            )
            self._chk_cu(cu.cuCtxSynchronize(), "sync")
            self._chk_cu(cu.cuMemcpyDtoH_v2(self._h_bufs[0], self._d_bufs[0], ctypes.c_size_t(blocks * 8)), "dtoh0")
            self._chk_cu(cu.cuMemcpyDtoH_v2(self._h_bufs[1], self._d_bufs[1], ctypes.c_size_t(blocks * 8)), "dtoh1")
            acc = 0
            for i in range(blocks):
                acc = (acc + ((int(self._h_bufs[0][i]) << 64) | int(self._h_bufs[1][i]))) & MASK128
            return acc

    def _run_bc(self, bit_pos: int, start: int, end: int) -> Tuple[int, int]:
        if start >= end:
            return 0, 0
        threads = 64
        blocks = min(self._max_blocks, max(1, (end - start + threads - 1) // threads))
        a0, a1, a2 = ctypes.c_uint64(bit_pos), ctypes.c_uint64(start), ctypes.c_uint64(end)
        d = [ctypes.c_uint64(self._d_bufs[i].value) for i in range(4)]
        params = (ctypes.c_void_p * 7)(
            ctypes.cast(ctypes.byref(a0), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a1), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a2), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d[0]), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d[1]), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d[2]), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(d[3]), ctypes.c_void_p),
        )
        cu = self._cu
        with self._lock:
            self._chk_cu(cu.cuCtxSetCurrent(self._ctx), "setctx")
            self._chk_cu(
                cu.cuLaunchKernel(self._fn_bc, blocks, 1, 1, threads, 1, 1, threads * 32, ctypes.c_void_p(0), params, ctypes.c_void_p(0)),
                "launch_bc",
            )
            self._chk_cu(cu.cuCtxSynchronize(), "sync")
            for i in range(4):
                self._chk_cu(cu.cuMemcpyDtoH_v2(self._h_bufs[i], self._d_bufs[i], ctypes.c_size_t(blocks * 8)), f"dtoh{i}")
            odd_acc = 0
            even_acc = 0
            for i in range(blocks):
                odd_acc = (odd_acc + ((int(self._h_bufs[0][i]) << 64) | int(self._h_bufs[1][i]))) & MASK128
                even_acc = (even_acc + ((int(self._h_bufs[2][i]) << 64) | int(self._h_bufs[3][i]))) & MASK128
            return odd_acc, even_acc

    def extract_all_6(
        self,
        hex_pos: int,
        num_digits: int = 30,
        chunk_terms: int = 10_000_000_000,
        checkpoint_path: Optional[Path] = None,
        verbose: bool = False,
    ) -> Dict[str, object]:
        """
        Extracts `num_digits` (up to 32) hex digits simultaneously for:
          ln(2), ln(3), ln(5), ln(6), ln(7), ln(10)
        at 0-based `hex_pos` (bit_pos = 4 * hex_pos), with resumable JSONL checkpointing.
        """
        b = 4 * hex_pos
        j_end = (b + 132) // 4 + 2       # A_odd: j in [0, j_end)
        m_end = (b + 132) // 4 + 2       # F_D:   m in [1, m_end)
        k_end = (b + 132) // 3 + 2       # B & C: k in [1, k_end)
        total_modexps = j_end + (m_end - 1) + (k_end - 1)

        completed: Dict[Tuple[str, int, int], dict] = {}
        if checkpoint_path and checkpoint_path.is_file():
            with checkpoint_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("hex_pos") == hex_pos:
                        completed[(rec["stage"], int(rec["start"]), int(rec["end"]))] = rec

        def save_rec(rec: dict) -> None:
            if not checkpoint_path:
                return
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        t0 = time.perf_counter()
        done_modexps = 0

        # Stage 1: A_odd
        a_odd = 0
        for s in range(0, j_end, chunk_terms):
            e = min(s + chunk_terms, j_end)
            key = ("a_odd", s, e)
            if key in completed:
                part = int(completed[key]["u128_hex"], 16)
            else:
                part = self._run_1out(self._fn_aodd, b, s, e)
                save_rec({"hex_pos": hex_pos, "stage": "a_odd", "start": s, "end": e, "u128_hex": f"{part:032X}"})
            a_odd = (a_odd + part) & MASK128
            done_modexps += (e - s)
            if verbose:
                el = time.perf_counter() - t0
                print(f"    [Log6] {done_modexps/total_modexps*100:5.1f}% | A_odd [{s:,}..{e:,}) | {el:.1f}s", flush=True)

        # Stage 2: F_D (gives D/2 and D)
        f_d = 0
        for s in range(1, m_end, chunk_terms):
            e = min(s + chunk_terms, m_end)
            key = ("f_d", s, e)
            if key in completed:
                part = int(completed[key]["u128_hex"], 16)
            else:
                part = self._run_1out(self._fn_fd, b, s, e)
                save_rec({"hex_pos": hex_pos, "stage": "f_d", "start": s, "end": e, "u128_hex": f"{part:032X}"})
            f_d = (f_d + part) & MASK128
            done_modexps += (e - s)
            if verbose:
                el = time.perf_counter() - t0
                print(f"    [Log6] {done_modexps/total_modexps*100:5.1f}% | F_D   [{s:,}..{e:,}) | {el:.1f}s", flush=True)

        # Stage 3: B & C (gives ln(9/8) and ln(8/7) simultaneously!)
        odd8 = 0
        even8 = 0
        for s in range(1, k_end, chunk_terms):
            e = min(s + chunk_terms, k_end)
            key = ("bc", s, e)
            if key in completed:
                po = int(completed[key]["odd_hex"], 16)
                pe = int(completed[key]["even_hex"], 16)
            else:
                po, pe = self._run_bc(b, s, e)
                save_rec({"hex_pos": hex_pos, "stage": "bc", "start": s, "end": e, "odd_hex": f"{po:032X}", "even_hex": f"{pe:032X}"})
            odd8 = (odd8 + po) & MASK128
            even8 = (even8 + pe) & MASK128
            done_modexps += (e - s)
            if verbose:
                el = time.perf_counter() - t0
                print(f"    [Log6] {done_modexps/total_modexps*100:5.1f}% | B&C   [{s:,}..{e:,}) | {el:.1f}s", flush=True)

        elapsed = time.perf_counter() - t0

        A = (a_odd + f_d) & MASK128
        D = (f_d << 1) & MASK128
        B = (odd8 - even8) & MASK128
        C = (odd8 + even8) & MASK128

        raw_constants = {
            "ln(2)":  (2 * A + B) & MASK128,
            "ln(3)":  (3 * A + 2 * B) & MASK128,
            "ln(5)":  (5 * A + 2 * B - D) & MASK128,
            "ln(6)":  (5 * A + 3 * B) & MASK128,
            "ln(7)":  (6 * A + 3 * B - C) & MASK128,
            "ln(10)": (7 * A + 3 * B - D) & MASK128,
        }
        n = min(max(1, num_digits), 32)
        hex_constants = {name: f"{val:032X}"[:n] for name, val in raw_constants.items()}

        return {
            "hex_pos": hex_pos,
            "bit_pos": b,
            "device": self.device_name,
            "total_modexps": total_modexps,
            "elapsed_sec": round(elapsed, 4),
            "modexps_per_sec": round(total_modexps / max(elapsed, 1e-6), 1),
            "constants": hex_constants,
        }
