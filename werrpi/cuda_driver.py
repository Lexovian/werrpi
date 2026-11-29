"""
werrpi.cuda_driver: Zero-FP64 Pure 128-bit Fixed-Point NVIDIA CUDA Driver + NVRTC Runtime (v3).

Architectural Breakthrough for Ada Lovelace (RTX 4060) / Consumer GPUs:
  Consumer NVIDIA GPUs have only 1/64 FP64 throughput vs INT32/FP32.
  v3 COMPLETELY ELIMINATES FP64 (`double`) AND HARDWARE INTEGER DIVISION (`%`, `/`)
  from the GPU inner loop:
    1. 128-bit Fixed-Point Accumulation `(u64 hi, u64 lo)` representing (hi*2^64 + lo)/2^128 in [0, 1):
       - 128-bit precision (~30+ accurate hex digits per pass — beats 106-bit Double-Double!)
       - Unsigned 128-bit wrap-around IS EXACT `mod 1.0` (4 PTX instructions, zero branches!)
    2. Unified Möller-Granlund 64-bit Reciprocal (`invert_norm64`) seeded via 1 FP32 `__frcp_rn`:
       - Computes `r1 = 2^64 mod m` with ZERO 64-bit `%` division!
       - Computes exact 128-bit quotient `floor(r * 2^128 / m)` with 4 integer muls and ZERO FP64!
    3. Left-to-Right Binary Montgomery Exponentiation (`pow2_mod_odd_fast`) using `__umul64hi`
       with 2-cycle modular doubling and `carry = (lo != 0)` optimization.
"""
from __future__ import annotations

import ctypes
import os
import platform
import threading
from pathlib import Path
from typing import Optional, Tuple

MASK64 = (1 << 64) - 1
MASK128 = (1 << 128) - 1

CUDA_KERNEL_SRC = r"""
typedef unsigned long long u64;
typedef long long i64;

struct fp128 {
    u64 hi;
    u64 lo;
};

__device__ __forceinline__ fp128 make_fp128(u64 hi, u64 lo) {
    fp128 r; r.hi = hi; r.lo = lo; return r;
}

/* Exact modulo-1.0 addition in 128-bit fixed point (4 instructions, zero branches!) */
__device__ __forceinline__ fp128 fp_add(fp128 a, fp128 b) {
    u64 lo = a.lo + b.lo;
    u64 carry = (lo < a.lo) ? 1ULL : 0ULL;
    u64 hi = a.hi + b.hi + carry;
    return make_fp128(hi, lo);
}

/* Exact modulo-1.0 subtraction in 128-bit fixed point */
__device__ __forceinline__ fp128 fp_sub(fp128 a, fp128 b) {
    u64 borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    u64 lo = a.lo - b.lo;
    u64 hi = a.hi - b.hi - borrow;
    return make_fp128(hi, lo);
}

/* Exact Moller-Granlund reciprocal v = floor((2^128 - 1) / M) - 2^64 for 2^63 < M < 2^64.
 * Uses 1 FP32 reciprocal seed + 2 INT64 Newton steps — ZERO FP64, ZERO integer division! */
__device__ __forceinline__ u64 invert_norm64(u64 M) {
    float mf = __ull2float_rn(M);
    float est = __frcp_rn(mf) * 3.9614081257132168796771975168e28f; /* 2^95 */
    u64 y = (u64)est;
    if (y >= (1ULL << 32)) y = (1ULL << 32) - 1ULL;
    if (y < (1ULL << 31))  y = (1ULL << 31);

    /* NR step 1: 22 -> 43 bits (scaled to 2^127 / M) */
    u64 my_lo = M * y;
    u64 my_hi = __umul64hi(M, y);
    u64 t = (my_hi << 32) | (my_lo >> 32);
    u64 corr = 0ULL - t;
    u64 yc_lo = y * corr;
    u64 yc_hi = __umul64hi(y, corr);
    u64 y1 = (yc_hi << 33) | (yc_lo >> 31);

    /* NR step 2: 43 -> 64 bits (scaled to 2^127 / M) */
    u64 t2 = __umul64hi(M, y1);
    u64 corr2 = 0ULL - (t2 + 1ULL);
    u64 y2_lo = y1 * corr2;
    u64 y2_hi = __umul64hi(y1, corr2);
    u64 y2 = (y2_hi << 1) | (y2_lo >> 63);

    u64 v = (y2 >= (1ULL << 63)) ? (y2 << 1) : 0ULL;

    /* Exact 129-bit product (2^64 + v) * M = (ov, p_hi, p_lo) */
    u64 p_lo = v * M;
    u64 p_hi_mul = __umul64hi(v, M);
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

/* Exact quotient & remainder of (u1 * 2^64) / M using precomputed Moller-Granlund reciprocal v.
 * Requires 0 <= u1 < M and 2^63 <= M < 2^64. ZERO divisions! */
__device__ __forceinline__ void udiv_qr_zero_lo(u64 u1, u64 M, u64 v, u64 &q_out, u64 &r_out) {
    u64 q1 = __umul64hi(v, u1) + u1;
    u64 q0 = v * u1;
    u64 q = q1 + 1ULL;
    u64 r = 0ULL - (q * M);
    if (r >= q0) {
        q -= 1ULL;
        r += M;
    }
    if (r >= M) {
        q += 1ULL;
        r -= M;
    }
    q_out = q;
    r_out = r;
}

/* Fast -m^{-1} mod 2^64: 5-bit seed + three 32-bit NR steps + ONE 64-bit NR step!
 * Replaces twelve 64-bit multiplies with just two 64-bit multiplies! */
__device__ __forceinline__ u64 mont_inv64(u64 m) {
    unsigned int m32 = (unsigned int)m;
    unsigned int inv32 = (3U * m32) ^ 2U;        /* 5 bits exact */
    inv32 *= 2U - m32 * inv32;                   /* 10 bits */
    inv32 *= 2U - m32 * inv32;                   /* 20 bits */
    inv32 *= 2U - m32 * inv32;                   /* 32 bits exact */
    u64 inv = (u64)inv32;
    inv *= 2ULL - m * inv;                       /* 64 bits exact! */
    return 0ULL - inv;
}

/* Fast Montgomery multiply for odd m < 2^63 (carry = (lo != 0)). */
__device__ __forceinline__ u64 mont_mul_fast(u64 a, u64 b, u64 m, u64 m_inv) {
    u64 lo = a * b;
    u64 hi = __umul64hi(a, b);
    u64 q  = lo * m_inv;
    u64 qm_hi = __umul64hi(q, m);
    u64 res = hi + qm_hi + (lo != 0ULL ? 1ULL : 0ULL);
    if (res >= m) res -= m;
    return res;
}

/*
 * v4.1 Left-to-Right Binary Montgomery 2^exp mod m with Warp-Uniform Top-5-Bit Seeding!
 * Eliminates warp divergence between k6/k5 and replaces variable shifts with MSB-shifted loop.
 */
__device__ __forceinline__ u64 pow2_mod_odd_v4(u64 exp, u64 m, int s, u64 M, u64 v) {
    if (exp == 0ULL) return 1ULL;
    u64 m_inv = mont_inv64(m);
    int top_bit = 63 - __clzll(exp);
    int max_k = 62 - s;

    u64 seed_u1;
    int start_bit;

    if (top_bit >= 5 && max_k >= 31) {
        int k5 = (int)(exp >> (top_bit - 4)); /* 16..31, always <= 31 <= max_k */
        seed_u1 = 1ULL << (k5 + s);
        start_bit = top_bit - 5;
    } else if (top_bit >= 4 && max_k >= 15) {
        int k4 = (int)(exp >> (top_bit - 3)); /* 8..15 */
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

/* Compute exact 128-bit fixed-point floor(r * 2^128 / m) using normalized M, s, v. */
__device__ __forceinline__ fp128 div128_with_v(u64 r, int s, u64 M, u64 v) {
    if (r == 0ULL) return make_fp128(0ULL, 0ULL);
    u64 q_hi, rem1, q_lo, rem2;
    udiv_qr_zero_lo(r << s, M, v, q_hi, rem1);
    udiv_qr_zero_lo(rem1, M, v, q_lo, rem2);
    return make_fp128(q_hi, q_lo);
}

/* Unified v4 Bellard term: computes ONE reciprocal v for denom, uses it for BOTH
 * direct top-bit seeded pow2_mod_odd_v4 AND exact 128-bit fixed-point division r / denom! */
__device__ __forceinline__ fp128 bellard_term_u128(i64 exp2, u64 denom) {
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
        /* Tail term: floor(2^(128 + exp2) / denom) = (floor(2^128 / denom)) >> (-exp2) */
        int e = (int)(-exp2);
        fp128 inv_d = div128_with_v(1ULL, s, M, v);
        if (e < 64) {
            return make_fp128(inv_d.hi >> e, (inv_d.lo >> e) | (inv_d.hi << (64 - e)));
        }
        return make_fp128(0ULL, inv_d.hi >> (e - 64));
    }
}

__device__ __forceinline__ u64 mul_mod_fallback(u64 a, u64 b, u64 m) {
    u64 res = 0ULL;
    a %= m;
    while (b > 0ULL) {
        if (b & 1ULL) {
            u64 diff = m - res;
            res = (a >= diff) ? (a - diff) : (res + a);
        }
        u64 diff = m - a;
        a = (a >= diff) ? (a - diff) : (a + a);
        b >>= 1;
    }
    return res;
}

/* BBP term: computes floor((16^e mod denom) * 2^128 / denom) (or tail) in pure 128-bit fixed-point */
__device__ __forceinline__ fp128 bbp_term_u128(u64 hex_pos, u64 uk, u64 denom) {
    if (denom <= 1ULL) {
        if (uk <= hex_pos) return make_fp128(0ULL, 0ULL);
        u64 diff = uk - hex_pos;
        if (diff >= 32ULL) return make_fp128(0ULL, 0ULL);
        int e = (int)(4ULL * diff);
        if (e < 64) return make_fp128(1ULL << (64 - e), 0ULL);
        return make_fp128(0ULL, 1ULL << (128 - e));
    }
    /* Factor out powers of 2 from denom so invert_norm64 always gets M > 2^63 */
    int tz = __ffsll((long long)denom) - 1;
    u64 odd_d = denom >> tz;

    if (uk <= hex_pos) {
        u64 exp2 = (hex_pos - uk) << 2;
        if (odd_d == 1ULL) {
            /* denom = 2^tz: (2^exp2 mod 2^tz) / 2^tz */
            if (exp2 >= (u64)tz) return make_fp128(0ULL, 0ULL);
            int shift = tz - (int)exp2;
            if (shift < 64) return make_fp128(1ULL << (64 - shift), 0ULL);
            if (shift < 128) return make_fp128(0ULL, 1ULL << (128 - shift));
            return make_fp128(0ULL, 0ULL);
        }
        /* General denom = odd_d * 2^tz:
         * 2^exp2 / (odd_d * 2^tz) = 2^(exp2 - tz) / odd_d  (mod 1)! */
        i64 adj_exp = (i64)exp2 - (i64)tz;
        return bellard_term_u128(adj_exp, odd_d);
    } else {
        u64 diff = uk - hex_pos;
        if (diff >= 32ULL) return make_fp128(0ULL, 0ULL);
        i64 adj_exp = -(i64)(4ULL * diff) - (i64)tz;
        return bellard_term_u128(adj_exp, odd_d);
    }
}

__device__ __forceinline__ fp128 fp_shl(fp128 a, int k) {
    return make_fp128((a.hi << k) | (a.lo >> (64 - k)), a.lo << k);
}

extern "C" __global__ void bellard_chunk_u128_kernel(
    u64 hex_pos,
    u64 k_start,
    u64 k_end,
    u64 *block_hi,
    u64 *block_lo
) {
    extern __shared__ u64 smem[];
    u64 *s_hi = smem;
    u64 *s_lo = smem + blockDim.x;

    const unsigned int tid = threadIdx.x;
    const u64 gid = (u64)blockIdx.x * blockDim.x + tid;
    const u64 stride = (u64)gridDim.x * blockDim.x;
    const i64 b4 = (i64)(4ULL * hex_pos);

    fp128 acc = make_fp128(0ULL, 0ULL);

    for (u64 uk = k_start + gid; uk < k_end; uk += stride) {
        const i64 base_e = b4 - (i64)(10ULL * uk);

        fp128 t0 = bellard_term_u128(base_e - 1, 4ULL * uk + 1ULL);
        fp128 t1 = bellard_term_u128(base_e - 6, 4ULL * uk + 3ULL);
        fp128 t2 = bellard_term_u128(base_e + 2, 10ULL * uk + 1ULL);
        fp128 t3 = bellard_term_u128(base_e,     10ULL * uk + 3ULL);
        fp128 t4 = bellard_term_u128(base_e - 4, 10ULL * uk + 5ULL);
        fp128 t5 = bellard_term_u128(base_e - 4, 10ULL * uk + 7ULL);
        fp128 t6 = bellard_term_u128(base_e - 6, 10ULL * uk + 9ULL);

        /* pos_sum = t2 + t6; neg_sum = t0 + t1 + t3 + t4 + t5 */
        fp128 pos = fp_add(t2, t6);
        fp128 neg = fp_add(fp_add(t0, t1), fp_add(t3, fp_add(t4, t5)));

        if ((uk & 1ULL) == 0ULL) {
            acc = fp_add(acc, fp_sub(pos, neg));
        } else {
            acc = fp_add(acc, fp_sub(neg, pos));
        }
    }

    s_hi[tid] = acc.hi;
    s_lo[tid] = acc.lo;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            fp128 c = fp_add(make_fp128(s_hi[tid], s_lo[tid]), make_fp128(s_hi[tid + s], s_lo[tid + s]));
            s_hi[tid] = c.hi;
            s_lo[tid] = c.lo;
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_hi[blockIdx.x] = s_hi[0];
        block_lo[blockIdx.x] = s_lo[0];
    }
}

extern "C" __global__ void bbp_chunk_u128_kernel(
    u64 hex_pos,
    u64 k_start,
    u64 k_end,
    u64 *block_hi,
    u64 *block_lo
) {
    extern __shared__ u64 smem[];
    u64 *s_hi = smem;
    u64 *s_lo = smem + blockDim.x;

    const unsigned int tid = threadIdx.x;
    const u64 gid = (u64)blockIdx.x * blockDim.x + tid;
    const u64 stride = (u64)gridDim.x * blockDim.x;

    fp128 acc = make_fp128(0ULL, 0ULL);

    for (u64 uk = k_start + gid; uk < k_end; uk += stride) {
        fp128 t1 = fp_shl(bbp_term_u128(hex_pos, uk, 8ULL * uk + 1ULL), 2); /* * 4 */
        fp128 t4 = fp_shl(bbp_term_u128(hex_pos, uk, 8ULL * uk + 4ULL), 1); /* * 2 */
        fp128 t5 = bbp_term_u128(hex_pos, uk, 8ULL * uk + 5ULL);
        fp128 t6 = bbp_term_u128(hex_pos, uk, 8ULL * uk + 6ULL);
        acc = fp_add(acc, fp_sub(t1, fp_add(t4, fp_add(t5, t6))));
    }

    s_hi[tid] = acc.hi;
    s_lo[tid] = acc.lo;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            fp128 c = fp_add(make_fp128(s_hi[tid], s_lo[tid]), make_fp128(s_hi[tid + s], s_lo[tid + s]));
            s_hi[tid] = c.hi;
            s_lo[tid] = c.lo;
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_hi[blockIdx.x] = s_hi[0];
        block_lo[blockIdx.x] = s_lo[0];
    }
}
"""


def u128_to_dd(val128: int) -> Tuple[float, float]:
    """Converts exact 128-bit fixed-point fraction val128 / 2^128 into 106-bit Double-Double."""
    val128 &= MASK128
    # Top 53 bits -> exact double hi; next 53 bits -> exact double lo!
    hi_int = val128 >> 75
    rem = val128 - (hi_int << 75)
    lo_int = rem >> 22
    hi = float(hi_int) * (2.0 ** -53)
    lo = float(lo_int) * (2.0 ** -106)
    s = hi + lo
    e = lo - (s - hi)
    return s, e


def dd_to_u128(hi: float, lo: float) -> int:
    """Converts a 106-bit Double-Double in [0, 1) into 128-bit fixed-point integer mod 2^128."""
    # Exact via float.as_integer_ratio()
    nh, dh = hi.as_integer_ratio()
    nl, dl = lo.as_integer_ratio()
    # Both dh and dl are exact powers of 2
    val = ((nh << 128) // dh) + ((nl << 128) // dl)
    return val & MASK128


def _find_nvrtc_dll() -> Optional[Path]:
    try:
        import nvidia.cuda_nvrtc  # type: ignore
        for base in nvidia.cuda_nvrtc.__path__:
            bin_dir = Path(base) / "bin"
            for pat in ("nvrtc64_120_0.dll", "nvrtc64_*.dll", "libnvrtc.so*"):
                matches = [m for m in bin_dir.glob(pat) if ".alt." not in m.name]
                if matches:
                    return matches[0]
    except Exception:
        pass
    return None


class CudaNVRTCBackend:
    """Persistent Zero-FP64 128-bit Fixed-Point CUDA Driver + NVRTC execution context."""

    def __init__(self) -> None:
        self.device_name: str = ""
        self.compute_cap: Tuple[int, int] = (0, 0)
        self._lock = threading.Lock()
        self._cu = ctypes.WinDLL("nvcuda.dll") if platform.system() == "Windows" else ctypes.CDLL("libcuda.so.1")
        nvrtc_path = _find_nvrtc_dll()
        if nvrtc_path is None:
            raise RuntimeError("NVRTC library not found. Install `nvidia-cuda-nvrtc-cu12`.")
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

    def _check_cu(self, err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"CUDA Driver error {err} in {op}")

    def _check_nvrtc(self, err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"NVRTC error {err} in {op}")

    def _init_cuda(self) -> None:
        cu = self._cu
        self._check_cu(cu.cuInit(0), "cuInit")
        count = ctypes.c_int(0)
        self._check_cu(cu.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
        if count.value <= 0:
            raise RuntimeError("No CUDA GPU detected")

        dev = ctypes.c_int(0)
        self._check_cu(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self._dev = dev

        name_buf = ctypes.create_string_buffer(256)
        self._check_cu(cu.cuDeviceGetName(name_buf, 256, dev), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("utf-8", errors="replace")

        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        self._check_cu(cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev), "cuDeviceGetAttribute(major)")
        self._check_cu(cu.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev), "cuDeviceGetAttribute(minor)")
        self.compute_cap = (major.value, minor.value)

        ctx = ctypes.c_void_p()
        self._check_cu(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate_v2")
        self._ctx = ctx

    def _compile_and_load(self) -> None:
        nvrtc = self._nvrtc
        prog = ctypes.c_void_p()
        src_bytes = CUDA_KERNEL_SRC.encode("utf-8")
        self._check_nvrtc(
            nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"werrpi_bellard_u128.cu", 0, None, None),
            "nvrtcCreateProgram",
        )
        arch_opt = f"--gpu-architecture=compute_{self.compute_cap[0]}{self.compute_cap[1]}".encode("utf-8")
        opts = (ctypes.c_char_p * 1)(arch_opt)
        err = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if err != 0:
            log_sz = ctypes.c_size_t(0)
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile failed ({err}):\n{log_buf.value.decode('utf-8', errors='replace')}")

        ptx_sz = ctypes.c_size_t(0)
        self._check_nvrtc(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz)), "nvrtcGetPTXSize")
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        self._check_nvrtc(nvrtc.nvrtcGetPTX(prog, ptx_buf), "nvrtcGetPTX")
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        cu = self._cu
        mod = ctypes.c_void_p()
        self._check_cu(cu.cuModuleLoadData(ctypes.byref(mod), ptx_buf), "cuModuleLoadData")
        self._mod = mod

        fn_bellard = ctypes.c_void_p()
        fn_bbp = ctypes.c_void_p()
        self._check_cu(cu.cuModuleGetFunction(ctypes.byref(fn_bellard), mod, b"bellard_chunk_u128_kernel"), "GetFunction(bellard_u128)")
        self._check_cu(cu.cuModuleGetFunction(ctypes.byref(fn_bbp), mod, b"bbp_chunk_u128_kernel"), "GetFunction(bbp_u128)")
        self._fn_bellard = fn_bellard
        self._fn_bbp = fn_bbp

        # Reusable 2048-block u128 device buffers (32 KB VRAM — O(1) constant!)
        self._max_blocks = 2048
        self._d_hi = ctypes.c_uint64(0)
        self._d_lo = ctypes.c_uint64(0)
        self._check_cu(cu.cuMemAlloc_v2(ctypes.byref(self._d_hi), ctypes.c_size_t(self._max_blocks * 8)), "cuMemAlloc_v2(hi)")
        self._check_cu(cu.cuMemAlloc_v2(ctypes.byref(self._d_lo), ctypes.c_size_t(self._max_blocks * 8)), "cuMemAlloc_v2(lo)")
        self._h_hi = (ctypes.c_uint64 * self._max_blocks)()
        self._h_lo = (ctypes.c_uint64 * self._max_blocks)()

    def _run_kernel_u128(self, fn: ctypes.c_void_p, hex_pos: int, k_start: int, k_end: int) -> int:
        if k_start >= k_end:
            return 0
        threads = 64
        count = k_end - k_start
        blocks = min(self._max_blocks, max(1, (count + threads - 1) // threads))

        a_pos = ctypes.c_uint64(hex_pos)
        a_ks = ctypes.c_uint64(k_start)
        a_ke = ctypes.c_uint64(k_end)
        a_hi = ctypes.c_uint64(self._d_hi.value)
        a_lo = ctypes.c_uint64(self._d_lo.value)
        params = (ctypes.c_void_p * 5)(
            ctypes.cast(ctypes.byref(a_pos), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_ks), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_ke), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_hi), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a_lo), ctypes.c_void_p),
        )
        cu = self._cu
        with self._lock:
            self._check_cu(cu.cuCtxSetCurrent(self._ctx), "cuCtxSetCurrent")
            self._check_cu(
                cu.cuLaunchKernel(
                    fn,
                    blocks, 1, 1,
                    threads, 1, 1,
                    threads * 16,
                    ctypes.c_void_p(0),
                    params,
                    ctypes.c_void_p(0),
                ),
                "cuLaunchKernel",
            )
            self._check_cu(cu.cuCtxSynchronize(), "cuCtxSynchronize")
            self._check_cu(cu.cuMemcpyDtoH_v2(self._h_hi, self._d_hi, ctypes.c_size_t(blocks * 8)), "cuMemcpyDtoH(hi)")
            self._check_cu(cu.cuMemcpyDtoH_v2(self._h_lo, self._d_lo, ctypes.c_size_t(blocks * 8)), "cuMemcpyDtoH(lo)")

            acc = 0
            for i in range(blocks):
                acc = (acc + ((int(self._h_hi[i]) << 64) | int(self._h_lo[i]))) & MASK128
            return acc

    def bellard_chunk_u128(self, hex_pos: int, k_start: int, k_end: int) -> int:
        return self._run_kernel_u128(self._fn_bellard, hex_pos, k_start, k_end)

    def bbp_chunk_u128(self, hex_pos: int, k_start: int, k_end: int) -> int:
        return self._run_kernel_u128(self._fn_bbp, hex_pos, k_start, k_end)

    def bellard_chunk_dd(self, hex_pos: int, k_start: int, k_end: int) -> Tuple[float, float]:
        return u128_to_dd(self.bellard_chunk_u128(hex_pos, k_start, k_end))

    def bbp_chunk_dd(self, hex_pos: int, k_start: int, k_end: int) -> Tuple[float, float]:
        return u128_to_dd(self.bbp_chunk_u128(hex_pos, k_start, k_end))

    def bellard_chunk(self, hex_pos: int, k_start: int, k_end: int) -> float:
        return self.bellard_chunk_dd(hex_pos, k_start, k_end)[0]

    def bbp_chunk(self, hex_pos: int, k_start: int, k_end: int) -> float:
        return self.bbp_chunk_dd(hex_pos, k_start, k_end)[0]


_CUDA_SINGLETON: Optional[CudaNVRTCBackend] = None
_CUDA_TRIED: bool = False


def get_cuda_backend() -> Optional[CudaNVRTCBackend]:
    global _CUDA_SINGLETON, _CUDA_TRIED
    if not _CUDA_TRIED:
        _CUDA_TRIED = True
        try:
            _CUDA_SINGLETON = CudaNVRTCBackend()
        except Exception:
            _CUDA_SINGLETON = None
    return _CUDA_SINGLETON
