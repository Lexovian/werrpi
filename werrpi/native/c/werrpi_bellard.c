/*
 * WERR-Pi Native C11 / OpenMP Constant-Storage (O(1) RAM) Pi Digit Extraction Kernel (v2)
 *
 * Features:
 *   - 106-bit IEEE-754 Double-Double (Dekker/Knuth TwoSum + FMA TwoProd) accumulation
 *   - Exact 64-bit integer to Double-Double conversion + 106-bit quotient r / m
 *     (zero truncation for denominators m > 2^53 up to 2^63!)
 *   - Fast Left-to-Right Binary Montgomery Exponentiation for 2^exp mod odd m
 *   - OpenMP lock-free thread-local Double-Double reduction across all CPU cores
 */
#include "werrpi_bellard.h"
#include <math.h>
#include <stdio.h>

#ifdef _OPENMP
  #include <omp.h>
#endif

#ifdef _MSC_VER
  #include <intrin.h>
#endif

typedef struct {
    double hi;
    double lo;
} dd_t;

static inline dd_t dd_make(double hi, double lo) {
    dd_t r = {hi, lo};
    return r;
}

static inline dd_t dd_quick_two_sum(double a, double b) {
    volatile double s = a + b;
    double e = b - (s - a);
    return dd_make(s, e);
}

static inline dd_t dd_two_sum(double a, double b) {
    volatile double s = a + b;
    volatile double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return dd_make(s, e);
}

static inline dd_t dd_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    return dd_make(p, e);
}

static inline dd_t dd_from_u64(uint64_t x) {
    double hi = (double)(x >> 32) * 4294967296.0;
    double lo = (double)(x & 0xFFFFFFFFULL);
    return dd_two_sum(hi, lo);
}

static inline dd_t dd_add(dd_t a, dd_t b) {
    dd_t s = dd_two_sum(a.hi, b.hi);
    dd_t t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_two_sum(s.hi, s.lo);
}

static inline dd_t dd_sub(dd_t a, dd_t b) {
    return dd_add(a, dd_make(-b.hi, -b.lo));
}

static inline dd_t dd_add_d(dd_t a, double b) {
    dd_t s = dd_two_sum(a.hi, b);
    s.lo += a.lo;
    return dd_two_sum(s.hi, s.lo);
}

static inline dd_t dd_mul_d(dd_t a, double b) {
    dd_t p = dd_two_prod(a.hi, b);
    p.lo = fma(a.lo, b, p.lo);
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd_t dd_div_u64(uint64_t r, uint64_t m) {
    if (r == 0ULL) return dd_make(0.0, 0.0);
    dd_t R = dd_from_u64(r);
    dd_t M = dd_from_u64(m);

    double q1 = R.hi / M.hi;
    dd_t rem1 = dd_sub(R, dd_mul_d(M, q1));
    double q2 = rem1.hi / M.hi;
    dd_t rem2 = dd_sub(rem1, dd_mul_d(M, q2));
    double q3 = rem2.hi / M.hi;

    dd_t res = dd_quick_two_sum(q1, q2);
    return dd_add_d(res, q3);
}

static inline dd_t dd_div_d_u64(double num, uint64_t m) {
    if (num == 0.0) return dd_make(0.0, 0.0);
    dd_t R = dd_make(num, 0.0);
    dd_t M = dd_from_u64(m);

    double q1 = R.hi / M.hi;
    dd_t rem1 = dd_sub(R, dd_mul_d(M, q1));
    double q2 = rem1.hi / M.hi;
    dd_t rem2 = dd_sub(rem1, dd_mul_d(M, q2));
    double q3 = rem2.hi / M.hi;

    dd_t res = dd_quick_two_sum(q1, q2);
    return dd_add_d(res, q3);
}

static inline dd_t dd_frac_mod1(dd_t x) {
    double f = floor(x.hi);
    if (f != 0.0) {
        x = dd_add_d(x, -f);
    }
    if (x.hi < 0.0 || (x.hi == 0.0 && x.lo < 0.0)) {
        x = dd_add_d(x, 1.0);
    } else if (x.hi >= 1.0) {
        x = dd_add_d(x, -1.0);
    }
    return x;
}

static inline uint64_t mont_inv64(uint64_t m) {
    uint64_t inv = 1ULL;
    for (int i = 0; i < 6; ++i) {
        inv *= 2ULL - m * inv;
    }
    return 0ULL - inv;
}

static inline uint64_t mont_mul_fast(uint64_t a, uint64_t b, uint64_t m, uint64_t m_inv) {
#if defined(__SIZEOF_INT128__)
    __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    uint64_t lo = (uint64_t)prod;
    uint64_t hi = (uint64_t)(prod >> 64);
    uint64_t q = lo * m_inv;
    uint64_t qm_hi = (uint64_t)(((__uint128_t)q * (__uint128_t)m) >> 64);
    uint64_t res = hi + qm_hi + (lo != 0ULL ? 1ULL : 0ULL);
    if (res >= m) res -= m;
    return res;
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(a, b, &hi);
    uint64_t q = lo * m_inv;
    uint64_t qm_hi = 0;
    _umul128(q, m, &qm_hi);
    uint64_t res = hi + qm_hi + (lo != 0ULL ? 1ULL : 0ULL);
    if (res >= m) res -= m;
    return res;
#else
    (void)m_inv;
    return (a * b) % m;
#endif
}

static inline int clz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    _BitScanReverse64(&idx, x);
    return 63 - (int)idx;
#else
    int n = 0;
    while ((x & (1ULL << 63)) == 0) { x <<= 1; ++n; }
    return n;
#endif
}

static inline uint64_t pow2_mod_odd_fast(uint64_t exp, uint64_t m) {
    if (m <= 1ULL) return 0ULL;
    if (exp == 0ULL) return 1ULL;
    uint64_t m_inv = mont_inv64(m);
    uint64_t acc = (0ULL - m) % m;
    int top_bit = 63 - clz64(exp);
    for (int bit = top_bit; bit >= 0; --bit) {
        acc = mont_mul_fast(acc, acc, m, m_inv);
        if ((exp >> bit) & 1ULL) {
            acc <<= 1;
            if (acc >= m) acc -= m;
        }
    }
    return mont_mul_fast(acc, 1ULL, m, m_inv);
}

static inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m) {
#if defined(__SIZEOF_INT128__)
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % m);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(a, b, &hi);
    uint64_t rem = 0;
    _udiv128(hi, lo, m, &rem);
    return rem;
#else
    uint64_t res = 0;
    a %= m;
    while (b > 0) {
        if (b & 1ULL) {
            uint64_t diff = m - res;
            res = (a >= diff) ? (a - diff) : (res + a);
        }
        uint64_t diff = m - a;
        a = (a >= diff) ? (a - diff) : (a + a);
        b >>= 1;
    }
    return res;
#endif
}

static inline uint64_t pow16_mod_u64(uint64_t exp, uint64_t m) {
    if (m <= 1ULL) return 0ULL;
    if (exp == 0ULL) return 1ULL;
    if ((m & 1ULL) && exp < (1ULL << 61)) {
        return pow2_mod_odd_fast(exp << 2, m);
    }
    uint64_t result = 1ULL;
    uint64_t base = 16ULL % m;
    while (exp > 0ULL) {
        if (exp & 1ULL) result = mul_mod_u64(result, base, m);
        base = mul_mod_u64(base, base, m);
        exp >>= 1;
    }
    return result;
}

static inline dd_t bellard_term_dd(int64_t exp2, uint64_t denom, double sign) {
    dd_t q;
    if (exp2 >= 0) {
        uint64_t r = pow2_mod_odd_fast((uint64_t)exp2, denom);
        q = dd_div_u64(r, denom);
    } else if (exp2 >= -116) {
        q = dd_div_d_u64(ldexp(1.0, (int)exp2), denom);
    } else {
        return dd_make(0.0, 0.0);
    }
    if (sign < 0.0) {
        q.hi = -q.hi;
        q.lo = -q.lo;
    }
    return q;
}

WERRPI_API void werrpi_bellard_chunk_dd(
    uint64_t hex_pos, uint64_t k_start, uint64_t k_end, int num_threads,
    double *out_hi, double *out_lo
) {
    if (k_start >= k_end) {
        if (out_hi) *out_hi = 0.0;
        if (out_lo) *out_lo = 0.0;
        return;
    }

    const int64_t b4 = (int64_t)(4ULL * hex_pos);
    dd_t total = dd_make(0.0, 0.0);

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
    #pragma omp parallel
    {
        dd_t local_sum = dd_make(0.0, 0.0);
        #pragma omp for schedule(static)
        for (int64_t k = (int64_t)k_start; k < (int64_t)k_end; ++k) {
            const uint64_t uk = (uint64_t)k;
            const double alt = (uk & 1ULL) ? -1.0 : 1.0;
            const int64_t base_e = b4 - (int64_t)(10ULL * uk);

            dd_t t = bellard_term_dd(base_e - 1, 4ULL * uk + 1ULL, -alt);
            t = dd_add(t, bellard_term_dd(base_e - 6, 4ULL * uk + 3ULL, -alt));
            t = dd_add(t, bellard_term_dd(base_e + 2, 10ULL * uk + 1ULL,  alt));
            t = dd_add(t, bellard_term_dd(base_e,     10ULL * uk + 3ULL, -alt));
            t = dd_add(t, bellard_term_dd(base_e - 4, 10ULL * uk + 5ULL, -alt));
            t = dd_add(t, bellard_term_dd(base_e - 4, 10ULL * uk + 7ULL, -alt));
            t = dd_add(t, bellard_term_dd(base_e - 6, 10ULL * uk + 9ULL,  alt));

            local_sum = dd_frac_mod1(dd_add(local_sum, t));
        }
        #pragma omp critical
        {
            total = dd_frac_mod1(dd_add(total, local_sum));
        }
    }
#else
    (void)num_threads;
    for (uint64_t uk = k_start; uk < k_end; ++uk) {
        const double alt = (uk & 1ULL) ? -1.0 : 1.0;
        const int64_t base_e = b4 - (int64_t)(10ULL * uk);

        dd_t t = bellard_term_dd(base_e - 1, 4ULL * uk + 1ULL, -alt);
        t = dd_add(t, bellard_term_dd(base_e - 6, 4ULL * uk + 3ULL, -alt));
        t = dd_add(t, bellard_term_dd(base_e + 2, 10ULL * uk + 1ULL,  alt));
        t = dd_add(t, bellard_term_dd(base_e,     10ULL * uk + 3ULL, -alt));
        t = dd_add(t, bellard_term_dd(base_e - 4, 10ULL * uk + 5ULL, -alt));
        t = dd_add(t, bellard_term_dd(base_e - 4, 10ULL * uk + 7ULL, -alt));
        t = dd_add(t, bellard_term_dd(base_e - 6, 10ULL * uk + 9ULL,  alt));

        total = dd_frac_mod1(dd_add(total, t));
    }
#endif

    total = dd_frac_mod1(total);
    if (out_hi) *out_hi = total.hi;
    if (out_lo) *out_lo = total.lo;
}

WERRPI_API void werrpi_bbp_chunk_dd(
    uint64_t hex_pos, uint64_t k_start, uint64_t k_end, int num_threads,
    double *out_hi, double *out_lo
) {
    if (k_start >= k_end) {
        if (out_hi) *out_hi = 0.0;
        if (out_lo) *out_lo = 0.0;
        return;
    }

    dd_t total = dd_make(0.0, 0.0);

#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
    #pragma omp parallel
    {
        dd_t local_sum = dd_make(0.0, 0.0);
        #pragma omp for schedule(static)
        for (int64_t k = (int64_t)k_start; k < (int64_t)k_end; ++k) {
            const uint64_t uk = (uint64_t)k;
            dd_t t = dd_make(0.0, 0.0);
            if (uk <= hex_pos) {
                uint64_t e = hex_pos - uk;
                uint64_t d1 = 8ULL * uk + 1ULL;
                uint64_t d4 = 8ULL * uk + 4ULL;
                uint64_t d5 = 8ULL * uk + 5ULL;
                uint64_t d6 = 8ULL * uk + 6ULL;
                dd_t t1 = dd_mul_d(dd_div_u64(pow16_mod_u64(e, d1), d1),  4.0);
                dd_t t4 = dd_mul_d(dd_div_u64(pow16_mod_u64(e, d4), d4), -2.0);
                dd_t t5 = dd_mul_d(dd_div_u64(pow16_mod_u64(e, d5), d5), -1.0);
                dd_t t6 = dd_mul_d(dd_div_u64(pow16_mod_u64(e, d6), d6), -1.0);
                t = dd_add(dd_add(t1, t4), dd_add(t5, t6));
            } else {
                int64_t diff = (int64_t)(uk - hex_pos);
                if (diff <= 29) {
                    double p = ldexp(1.0, (int)(-4 * diff));
                    dd_t t1 = dd_mul_d(dd_div_d_u64(p, 8ULL * uk + 1ULL),  4.0);
                    dd_t t4 = dd_mul_d(dd_div_d_u64(p, 8ULL * uk + 4ULL), -2.0);
                    dd_t t5 = dd_mul_d(dd_div_d_u64(p, 8ULL * uk + 5ULL), -1.0);
                    dd_t t6 = dd_mul_d(dd_div_d_u64(p, 8ULL * uk + 6ULL), -1.0);
                    t = dd_add(dd_add(t1, t4), dd_add(t5, t6));
                }
            }
            local_sum = dd_frac_mod1(dd_add(local_sum, t));
        }
        #pragma omp critical
        {
            total = dd_frac_mod1(dd_add(total, local_sum));
        }
    }
#else
    (void)num_threads;
    for (uint64_t uk = k_start; uk < k_end; ++uk) {
        dd_t t = dd_make(0.0, 0.0);
        if (uk <= hex_pos) {
            uint64_t e = hex_pos - uk;
            uint64_t d1 = 8ULL * uk + 1ULL;
            uint64_t d4 = 8ULL * uk + 4ULL;
            uint64_t d5 = 8ULL * uk + 5ULL;
            uint64_t d6 = 8ULL * uk + 6ULL;
            dd_t t1 = dd_mul_d(dd_div_u64(pow16_mod_u64(e, d1), d1),  4.0);
            dd_t t4 = dd_mul_d(dd_div_u64(pow16_mod_u64(e, d4), d4), -2.0);
            dd_t t5 = dd_mul_d(dd_div_u64(pow16_mod_u64(e, d5), d5), -1.0);
            dd_t t6 = dd_mul_d(dd_div_u64(pow16_mod_u64(e, d6), d6), -1.0);
            t = dd_add(dd_add(t1, t4), dd_add(t5, t6));
        } else {
            int64_t diff = (int64_t)(uk - hex_pos);
            if (diff <= 29) {
                double p = ldexp(1.0, (int)(-4 * diff));
                dd_t t1 = dd_mul_d(dd_div_d_u64(p, 8ULL * uk + 1ULL),  4.0);
                dd_t t4 = dd_mul_d(dd_div_d_u64(p, 8ULL * uk + 4ULL), -2.0);
                dd_t t5 = dd_mul_d(dd_div_d_u64(p, 8ULL * uk + 5ULL), -1.0);
                dd_t t6 = dd_mul_d(dd_div_d_u64(p, 8ULL * uk + 6ULL), -1.0);
                t = dd_add(dd_add(t1, t4), dd_add(t5, t6));
            }
        }
        total = dd_frac_mod1(dd_add(total, t));
    }
#endif

    total = dd_frac_mod1(total);
    if (out_hi) *out_hi = total.hi;
    if (out_lo) *out_lo = total.lo;
}

WERRPI_API double werrpi_bellard_chunk(uint64_t hex_pos, uint64_t k_start, uint64_t k_end, int num_threads) {
    double hi = 0.0, lo = 0.0;
    werrpi_bellard_chunk_dd(hex_pos, k_start, k_end, num_threads, &hi, &lo);
    return hi;
}

WERRPI_API double werrpi_bbp_chunk(uint64_t hex_pos, uint64_t k_start, uint64_t k_end, int num_threads) {
    double hi = 0.0, lo = 0.0;
    werrpi_bbp_chunk_dd(hex_pos, k_start, k_end, num_threads, &hi, &lo);
    return hi;
}

WERRPI_API double werrpi_bellard_full(uint64_t hex_pos, int num_threads) {
    uint64_t k_end = (4ULL * hex_pos + 2ULL) / 10ULL + 16ULL;
    return werrpi_bellard_chunk(hex_pos, 0ULL, k_end, num_threads);
}

WERRPI_API double werrpi_bbp_full(uint64_t hex_pos, int num_threads) {
    uint64_t k_end = hex_pos + 32ULL;
    return werrpi_bbp_chunk(hex_pos, 0ULL, k_end, num_threads);
}

WERRPI_API int werrpi_pi_hex_digits(uint64_t hex_pos, int num_digits, int algo, int num_threads, char *out_buf) {
    static const char HEX[] = "0123456789ABCDEF";
    if (!out_buf || num_digits <= 0) return -1;
    if (num_digits > 24) num_digits = 24;

    dd_t frac = dd_make(0.0, 0.0);
    if (algo == 1) {
        werrpi_bbp_chunk_dd(hex_pos, 0ULL, hex_pos + 32ULL, num_threads, &frac.hi, &frac.lo);
    } else {
        werrpi_bellard_chunk_dd(hex_pos, 0ULL, (4ULL * hex_pos + 2ULL) / 10ULL + 16ULL, num_threads, &frac.hi, &frac.lo);
    }

    for (int i = 0; i < num_digits; ++i) {
        frac = dd_mul_d(frac, 16.0);
        int digit = (int)floor(frac.hi);
        if (digit < 0) digit = 0;
        if (digit > 15) digit = 15;
        out_buf[i] = HEX[digit];
        frac = dd_add_d(frac, -(double)digit);
    }
    out_buf[num_digits] = '\0';
    return num_digits;
}
