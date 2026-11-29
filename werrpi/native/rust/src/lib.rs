//! WERR-Pi Rust Constant-Storage (O(1) RAM) 106-bit Double-Double Pi Extractor (v2)
//!
//! Uses:
//! - 106-bit IEEE-754 Double-Double (TwoSum + hardware FMA TwoProd) accumulation
//! - Exact 64-bit integer division `dd_div_u64` (accurate for m up to 2^63)
//! - Fast Left-to-Right Binary Montgomery Exponentiation (`pow2_mod_odd_fast`)
//! - Lock-free `std::thread::scope` multi-core reduction (zero external crates)

use std::ffi::c_char;
use std::thread;

#[derive(Copy, Clone, Debug)]
pub struct DoubleDouble {
    pub hi: f64,
    pub lo: f64,
}

impl DoubleDouble {
    #[inline(always)]
    pub const fn new(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    #[inline(always)]
    fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self { hi: s, lo: e }
    }

    #[inline(always)]
    fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        Self { hi: s, lo: e }
    }

    #[inline(always)]
    fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        let e = a.mul_add(b, -p);
        Self { hi: p, lo: e }
    }

    #[inline(always)]
    pub fn from_u64(x: u64) -> Self {
        let hi = ((x >> 32) as f64) * 4294967296.0_f64;
        let lo = (x & 0xFFFF_FFFF) as f64;
        Self::two_sum(hi, lo)
    }

    #[inline(always)]
    pub fn add(self, b: Self) -> Self {
        let mut s = Self::two_sum(self.hi, b.hi);
        let t = Self::two_sum(self.lo, b.lo);
        s.lo += t.hi;
        s = Self::two_sum(s.hi, s.lo);
        s.lo += t.lo;
        Self::two_sum(s.hi, s.lo)
    }

    #[inline(always)]
    pub fn sub(self, b: Self) -> Self {
        self.add(Self::new(-b.hi, -b.lo))
    }

    #[inline(always)]
    pub fn add_f64(self, b: f64) -> Self {
        let mut s = Self::two_sum(self.hi, b);
        s.lo += self.lo;
        Self::two_sum(s.hi, s.lo)
    }

    #[inline(always)]
    pub fn mul_f64(self, b: f64) -> Self {
        let mut p = Self::two_prod(self.hi, b);
        p.lo = self.lo.mul_add(b, p.lo);
        Self::quick_two_sum(p.hi, p.lo)
    }

    #[inline(always)]
    pub fn div_u64(r: u64, m: u64) -> Self {
        if r == 0 {
            return Self::new(0.0, 0.0);
        }
        let rr = Self::from_u64(r);
        let mm = Self::from_u64(m);
        let q1 = rr.hi / mm.hi;
        let rem1 = rr.sub(mm.mul_f64(q1));
        let q2 = rem1.hi / mm.hi;
        let rem2 = rem1.sub(mm.mul_f64(q2));
        let q3 = rem2.hi / mm.hi;
        Self::quick_two_sum(q1, q2).add_f64(q3)
    }

    #[inline(always)]
    pub fn div_f64_u64(num: f64, m: u64) -> Self {
        if num == 0.0 {
            return Self::new(0.0, 0.0);
        }
        let rr = Self::new(num, 0.0);
        let mm = Self::from_u64(m);
        let q1 = rr.hi / mm.hi;
        let rem1 = rr.sub(mm.mul_f64(q1));
        let q2 = rem1.hi / mm.hi;
        let rem2 = rem1.sub(mm.mul_f64(q2));
        let q3 = rem2.hi / mm.hi;
        Self::quick_two_sum(q1, q2).add_f64(q3)
    }

    #[inline(always)]
    pub fn frac_mod1(mut self) -> Self {
        let f = self.hi.floor();
        if f != 0.0 {
            self = self.add_f64(-f);
        }
        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            self = self.add_f64(1.0);
        } else if self.hi >= 1.0 {
            self = self.add_f64(-1.0);
        }
        self
    }
}

#[inline(always)]
fn mont_inv64(m: u64) -> u64 {
    let mut inv: u64 = 1;
    for _ in 0..6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(m.wrapping_mul(inv)));
    }
    0u64.wrapping_sub(inv)
}

#[inline(always)]
fn mont_mul_fast(a: u64, b: u64, m: u64, m_inv: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let lo = prod as u64;
    let hi = (prod >> 64) as u64;
    let q = lo.wrapping_mul(m_inv);
    let qm_hi = (((q as u128) * (m as u128)) >> 64) as u64;
    let mut res = hi.wrapping_add(qm_hi).wrapping_add(u64::from(lo != 0));
    if res >= m {
        res -= m;
    }
    res
}

#[inline(always)]
fn pow2_mod_odd_fast(exp: u64, m: u64) -> u64 {
    if m <= 1 {
        return 0;
    }
    if exp == 0 {
        return 1;
    }
    let m_inv = mont_inv64(m);
    let mut acc = 0u64.wrapping_sub(m) % m;
    let top_bit = 63 - exp.leading_zeros() as i32;
    for bit in (0..=top_bit).rev() {
        acc = mont_mul_fast(acc, acc, m, m_inv);
        if ((exp >> bit) & 1) == 1 {
            acc <<= 1;
            if acc >= m {
                acc -= m;
            }
        }
    }
    mont_mul_fast(acc, 1, m, m_inv)
}

#[inline(always)]
fn pow16_mod_u64(mut exp: u64, m: u64) -> u64 {
    if m <= 1 {
        return 0;
    }
    if exp == 0 {
        return 1;
    }
    if (m & 1) == 1 && exp < (1u64 << 61) {
        return pow2_mod_odd_fast(exp << 2, m);
    }
    let m128 = m as u128;
    let mut res: u128 = 1;
    let mut b: u128 = 16 % m128;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = (res * b) % m128;
        }
        b = (b * b) % m128;
        exp >>= 1;
    }
    res as u64
}

#[inline(always)]
fn bellard_term_dd(exp2: i64, denom: u64, sign: f64) -> DoubleDouble {
    let mut q = if exp2 >= 0 {
        let r = pow2_mod_odd_fast(exp2 as u64, denom);
        DoubleDouble::div_u64(r, denom)
    } else if exp2 >= -116 {
        DoubleDouble::div_f64_u64(2.0_f64.powi(exp2 as i32), denom)
    } else {
        return DoubleDouble::new(0.0, 0.0);
    };
    if sign < 0.0 {
        q.hi = -q.hi;
        q.lo = -q.lo;
    }
    q
}

fn bellard_range_dd(hex_pos: u64, k_start: u64, k_end: u64) -> DoubleDouble {
    let b4 = (4u128 * hex_pos as u128) as i64;
    let mut sum = DoubleDouble::new(0.0, 0.0);
    for k in k_start..k_end {
        let alt = if (k & 1) == 1 { -1.0_f64 } else { 1.0_f64 };
        let base_e = b4 - (10 * k as i64);

        let mut t = bellard_term_dd(base_e - 1, 4 * k + 1, -alt);
        t = t.add(bellard_term_dd(base_e - 6, 4 * k + 3, -alt));
        t = t.add(bellard_term_dd(base_e + 2, 10 * k + 1, alt));
        t = t.add(bellard_term_dd(base_e, 10 * k + 3, -alt));
        t = t.add(bellard_term_dd(base_e - 4, 10 * k + 5, -alt));
        t = t.add(bellard_term_dd(base_e - 4, 10 * k + 7, -alt));
        t = t.add(bellard_term_dd(base_e - 6, 10 * k + 9, alt));

        sum = sum.add(t).frac_mod1();
    }
    sum
}

fn bbp_range_dd(hex_pos: u64, k_start: u64, k_end: u64) -> DoubleDouble {
    let mut sum = DoubleDouble::new(0.0, 0.0);
    for k in k_start..k_end {
        let t = if k <= hex_pos {
            let e = hex_pos - k;
            let d1 = 8 * k + 1;
            let d4 = 8 * k + 4;
            let d5 = 8 * k + 5;
            let d6 = 8 * k + 6;
            let t1 = DoubleDouble::div_u64(pow16_mod_u64(e, d1), d1).mul_f64(4.0);
            let t4 = DoubleDouble::div_u64(pow16_mod_u64(e, d4), d4).mul_f64(-2.0);
            let t5 = DoubleDouble::div_u64(pow16_mod_u64(e, d5), d5).mul_f64(-1.0);
            let t6 = DoubleDouble::div_u64(pow16_mod_u64(e, d6), d6).mul_f64(-1.0);
            t1.add(t4).add(t5.add(t6))
        } else {
            let diff = k - hex_pos;
            if diff <= 29 {
                let p = 16.0_f64.powi(-(diff as i32));
                let t1 = DoubleDouble::div_f64_u64(p, 8 * k + 1).mul_f64(4.0);
                let t4 = DoubleDouble::div_f64_u64(p, 8 * k + 4).mul_f64(-2.0);
                let t5 = DoubleDouble::div_f64_u64(p, 8 * k + 5).mul_f64(-1.0);
                let t6 = DoubleDouble::div_f64_u64(p, 8 * k + 6).mul_f64(-1.0);
                t1.add(t4).add(t5.add(t6))
            } else {
                DoubleDouble::new(0.0, 0.0)
            }
        };
        sum = sum.add(t).frac_mod1();
    }
    sum
}

pub fn bellard_chunk_dd_parallel(hex_pos: u64, k_start: u64, k_end: u64, num_threads: usize) -> DoubleDouble {
    if k_start >= k_end {
        return DoubleDouble::new(0.0, 0.0);
    }
    let threads = if num_threads == 0 {
        thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        num_threads
    };
    let len = k_end - k_start;
    if threads <= 1 || len < 1024 {
        return bellard_range_dd(hex_pos, k_start, k_end);
    }
    let chunk = (len + threads as u64 - 1) / threads as u64;
    let total = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let ks = k_start + (t as u64) * chunk;
            if ks >= k_end {
                break;
            }
            let ke = (ks + chunk).min(k_end);
            handles.push(s.spawn(move || bellard_range_dd(hex_pos, ks, ke)));
        }
        let mut acc = DoubleDouble::new(0.0, 0.0);
        for h in handles {
            acc = acc.add(h.join().unwrap_or(DoubleDouble::new(0.0, 0.0))).frac_mod1();
        }
        acc
    });
    total.frac_mod1()
}

pub fn bbp_chunk_dd_parallel(hex_pos: u64, k_start: u64, k_end: u64, num_threads: usize) -> DoubleDouble {
    if k_start >= k_end {
        return DoubleDouble::new(0.0, 0.0);
    }
    let threads = if num_threads == 0 {
        thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        num_threads
    };
    let len = k_end - k_start;
    if threads <= 1 || len < 1024 {
        return bbp_range_dd(hex_pos, k_start, k_end);
    }
    let chunk = (len + threads as u64 - 1) / threads as u64;
    let total = thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let ks = k_start + (t as u64) * chunk;
            if ks >= k_end {
                break;
            }
            let ke = (ks + chunk).min(k_end);
            handles.push(s.spawn(move || bbp_range_dd(hex_pos, ks, ke)));
        }
        let mut acc = DoubleDouble::new(0.0, 0.0);
        for h in handles {
            acc = acc.add(h.join().unwrap_or(DoubleDouble::new(0.0, 0.0))).frac_mod1();
        }
        acc
    });
    total.frac_mod1()
}

pub fn bellard_full_dd(hex_pos: u64, num_threads: usize) -> DoubleDouble {
    let k_end = (4 * hex_pos + 2) / 10 + 16;
    bellard_chunk_dd_parallel(hex_pos, 0, k_end, num_threads)
}

pub fn bbp_full_dd(hex_pos: u64, num_threads: usize) -> DoubleDouble {
    let k_end = hex_pos + 32;
    bbp_chunk_dd_parallel(hex_pos, 0, k_end, num_threads)
}

pub fn bellard_full(hex_pos: u64, num_threads: usize) -> f64 {
    bellard_full_dd(hex_pos, num_threads).hi
}

pub fn bbp_full(hex_pos: u64, num_threads: usize) -> f64 {
    bbp_full_dd(hex_pos, num_threads).hi
}

pub fn dd_to_hex(mut frac: DoubleDouble, num_digits: usize) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let n = num_digits.min(24);
    let mut out = String::with_capacity(n);
    for _ in 0..n {
        frac = frac.mul_f64(16.0);
        let d = (frac.hi.floor() as isize).clamp(0, 15) as usize;
        out.push(HEX[d] as char);
        frac = frac.add_f64(-(d as f64));
    }
    out
}

pub fn frac_to_hex(frac: f64, num_digits: usize) -> String {
    dd_to_hex(DoubleDouble::new(frac, 0.0), num_digits.min(12))
}

#[no_mangle]
pub unsafe extern "C" fn werrpi_bellard_chunk_dd(
    hex_pos: u64,
    k_start: u64,
    k_end: u64,
    num_threads: i32,
    out_hi: *mut f64,
    out_lo: *mut f64,
) {
    let r = bellard_chunk_dd_parallel(hex_pos, k_start, k_end, num_threads.max(0) as usize);
    if !out_hi.is_null() {
        *out_hi = r.hi;
    }
    if !out_lo.is_null() {
        *out_lo = r.lo;
    }
}

#[no_mangle]
pub unsafe extern "C" fn werrpi_bbp_chunk_dd(
    hex_pos: u64,
    k_start: u64,
    k_end: u64,
    num_threads: i32,
    out_hi: *mut f64,
    out_lo: *mut f64,
) {
    let r = bbp_chunk_dd_parallel(hex_pos, k_start, k_end, num_threads.max(0) as usize);
    if !out_hi.is_null() {
        *out_hi = r.hi;
    }
    if !out_lo.is_null() {
        *out_lo = r.lo;
    }
}

#[no_mangle]
pub extern "C" fn werrpi_bellard_chunk(hex_pos: u64, k_start: u64, k_end: u64, num_threads: i32) -> f64 {
    bellard_chunk_dd_parallel(hex_pos, k_start, k_end, num_threads.max(0) as usize).hi
}

#[no_mangle]
pub extern "C" fn werrpi_bbp_chunk(hex_pos: u64, k_start: u64, k_end: u64, num_threads: i32) -> f64 {
    bbp_chunk_dd_parallel(hex_pos, k_start, k_end, num_threads.max(0) as usize).hi
}

#[no_mangle]
pub extern "C" fn werrpi_bellard_full(hex_pos: u64, num_threads: i32) -> f64 {
    bellard_full(hex_pos, num_threads.max(0) as usize)
}

#[no_mangle]
pub extern "C" fn werrpi_bbp_full(hex_pos: u64, num_threads: i32) -> f64 {
    bbp_full(hex_pos, num_threads.max(0) as usize)
}

#[no_mangle]
pub unsafe extern "C" fn werrpi_pi_hex_digits(
    hex_pos: u64,
    num_digits: i32,
    algo: i32,
    num_threads: i32,
    out_buf: *mut c_char,
) -> i32 {
    if out_buf.is_null() || num_digits <= 0 {
        return -1;
    }
    let n = (num_digits as usize).min(24);
    let frac = if algo == 1 {
        bbp_full_dd(hex_pos, num_threads.max(0) as usize)
    } else {
        bellard_full_dd(hex_pos, num_threads.max(0) as usize)
    };
    let s = dd_to_hex(frac, n);
    for (i, b) in s.bytes().enumerate() {
        *out_buf.add(i) = b as c_char;
    }
    *out_buf.add(s.len()) = 0;
    s.len() as i32
}
