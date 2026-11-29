use std::env;
use std::time::Instant;
use werrpi_rs::{bbp_full_dd, bellard_full_dd, dd_to_hex};

fn main() {
    let args: Vec<String> = env::args().collect();
    let hex_pos: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let digits: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);

    let t0 = Instant::now();
    let frac_b = bellard_full_dd(hex_pos, threads);
    let dt_b = t0.elapsed().as_secs_f64();
    let hex_b = dd_to_hex(frac_b, digits);

    let t1 = Instant::now();
    let frac_p = bbp_full_dd(hex_pos, threads);
    let dt_p = t1.elapsed().as_secs_f64();
    let hex_p = dd_to_hex(frac_p, digits);

    let cmp = digits.min(18);
    println!("WERR-Pi Rust 106-bit Double-Double Engine (O(1) RAM)");
    println!("  hex_pos : {} (bit {})", hex_pos, hex_pos * 4);
    println!("  Bellard : {} ({:.4}s)", hex_b, dt_b);
    println!("  BBP     : {} ({:.4}s)", hex_p, dt_p);
    println!("  Match({}): {}", cmp, hex_b[..cmp] == hex_p[..cmp]);
}
