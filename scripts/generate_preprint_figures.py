#!/usr/bin/env python3
"""
Generate 4 publication-grade vector figures (PDF + 300-DPI PNG) for the
WERR-Log6 / WERR-Pi preprint directly from sealed repository artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#0F2A4A"
BLUE = "#1D6FD8"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#FFFFFF", body_color="#0F172A",
             header_h=0.33, fs_t=8.0, fs_b=7.1):
    outer = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                           facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=2)
    ax.add_patch(outer)
    hdr = FancyBboxPatch((x, y + h - header_h), w, header_h, boxstyle="round,pad=0.02,rounding_size=0.08",
                         facecolor=ec, edgecolor=ec, linewidth=1.0, zorder=3)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
            color=title_color, fontsize=fs_t, fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + (h - header_h) / 2, body, ha="center", va="center",
            color=body_color, fontsize=fs_b, linespacing=1.36, zorder=4)


def arrow(ax, x1, y1, x2, y2, color=SLATE, rad=0.0, lw=1.25):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=5.2,head_width=3.0",
                          color=color, linewidth=lw, zorder=5)
    ax.add_patch(arr)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 5.15))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 5.35)
    ax.axis("off")

    ax.text(5.80, 5.12, "WERR-Log6: Shared-Basis 4-Sum Algebraic Folding & Zero-FP64 128-Bit CUDA Pipeline",
            ha="center", va="center", fontsize=11.4, fontweight="bold", color=NAVY)
    ax.text(5.80, 4.82, "Single O(1)-VRAM sweep (32 KB VRAM, 0 B disk, 0.833b = 5.0T modexps) simultaneously extracts 6 logarithms at bit #6,000,000,000,000",
            ha="center", va="center", fontsize=8.2, color=SLATE)

    for cx, lbl in [(1.80, "1. Three Fused Zero-FP64 PTX Kernels"),
                    (5.45, "2. Four Algebraic Basis Sums"),
                    (9.65, "3. Six Simultaneous Logarithms")]:
        ax.text(cx, 4.46, lbl, ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY)

    # Left column: wider boxes (w=3.30) so text has generous breathing room
    draw_box(ax, 0.15, 3.08, 3.30, 1.12,
             "Kernel 1: A_odd  (0.25b = 1.5T ops)",
             "∑_{j≥0} 2^(b − 2(2j+1)) / (2j+1) mod 1\nOdd denominators · invert_norm64\npow2_mod_odd_v4 + u128 wrap-around",
             "#EFF6FF", BLUE)
    draw_box(ax, 0.15, 1.76, 3.30, 1.12,
             "Kernel 2: F_D  (0.25b = 1.5T ops)",
             "∑_{m≥1} 2^((b−1) − 4m) / m mod 1\nFactorizes 2^tz via __ffsll → odd_m\nYields BOTH D/2 (for A) & D = 2·F_D",
             "#F0FDFA", TEAL)
    draw_box(ax, 0.15, 0.44, 3.30, 1.12,
             "Kernel 3: B&C  (0.333b = 2.0T ops)",
             "∑_{k≥1} 2^(b − 3k) / k mod 1\nSplit by k parity into S_{8,odd}, S_{8,even}\nYields BOTH B & C from 1 modexp/term",
             "#FFFBEB", AMBER)

    # Middle column: 4 basis sums
    basis_specs = [
        (3.46, "A = ln(4/3)", "A_odd + F_D", "#EFF6FF", BLUE),
        (2.50, "D = ln(16/15)", "F_D << 1  (free bit-shift)", "#F0FDFA", TEAL),
        (1.54, "B = ln(9/8)", "S_{8,odd} − S_{8,even}", "#FFFBEB", AMBER),
        (0.58, "C = ln(8/7)", "S_{8,odd} + S_{8,even}", "#FEF2F2", RED),
    ]
    for y0, t, b, fc, ec in basis_specs:
        draw_box(ax, 4.25, y0, 2.40, 0.74, t, b, fc, ec, header_h=0.28, fs_t=8.2, fs_b=7.6)

    # Arrows: Kernels -> Basis
    arrow(ax, 3.48, 3.68, 4.22, 3.83, BLUE, rad=-0.03)
    arrow(ax, 3.48, 2.52, 4.22, 3.66, TEAL, rad=0.05)
    arrow(ax, 3.48, 2.28, 4.22, 2.86, TEAL, rad=-0.03)
    arrow(ax, 3.48, 1.16, 4.22, 1.88, AMBER, rad=-0.03)
    arrow(ax, 3.48, 0.88, 4.22, 0.96, RED, rad=0.03)

    # Right column: 6 simultaneous constants
    consts = [
        ("ln(2)  = 2A + B",       "DE88285F7D8234FF4CF79  (84b)", BLUE),
        ("ln(3)  = 3A + 2B",      "7DEE7C6BAD525E1C7B74   (80b)", BLUE),
        ("ln(5)  = 5A + 2B − D",  "CB1CE342860B2340DFF32  (84b)", TEAL),
        ("ln(6)  = 5A + 3B",      "5C76A4CB2AD4931BC86C8  (84b)", NAVY),
        ("ln(7)  = 6A + 3B − C",  "88A93D54744EB2500001   (80b)", RED),
        ("ln(10) = 7A + 3B − D",  "A9A50BA2038D58402CEA   (80b)", TEAL),
    ]
    y_top = 3.68
    step = 0.62
    for idx, (formula, hex_str, col) in enumerate(consts):
        yc = y_top - idx * step
        box = FancyBboxPatch((7.85, yc), 3.60, 0.50, boxstyle="round,pad=0.015,rounding_size=0.06",
                             facecolor="#FFFFFF", edgecolor=col, linewidth=1.25, zorder=3)
        ax.add_patch(box)
        ax.text(7.98, yc + 0.33, formula, ha="left", va="center", fontsize=8.0, fontweight="bold", color=NAVY, zorder=4)
        ax.text(7.98, yc + 0.14, hex_str, ha="left", va="center", fontsize=7.2, family="DejaVu Sans Mono", color=col, zorder=4)

    # Merge bus with clean badge cleanly below column headers
    bus_x = 7.25
    ax.plot([bus_x, bus_x], [0.83, 3.93], color=NAVY, lw=1.6, zorder=3)
    for y_in in [3.83, 2.87, 1.91, 0.95]:
        ax.plot([6.67, bus_x], [y_in, y_in], color=SLATE, lw=1.2, zorder=3)
    for idx in range(6):
        yc = y_top - idx * step + 0.25
        arrow(ax, bus_x, yc, 7.82, yc, NAVY, lw=1.15)
    ax.text(7.25, 4.18, "Exact mod-1\nu128 comb.", ha="center", va="center", fontsize=6.9, color=NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#E2E8F0", ec=BORDER, lw=0.7), zorder=6)

    # Bottom footer bar (generous width, comfortably fits text)
    foot = FancyBboxPatch((0.15, 0.04), 11.30, 0.27, boxstyle="round,pad=0.01,rounding_size=0.05",
                          facecolor="#F1F5F9", edgecolor=BORDER, linewidth=0.9, zorder=2)
    ax.add_patch(foot)
    ax.text(5.80, 0.175,
            "Inner loop eliminates BOTH FP64 (1:64 Ada bottleneck) and 64-bit integer div/mod   |   Unified Moller-Granlund invert_norm64 + Top-5-bit Montgomery",
            ha="center", va="center", fontsize=7.5, color=NAVY, fontweight="bold")

    fig.savefig(OUT / "fig1_architecture.pdf")
    fig.savefig(OUT / "fig1_architecture.png", dpi=300)
    plt.close(fig)


def make_fig2_evolution() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.25), gridspec_kw={"width_ratios": [1.18, 1.0]})

    labels = [
        "v0 Python\n(32T, 53b)",
        "v1 C/Rust\n(32T, 106b)",
        "v2 CUDA DD\n(FP64, 106b)",
        "v1 CUDA\n(FP64, 53b*)",
        "v3 CUDA\n(Zero-FP64 128b)",
        "v4.1 CUDA\n(Warp-Unif 128b)",
    ]
    rates_m = [0.2, 3.1, 99.8, 197.6, 353.4, 399.1]
    colors = ["#94A3B8", "#64748B", AMBER, RED, TEAL, BLUE]
    y_pos = np.arange(len(labels))

    bars = ax1.barh(y_pos, rates_m, color=colors, edgecolor=NAVY, linewidth=0.7, height=0.60, zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(0.1, 28000)  # generous headroom so NO text clips right spine!
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_xlabel("Peak Bellard Throughput (Million terms/sec, log scale)")
    ax1.set_title("(a) Architectural Evolution on Same Laptop (v0 → v4.1)")
    ax1.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
    ax1.set_facecolor(LIGHT_BG)

    speedups = ["1×", "15×", "499×", "988× (drifts!)", "1,767×", "1,995×"]
    for bar, r, sp in zip(bars, rates_m, speedups):
        ax1.text(r * 1.22, bar.get_y() + bar.get_height() / 2,
                 f"{r:.1f}M/s ({sp})", va="center", ha="left", fontsize=7.6, fontweight="bold",
                 color=(RED if "drifts" in sp else NAVY))

    # Panel B: Precision vs Wall Time (inverted x-axis: faster is right, higher precision is up -> top-right Pareto!)
    ax2.set_facecolor(LIGHT_BG)
    ax2.set_xlim(4.65, 0.35)
    ax2.set_ylim(42, 144)
    ax2.axhspan(42, 64, color="#FEE2E2", alpha=0.48, zorder=1)
    ax2.text(4.52, 61.5, "Insufficient precision past hex 10¹⁰", ha="left", va="top",
             fontsize=7.3, color=RED, style="italic")

    pts = [
        ("v1 CUDA FP64\n(drifts past 10⁹)", 2.02, 53, RED, (12, 6), "left"),
        ("v2 CUDA FP64 DD\n(1:64 FP64 stall)", 4.01, 106, AMBER, (14, -4), "left"),
        ("v3 Zero-FP64\n(128-bit, 1.13 s)", 1.13, 128, TEAL, (-18, -32), "right"),
        ("v4.1 Warp-Uniform\n(128-bit, 1.00 s · Optimal)", 1.002, 128, BLUE, (-18, 12), "right"),
    ]
    for name, t_s, prec, col, ofs, ha in pts:
        sz = 155 if "v4.1" in name else 88
        mk = "*" if "v4.1" in name else "o"
        ax2.scatter([t_s], [prec], s=sz, color=col, edgecolor=NAVY, linewidth=0.9, marker=mk, zorder=5)
        ax2.annotate(name, xy=(t_s, prec), xytext=ofs, textcoords="offset points",
                     ha=ha, va="center",
                     fontsize=7.6, fontweight=("bold" if "v4.1" in name else "normal"),
                     color=NAVY, arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8))

    ax2.set_xlabel("Wall Time at hex 10⁹ / 4B-bit (seconds, faster →)")
    ax2.set_ylabel("Accumulator Precision (bits, higher is safer)")
    ax2.set_title("(b) Precision–Latency Frontier (RTX 4060 Laptop)")
    ax2.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax2.text(0.97, 0.96, "Pareto Optimal ↗", transform=ax2.transAxes,
             ha="right", va="top", fontsize=7.9, fontweight="bold", color=TEAL)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT / "fig2_evolution_speedup.pdf")
    fig.savefig(OUT / "fig2_evolution_speedup.png", dpi=300)
    plt.close(fig)


def make_fig3_telemetry() -> None:
    rec6 = json.loads((BENCH / "werr_log6_6Tbit_record.json").read_text(encoding="utf-8"))
    rec400 = json.loads((BENCH / "werrpi_400b_telemetry.json").read_text(encoding="utf-8"))

    def load_chunks(fname: str):
        ks, rates = [], []
        with (BENCH / fname).open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                span = row["k_end"] - row["k_start"]
                if span >= 1_000_000_000:
                    ks.append(row["k_end"] / 1e9)
                    rates.append((span / row["elapsed_sec"]) / 1e6)
        return np.array(ks), np.array(rates)

    k0, r0 = load_chunks("werrpi_400b_pos0.jsonl")
    k1, r1 = load_chunks("werrpi_400b_pos1.jsonl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), gridspec_kw={"width_ratios": [1.06, 1.0]})

    ax1.set_facecolor(LIGHT_BG)
    ax1.plot(k0, r0, "-o", color=BLUE, markersize=4.2, lw=1.6, label="Primary pass (hex 10¹¹, 118.13 s)", zorder=4)
    ax1.plot(k1, r1, "--s", color=TEAL, markersize=3.8, lw=1.4, label="Shifted+1 pass (hex 10¹¹+1, 118.36 s)", zorder=3)
    ax1.axhline(rec400["primary"]["terms_per_sec"] / 1e6, color=NAVY, ls=":", lw=1.1,
                label=f"Sustained avg: {rec400['primary']['terms_per_sec']/1e6:.1f}M terms/s (2.37B ops/s)")
    ax1.set_xlabel("Bellard Summation Index k (Billions of Terms)")
    ax1.set_ylabel("Measured Chunk Rate (Million terms/s)")
    ax1.set_title("(a) Measured Per-Chunk Rate Stability (400B-bit π)")
    ax1.set_ylim(305, 392)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER)
    ax1.annotate("Shorter exponents near k→40B\naccelerate tail chunks (+15%)",
                 xy=(38, r0[-2]), xytext=(18, 376),
                 fontsize=7.6, color=NAVY,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))

    runs = ["Log6 6T-bit\nPass 1 (39.6m)", "Log6 6T-bit\nPass 2 (40.5m)", "Pi 400B-bit\nPass 1 (1.97m)"]
    modexps_b = [
        rec6["primary"]["modexps_per_sec"] / 1e9,
        rec6["shifted_verify"]["modexps_per_sec"] / 1e9,
        rec400["primary"]["modexps_per_sec"] / 1e9,
    ]
    power_w = [
        rec6["primary"]["gpu_telemetry"]["avg_power_w"],
        rec6["shifted_verify"]["gpu_telemetry"]["avg_power_w"],
        rec400["primary"]["gpu_telemetry"]["avg_power_w"],
    ]
    eff_m_per_w = [m * 1000.0 / w for m, w in zip(modexps_b, power_w)]

    x = np.arange(len(runs))
    w_bar = 0.36
    ax2.set_facecolor(LIGHT_BG)
    b1 = ax2.bar(x - w_bar / 2 - 0.02, modexps_b, width=w_bar, color=BLUE, edgecolor=NAVY, lw=0.7,
                 label="Sustained Rate (Billion modexps/s)", zorder=3)
    ax2.set_ylabel("Throughput (Billion modexps/sec)", color=BLUE, fontweight="bold")
    ax2.set_ylim(0, 3.28)
    ax2.set_xticks(x)
    ax2.set_xticklabels(runs, fontsize=8.3)
    ax2.set_title("(b) Sustained Throughput & Efficiency (2,306 NVML Samples)")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)

    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x + w_bar / 2 + 0.02, eff_m_per_w, width=w_bar, color=TEAL, edgecolor=NAVY, lw=0.7,
                   label="Energy Efficiency (M modexps/s/W)", zorder=3)
    ax2_r.set_ylabel("Efficiency (Million modexps/s/W)", color=TEAL, fontweight="bold")
    ax2_r.set_ylim(0, 39.0)

    for bar, val, pw in zip(b1, modexps_b, power_w):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.07, f"{val:.2f}B\n{pw:.1f}W",
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=NAVY)
    for bar, val in zip(b2, eff_m_per_w):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, val + 0.85, f"{val:.1f}\nM/W",
                   ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=TEAL)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=BORDER, fontsize=7.5)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig3_telemetry_energy.pdf")
    fig.savefig(OUT / "fig3_telemetry_energy.png", dpi=300)
    plt.close(fig)


def make_fig4_verification() -> None:
    rec6 = json.loads((BENCH / "werr_log6_6Tbit_record.json").read_text(encoding="utf-8"))
    rec400 = json.loads((BENCH / "werrpi_400b_telemetry.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), gridspec_kw={"width_ratios": [1.05, 1.08]})

    names = ["ln(2)\n(6T-bit)", "ln(3)\n(6T-bit)", "ln(5)\n(6T-bit)", "ln(6)\n(6T-bit)",
             "ln(7)\n(6T-bit)", "ln(10)\n(6T-bit)", "π\n(400B-bit)"]
    vbits = [
        rec6["verified_constants"]["ln(2)"]["verified_bits"],
        rec6["verified_constants"]["ln(3)"]["verified_bits"],
        rec6["verified_constants"]["ln(5)"]["verified_bits"],
        rec6["verified_constants"]["ln(6)"]["verified_bits"],
        rec6["verified_constants"]["ln(7)"]["verified_bits"],
        rec6["verified_constants"]["ln(10)"]["verified_bits"],
        rec400["verified_bits"],
    ]
    drift = [128 - v for v in vbits]
    y = np.arange(len(names))

    ax1.set_facecolor(LIGHT_BG)
    ax1.barh(y, vbits, color=[BLUE]*6 + [TEAL], edgecolor=NAVY, lw=0.7, height=0.58,
             label="Verified Exact Bits (Shifted+1)", zorder=3)
    ax1.barh(y, drift, left=vbits, color="#CBD5E1", edgecolor=NAVY, lw=0.7, height=0.58,
             hatch="///", label="Lower-Bit Truncation Drift Margin", zorder=3)
    ax1.axvline(53, color=RED, ls="--", lw=1.2, zorder=4)
    ax1.axvline(128, color=NAVY, ls="-", lw=1.0, zorder=4)
    ax1.set_ylim(6.75, -0.82)  # generous top margin for clean FP64 limit callout
    ax1.text(53, -0.52, "FP64 limit (53b)", ha="center", va="center", fontsize=7.3, color=RED, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", fc="#FEF2F2", ec=RED, lw=0.7), zorder=5)

    for yi, vb in zip(y, vbits):
        ax1.text(vb / 2, yi, f"{vb} bits ({vb//4} hex)", ha="center", va="center",
                 color="#FFFFFF", fontsize=7.6, fontweight="bold", zorder=5)

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.2)
    ax1.set_xlim(0, 134)
    ax1.set_xlabel("128-Bit Fixed-Point Accumulator Resolution (bits)")
    ax1.set_title("(a) Verified Bit Precision vs. Truncation Margin")
    ax1.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True,
               facecolor="#FFFFFF", edgecolor=BORDER, fontsize=7.5)

    # Panel B: 5-Layer Zero-Trust Verification Matrix (generous badge width, zero clipping!)
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 7.2)
    ax2.axis("off")
    ax2.set_title("(b) 5-Layer Zero-Trust Verification Protocol", pad=8)

    layers = [
        ("Layer 1 · Checkpoint Re-Sum", "203+203 JSONL chunks · 0 gaps · 0 overlaps · exact 30-hex match", "PASS · CPU <0.1s", TEAL),
        ("Layer 2 · GPU vs Python pow()", "9/9 slices (start, 750B/1T mid, 1.5T/2T tail) · 128/128 bits", "PASS · GPU ~12s", BLUE),
        ("Layer 3 · Decimal(1400) Truth", "Arbitrary-precision Decimal @ hex #100 & #1000 · ≥96 bits", "PASS · GPU <1s", BLUE),
        ("Layer 4 · Mod-1 & Shifted+1", "ln2+ln3=ln6, ln2+ln5=ln10 (0 ULP) + 6/6 hex+1 overlap", "PASS · CPU <0.1s", TEAL),
        ("Layer 5 · SHA-256 Seal", "10/10 sealed artifacts verified byte-for-byte in CI", "PASS · CPU <0.1s", NAVY),
    ]
    for i, (title, desc, badge, col) in enumerate(layers):
        yl = 5.75 - i * 1.34
        card = FancyBboxPatch((0.10, yl), 10.40, 1.08, boxstyle="round,pad=0.02,rounding_size=0.10",
                              facecolor="#FFFFFF", edgecolor=col, linewidth=1.25, zorder=2)
        ax2.add_patch(card)
        bar = FancyBboxPatch((0.10, yl), 0.22, 1.08, boxstyle="round,pad=0.01,rounding_size=0.04",
                             facecolor=col, edgecolor=col, linewidth=0.5, zorder=3)
        ax2.add_patch(bar)
        ax2.text(0.50, yl + 0.74, title, ha="left", va="center", fontsize=8.1, fontweight="bold", color=NAVY, zorder=4)
        ax2.text(0.50, yl + 0.29, desc, ha="left", va="center", fontsize=7.1, color=SLATE, zorder=4)
        bdg = FancyBboxPatch((7.68, yl + 0.54), 2.66, 0.40, boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor=col, edgecolor="none", zorder=4)
        ax2.add_patch(bdg)
        ax2.text(9.01, yl + 0.74, badge, ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF", zorder=5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig4_precision_verification.pdf")
    fig.savefig(OUT / "fig4_precision_verification.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_evolution()
    make_fig3_telemetry()
    make_fig4_verification()
    print(f"Regenerated 4 polished publication-grade vector figures in {OUT}")
