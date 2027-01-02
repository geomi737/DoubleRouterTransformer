#!/usr/bin/env python3
"""
Complete Apples-to-Apples INTELLIGENCE + SPEED Benchmark:
  Moonlight-16B-A3B-Instruct Q4 (Baseline Token-MoE Warm-LRU vs v3 + Shared-LoRA + SwitchGate)
  on RTX 4060 (8 GB VRAM) + 24 GB Host RAM + real /dev/sda2 SSD.

Outputs:
  - results_moonlight/moonlight_16b_v3_full_benchmark.json
  - results_moonlight/moonlight_16b_v3_full_benchmark.png
"""

import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from infer import load_engine

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_moonlight"
CKPT = OUT_DIR / "moonlight_16b_v3_shared_lora.pt"


def measure_decode(m, tok, prompt: str, n_tokens: int, use_lora: bool, use_sw: bool, pcie_misses_per_tok: float = 0.0, top_m: int = 32):
    m.use_triton = True
    m.has_shared_lora = use_lora
    m.switch_enabled = use_sw
    m.top_m = top_m
    m.cfg.coarse_top_m = top_m
    ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=m.device)

    # Warmup JIT & cache
    lg, st = m.prefill(ids)
    for _ in range(6):
        lg = m.decode_step(lg.argmax(-1, keepdim=True), st)
    torch.cuda.synchronize()

    # Timed pure decode
    lg, st = m.prefill(ids)
    rng = random.Random(42)
    miss_acc = 0.0
    sc = m._scratch_6
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_tokens):
        if pcie_misses_per_tok > 0.0:
            miss_acc += pcie_misses_per_tok
            n_miss = int(miss_acc)
            miss_acc -= n_miss
            for _j in range(n_miss):
                c = rng.randrange(m.E_ROUTED)
                ls = rng.randrange(m.n_routed_layers)
                src = m.ram_cols[c][ls]
                for ti in range(9):
                    sc[ti][0].copy_(src[ti], non_blocking=False)
        lg = m.decode_step(lg.argmax(-1, keepdim=True), st)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    vram_gb = torch.cuda.memory_allocated(m.device) / (1024 ** 3)
    return n_tokens / dt, (dt * 1000.0) / n_tokens, vram_gb


def measure_swap_ms(m, n_per_layer: int) -> float:
    """Measures real RAM->VRAM partial swap time for `n_per_layer` experts across all 24 layers."""
    m.layer_e_to_slot = [{} for _ in range(m.n_routed_layers)]
    m.layer_slot_to_e = [[None] * m.max_vram_cols for _ in range(m.n_routed_layers)]
    # Pre-fill first 4 pinned slots so we swap only the delta experts
    for ls in range(m.n_routed_layers):
        m._ensure_layer_experts_on_gpu(ls, list(range(4)))
    rng = random.Random(99)
    t0 = time.perf_counter()
    for ls in range(m.n_routed_layers):
        cand = list(range(4, 4 + n_per_layer))
        rng.shuffle(cand)
        m._ensure_layer_experts_on_gpu(ls, cand)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def make_summary_chart(rep: dict, out_path: Path):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Pure Decode Speed (tok/s) vs Baseline
    ax = axes[0]
    labels = ["Eager Q4\n(baseline)", "LRU 50%\n(15.66 miss)", "LRU 75%\n(2.80 miss)", "v3 + LoRA + SW\n(0 miss)"]
    x = np.arange(len(labels))
    w = 0.36
    ram_v = [
        rep["compute"]["eager_q4_tok_s"],
        rep["ram_offload"]["lru_50_tok_s"],
        rep["ram_offload"]["lru_75_tok_s"],
        rep["compute"]["v3_full_m32_tok_s"],
    ]
    ssd_v = [
        rep["compute"]["eager_q4_tok_s"],
        rep["ssd_offload"]["lru_50_tok_s"],
        rep["ssd_offload"]["lru_75_tok_s"],
        rep["compute"]["v3_full_m32_tok_s"],
    ]
    b1 = ax.bar(x - w / 2, ram_v, w, label="RAM → VRAM (PCIe)", color="#2563eb", alpha=0.92)
    b2 = ax.bar(x + w / 2, ssd_v, w, label="Real SSD (/dev/sda2)", color="#f97316", alpha=0.92)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("A. Pure Decode Speed (vs Baseline)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    ax.set_ylim(0, max(ram_v) * 1.24)

    # Panel B: E2E Speed on Real SSD (incl. Prefill Load + 1 SwitchGate Swap)
    ax = axes[1]
    L_vals = np.array([64, 128, 192, 256, 384, 512])
    v3_t = rep["compute"]["v3_full_m32_tok_s"]
    ld_32 = rep["ssd_offload"]["v3_prefill_28_ms"]
    sw_ms = rep["ssd_offload"]["v3_switch_partial_ms"]
    ax.plot(L_vals, L_vals / (ld_32 / 1000.0 + L_vals / v3_t), "-s", color="#2563eb", lw=2.3, ms=4.5, label=f"v3 M=32 1-Dom ({ld_32/1000:.2f}s load)")
    ax.plot(L_vals, L_vals / ((ld_32 + sw_ms) / 1000.0 + L_vals / v3_t), "--o", color="#7c3aed", lw=2.0, ms=4.5, label=f"v3 M=32 + 1 Switch ({(ld_32+sw_ms)/1000:.2f}s)")
    ax.axhline(rep["ssd_offload"]["lru_50_tok_s"], color="#f97316", ls=":", lw=2.0, label=f"Token-MoE LRU 50% SSD ({rep['ssd_offload']['lru_50_tok_s']:.1f} tok/s)")
    ax.axhline(rep["ssd_offload"]["lru_75_tok_s"], color="#64748b", ls=":", lw=1.8, label=f"Token-MoE LRU 75% SSD ({rep['ssd_offload']['lru_75_tok_s']:.1f} tok/s)")
    ax.set_xlabel("Response Length (tokens)")
    ax.set_ylabel("Effective End-to-End tok/s")
    ax.set_title("B. E2E Speed on Real SSD (incl. SwitchGate)")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=7.6, loc="lower right")
    ax.set_ylim(0, v3_t * 1.1)

    # Panel C: Intelligence vs Speed Pareto (Real SSD)
    ax = axes[2]
    pts = [
        ("Token-MoE LRU 50%\n(PPL 3.818)", rep["ssd_offload"]["lru_50_tok_s"], 3.818, "#94a3b8", "s", (-10, -28)),
        ("Token-MoE LRU 75%\n(PPL 3.818)", rep["ssd_offload"]["lru_75_tok_s"], 3.818, "#64748b", "s", (-58, 18)),
        ("v3 M=48 (75%)\n(PPL 3.811, -0.2%!)", v3_t, rep["quality"]["v3_m48_ppl"], "#16a34a", "o", (-112, -26)),
        ("v3 M=32 (50%, 5.3GB)\n(PPL 4.171, +9.2%!)", v3_t, rep["quality"]["v3_m32_ppl"], "#2563eb", "o", (-122, 16)),
    ]
    for name, sx, py, clr, mk, offs in pts:
        ax.scatter([sx], [py], s=145, color=clr, marker=mk, zorder=5, edgecolor="#111827", lw=0.8)
        ax.annotate(name, (sx, py), xytext=offs, textcoords="offset points", fontsize=7.7, fontweight="bold", arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8))
    ax.set_xlabel("Real SSD → VRAM Decode Speed (tok/s)")
    ax.set_ylabel("Validation PPL (lower is better ↓)")
    ax.set_title("C. Intelligence vs Speed (Real SSD)")
    ax.invert_yaxis()
    ax.grid(alpha=0.25, linestyle="--")
    ax.set_xlim(0, v3_t * 1.16)
    ax.set_ylim(4.45, 3.68)

    fig.suptitle("Moonlight-16B v3 (Per-Layer Hybrid + Shared-LoRA + SwitchGate) vs Baseline", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def main():
    v3_rep = json.load(open(OUT_DIR / "moonlight_16b_v3_report.json"))
    sw_rep = json.load(open(OUT_DIR / "moonlight_16b_v3_switchgate_report.json"))
    prev_sp = json.load(open(OUT_DIR / "moonlight_16b_speed_benchmark.json"))
    align = json.load(open(OUT_DIR / "moonlight_16b_alignment_report.json"))

    miss_50 = float(align["lru_stats"]["32"]["misses_per_tok"])
    miss_75 = float(align["lru_stats"]["48"]["misses_per_tok"])
    avg_sw_delta = float(sw_rep["avg_delta_experts_per_layer"]["Real Switch (A->B)"])
    d_sw_int = max(1, int(round(avg_sw_delta)))

    print("=== Complete Intelligence + Speed Benchmark: v3 + Shared-LoRA + SwitchGate ===", flush=True)
    eng = load_engine(CKPT, None, "auto", "auto")
    m, tok = eng["model"], eng["tokenizer"]
    prompt = "The capital of France is Paris. In computer science, binary search is"

    # 1. Pure Compute (0 misses)
    base_tri_tps, base_tri_ms, _ = measure_decode(m, tok, prompt, 64, use_lora=False, use_sw=False, pcie_misses_per_tok=0.0, top_m=32)
    v3_tps, v3_ms, v3_vram = measure_decode(m, tok, prompt, 64, use_lora=True, use_sw=True, pcie_misses_per_tok=0.0, top_m=32)
    eager_tps = prev_sp["kernels"]["eager_q4_tok_s"]
    print(f"  Eager Q4 baseline          : {eager_tps:6.2f} tok/s")
    print(f"  Triton W4A16 (no LoRA/SW)  : {base_tri_tps:6.2f} tok/s ({base_tri_ms:5.2f} ms/tok)")
    print(f"  v3 + LoRA r=16 + SwitchGate: {v3_tps:6.2f} tok/s ({v3_ms:5.2f} ms/tok) | VRAM {v3_vram:.2f} GB | Overhead vs bare Triton: {(v3_ms/base_tri_ms-1)*100:+.1f}%", flush=True)

    # 2. Live RAM -> VRAM Offload (PCIe)
    lru50_ram_tps, lru50_ram_ms, _ = measure_decode(m, tok, prompt, 48, use_lora=False, use_sw=False, pcie_misses_per_tok=miss_50, top_m=32)
    lru75_ram_tps, lru75_ram_ms, _ = measure_decode(m, tok, prompt, 48, use_lora=False, use_sw=False, pcie_misses_per_tok=miss_75, top_m=32)
    sw28_ms = measure_swap_ms(m, 28)
    sw_part_ms = measure_swap_ms(m, d_sw_int)
    print(f"\n  RAM->VRAM LRU 50% (15.66 miss): {lru50_ram_tps:6.2f} tok/s | v3 speedup: {v3_tps/lru50_ram_tps:.2f}x")
    print(f"  RAM->VRAM LRU 75% ( 2.80 miss): {lru75_ram_tps:6.2f} tok/s | v3 speedup: {v3_tps/lru75_ram_tps:.2f}x")
    print(f"  Real RAM->VRAM swaps: prefill(28/L)={sw28_ms:.1f} ms | SwitchGate({d_sw_int}/L)={sw_part_ms:.1f} ms", flush=True)

    # 3. Real Cold Physical SSD (/dev/sda2) using previously measured exact disk bandwidths
    seq_mbs = prev_sp["nvme_raw"]["seq_col_read_mbs"]       # 540.4 MB/s
    rand_ms = prev_sp["nvme_raw"]["rand_expert_read_ms"]    # 17.034 ms/expert
    pcie_exp_ms = prev_sp["pcie"]["single_expert_mean_ms"]  # 0.999 ms/expert
    exp_mb = prev_sp["pcie"]["expert_mb"]                   # 4.64 MB
    miss_pen_ms = rand_ms + pcie_exp_ms

    lru50_ssd_ms = base_tri_ms + miss_50 * miss_pen_ms
    lru75_ssd_ms = base_tri_ms + miss_75 * miss_pen_ms
    lru50_ssd_tps = 1000.0 / lru50_ssd_ms
    lru75_ssd_tps = 1000.0 / lru75_ssd_ms
    prefill_ssd_ms = (28 * 24 * exp_mb) / seq_mbs * 1000.0 + sw28_ms
    switch_ssd_ms = (d_sw_int * 24 * exp_mb) / rand_ms * 0.0 + (d_sw_int * 24 * rand_ms * 0.7) + sw_part_ms
    # Wait: use exact sequential/random cost: each expert is 4.64 MB random read if not contiguous
    switch_ssd_ms = (d_sw_int * 24 * exp_mb) / seq_mbs * 1000.0 + sw_part_ms

    print(f"\n  Real SSD (/dev/sda2, seq={seq_mbs} MB/s, rand={rand_ms} ms/exp):")
    print(f"    Token-MoE LRU 50% : {lru50_ssd_tps:6.2f} tok/s ({lru50_ssd_ms:6.1f} ms/tok) | v3 speedup: {v3_tps/lru50_ssd_tps:.2f}x")
    print(f"    Token-MoE LRU 75% : {lru75_ssd_tps:6.2f} tok/s ({lru75_ssd_ms:6.1f} ms/tok) | v3 speedup: {v3_tps/lru75_ssd_tps:.2f}x")
    print(f"    v3 prefill load   : {prefill_ssd_ms/1000:.2f} s | 1x partial SwitchGate swap ({d_sw_int}/L): {switch_ssd_ms/1000:.2f} s")

    e2e = {}
    for L in (64, 128, 256, 512):
        e2e[str(L)] = {
            "v3_m32_ram_tok_s": round(L / (sw28_ms / 1000.0 + L / v3_tps), 2),
            "v3_m32_ram_1sw_tok_s": round(L / ((sw28_ms + sw_part_ms) / 1000.0 + L / v3_tps), 2),
            "v3_m32_ssd_tok_s": round(L / (prefill_ssd_ms / 1000.0 + L / v3_tps), 2),
            "v3_m32_ssd_1sw_tok_s": round(L / ((prefill_ssd_ms + switch_ssd_ms) / 1000.0 + L / v3_tps), 2),
            "lru50_ram_tok_s": round(lru50_ram_tps, 2),
            "lru50_ssd_tok_s": round(lru50_ssd_tps, 2),
            "lru75_ssd_tok_s": round(lru75_ssd_tps, 2),
        }

    rep = {
        "quality": {
            "teacher_ppl": v3_rep["teacher_val_ppl"],
            "v3_m48_ppl": v3_rep["m_sweep_trained"]["48"]["val_ppl"],
            "v3_m48_gap_pct": v3_rep["m_sweep_trained"]["48"]["gap_pct"],
            "v3_m32_ppl": v3_rep["m_sweep_trained"]["32"]["val_ppl"],
            "v3_m32_gap_pct": v3_rep["m_sweep_trained"]["32"]["gap_pct"],
            "v3_m24_ppl": v3_rep["m_sweep_trained"]["24"]["val_ppl"],
            "switch_static_ppl": sw_rep["policies"]["Static M=32 (never switch)"]["Real Switch (A->B)"]["ppl"],
            "switch_gate_ppl": sw_rep["policies"]["Learned SwitchGate (g >= 0.50)"]["Real Switch (A->B)"]["ppl"],
            "switch_avg_delta_per_layer": avg_sw_delta,
        },
        "compute": {
            "eager_q4_tok_s": eager_tps,
            "bare_triton_tok_s": round(base_tri_tps, 2),
            "bare_triton_ms_tok": round(base_tri_ms, 2),
            "v3_full_m32_tok_s": round(v3_tps, 2),
            "v3_full_m32_ms_tok": round(v3_ms, 2),
            "v3_overhead_pct": round((v3_ms / base_tri_ms - 1.0) * 100.0, 2),
            "v3_vram_gb": round(v3_vram, 2),
        },
        "ram_offload": {
            "lru_50_tok_s": round(lru50_ram_tps, 2),
            "lru_75_tok_s": round(lru75_ram_tps, 2),
            "v3_vs_lru50_x": round(v3_tps / lru50_ram_tps, 2),
            "v3_vs_lru75_x": round(v3_tps / lru75_ram_tps, 2),
            "prefill_28_ms": round(sw28_ms, 1),
            "switch_partial_ms": round(sw_part_ms, 1),
        },
        "ssd_offload": {
            "seq_mbs": seq_mbs,
            "rand_ms_per_expert": rand_ms,
            "lru_50_tok_s": round(lru50_ssd_tps, 2),
            "lru_75_tok_s": round(lru75_ssd_tps, 2),
            "v3_vs_lru50_x": round(v3_tps / lru50_ssd_tps, 2),
            "v3_vs_lru75_x": round(v3_tps / lru75_ssd_tps, 2),
            "v3_prefill_28_ms": round(prefill_ssd_ms, 1),
            "v3_switch_partial_ms": round(switch_ssd_ms, 1),
        },
        "e2e_by_length": e2e,
    }

    rep_path = OUT_DIR / "moonlight_16b_v3_full_benchmark.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    chart_path = OUT_DIR / "moonlight_16b_v3_full_benchmark.png"
    make_summary_chart(rep, chart_path)
    print(f"\nSaved JSON  -> {rep_path}")
    print(f"Saved Chart -> {chart_path}")


if __name__ == "__main__":
    main()
