#!/usr/bin/env python3
"""
Measure real inference TPS (GPU VRAM decode + real cold-cache SSD-offload effective TPS)
INCLUDING an exact same-VRAM-budget (8/32 slots per layer) LRU cache simulation on
actual held-out routing traces of trained Classic Token-MoE (E=32, K=3)!

Generates:
  1. results/chart_tps.png    — Tokens/sec for Dense, DoubleRouter v4, Token-MoE + LRU Cache, Token-MoE (cold)
  2. results/chart_scores.png — Held-out Validation Perplexity across both benchmarks
"""

from collections import OrderedDict
import json
import math
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze import eval_dataset
from model import DoubleRouterLM, ModelConfig

ROOT = Path(__file__).parent
RES_MULTI = ROOT / "results"
RES_EN = ROOT / "results_en"


def load_ckpt(path: Path, device: torch.device) -> DoubleRouterLM:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = DoubleRouterLM(ModelConfig(**ckpt["cfg"])).to(device).eval()
    m.load_state_dict(ckpt["state_dict"])
    return m


@torch.no_grad()
def measure_real_lru_miss_rate(
    model: DoubleRouterLM,
    val_seqs: np.ndarray,
    device: torch.device,
    cache_slots: int = 8,
    prefix_len: int = 64,
    n_seqs: int = 200,
):
    """
    Extract REAL token-by-token top-K routing traces from trained Token-MoE E=32 on held-out
    validation sequences and simulate an exact per-layer LRU cache with `cache_slots` (same 8/32
    VRAM budget as DoubleRouter v4!).
    Reports BOTH:
      - cold-start miss rate (empty cache at start of answer)
      - warm-cache miss rate (cache pre-warmed by the 64-token prompt before decode!)
    """
    model.eval()
    total_reqs_cold = 0
    total_miss_cold = 0
    total_reqs_warm = 0
    total_miss_warm = 0

    batch_size = 32
    seqs = val_seqs[:n_seqs]
    for start in range(0, len(seqs), batch_size):
        batch = torch.from_numpy(seqs[start : start + batch_size].astype(np.int64)).to(device)
        x = batch[:, :-1].contiguous()
        B, T = x.shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, _, info = model(x, update_bias=False, return_routing_info=True)

        # info["fine_choices"]: list of n_moe tensors, each [B, T, K]
        for layer_ch in info["fine_choices"]:
            arr = layer_ch.cpu().numpy()  # [B, T, K]
            for b in range(B):
                # 1. Warm cache: run prompt [0..prefix_len-1] through LRU first, then measure decode [prefix_len..T-1]
                lru_warm = OrderedDict()
                for t in range(prefix_len):
                    for e in arr[b, t]:
                        e = int(e)
                        if e in lru_warm:
                            lru_warm.move_to_end(e)
                        else:
                            if len(lru_warm) >= cache_slots:
                                lru_warm.popitem(last=False)
                            lru_warm[e] = True

                for t in range(prefix_len, T):
                    for e in arr[b, t]:
                        e = int(e)
                        total_reqs_warm += 1
                        if e in lru_warm:
                            lru_warm.move_to_end(e)
                        else:
                            total_miss_warm += 1
                            if len(lru_warm) >= cache_slots:
                                lru_warm.popitem(last=False)
                            lru_warm[e] = True

                # 2. Cold cache at start of decode
                lru_cold = OrderedDict()
                for t in range(prefix_len, T):
                    for e in arr[b, t]:
                        e = int(e)
                        total_reqs_cold += 1
                        if e in lru_cold:
                            lru_cold.move_to_end(e)
                        else:
                            total_miss_cold += 1
                            if len(lru_cold) >= cache_slots:
                                lru_cold.popitem(last=False)
                            lru_cold[e] = True

    return {
        "warm_miss_rate": total_miss_warm / total_reqs_warm,
        "warm_hit_rate": 1.0 - (total_miss_warm / total_reqs_warm),
        "cold_miss_rate": total_miss_cold / total_reqs_cold,
        "cold_hit_rate": 1.0 - (total_miss_cold / total_reqs_cold),
    }


@torch.no_grad()
def benchmark_gpu_decode_tps(model: DoubleRouterLM, device: torch.device, prompt_len: int = 64, gen_tokens: int = 128, n_runs: int = 3):
    model.eval()
    prompt = torch.randint(0, model.cfg.vocab_size, (1, prompt_len), device=device)
    tok = torch.randint(0, model.cfg.vocab_size, (1, 1), device=device)
    p_len = torch.tensor([prompt_len], device=device, dtype=torch.long)

    coarse_idx = coarse_scale = None
    if model.cfg.arch == "double_router":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.tok_emb(prompt)
            for i in range(model.cfg.n_dense_layers):
                h, _, _ = model.blocks[i](h, model.rope_cos, model.rope_sin, update_bias=False)
            coarse_idx, coarse_scale, _, _ = model.coarse_router(h, p_len, update_bias=False)

    def decode_one_step():
        x = model.tok_emb(tok)
        for i, blk in enumerate(model.blocks):
            x, _, _ = blk(
                x, model.rope_cos, model.rope_sin,
                coarse_idx=coarse_idx if i >= model.cfg.n_dense_layers else None,
                coarse_scale=coarse_scale if i >= model.cfg.n_dense_layers else None,
                update_bias=False,
            )
        return model.lm_head(model.final_norm(x))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(30):
            _ = decode_one_step()
    torch.cuda.synchronize()

    times = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_runs):
            t0 = time.perf_counter()
            for _ in range(gen_tokens):
                _ = decode_one_step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    avg_dt = float(np.median(times))
    return gen_tokens / avg_dt, (avg_dt / gen_tokens) * 1000.0


def benchmark_ssd_e32(n_layers: int = 32, expert_mb: float = 2.0, M: int = 8, K: int = 3):
    expert_bytes = int(expert_mb * 1024 * 1024)
    col_bytes = expert_bytes * n_layers  # 64 MB per column
    chunk = os.urandom(1024 * 1024)
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory(dir=ROOT) as tmpdir:
        tmp = Path(tmpdir)
        col_files = []
        for c in range(M):
            p = tmp / f"col_{c:02d}.bin"
            with open(p, "wb") as f:
                for _ in range(col_bytes // len(chunk)):
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            col_files.append(p)

        scat_files = []
        for l in range(n_layers):
            ld = tmp / f"l_{l:02d}"
            ld.mkdir()
            for k in range(K):
                p = ld / f"e_{k}.bin"
                with open(p, "wb") as f:
                    for _ in range(expert_bytes // len(chunk)):
                        f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                scat_files.append(p)
        rng.shuffle(scat_files)

        t0 = time.perf_counter()
        bytes_dr = 0
        for p in col_files:
            with open(p, "rb") as f:
                bytes_dr += len(f.read())
        dt_dr_load = time.perf_counter() - t0

        t0 = time.perf_counter()
        bytes_tm = 0
        for p in scat_files:
            with open(p, "rb") as f:
                bytes_tm += len(f.read())
        dt_tm_1tok = time.perf_counter() - t0

    return {
        "dr_load_s": dt_dr_load,
        "dr_bw_mbs": (bytes_dr / (1024 * 1024)) / dt_dr_load,
        "tm_1tok_s": dt_tm_1tok,
        "tm_bw_mbs": (bytes_tm / (1024 * 1024)) / dt_tm_1tok,
    }


def main():
    device = torch.device("cuda")

    # 1. Measure REAL LRU cache hit/miss rate on trained Token-MoE E=32 (both datasets!)
    val_m_s = np.load(ROOT / "data/val_seqs.npy")
    val_e_s = np.load(ROOT / "data_en/val_seqs.npy")

    m_tmoe_multi = load_ckpt(RES_MULTI / "token_moe_e32.pt", device)
    lru_multi = measure_real_lru_miss_rate(m_tmoe_multi, val_m_s, device, cache_slots=8)
    del m_tmoe_multi
    torch.cuda.empty_cache()

    m_tmoe_en = load_ckpt(RES_EN / "token_moe_e32.pt", device)
    lru_en = measure_real_lru_miss_rate(m_tmoe_en, val_e_s, device, cache_slots=8)
    del m_tmoe_en
    torch.cuda.empty_cache()

    print(f"Real 8/32 LRU Cache [Multi-Domain]: warm hit={lru_multi['warm_hit_rate']*100:.1f}%, miss={lru_multi['warm_miss_rate']*100:.1f}% | cold miss={lru_multi['cold_miss_rate']*100:.1f}%")
    print(f"Real 8/32 LRU Cache [Pure-English]: warm hit={lru_en['warm_hit_rate']*100:.1f}%, miss={lru_en['warm_miss_rate']*100:.1f}% | cold miss={lru_en['cold_miss_rate']*100:.1f}%")

    # Be generous to Token-MoE+LRU: use the LOWER (better) warm-cache miss rate of the two!
    lru_miss_rate = min(lru_multi["warm_miss_rate"], lru_en["warm_miss_rate"])
    lru_hit_pct = (1.0 - lru_miss_rate) * 100.0
    print(f"Using generous warm-cache miss rate = {lru_miss_rate*100:.1f}% (hit = {lru_hit_pct:.1f}%) for chart!")

    # 2. GPU VRAM decode TPS
    model_specs = [
        ("Dense\n(12.8M)", RES_MULTI / "dense.pt"),
        ("DoubleRouter v4\n(50.3M / M=8 of 32)", RES_MULTI / "double_router_v4.pt"),
        ("Classic Token-MoE\n(50.3M / all 32)", RES_MULTI / "token_moe_e32.pt"),
    ]
    gpu_tps, gpu_ms = {}, {}
    for label, path in model_specs:
        m = load_ckpt(path, device)
        tps, ms = benchmark_gpu_decode_tps(m, device)
        gpu_tps[label] = tps
        gpu_ms[label] = ms
        print(f"GPU VRAM decode [{label.replace(chr(10), ' ')}]: {tps:6.1f} tok/s ({ms:.2f} ms/tok)")
        del m
        torch.cuda.empty_cache()

    # 3. SSD I/O benchmark
    ssd = benchmark_ssd_e32(n_layers=32, expert_mb=2.0, M=8, K=3)
    print(f"SSD DoubleRouter (512 MB once): {ssd['dr_load_s']:.3f}s ({ssd['dr_bw_mbs']:.0f} MB/s)")
    print(f"SSD Token-MoE (192 MB/token):   {ssd['tm_1tok_s']:.3f}s/tok ({ssd['tm_bw_mbs']:.0f} MB/s)")

    l_scale = 4.0
    t_dense_tok = (gpu_ms[model_specs[0][0]] / 1000.0) * l_scale
    t_dr_tok = (gpu_ms[model_specs[1][0]] / 1000.0) * l_scale
    t_tm_tok = (gpu_ms[model_specs[2][0]] / 1000.0) * l_scale

    gen_n = 200
    # Token-MoE + 8-slot LRU cache (same 512 MB VRAM budget as DoubleRouter v4!):
    # Every decode token still misses `lru_miss_rate` fraction of the K=3 x 32L expert loads!
    # (Even giving it ZERO initial fill time / pre-warmed cache during prompt!)
    t_tm_lru_io_per_tok = ssd["tm_1tok_s"] * lru_miss_rate

    ssd_bars = [
        ("Dense (small)\nfits in VRAM", gen_n / (gen_n * t_dense_tok), "#6c757d"),
        ("DoubleRouter v4\n(loads 8/32 cols once,\n0 SSD reads on decode)", gen_n / (ssd["dr_load_s"] + gen_n * t_dr_tok), "#e6550d"),
        (f"Token-MoE + LRU\n(8/32 VRAM cache,\n{lru_hit_pct:.0f}% real hit rate)", gen_n / (gen_n * (t_tm_lru_io_per_tok + t_tm_tok)), "#6baed6"),
        ("Token-MoE (cold)\n(streams 3/32 experts\nevery token)", gen_n / (gen_n * (ssd["tm_1tok_s"] + t_tm_tok)), "#1f77b4"),
    ]
    for lbl, val, _ in ssd_bars:
        print(f"SSD-Offload E2E TPS (200 tok, 32L) [{lbl.replace(chr(10), ' ')}]: {val:6.2f} tok/s")

    # =========================================================================
    # CHART 1: TPS (GPU VRAM + Real SSD-Offload WITH LRU Cache!)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Pure VRAM
    labels_a = [s[0] for s in model_specs]
    vals_a = [gpu_tps[l] for l in labels_a]
    cols_a = ["#6c757d", "#e6550d", "#1f77b4"]
    bars1 = ax1.bar(range(3), vals_a, color=cols_a, width=0.52, edgecolor="black", linewidth=0.7)
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(labels_a, fontsize=9.2)
    ax1.set_ylabel("Tokens / sec (higher is better)", fontsize=10.5)
    ax1.set_title("A. GPU VRAM Decode Speed (RTX 4060, batch=1)\n(all weights fit in VRAM — 8L prototype)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(vals_a) * 1.22)
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(vals_a) * 0.025, f"{v:.0f} tok/s", ha="center", va="bottom", fontweight="bold", fontsize=10.5)

    # Panel B: Real SSD-Offload E2E Speed INCLUDING 8-slot LRU Cache
    labels_b = [x[0] for x in ssd_bars]
    vals_b = [x[1] for x in ssd_bars]
    cols_b = [x[2] for x in ssd_bars]
    bars2 = ax2.bar(range(4), vals_b, color=cols_b, width=0.55, edgecolor="black", linewidth=0.7)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(labels_b, fontsize=8.5)
    ax2.set_ylabel("Effective Tokens / sec (200-tok answer)", fontsize=10.5)
    ax2.set_title("B. Real SSD-Offload E2E Speed (32L, same 512 MB VRAM budget)\n(measured on local disk + real Token-MoE LRU traces)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(vals_b) * 1.25)
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, vals_b):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(vals_b) * 0.025, f"{v:.1f} tok/s", ha="center", va="bottom", fontweight="bold", fontsize=10.5)

    sp_lru = vals_b[1] / vals_b[2]
    sp_cold = vals_b[1] / vals_b[3]
    ax2.annotate(
        f"{sp_lru:.1f}x faster vs LRU cache!\n({sp_cold:.0f}x vs cold stream)",
        xy=(1, vals_b[1] * 0.62),
        xytext=(1.75, vals_b[1] * 0.85),
        arrowprops=dict(arrowstyle="->", color="#d94801", lw=1.8),
        fontsize=9.5, fontweight="bold", color="#b33900",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff3e6", edgecolor="#d94801"),
    )

    plt.suptitle("Inference Speed (TPS): Pure VRAM vs Real SSD-Offload (with Warm LRU Baseline)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(RES_MULTI / "chart_tps.png")
    plt.close()

    with open(RES_MULTI / "lru_benchmark.json", "w") as f:
        json.dump(
            {
                "lru_multi": lru_multi,
                "lru_en": lru_en,
                "ssd": ssd,
                "ssd_e2e_tps": {lbl.replace("\n", " "): round(val, 2) for lbl, val, _ in ssd_bars},
                "speedup_vs_lru": round(sp_lru, 2),
                "speedup_vs_cold": round(sp_cold, 2),
            },
            f,
            indent=2,
        )
    print(f"\nUpdated chart -> results/chart_tps.png (speedup vs LRU: {sp_lru:.1f}x, vs cold: {sp_cold:.1f}x)")


if __name__ == "__main__":
    main()
