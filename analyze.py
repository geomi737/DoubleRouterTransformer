#!/usr/bin/env python3
"""
Full analysis suite for DoubleRouter MoE prototype:
  1. Overall & per-domain val loss / perplexity comparison (Dense vs Token-MoE vs DoubleRouter)
  2. Domain-switch stress test (prompt from Domain A -> answer from Domain B)
  3. Unique experts touched per sequence (Token-MoE vs DoubleRouter)
  4. Domain x Column coarse-router activation heatmap (saved as PNG)
  5. Training loss curves comparison (saved as PNG)
  6. Surgical column pruning (REAP): keep top-50% (8/16) and top-25% (4/16) columns per domain
  7. Real SSD/disk I/O benchmark: contiguous column read (Variant 1) vs per-layer scattered reads
"""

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

from model import DoubleRouterLM, ModelConfig

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"


def load_model(arch: str, device: torch.device) -> DoubleRouterLM:
    ckpt = torch.load(OUT_DIR / f"{arch}.pt", map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["cfg"])
    model = DoubleRouterLM(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def eval_dataset(
    model: DoubleRouterLM,
    seqs: np.ndarray,
    doms: np.ndarray,
    device: torch.device,
    fixed_prefix: int = 64,
    allowed_columns: torch.Tensor | None = None,
    collect_stats: bool = False,
):
    model.eval()
    n = len(seqs)
    batch_size = 16
    per_dom_sum = {}
    per_dom_cnt = {}
    total_loss = 0.0
    total_n = 0

    E = model.cfg.num_experts
    n_doms = int(doms.max()) + 1 if doms.ndim == 1 else 4
    coarse_counts = np.zeros((n_doms, E), dtype=np.float64)
    coarse_prob_sum = np.zeros((n_doms, E), dtype=np.float64)
    dom_seq_counts = np.zeros(n_doms, dtype=np.float64)
    unique_experts_per_seq = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = torch.from_numpy(seqs[start:end].astype(np.int64)).to(device)
        x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
        B, T = x.shape
        p = torch.full((B,), fixed_prefix, device=device, dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, ce, _, info = model(
                x,
                targets=y,
                prefix_lens=p,
                allowed_columns=allowed_columns,
                update_bias=False,
                return_routing_info=collect_stats,
            )

        V = logits.size(-1)
        pos = torch.arange(T, device=device).unsqueeze(0)
        ans_mask = pos >= p.unsqueeze(1)
        tok_loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, V), y.reshape(-1), reduction="none"
        ).view(B, T)
        sample_loss = (tok_loss * ans_mask).sum(dim=1) / ans_mask.sum(dim=1).clamp(min=1)

        b_doms = doms[start:end]
        for idx_in_b, s_l in enumerate(sample_loss.cpu().tolist()):
            d = int(b_doms[idx_in_b]) if doms.ndim == 1 else int(b_doms[idx_in_b, 1])
            per_dom_sum[d] = per_dom_sum.get(d, 0.0) + s_l
            per_dom_cnt[d] = per_dom_cnt.get(d, 0) + 1
        total_loss += ce.item() * B
        total_n += B

        if collect_stats and info is not None:
            if info["coarse_idx"] is not None:
                c_idx = info["coarse_idx"].cpu().numpy()   # [B, M]
                c_prb = info["coarse_probs"].float().cpu().numpy() # [B, E]
                for idx_in_b in range(B):
                    d = int(b_doms[idx_in_b]) if doms.ndim == 1 else int(b_doms[idx_in_b, 0])
                    dom_seq_counts[d] += 1
                    coarse_prob_sum[d] += c_prb[idx_in_b]
                    for col in c_idx[idx_in_b]:
                        coarse_counts[d, col] += 1
            if info["fine_choices"]:
                # Count unique experts activated on ANSWER tokens [P..T-1] per layer, averaged across layers
                layer_uniques = []
                for layer_ch in info["fine_choices"]:
                    # layer_ch: [B, T, K]
                    ans_ch = layer_ch[:, fixed_prefix:, :].cpu().numpy()  # [B, T_ans, K]
                    for idx_in_b in range(B):
                        layer_uniques.append(len(np.unique(ans_ch[idx_in_b])))
                unique_experts_per_seq.extend(layer_uniques)

    overall = total_loss / total_n
    dom_avg = {d: per_dom_sum[d] / per_dom_cnt[d] for d in sorted(per_dom_sum)}
    stats = {
        "coarse_sel_freq": coarse_counts / np.maximum(dom_seq_counts[:, None], 1.0),
        "coarse_mean_prob": coarse_prob_sum / np.maximum(dom_seq_counts[:, None], 1.0),
        "avg_unique_experts_per_layer": float(np.mean(unique_experts_per_seq)) if unique_experts_per_seq else 0.0,
    }
    return overall, dom_avg, stats


def plot_loss_curves(histories: dict, out_path: Path):
    plt.figure(figsize=(8.5, 4.8), dpi=150)
    styles = {
        "dense": ("Dense (baseline)", "#6c757d", "--"),
        "token_moe": ("Classic Token-MoE (all 16)", "#1f77b4", "-"),
        "double_router": ("DoubleRouter (M=4/16 cols)", "#e6550d", "-"),
    }
    for arch, hist in histories.items():
        label, color, ls = styles.get(arch, (arch, None, "-"))
        toks_m = [h["tokens"] / 1e6 for h in hist]
        val_ce = [h["val_ce"] for h in hist]
        plt.plot(toks_m, val_ce, label=label, color=color, linestyle=ls, linewidth=2.2, marker="o", markersize=4)
    plt.xlabel("Training Tokens (Millions)")
    plt.ylabel("Validation Cross-Entropy Loss (Answer Tokens)")
    plt.title("Iso-FLOP Comparison on 4 Domains (RTX 4060 Prototype)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_heatmap(freq_matrix: np.ndarray, domains: list[str], out_path: Path):
    # Sort columns by their peak domain so clusters jump out visually!
    peak_dom = np.argmax(freq_matrix, axis=0)
    peak_val = np.max(freq_matrix, axis=0)
    col_order = np.lexsort((-peak_val, peak_dom))
    sorted_mat = freq_matrix[:, col_order]

    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    im = ax.imshow(sorted_mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(domains)))
    ax.set_yticklabels([d.upper() for d in domains], fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels([f"C{c}" for c in col_order], fontsize=9)
    ax.set_xlabel("Expert Column ID (sorted by dominant domain)")
    ax.set_title("Coarse Router Selection Frequency: P(column selected in Top-4 | domain)")

    for i in range(sorted_mat.shape[0]):
        for j in range(sorted_mat.shape[1]):
            v = sorted_mat[i, j]
            if v >= 0.05:
                txt_color = "white" if v > 0.55 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Selection Frequency")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def run_ssd_io_benchmark(scale_mb_per_layer_expert: float = 4.0, n_layers: int = 32, E: int = 16, M: int = 4):
    """
    Realistic disk I/O micro-benchmark simulating a 4-bit quantized ~30B-class MoE on local NVMe:
      - 32 MoE layers, E=16 experts/layer, each expert = 4 MB -> 128 MB per vertical column (2.0 GB total experts).
      - Layout A (DoubleRouter Variant 1): 1 contiguous file per vertical column (128 MB each).
        Loading M=4 columns = 4 large sequential reads (512 MB total) ONCE before decode, then 0 reads during decode!
      - Layout B (Classic Token-MoE per-layer scattered reads): reading 4 random experts per layer
        across 32 layers = 128 separate scattered file reads (512 MB total) EVERY token/prefill step!
    Uses posix_fadvise(POSIX_FADV_DONTNEED) to drop Linux page cache so we measure real disk I/O.
    """
    expert_bytes = int(scale_mb_per_layer_expert * 1024 * 1024)
    col_bytes = expert_bytes * n_layers  # 128 MB per column
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory(dir=ROOT) as tmpdir:
        tmp = Path(tmpdir)
        # Write M=4 contiguous column files (each 128 MB)
        col_files = []
        chunk = os.urandom(1024 * 1024)
        for c in range(M):
            p = tmp / f"col_{c}.bin"
            with open(p, "wb") as f:
                for _ in range(col_bytes // len(chunk)):
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            col_files.append(p)

        # Write scattered per-layer expert files (simulate reading M experts across n_layers from E=16 pool)
        # Create 128 distinct 4 MB files scattered across subdirectories to avoid contiguous OS prefetch
        scat_files = []
        for l in range(n_layers):
            ldir = tmp / f"layer_{l:02d}"
            ldir.mkdir()
            for k in range(M):
                p = ldir / f"exp_{k}.bin"
                with open(p, "wb") as f:
                    for _ in range(expert_bytes // len(chunk)):
                        f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                scat_files.append(p)

        rng.shuffle(scat_files)

        # 1. Measure DoubleRouter Variant 1: 4 contiguous column reads (cold cache)
        t0 = time.perf_counter()
        total_bytes_a = 0
        for p in col_files:
            with open(p, "rb") as f:
                data = f.read()
                total_bytes_a += len(data)
        dt_contig = time.perf_counter() - t0

        # 2. Measure Scattered per-layer reads (same 512 MB total, 128 files, cold cache)
        t0 = time.perf_counter()
        total_bytes_b = 0
        for p in scat_files:
            with open(p, "rb") as f:
                data = f.read()
                total_bytes_b += len(data)
        dt_scat = time.perf_counter() - t0

        # Also simulate 1 token of Classic Token-MoE (top-2 out of 16 across 32 layers = 64 files = 256 MB)
        for p in scat_files[:64]:
            with open(p, "rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        t0 = time.perf_counter()
        tok_bytes = 0
        for p in scat_files[:64]:
            with open(p, "rb") as f:
                tok_bytes += len(f.read())
        dt_one_tok_classic = time.perf_counter() - t0

    return {
        "total_mb_loaded": total_bytes_a / (1024 * 1024),
        "double_router_ttft_load_s": round(dt_contig, 3),
        "double_router_bw_mbs": round((total_bytes_a / (1024 * 1024)) / dt_contig, 1),
        "scattered_same_mb_s": round(dt_scat, 3),
        "scattered_bw_mbs": round((total_bytes_b / (1024 * 1024)) / dt_scat, 1),
        "classic_moe_1_token_io_s": round(dt_one_tok_classic, 3),
        "classic_moe_max_tok_per_s": round(1.0 / dt_one_tok_classic, 2),
        "double_router_200tok_total_io_s": round(dt_contig, 3),
        "classic_moe_200tok_total_io_s": round(dt_one_tok_classic * 200, 1),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(DATA_DIR / "meta.json") as f:
        meta = json.load(f)
    domains = meta["domains"]

    val_seqs = np.load(DATA_DIR / "val_seqs.npy")
    val_doms = np.load(DATA_DIR / "val_doms.npy")
    switch_seqs = np.load(DATA_DIR / "switch_seqs.npy")
    switch_meta = np.load(DATA_DIR / "switch_meta.npy")

    with open(OUT_DIR / "train_histories.json") as f:
        histories = json.load(f)

    plot_loss_curves(histories, OUT_DIR / "loss_curves.png")

    report = {"models": {}, "pruning": {}, "ssd_benchmark": {}}

    print("\n" + "=" * 72)
    print("1. IN-DOMAIN & DOMAIN-SWITCH VALIDATION COMPARISON (Answer Tokens)")
    print("=" * 72)

    dr_stats = None
    dr_model = None
    for arch in ["dense", "token_moe", "double_router"]:
        model = load_model(arch, device)
        val_ce, dom_ce, stats = eval_dataset(model, val_seqs, val_doms, device, fixed_prefix=64, collect_stats=(arch != "dense"))
        sw_ce, _, _ = eval_dataset(model, switch_seqs, switch_meta, device, fixed_prefix=64, collect_stats=False)
        tot_p, act_p = model.count_params()

        report["models"][arch] = {
            "total_params_m": round(tot_p / 1e6, 2),
            "active_params_m": round(act_p / 1e6, 2),
            "val_ce": round(val_ce, 4),
            "val_ppl": round(math.exp(val_ce), 2),
            "dom_ce": {domains[d]: round(v, 4) for d, v in dom_ce.items()},
            "dom_ppl": {domains[d]: round(math.exp(v), 2) for d, v in dom_ce.items()},
            "switch_ce": round(sw_ce, 4),
            "switch_ppl": round(math.exp(sw_ce), 2),
            "avg_unique_experts_per_layer": round(stats["avg_unique_experts_per_layer"], 2),
        }

        dom_str = " | ".join(f"{domains[d]}: {dom_ce[d]:.3f} (ppl {math.exp(dom_ce[d]):.1f})" for d in sorted(dom_ce))
        print(
            f"{arch:14s} | val_ce={val_ce:.4f} (ppl={math.exp(val_ce):5.2f}) | "
            f"switch_ce={sw_ce:.4f} (ppl={math.exp(sw_ce):5.2f}) | "
            f"uniq_exp/layer={stats['avg_unique_experts_per_layer']:4.2f}"
        )
        print(f"               | {dom_str}")

        if arch == "double_router":
            dr_stats = stats
            dr_model = model
        else:
            del model

    # Gap closure metric
    dense_ce = report["models"]["dense"]["val_ce"]
    tmoe_ce = report["models"]["token_moe"]["val_ce"]
    dr_ce = report["models"]["double_router"]["val_ce"]
    if dense_ce > tmoe_ce:
        gap_closed_pct = (dense_ce - dr_ce) / (dense_ce - tmoe_ce) * 100.0
    else:
        gap_closed_pct = 0.0
    report["gap_closed_pct"] = round(gap_closed_pct, 1)
    print(f"\n>>> DoubleRouter closed {gap_closed_pct:.1f}% of the Dense -> Classic Token-MoE gap (with M=4/16 = 25% experts loaded)!")

    # 2. Heatmap
    freq = dr_stats["coarse_sel_freq"]  # [4, 16]
    plot_heatmap(freq, domains, OUT_DIR / "coarse_heatmap.png")
    print("\n" + "=" * 72)
    print("2. COARSE ROUTER DOMAIN x COLUMN SELECTION FREQUENCY (Top-4 out of 16)")
    print("=" * 72)
    header = "Dom  | " + " ".join(f"C{i:02d} " for i in range(16))
    print(header)
    print("-" * len(header))
    for d_idx, dom in enumerate(domains):
        row = " ".join(f"{freq[d_idx, c]:.2f}" for c in range(16))
        print(f"{dom:4s} | {row}")

    # Specialization score: average purity / max-vs-mean ratio of columns
    col_sums = freq.sum(axis=0)
    col_max = freq.max(axis=0)
    purity = float(np.mean(col_max[col_sums > 0.05] / col_sums[col_sums > 0.05]))
    report["column_domain_purity"] = round(purity, 3)
    print(f"Average column domain purity: {purity:.3f} (0.25 = uniform/random, 1.00 = 100% single-domain specialist)")

    # 3. Surgical Pruning (REAP) per domain
    print("\n" + "=" * 72)
    print("3. SURGICAL DOMAIN PRUNING (REAP) ON DOUBLE ROUTER")
    print("=" * 72)
    E = dr_model.cfg.num_experts
    for d_idx, dom in enumerate(domains):
        dom_mask = val_doms == d_idx
        d_seqs = val_seqs[dom_mask]
        d_doms = val_doms[dom_mask]
        base_ce = report["models"]["double_router"]["dom_ce"][dom]
        base_ppl = math.exp(base_ce)

        # Rank columns by activation frequency on this domain
        col_rank = np.argsort(-freq[d_idx])
        pruning_res = {"base_ce": base_ce, "base_ppl": round(base_ppl, 2)}

        parts = [f"full(16/16)={base_ce:.4f} (ppl {base_ppl:.2f})"]
        for keep_n in [8, 4]:
            keep_cols = col_rank[:keep_n]
            mask_t = torch.zeros(E, dtype=torch.bool, device=device)
            mask_t[keep_cols.tolist()] = True
            p_ce, _, _ = eval_dataset(dr_model, d_seqs, d_doms, device, fixed_prefix=64, allowed_columns=mask_t)
            p_ppl = math.exp(p_ce)
            delta_pct = (p_ppl - base_ppl) / base_ppl * 100.0
            pruning_res[f"keep_{keep_n}"] = {
                "cols": keep_cols.tolist(),
                "ce": round(p_ce, 4),
                "ppl": round(p_ppl, 2),
                "ppl_change_pct": round(delta_pct, 2),
            }
            parts.append(f"keep {keep_n:2d}/16 ({100*(1-keep_n/E):.0f}% pruned)={p_ce:.4f} (ppl {p_ppl:.2f}, {delta_pct:+.2f}%)")

        report["pruning"][dom] = pruning_res
        print(f"[{dom:4s}] " + " | ".join(parts))

    # 4. Real Disk / SSD I/O Benchmark
    print("\n" + "=" * 72)
    print("4. REAL DISK I/O BENCHMARK (32-layer MoE sim, 4 MB/expert, 512 MB working set)")
    print("=" * 72)
    ssd_res = run_ssd_io_benchmark()
    report["ssd_benchmark"] = ssd_res
    print(f"DoubleRouter (4 contiguous column files, 512 MB once):  {ssd_res['double_router_ttft_load_s']:.3f}s ({ssd_res['double_router_bw_mbs']:.0f} MB/s)")
    print(f"Scattered per-layer reads (128 files, same 512 MB):     {ssd_res['scattered_same_mb_s']:.3f}s ({ssd_res['scattered_bw_mbs']:.0f} MB/s)")
    print(f"Classic Token-MoE per-token I/O (top-2 x 32L = 256 MB): {ssd_res['classic_moe_1_token_io_s']:.3f}s/tok (max {ssd_res['classic_moe_max_tok_per_s']:.2f} tok/s)")
    print(f"Projected I/O for 200-token answer: DoubleRouter = {ssd_res['double_router_200tok_total_io_s']:.2f}s vs Classic MoE = {ssd_res['classic_moe_200tok_total_io_s']:.1f}s")

    with open(OUT_DIR / "analysis_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full report -> {OUT_DIR / 'analysis_report.json'}")
    print(f"Saved plots -> {OUT_DIR / 'loss_curves.png'}, {OUT_DIR / 'coarse_heatmap.png'}")


if __name__ == "__main__":
    main()
