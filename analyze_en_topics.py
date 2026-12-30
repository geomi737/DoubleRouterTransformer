#!/usr/bin/env python3
"""
Evaluate Dense, Token-MoE (E=32, K=3), and DoubleRouter v4 (E=32, M=8, K=3)
on the SINGLE-LANGUAGE 4-topic English prose dataset (wiki, fiction, medical, legal).
Generates heatmap, loss curves, and full pruning / anti-pruning / shared-only ablations.
"""

import json
import math
import os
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
DATA_DIR = ROOT / "data_en"
OUT_DIR = ROOT / "results_en"


def load_ckpt(name: str, device: torch.device) -> DoubleRouterLM:
    ckpt = torch.load(OUT_DIR / f"{name}.pt", map_location=device, weights_only=False)
    m = DoubleRouterLM(ModelConfig(**ckpt["cfg"])).to(device).eval()
    m.load_state_dict(ckpt["state_dict"])
    return m


def main():
    device = torch.device("cuda")
    with open(DATA_DIR / "meta.json") as f:
        meta = json.load(f)
    topics = meta["domains"]
    val_seqs = np.load(DATA_DIR / "val_seqs.npy")
    val_doms = np.load(DATA_DIR / "val_doms.npy")

    print("=" * 90)
    print("SINGLE-LANGUAGE (100% ENGLISH PROSE) 4-TOPIC COMPARISON: wiki / fiction / medical / legal")
    print("=" * 90)

    results = {}
    dr_model = None
    dr_stats = None
    dr_dom_ce = None

    for name in ["dense", "token_moe_e32", "double_router_v4"]:
        m = load_ckpt(name, device)
        val_ce, dom_ce, stats = eval_dataset(m, val_seqs, val_doms, device, fixed_prefix=64, collect_stats=(name != "dense"))
        tot_p, act_p = m.count_params()
        results[name] = {
            "total_m": round(tot_p / 1e6, 2),
            "active_m": round(act_p / 1e6, 2),
            "val_ce": round(val_ce, 4),
            "val_ppl": round(math.exp(val_ce), 2),
            "dom_ce": {topics[d]: round(v, 4) for d, v in dom_ce.items()},
            "dom_ppl": {topics[d]: round(math.exp(v), 2) for d, v in dom_ce.items()},
            "uniq_exp": round(stats["avg_unique_experts_per_layer"], 2),
        }
        dom_str = " | ".join(f"{topics[d]}={dom_ce[d]:.4f} (ppl {math.exp(dom_ce[d]):.1f})" for d in range(len(topics)))
        print(f"{name:17s} | {tot_p/1e6:5.2f}M/{act_p/1e6:5.2f}M | val_ce={val_ce:.4f} (ppl={math.exp(val_ce):5.2f}) | uniq={stats['avg_unique_experts_per_layer']:5.2f}")
        print(f"                  | {dom_str}")
        if name == "double_router_v4":
            dr_model, dr_stats, dr_dom_ce = m, stats, dom_ce
        else:
            del m

    d_ce = results["dense"]["val_ce"]
    t_ce = results["token_moe_e32"]["val_ce"]
    dr_ce = results["double_router_v4"]["val_ce"]
    gap_pct = (d_ce - dr_ce) / max(d_ce - t_ce, 1e-6) * 100.0
    print(f"\n>>> DoubleRouter v4 closed {gap_pct:.1f}% of the Dense -> Token-MoE(E=32) gap on PURE ENGLISH PROSE!")

    # Heatmap
    freq = dr_stats["coarse_sel_freq"]  # [4, 32]
    E = dr_model.cfg.num_experts
    col_sums = freq.sum(axis=0)
    col_max = freq.max(axis=0)
    purity = float(np.mean(col_max[col_sums > 0.05] / col_sums[col_sums > 0.05]))
    print(f"Column topic purity (32 cols, pure English): {purity:.3f} (0.25 = random, 1.00 = pure)")

    print("\nTop-8 columns per English topic:")
    for tid, tname in enumerate(topics):
        rank = np.argsort(-freq[tid])
        print(f"  [{tname:7s}] " + " ".join(f"C{c:02d}:{freq[tid,c]:.2f}" for c in rank[:8]))

    peak_dom = np.argmax(freq, axis=0)
    peak_val = np.max(freq, axis=0)
    col_order = np.lexsort((-peak_val, peak_dom))
    sorted_mat = freq[:, col_order]
    fig, ax = plt.subplots(figsize=(15, 4.5), dpi=150)
    im = ax.imshow(sorted_mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(topics)))
    ax.set_yticklabels([t.upper() for t in topics], fontsize=11, fontweight="bold")
    ax.set_xticks(range(E))
    ax.set_xticklabels([f"C{c}" for c in col_order], fontsize=7.5, rotation=45)
    ax.set_xlabel("Expert Column ID (32 columns, sorted by dominant English topic)")
    ax.set_title("Pure English Semantic Topics (v4, E=32, M=8): P(column in Top-8 | topic)")
    for i in range(len(topics)):
        for j in range(E):
            v = sorted_mat[i, j]
            if v >= 0.15:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=("white" if v > 0.55 else "black"), fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015, label="Selection Frequency")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "coarse_heatmap_en.png")
    plt.close()

    # Loss curves
    with open(OUT_DIR / "train_histories.json") as f:
        hists = json.load(f)
    plt.figure(figsize=(8.8, 4.8), dpi=150)
    styles = {
        "dense": ("Dense (12.8M)", "#6c757d", "--"),
        "token_moe_e32": ("Classic Token-MoE E=32 (50.3M / 12.8M act)", "#1f77b4", "-"),
        "double_router_v4": ("DoubleRouter v4 M=8/32 (50.3M / 12.8M act)", "#d94801", "-"),
    }
    for k, (lbl, col, ls) in styles.items():
        if k in hists:
            plt.plot([x["tokens"] / 1e6 for x in hists[k]], [x["val_ce"] for x in hists[k]], label=lbl, color=col, linestyle=ls, linewidth=2.3, marker="o", markersize=4)
    plt.xlabel("Training Tokens (Millions)")
    plt.ylabel("Validation Cross-Entropy Loss (Answer Tokens)")
    plt.title("Single-Language (100% English) 4 Topics: Dense vs Token-MoE(E=32) vs DoubleRouter v4")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "loss_curves_en.png")
    plt.close()

    # Pruning & Anti-Pruning
    print("\n" + "=" * 90)
    print("PRUNING & ANTI-PRUNING ON PURE ENGLISH TOPICS (v4, E=32, M=8)")
    print("=" * 90)
    for tid, tname in enumerate(topics):
        d_mask = val_doms == tid
        d_seqs, d_doms = val_seqs[d_mask], val_doms[d_mask]
        rank = np.argsort(-freq[tid])
        base_ce = dr_dom_ce[tid]
        base_ppl = math.exp(base_ce)

        def test_mask(keep_cols):
            mask = torch.zeros(E, dtype=torch.bool, device=device)
            mask[keep_cols.tolist()] = True
            ce, _, _ = eval_dataset(dr_model, d_seqs, d_doms, device, fixed_prefix=64, allowed_columns=mask)
            ppl = math.exp(ce)
            return ce, ppl, (ppl - base_ppl) / base_ppl * 100.0

        k8 = test_mask(rank[:8])
        d4 = test_mask(rank[4:])
        d8 = test_mask(rank[8:])
        w8 = test_mask(rank[-8:])
        print(f"[{tname:7s}] Full: {base_ppl:6.2f} | Keep BEST-8 (-75%): {k8[1]:6.2f} ({k8[2]:+6.2f}%) | Drop TOP-4: {d4[1]:6.2f} ({d4[2]:+6.2f}%) | Drop TOP-8: {d8[1]:6.2f} ({d8[2]:+6.2f}%) | WORST-8: {w8[1]:6.2f} ({w8[2]:+6.2f}%)")

    # Shared-only
    for blk in dr_model.blocks:
        if blk.is_moe:
            blk.ffn.w2.data.zero_()
    sh_ce, sh_dom, _ = eval_dataset(dr_model, val_seqs, val_doms, device, fixed_prefix=64)
    print(f"\nShared-only (all 32 cols zeroed): ce={sh_ce:.4f} (ppl {math.exp(sh_ce):.2f}) vs Full {dr_ce:.4f} (ppl {math.exp(dr_ce):.2f})")

    with open(OUT_DIR / "analysis_en.json", "w") as f:
        json.dump({"models": results, "gap_closed_pct": round(gap_pct, 1), "purity": round(purity, 3)}, f, indent=2)


if __name__ == "__main__":
    main()
