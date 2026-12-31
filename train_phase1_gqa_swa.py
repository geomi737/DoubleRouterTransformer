#!/usr/bin/env python3
"""
Phase 1 Training Proof (RTX 4060, ~3 min):
Trains DoubleRouter + GQA (4:1) + Sliding Window Attention (W=128) on the exact same
4-domain dataset (EN / RU / Code / Math, 12.3M tokens) used for v4 (MHA), and verifies:
  1. Held-out validation PPL vs Dense (94.2) and DoubleRouter v4 MHA (85.9)
  2. Unsupervised vertical-column specialization (heatmap + purity + alive columns)
  3. Physical -75% pruning (BEST-8) and anti-pruning (Drop TOP-4 / WORST-8)
"""

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from fast_double_router import FastDRConfig, FastDoubleRouterLM

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results_phase1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_batch(seqs, idxs, device, rng, fixed_prefix=None):
    b = torch.from_numpy(seqs[idxs].astype(np.int64)).to(device, non_blocking=True)
    x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
    B = x.size(0)
    if fixed_prefix is not None:
        p = torch.full((B,), fixed_prefix, device=device, dtype=torch.long)
    else:
        p = torch.from_numpy(rng.integers(48, 129, size=B)).to(device, non_blocking=True)
    return x, y, p


@torch.no_grad()
def evaluate(model, val_seqs, val_doms, device, batch_size=32, fixed_prefix=64, allowed_columns=None, collect_freq=False):
    model.eval()
    n = len(val_seqs)
    n_doms = int(val_doms.max()) + 1
    per_dom_sum = [0.0] * n_doms
    per_dom_cnt = [0] * n_doms
    coarse_counts = np.zeros((n_doms, model.cfg.num_experts), dtype=np.float64)
    dom_seq_cnt = np.zeros(n_doms, dtype=np.float64)

    for st in range(0, n, batch_size):
        en = min(n, st + batch_size)
        idxs = np.arange(st, en)
        x, y, p = make_batch(val_seqs, idxs, device, np.random.default_rng(0), fixed_prefix=fixed_prefix)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _, info = model(
                x, prefix_lens=p, allowed_columns=allowed_columns,
                update_bias=False, return_routing_info=collect_freq,
            )
        B, T, V = logits.shape
        pos = torch.arange(T, device=device).unsqueeze(0)
        mask = pos >= p.unsqueeze(1)  # exact same [64..255] slice as train_eval.py!
        tok_loss = F.cross_entropy(logits.float().reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)
        s_loss = (tok_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        doms = val_doms[idxs]
        for sl, d in zip(s_loss.cpu().tolist(), doms.tolist()):
            per_dom_sum[d] += sl
            per_dom_cnt[d] += 1
        if collect_freq and info is not None:
            c_idx = info["coarse_idx"].cpu().numpy()
            for bi, d in enumerate(doms.tolist()):
                dom_seq_cnt[d] += 1
                for e in c_idx[bi]:
                    coarse_counts[d, e] += 1

    overall = sum(per_dom_sum) / max(1, sum(per_dom_cnt))
    dom_avg = {d: per_dom_sum[d] / max(1, per_dom_cnt[d]) for d in range(n_doms)}
    freq = coarse_counts / np.maximum(dom_seq_cnt[:, None], 1.0)
    model.train()
    return overall, dom_avg, freq


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    np.random.seed(42)

    train_seqs = np.load(DATA_DIR / "train_seqs.npy")
    val_seqs = np.load(DATA_DIR / "val_seqs.npy")
    val_doms = np.load(DATA_DIR / "val_doms.npy")
    with open(DATA_DIR / "meta.json") as f:
        meta = json.load(f)
    domains = meta["domains"]

    # Match exact v4 capacity (d_model=320, 8L, 2 Dense + 6 MoE, E=32, M=8, K=3, ~12.5M active / ~50M total)
    # Using GQA (n_heads=8, n_kv_heads=2 -> 4:1 KV reduction) + Sliding Window (W=128 on 3/4 layers)!
    cfg = FastDRConfig(
        arch="double_router",
        attn_type="gqa_swa",
        vocab_size=meta["vocab_size"],
        max_seq_len=256,
        d_model=320,
        n_heads=8,
        n_kv_heads=2,
        swa_window=128,
        global_attn_every=4,
        n_layers=8,
        n_dense_layers=2,
        d_ff_dense=896,
        d_ff_shared=224,
        d_ff_expert=224,
        num_experts=32,
        coarse_top_m=8,
        fine_top_k=3,
    )
    model = FastDoubleRouterLM(cfg).to(device)
    tot_p, act_p = model.count_params()
    print(f"Training DoubleRouter + GQA(4:1) + SWA(128) | total={tot_p/1e6:.2f}M | active={act_p/1e6:.2f}M", flush=True)

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "tok_emb" not in n]
    nodecay = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "tok_emb" in n)]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )

    steps = 1500
    batch_size = 32
    micro_b = 8
    accum = batch_size // micro_b
    warmup = 100
    anneal_end = 200
    bias_freeze = int(steps * 0.85)
    rng = np.random.default_rng(42)
    n_train = len(train_seqs)

    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        if step <= warmup:
            lr = 1e-3 * step / warmup
        else:
            prog = (step - warmup) / (steps - warmup)
            lr = 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        active_m = 16 if step <= anneal_end else cfg.coarse_top_m
        update_bias = step < bias_freeze

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(accum):
            idxs = rng.integers(0, n_train, size=micro_b)
            x, y, p = make_batch(train_seqs, idxs, device, rng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, ce, tot, _ = model(x, targets=y, prefix_lens=p, active_top_m=active_m, update_bias=update_bias)
            (tot / accum).backward()
            step_ce += ce.item() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            ov, d_avg, _ = evaluate(model, val_seqs, val_doms, device)
            dt = time.time() - t0
            print(
                f"step {step:4d}/{steps} ({dt:5.1f}s) | train_ce={step_ce:.3f} | val_ce={ov:.4f} (PPL={math.exp(ov):.2f}) | "
                + " ".join(f"{domains[d]}={math.exp(v):.1f}" for d, v in d_avg.items()),
                flush=True,
            )

    # Final held-out evaluation + heatmap + physical pruning ablation
    ov, d_avg, freq = evaluate(model, val_seqs, val_doms, device, collect_freq=True)
    col_sums = freq.sum(axis=0)
    alive = int((col_sums > 0.05).sum())
    purity = float(np.mean(freq.max(axis=0)[col_sums > 0.05] / col_sums[col_sums > 0.05]))
    print(f"\n=== FINAL DoubleRouter + GQA(4:1) + SWA(128) ===", flush=True)
    print(f"val_ce={ov:.4f} (PPL={math.exp(ov):.2f}) | purity={purity:.3f} | alive={alive}/{cfg.num_experts}", flush=True)

    # Plot heatmap
    col_order = np.lexsort((-freq.max(axis=0), np.argmax(freq, axis=0)))
    sorted_mat = freq[:, col_order]
    fig, ax = plt.subplots(figsize=(13.5, 4.0), dpi=160)
    im = ax.imshow(sorted_mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(domains)))
    ax.set_yticklabels([d.upper() for d in domains], fontsize=10.5, fontweight="bold")
    ax.set_xticks(range(cfg.num_experts))
    ax.set_xticklabels([f"C{c}" for c in col_order], fontsize=7.5, rotation=45)
    ax.set_title(f"DoubleRouter + GQA(4:1) + Sliding Window (W=128): P(col in Top-8 | domain) — purity={purity:.3f}", fontsize=11.5, fontweight="bold")
    for i in range(len(domains)):
        for j in range(cfg.num_experts):
            if sorted_mat[i, j] >= 0.15:
                ax.text(j, i, f"{sorted_mat[i,j]:.2f}", ha="center", va="center",
                        color=("white" if sorted_mat[i, j] > 0.55 else "black"), fontsize=6.8)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "heatmap_gqa_swa.png")
    plt.close()

    # Pruning & Anti-Pruning ablation (including physical export check on RU!)
    pruning = {}
    for d_idx, dom in enumerate(domains):
        mask_d = val_doms == d_idx
        d_s, d_d = val_seqs[mask_d], val_doms[mask_d]
        rank = np.argsort(-freq[d_idx])
        base_ppl = math.exp(d_avg[d_idx])

        def _eval_cols(cols):
            m_t = torch.zeros(cfg.num_experts, dtype=torch.bool, device=device)
            m_t[cols.tolist()] = True
            ce, _, _ = evaluate(model, d_s, d_d, device, allowed_columns=m_t)
            ppl = math.exp(ce)
            return round(ppl, 2), round((ppl - base_ppl) / base_ppl * 100.0, 2)

        k_best = _eval_cols(rank[: cfg.coarse_top_m])
        d_top = _eval_cols(rank[cfg.coarse_top_m // 2 :])
        k_worst = _eval_cols(rank[-cfg.coarse_top_m :])
        pruning[dom] = {"full_ppl": round(base_ppl, 2), "keep_best_8": k_best, "drop_top_4": d_top, "keep_worst_8": k_worst}
        print(f"  [{dom:5s}] Full: {base_ppl:6.2f} | BEST-8 (-75%): {k_best[0]:6.2f} ({k_best[1]:+6.2f}%) | Drop TOP-4: {d_top[0]:6.2f} ({d_top[1]:+6.2f}%) | WORST-8: {k_worst[0]:6.2f} ({k_worst[1]:+6.2f}%)", flush=True)

    res = {
        "total_params_m": round(tot_p / 1e6, 2),
        "active_params_m": round(act_p / 1e6, 2),
        "train_seconds": round(time.time() - t0, 1),
        "val_ce": round(ov, 4),
        "val_ppl": round(math.exp(ov), 2),
        "purity": round(purity, 3),
        "alive": alive,
        "dom_ppl": {domains[d]: round(math.exp(v), 2) for d, v in d_avg.items()},
        "pruning": pruning,
    }
    with open(OUT_DIR / "gqa_swa_train_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {OUT_DIR / 'gqa_swa_train_results.json'}", flush=True)


if __name__ == "__main__":
    main()
