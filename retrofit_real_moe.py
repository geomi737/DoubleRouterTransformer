#!/usr/bin/env python3
"""
Real Open-Weights MoE Test: Unsupervised Hungarian Vertical Alignment & Zero-Shot Column Truncation
on `ibm-granite/granite-3.1-1b-a400m-base` (1.33B total / 400M active, 24 MoE layers, E=32, K=8, 10T tokens).

Tests (0 training steps, 0 domain labels for alignment):
  1. Offloading diagnostics on a real 10T-token MoE: unique experts/layer & Warm-LRU hit rate.
  2. Per-layer domain specialization: do real production MoE experts specialize by domain?
  3. Unsupervised Hungarian Vertical Alignment across all 24 layers (exact Δval_ce == 0.000000 check).
  4. Zero-Shot Vertical Column Truncation (M = 24, 16, 12, 8 out of 32):
       - Unaligned vs Hungarian-Aligned (Prefix-Only Causal Selector `[0..63]` -> lock cols for `[64..255]`)
       - On-Device Static Domain Bundles (`BEST-M` vs `WORST-M` Anti-Pruning on held-out val!)
"""

import json
import math
import os
import pickle
import time
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_real_moe"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "ibm-granite/granite-3.1-1b-a400m-base"
DOMAINS = ["en_chat", "ru_chat", "code", "math", "medical", "legal"]
DOM_LABELS = ["EN", "RU", "CODE", "MATH", "MEDICAL", "LEGAL"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32


def load_six_domain_texts(tokenizer, n_cal_per_dom=80, n_val_per_dom=60, seq_len=256):
    """Build strictly disjoint calibration & held-out validation token tensors from data_colab/sft_raw_48k.pkl."""
    raw_path = ROOT / "data_colab" / "sft_raw_48k.pkl"
    with open(raw_path, "rb") as f:
        raw = pickle.load(f)

    def pack_split(is_val: bool, per_dom: int):
        seqs, doms = [], []
        for dom_idx, d in enumerate(DOMAINS):
            items = raw[d]
            split_pt = int(len(items) * 0.8)
            subset = items[split_pt:] if is_val else items[:split_pt]
            buf = []
            got = 0
            for user_txt, asst_txt in subset:
                txt = f"{user_txt}\n\n{asst_txt}".strip()
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if len(ids) < 20:
                    continue
                buf.extend(ids)
                buf.append(tokenizer.eos_token_id)
                while len(buf) >= seq_len and got < per_dom:
                    seqs.append(buf[:seq_len])
                    doms.append(dom_idx)
                    buf = buf[seq_len:]
                    got += 1
                if got >= per_dom:
                    break
            if got < per_dom:
                print(f"  [warn] domain {d} yielded {got}/{per_dom} sequences")
        return torch.tensor(seqs, dtype=torch.long), np.array(doms, dtype=np.int64)

    cal_seqs, cal_doms = pack_split(is_val=False, per_dom=n_cal_per_dom)
    val_seqs, val_doms = pack_split(is_val=True, per_dom=n_val_per_dom)
    return cal_seqs, cal_doms, val_seqs, val_doms


class MaskedGraniteRouterWrapper:
    """Temporarily hooks all 24 GraniteMoeTopKRouter modules to record routing & optionally restrict to Top-M columns."""

    def __init__(self, model):
        self.model = model
        self.layers = model.model.layers
        self.n_layers = len(self.layers)
        self.E = model.config.num_local_experts
        self.K = model.config.num_experts_per_tok
        self.orig_forwards = []
        self.allowed_mask = None  # [B, E] bool or [E] bool or None
        self.record_buffer = None  # list of [B, T, K] per layer when recording

    def install(self):
        self.orig_forwards = []
        for l_idx, layer in enumerate(self.layers):
            router = layer.block_sparse_moe.router
            orig_fwd = router.forward
            self.orig_forwards.append((router, orig_fwd))

            def make_fwd(r_mod, layer_i):
                def custom_forward(hidden_states):
                    # hidden_states: [B*T, D]
                    router_logits = F.linear(hidden_states, r_mod.weight).float()
                    if self.allowed_mask is not None:
                        if self.allowed_mask.dim() == 1:
                            # [E] static mask
                            router_logits = router_logits.masked_fill(~self.allowed_mask.unsqueeze(0), -1e9)
                        else:
                            # [B, E] per-sequence mask; hidden_states is [B*T, D]
                            B = self.allowed_mask.size(0)
                            T = hidden_states.size(0) // B
                            m = self.allowed_mask.unsqueeze(1).expand(B, T, self.E).reshape(B * T, self.E)
                            router_logits = router_logits.masked_fill(~m, -1e9)
                    top_k_logits, top_k_index = router_logits.topk(r_mod.top_k, dim=-1)
                    top_k_weights = torch.softmax(top_k_logits, dim=-1).type_as(hidden_states)
                    if self.record_buffer is not None:
                        self.record_buffer[layer_i] = top_k_index.detach().cpu()
                    return router_logits, top_k_weights, top_k_index
                return custom_forward

            router.forward = make_fwd(router, l_idx)

    def remove(self):
        for router, orig_fwd in self.orig_forwards:
            router.forward = orig_fwd
        self.orig_forwards = []


@torch.no_grad()
def profile_model(model, wrapper, seqs, doms, batch_size=8, prefix_len=64):
    """
    Single pass over `seqs`:
      - Computes continuation CE `[prefix_len .. T-1]` (overall + per-domain)
      - Records per-sequence expert activation frequencies:
          full_act   : [L, E, N] (over full sequence)
          prefix_act : [L, E, N] (over prefix `[0..prefix_len-1]` ONLY — strictly causal!)
      - Computes unique experts/layer & Warm-LRU (8-slot and 16-slot) hit rates
    """
    model.eval()
    N, T = seqs.shape
    L, E = wrapper.n_layers, wrapper.E
    full_act = torch.zeros((L, E, N), dtype=torch.float32)
    prefix_act = torch.zeros((L, E, N), dtype=torch.float32)

    total_nll = 0.0
    total_tok = 0
    dom_nll = [0.0] * len(DOMAINS)
    dom_tok = [0] * len(DOMAINS)

    unique_counts = []
    lru_hits = {8: 0, 16: 0}
    lru_total = 0

    wrapper.allowed_mask = None
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x = seqs[start:end].to(device)
        B = x.size(0)
        wrapper.record_buffer = [None] * L

        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(input_ids=x, use_cache=False).logits  # [B, T, V]

        # Causal continuation loss on targets `[prefix_len .. T-1]`
        shift_logits = logits[:, prefix_len - 1 : -1, :].float()
        shift_labels = x[:, prefix_len:]
        losses = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(B, -1)
        seq_nll = losses.sum(dim=1).cpu().tolist()
        n_cont = shift_labels.size(1)
        for bi in range(B):
            d = int(doms[start + bi])
            total_nll += seq_nll[bi]
            total_tok += n_cont
            dom_nll[d] += seq_nll[bi]
            dom_tok[d] += n_cont

        # Extract routing stats
        for l_idx in range(L):
            ch = wrapper.record_buffer[l_idx].view(B, T, -1)  # [B, T, K]
            for bi in range(B):
                idx = start + bi
                # Full sequence profile
                cnt_f = torch.bincount(ch[bi].reshape(-1), minlength=E).float()
                full_act[l_idx, :, idx] = cnt_f / cnt_f.sum().clamp(min=1.0)
                unique_counts.append(int((cnt_f > 0).sum().item()))

                # Prefix-only profile (strictly causal!)
                cnt_p = torch.bincount(ch[bi, :prefix_len].reshape(-1), minlength=E).float()
                prefix_act[l_idx, :, idx] = cnt_p / cnt_p.sum().clamp(min=1.0)

                # Warm-LRU hit rate on continuation tokens (sample first 12 sequences for speed)
                if idx < 12:
                    for cap in (8, 16):
                        cache = OrderedDict()
                        # Warm cache with prefix tokens
                        for tok_e in ch[bi, :prefix_len].reshape(-1).tolist():
                            if tok_e in cache:
                                cache.move_to_end(tok_e)
                            else:
                                if len(cache) >= cap:
                                    cache.popitem(last=False)
                                cache[tok_e] = True
                        # Evaluate hits on continuation
                        for tok_e in ch[bi, prefix_len:].reshape(-1).tolist():
                            if tok_e in cache:
                                lru_hits[cap] += 1
                                cache.move_to_end(tok_e)
                            else:
                                if len(cache) >= cap:
                                    cache.popitem(last=False)
                                cache[tok_e] = True
                            if cap == 8:
                                lru_total += 1

    wrapper.record_buffer = None
    val_ce = total_nll / max(total_tok, 1)
    dom_ce = [dom_nll[d] / max(dom_tok[d], 1) for d in range(len(DOMAINS))]
    stats = {
        "val_ce": val_ce,
        "val_ppl": math.exp(val_ce),
        "dom_ppl": {DOMAINS[d]: round(math.exp(dom_ce[d]), 2) for d in range(len(DOMAINS))},
        "avg_unique_experts": float(np.mean(unique_counts)),
        "lru8_hit_rate": lru_hits[8] / max(lru_total, 1),
        "lru16_hit_rate": lru_hits[16] / max(lru_total, 1),
    }
    return stats, full_act, prefix_act


def compute_hungarian_alignment(act: torch.Tensor, n_iters: int = 10):
    """
    Unsupervised iterative Hungarian Vertical Alignment across all L MoE layers.
    act: [L, E, N] (zero domain labels used!)
    """
    L, E, N = act.shape
    prof = act - act.mean(dim=2, keepdim=True)
    prof = F.normalize(prof, dim=2)

    perms = [np.arange(E, dtype=np.int64) for _ in range(L)]

    def cross_layer_sim(cur_perms):
        aligned = torch.stack([prof[l, cur_perms[l]] for l in range(L)], dim=0)  # [L, E, N]
        # Pairwise cosine matrix [L, L] averaged over E columns
        sim_mat = np.zeros((L, L), dtype=np.float32)
        for l1 in range(L):
            for l2 in range(L):
                sim_mat[l1, l2] = (aligned[l1] * aligned[l2]).sum(dim=-1).mean().item()
        off_diag = sim_mat[~np.eye(L, dtype=bool)]
        adj = [sim_mat[l, l + 1] for l in range(L - 1)]
        return float(off_diag.mean()), float(np.mean(adj)), sim_mat

    sim_before, adj_before, mat_before = cross_layer_sim(perms)

    for _ in range(n_iters):
        for l in range(L):
            others = torch.stack([prof[j, perms[j]] for j in range(L) if j != l], dim=0).mean(dim=0)
            others = F.normalize(others, dim=-1)
            sim = (prof[l] @ others.T).numpy()
            row_ind, col_ind = linear_sum_assignment(-sim)
            new_p = np.empty(E, dtype=np.int64)
            for orig_e, target_col in zip(row_ind, col_ind):
                new_p[target_col] = orig_e
            perms[l] = new_p

    sim_after, adj_after, mat_after = cross_layer_sim(perms)
    return perms, (sim_before, adj_before, mat_before), (sim_after, adj_after, mat_after)


@torch.no_grad()
def apply_permutations_inplace(model, perms):
    """Permute GraniteMoe router & expert weights in-place so column `c` uses expert `perms[l][c]`."""
    for l_idx, layer in enumerate(model.model.layers):
        p = torch.tensor(perms[l_idx], dtype=torch.long, device=device)
        moe = layer.block_sparse_moe
        moe.router.weight.data.copy_(moe.router.weight.data[p])
        moe.experts.gate_up_proj.data.copy_(moe.experts.gate_up_proj.data[p])
        moe.experts.down_proj.data.copy_(moe.experts.down_proj.data[p])


@torch.no_grad()
def eval_masked(model, wrapper, seqs, doms, allowed_masks, batch_size=8, prefix_len=64):
    """
    Evaluate continuation PPL `[prefix_len..T-1]` with per-sequence or static column masks.
    allowed_masks: [N, E] bool tensor on CPU (or [E] bool tensor for static mask).
    """
    model.eval()
    N = seqs.size(0)
    total_nll, total_tok = 0.0, 0
    dom_nll = [0.0] * len(DOMAINS)
    dom_tok = [0] * len(DOMAINS)
    wrapper.record_buffer = None

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x = seqs[start:end].to(device)
        B = x.size(0)
        if allowed_masks.dim() == 1:
            wrapper.allowed_mask = allowed_masks.to(device)
        else:
            wrapper.allowed_mask = allowed_masks[start:end].to(device)

        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(input_ids=x, use_cache=False).logits

        shift_logits = logits[:, prefix_len - 1 : -1, :].float()
        shift_labels = x[:, prefix_len:]
        losses = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            reduction="none",
        ).view(B, -1)
        seq_nll = losses.sum(dim=1).cpu().tolist()
        n_cont = shift_labels.size(1)
        for bi in range(B):
            d = int(doms[start + bi])
            total_nll += seq_nll[bi]
            total_tok += n_cont
            dom_nll[d] += seq_nll[bi]
            dom_tok[d] += n_cont

    wrapper.allowed_mask = None
    val_ce = total_nll / max(total_tok, 1)
    return {
        "val_ce": val_ce,
        "val_ppl": math.exp(val_ce),
        "dom_ppl": {DOMAINS[d]: round(math.exp(dom_nll[d] / max(dom_tok[d], 1)), 2) for d in range(len(DOMAINS))},
    }


def make_prefix_masks(prefix_act: torch.Tensor, top_m: int) -> torch.Tensor:
    """
    Strictly causal zero-shot column selector:
    Averages prefix `[0..63]` activation across all 24 layers -> picks Top-M columns per sequence.
    Returns [N, E] bool tensor.
    """
    scores = prefix_act.mean(dim=0).T  # [N, E]
    _, top_idx = scores.topk(top_m, dim=-1)
    masks = torch.zeros_like(scores, dtype=torch.bool)
    masks.scatter_(1, top_idx, True)
    return masks


def analyze_domain_columns(act: torch.Tensor, doms: np.ndarray, top_m: int = 12):
    """
    Compute per-domain column selection frequency matrix [D, E] when choosing Top-M columns per prompt,
    plus column purity and per-layer specialization.
    """
    L, E, N = act.shape
    D = len(DOMAINS)
    # Column score per prompt: mean activation across all 24 layers [N, E]
    col_scores = act.mean(dim=0).T  # [N, E]
    _, top_idx = col_scores.topk(top_m, dim=-1)  # [N, M]
    picked = torch.zeros((N, E), dtype=torch.float32)
    picked.scatter_(1, top_idx, 1.0)

    freq = np.zeros((D, E), dtype=np.float32)
    for d in range(D):
        m = (doms == d)
        freq[d] = picked[m].mean(dim=0).numpy()

    # Purity: for each column, max_d(freq[d, e]) / sum_d(freq[d, e])
    col_sums = freq.sum(axis=0)
    alive = col_sums > 0.01
    purity = float(np.mean(freq[:, alive].max(axis=0) / col_sums[alive])) if alive.any() else 0.0

    # Also compute mean relative activation lift per domain [D, E]
    mean_act = np.zeros((D, E), dtype=np.float32)
    for d in range(D):
        mean_act[d] = col_scores[doms == d].mean(dim=0).numpy()
    lift = mean_act / (mean_act.mean(axis=0, keepdims=True) + 1e-8)
    return freq, lift, purity


def plot_results(mat_before, mat_after, freq_before, freq_after, pur_before, pur_after, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), dpi=160)

    # Top-left: Cross-layer similarity BEFORE
    im0 = axes[0, 0].imshow(mat_before, cmap="RdYlGn", vmin=-0.1, vmax=0.7)
    axes[0, 0].set_title(f"Cross-Layer Column Cosine BEFORE Align\n(mean off-diag = {mat_before[~np.eye(len(mat_before), dtype=bool)].mean():+.3f})")
    axes[0, 0].set_xlabel("MoE Layer")
    axes[0, 0].set_ylabel("MoE Layer")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    # Top-right: Cross-layer similarity AFTER
    im1 = axes[0, 1].imshow(mat_after, cmap="RdYlGn", vmin=-0.1, vmax=0.7)
    axes[0, 1].set_title(f"Cross-Layer Column Cosine AFTER Hungarian Align\n(mean off-diag = {mat_after[~np.eye(len(mat_after), dtype=bool)].mean():+.3f})")
    axes[0, 1].set_xlabel("MoE Layer")
    axes[0, 1].set_ylabel("MoE Layer")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    # Bottom-left: Domain Top-12 frequency BEFORE
    order_b = np.lexsort((-freq_before.max(axis=0), freq_before.argmax(axis=0)))
    im2 = axes[1, 0].imshow(freq_before[:, order_b], cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    axes[1, 0].set_yticks(range(len(DOM_LABELS)))
    axes[1, 0].set_yticklabels(DOM_LABELS, fontweight="bold")
    axes[1, 0].set_xticks(range(32))
    axes[1, 0].set_xticklabels([f"C{c}" for c in order_b], rotation=55, fontsize=7)
    axes[1, 0].set_title(f"BEFORE Align: P(col in Top-12 | domain) — purity={pur_before:.3f}")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.03)

    # Bottom-right: Domain Top-12 frequency AFTER
    order_a = np.lexsort((-freq_after.max(axis=0), freq_after.argmax(axis=0)))
    im3 = axes[1, 1].imshow(freq_after[:, order_a], cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    axes[1, 1].set_yticks(range(len(DOM_LABELS)))
    axes[1, 1].set_yticklabels(DOM_LABELS, fontweight="bold")
    axes[1, 1].set_xticks(range(32))
    axes[1, 1].set_xticklabels([f"C{c}" for c in order_a], rotation=55, fontsize=7)
    axes[1, 1].set_title(f"AFTER Hungarian Align (0 steps!): P(col in Top-12 | domain) — purity={pur_after:.3f}")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.03)

    fig.suptitle("Granite-3.1-1B-A400M (1.33B / 24L / E=32 / K=8, 10T tokens): Unsupervised Hungarian Vertical Alignment", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    t0 = time.perf_counter()
    print(f"=== Real Open-Weights MoE Alignment Test: {MODEL_ID} ===")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | dtype: {dtype}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    cal_seqs, cal_doms, val_seqs, val_doms = load_six_domain_texts(tokenizer, n_cal_per_dom=80, n_val_per_dom=60, seq_len=256)
    print(f"Loaded disjoint 6-domain splits: cal={len(cal_seqs)} seqs, val={len(val_seqs)} seqs (seq_len=256, prefix=64)")

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True).to(device)
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(f"Loaded {MODEL_ID} in {time.perf_counter()-t0:.1f}s | VRAM: {vram_gb:.2f} GB\n")

    wrapper = MaskedGraniteRouterWrapper(model)
    wrapper.install()

    # 1. Profile Unaligned Baseline on Cal + Held-Out Val
    print("=== 1. Unaligned Baseline & Offloading Diagnostics ===")
    _, cal_act_raw, _ = profile_model(model, wrapper, cal_seqs, cal_doms, batch_size=8, prefix_len=64)
    base_stats, val_act_raw, val_pref_raw = profile_model(model, wrapper, val_seqs, val_doms, batch_size=8, prefix_len=64)
    print(f"  Full M=32/32 val_ce={base_stats['val_ce']:.4f} (PPL={base_stats['val_ppl']:.2f})")
    print(f"  Per-domain PPL     : {base_stats['dom_ppl']}")
    print(f"  Unique experts/lyr : {base_stats['avg_unique_experts']:.2f} / 32 ({base_stats['avg_unique_experts']/32*100:.1f}%)")
    print(f"  Warm-LRU hit rates : 8-slot={base_stats['lru8_hit_rate']*100:.1f}% | 16-slot={base_stats['lru16_hit_rate']*100:.1f}%\n")

    # 2. Zero-Shot Causal Prefix Truncation BEFORE Alignment
    print("=== 2. Zero-Shot Causal Prefix Truncation BEFORE Alignment (0 steps) ===")
    zs_before = {}
    for m in [24, 16, 12, 8]:
        masks = make_prefix_masks(val_pref_raw, top_m=m)
        res = eval_masked(model, wrapper, val_seqs, val_doms, masks, batch_size=8, prefix_len=64)
        delta = (res["val_ppl"] / base_stats["val_ppl"] - 1.0) * 100.0
        zs_before[m] = {**res, "delta_pct": round(delta, 2)}
        print(f"  [UNALIGNED M={m:2d}/32 (-{int((1-m/32)*100):2d}%)] PPL={res['val_ppl']:7.2f} ({delta:+6.2f}%) | {res['dom_ppl']}")

    # 3. Unsupervised Hungarian Vertical Alignment (computed ONLY on unlabeled cal_act_raw!)
    print("\n=== 3. Unsupervised Hungarian Vertical Alignment (0 training steps, 0 domain labels!) ===")
    perms, (sim_b, adj_b, mat_b), (sim_a, adj_a, mat_a) = compute_hungarian_alignment(cal_act_raw, n_iters=12)
    print(f"  Cross-layer column cosine (all pairs) : {sim_b:+.4f} -> {sim_a:+.4f}")
    print(f"  Adjacent-layer column cosine          : {adj_b:+.4f} -> {adj_a:+.4f}")

    # Apply permutations in-place and verify exact mathematical equivalence!
    apply_permutations_inplace(model, perms)
    aln_stats, val_act_aln, val_pref_aln = profile_model(model, wrapper, val_seqs, val_doms, batch_size=8, prefix_len=64)
    print(f"  Exact equivalence check after perm    : Δval_ce = {abs(aln_stats['val_ce'] - base_stats['val_ce']):.6f} (PPL {base_stats['val_ppl']:.2f} -> {aln_stats['val_ppl']:.2f})\n")

    # Also permute cal_act_raw with perms to get calibrated domain bundles (no val leakage!)
    cal_act_aln = torch.stack([cal_act_raw[l, perms[l]] for l in range(wrapper.n_layers)], dim=0)

    # 4. Zero-Shot Causal Prefix Truncation AFTER Hungarian Alignment
    print("=== 4. Zero-Shot Causal Prefix Truncation AFTER Hungarian Alignment (0 steps) ===")
    zs_after = {}
    for m in [24, 16, 12, 8]:
        masks = make_prefix_masks(val_pref_aln, top_m=m)
        res = eval_masked(model, wrapper, val_seqs, val_doms, masks, batch_size=8, prefix_len=64)
        delta = (res["val_ppl"] / base_stats["val_ppl"] - 1.0) * 100.0
        zs_after[m] = {**res, "delta_pct": round(delta, 2)}
        print(f"  [ALIGNED   M={m:2d}/32 (-{int((1-m/32)*100):2d}%)] PPL={res['val_ppl']:7.2f} ({delta:+6.2f}%) | {res['dom_ppl']}")

    # 5. On-Device Static Domain Bundle Pruning (M=16/32 = -50% experts): BEST-16 vs WORST-16 (Anti-Pruning!)
    print("\n=== 5. Zero-Shot Static Domain Bundles on Held-Out Val (M=16/32 = -50% experts, 0 steps) ===")
    cal_freq_aln, _, _ = analyze_domain_columns(cal_act_aln, cal_doms, top_m=12)
    val_freq_raw, _, pur_raw = analyze_domain_columns(val_act_raw, val_doms, top_m=12)
    val_freq_aln, _, pur_aln = analyze_domain_columns(val_act_aln, val_doms, top_m=12)
    print(f"  Held-out Top-12 column purity: {pur_raw:.3f} (unaligned) -> {pur_aln:.3f} (Hungarian aligned)")

    bundle_results = {}
    for d_idx, d_name in enumerate(DOMAINS):
        sub_mask = (val_doms == d_idx)
        sub_seqs = val_seqs[sub_mask]
        sub_doms = val_doms[sub_mask]
        order = np.argsort(-cal_freq_aln[d_idx])  # chosen strictly on CAL set!
        best16 = torch.zeros(32, dtype=torch.bool)
        best16[order[:16]] = True
        worst16 = torch.zeros(32, dtype=torch.bool)
        worst16[order[-16:]] = True

        r_best = eval_masked(model, wrapper, sub_seqs, sub_doms, best16, batch_size=8, prefix_len=64)
        r_worst = eval_masked(model, wrapper, sub_seqs, sub_doms, worst16, batch_size=8, prefix_len=64)
        full_p = base_stats["dom_ppl"][d_name]
        db = (r_best["val_ppl"] / full_p - 1.0) * 100.0
        dw = (r_worst["val_ppl"] / full_p - 1.0) * 100.0
        bundle_results[d_name] = {
            "full_ppl": full_p,
            "best16_ppl": round(r_best["val_ppl"], 2),
            "best16_delta_pct": round(db, 2),
            "worst16_ppl": round(r_worst["val_ppl"], 2),
            "worst16_delta_pct": round(dw, 2),
        }
        print(f"  [{d_name:7s}] Full: {full_p:6.2f} | BEST-16 (-50%): {r_best['val_ppl']:6.2f} ({db:+6.2f}%) | WORST-16 (Anti-Prune): {r_worst['val_ppl']:6.2f} ({dw:+6.2f}%)")

    # 6. Plot & Save Report
    hm_path = OUT_DIR / "granite_3.1_hungarian_alignment.png"
    plot_results(mat_b, mat_a, val_freq_raw, val_freq_aln, pur_raw, pur_aln, hm_path)
    print(f"\nSaved figure -> {hm_path}")

    report = {
        "model_id": MODEL_ID,
        "base_stats": base_stats,
        "alignment": {
            "cross_layer_sim_before": round(sim_b, 4),
            "cross_layer_sim_after": round(sim_a, 4),
            "adj_layer_sim_before": round(adj_b, 4),
            "adj_layer_sim_after": round(adj_a, 4),
            "equiv_delta_ce": round(abs(aln_stats["val_ce"] - base_stats["val_ce"]), 6),
            "purity_top12_before": round(pur_raw, 3),
            "purity_top12_after": round(pur_aln, 3),
        },
        "zeroshot_prefix_unaligned": zs_before,
        "zeroshot_prefix_aligned": zs_after,
        "static_domain_bundles_m16": bundle_results,
    }
    rep_path = OUT_DIR / "granite_3.1_alignment_report.json"
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report -> {rep_path}")
    print(f"Total elapsed: {time.perf_counter()-t0:.1f}s")
    wrapper.remove()


if __name__ == "__main__":
    main()
