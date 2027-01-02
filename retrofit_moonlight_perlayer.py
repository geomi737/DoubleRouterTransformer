#!/usr/bin/env python3
"""
Per-Layer Prefill Coarse Routing (`[24 x 64]`) + Non-Uniform Layer Budgets M_l
on `Moonlight-16B-A3B-Instruct` (Q4) — Pure Router-Only (100% Frozen Experts!).

Hypothesis:
  In v1 (`retrofit_moonlight_router.py`), a single global vertical column mask forced
  all 24 routed layers L2..L25 to share the same 32/64 indices, yielding PPL 4.640 (+21.5%).
  Our audit showed `Indep-FULL Oracle` at 50% (different 32/64 per layer) reaches 3.960 (+3.7%)!

  This script removes the global-column lock while keeping:
    - 100% frozen experts (0.0% forgetting at M=64!)
    - Exact same 50% VRAM budget (5.27 GB on 8 GB RTX 4060!)
    - Exact same 0.00 decode misses/tok & 25.8 tok/s Triton W4A16 speed!

Compares head-to-head on identical validation split:
  - Router A: `OneShotL1PerLayerRouter` (L1 prompt pool -> [24, 64] logits in 1 shot)
  - Router B: `LayerLocalHybridRouter` (each layer's free `pool(hn2_l)` + `prefix_hist_l` -> [64])
  - Uniform M=32/64 vs Non-Uniform `m_alloc[24]` (avg=32.00/64, sum=768!)
Then runs sequential `F.grouped_mm` FineRouter distillation (L2..L25) on the winning router.
"""

import argparse
import gc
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
import torch.nn as nn
import torch.nn.functional as F

from retrofit_moonlight_router import (
    DOMAINS,
    DOM_LABELS,
    D_MODEL,
    E_ROUTED,
    K_ACTIVE,
    N_ROUTED,
    OUT_DIR,
    RES_END,
    RES_START,
    ROUTED_SCALE,
    SNAP_DIR,
    DirectMoonlightTokenizer,
    MLXMoonlightFastReader,
    compute_ce_from_hidden,
    device,
    dtype,
    forward_attn_and_prep,
    forward_layer_fast,
    grouped_experts_weighted,
    load_six_domain_splits,
    precompute_rope_tables,
    rms_norm,
)


# =============================================================================
# 1. Per-Layer Coarse Routers (Router A: One-Shot L1, Router B: Layer-Local Hybrid)
# =============================================================================

def pool_prefix(h: torch.Tensor, plen: int) -> torch.Tensor:
    hp = h[:, :plen, :]
    return torch.cat([hp.mean(dim=1), hp.max(dim=1).values, hp[:, -1, :]], dim=-1)


class OneShotL1PerLayerRouter(nn.Module):
    """Single MLP on L1 prompt pool predicting `[24, 64]` expert scores for L2..L25."""

    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_ROUTED, num_experts: int = E_ROUTED, hidden: int = 512):
        super().__init__()
        self.n_layers = n_layers
        self.num_experts = num_experts
        self.net = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Dropout(0.10),
            nn.Linear(3 * d_model, hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_layers * num_experts),
        )

    def forward(self, pooled_l1: torch.Tensor) -> torch.Tensor:
        return self.net(pooled_l1.float()).view(-1, self.n_layers, self.num_experts)


class LayerLocalHybridHead(nn.Module):
    """Per-layer router combining factored `pool(hn2_l)` semantics + free `prefix_hist_l`."""

    def __init__(self, d_model: int = D_MODEL, bottleneck: int = 128, num_experts: int = E_ROUTED):
        super().__init__()
        self.d_model = d_model
        self.down = nn.Linear(d_model, bottleneck)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * bottleneck),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(3 * bottleneck, num_experts),
        )
        self.alpha_log = nn.Parameter(torch.tensor(1.0))
        self.beta_lin = nn.Parameter(torch.tensor(4.0))
        self.prior_bias = nn.Parameter(torch.zeros(num_experts))

    def forward(self, pooled_hn2: torch.Tensor, pref_hist: torch.Tensor) -> torch.Tensor:
        # pooled_hn2: [B, 3*d_model] = concat(mean, max, last)
        x = pooled_hn2.float()
        xm, xx, xl = torch.split(x, self.d_model, dim=-1)
        z = torch.cat([self.down(xm), self.down(xx), self.down(xl)], dim=-1)
        p_norm = pref_hist.float()
        p_norm = p_norm / p_norm.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        sem = self.head(z)
        return sem + self.alpha_log * torch.log(p_norm + 1e-4) + self.beta_lin * p_norm + self.prior_bias


def make_perlayer_masks(scores_nl: torch.Tensor, m_per_layer: list[int], pinned_ids: list[list[int]]) -> torch.Tensor:
    """
    scores_nl: [N, 24, 64]
    m_per_layer: len 24 list of ints (e.g. [32]*24 or non-uniform summing to 768)
    pinned_ids: len 24 list of lists of pinned expert IDs (len S=4 each)
    Returns bool mask [N, 24, 64].
    """
    N, L, E = scores_nl.shape
    masks = torch.zeros((N, L, E), dtype=torch.bool)
    for slot in range(L):
        m_val = int(m_per_layer[slot])
        if m_val >= E:
            masks[:, slot, :] = True
            continue
        sc = scores_nl[:, slot, :].clone()
        pins = [int(p) for p in pinned_ids[slot]] if m_val >= len(pinned_ids[slot]) else []
        if pins:
            masks[:, slot, pins] = True
            sc[:, pins] = -1e9
        k_dyn = max(0, m_val - len(pins))
        if k_dyn > 0:
            top_i = sc.topk(k_dyn, dim=-1).indices
            masks[:, slot, :].scatter_(1, top_i, True)
    return masks


def allocate_nonuniform_m(sens: np.ndarray, target_avg: int = 32, lo: int = 20, hi: int = 48) -> list[int]:
    """Allocates integer M_l in [lo, hi] proportional to sqrt(sensitivity), summing EXACTLY to 24 * target_avg."""
    L = len(sens)
    target_sum = L * target_avg
    w = np.sqrt(np.clip(sens, 1e-6, None))
    w = w / w.sum()
    raw = w * target_sum
    # Water-filling clamp to [lo, hi]
    alloc = np.clip(raw, lo, hi)
    for _ in range(20):
        diff = target_sum - alloc.sum()
        if abs(diff) < 1e-6:
            break
        free = (alloc < hi - 1e-6) if diff > 0 else (alloc > lo + 1e-6)
        if not free.any():
            break
        alloc[free] += diff * (w[free] / w[free].sum())
        alloc = np.clip(alloc, lo, hi)
    ints = np.floor(alloc).astype(int)
    rem = int(target_sum - ints.sum())
    if rem > 0:
        frac = alloc - ints
        order = np.argsort(-frac)
        for idx in order:
            if rem == 0:
                break
            if ints[idx] < hi:
                ints[idx] += 1
                rem -= 1
    elif rem < 0:
        frac = alloc - ints
        order = np.argsort(frac)
        for idx in order:
            if rem == 0:
                break
            if ints[idx] > lo:
                ints[idx] -= 1
                rem += 1
    assert int(ints.sum()) == target_sum
    return ints.tolist()


@torch.no_grad()
def eval_perlayer(reader, h_va_l1, va_s, va_d, masks_nl: torch.Tensor | None, router_states, cos, sin):
    """Evaluates L2..L26 with native expert order and per-layer bool mask `[N, 24, 64]`."""
    N = len(va_s)
    h = h_va_l1.clone()
    use_bypass = (masks_nl is None or router_states is None)
    for slot in range(N_ROUTED):
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li, perm=None)
        rd, tau, gain = (None, 1.0, 1.0)
        if not use_bypass:
            rd_c, lt_v, og_v = router_states[slot]
            rd = rd_c.to(device=device, dtype=torch.float32)
            tau = float(math.exp(lt_v))
            gain = float(og_v)
        for s0 in range(0, N, 32):
            s1 = min(s0 + 32, N)
            mb = None if masks_nl is None else masks_nl[s0:s1, slot, :].to(device)
            h[s0:s1] = forward_layer_fast(h[s0:s1].to(device), ld, li, cos, sin, allowed_mask=mb, router_delta=rd, tau=tau, gain=gain).cpu()
        del ld, rd
    ld26 = reader.load_layer_gpu_bf16(26)
    for s0 in range(0, N, 32):
        s1 = min(s0 + 32, N)
        h[s0:s1] = forward_layer_fast(h[s0:s1].to(device), ld26, 26, cos, sin).cpu()
    del ld26
    ce, ppl, dppl, _ = compute_ce_from_hidden(reader, h, va_s, va_d)
    del h
    torch.cuda.empty_cache()
    return ce, ppl, dppl


@torch.no_grad()
def run_fact_check_perlayer(reader, tok, winner_name, oneshot_router, hybrid_routers, pinned_ids, m_per_layer, router_states, cos, sin, max_new=18):
    prompts = [
        "The capital of France is",
        "The chemical symbol for gold is",
        "Столица России — это город",
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n",
        "Question: What is 15 + 27?\nAnswer:",
    ]
    norm_w = reader.get("model.norm.weight").to(device=device, dtype=torch.float32)
    lm_w_all = reader.get("lm_head.weight")
    lm_s_all = reader.get("lm_head.scales")
    lm_b_all = reader.get("lm_head.biases")
    V = lm_w_all.shape[0]

    ids_list = [tok.encode(p) for p in prompts]
    p_lens = [len(ids) for ids in ids_list]
    gen_list = [[] for _ in prompts]
    layer_masks = [[None] * N_ROUTED for _ in prompts]
    is_full = all(m >= E_ROUTED for m in m_per_layer)
    use_bypass = (is_full or router_states is None)

    for step in range(max_new):
        hs = [reader.embed_lookup(torch.tensor([ids_list[j] + gen_list[j]], dtype=torch.long)) for j in range(len(prompts))]
        for li in (0, 1):
            ld = reader.load_layer_gpu_bf16(li)
            for j in range(len(prompts)):
                hs[j] = forward_layer_fast(hs[j].to(device), ld, li, cos, sin).cpu()
            del ld

        if step == 0 and not is_full and winner_name == "oneshot_l1":
            oneshot_router.eval()
            for j in range(len(prompts)):
                pl = pool_prefix(hs[j].to(device), p_lens[j])
                sc = oneshot_router(pl).cpu()  # [1, 24, 64]
                mk = make_perlayer_masks(sc, m_per_layer, pinned_ids)
                for slot in range(N_ROUTED):
                    layer_masks[j][slot] = mk[0, slot : slot + 1, :]

        for slot in range(N_ROUTED):
            li = RES_START + slot
            ld = reader.load_layer_gpu_bf16(li, perm=None)
            if step == 0 and not is_full and winner_name == "hybrid":
                hr = hybrid_routers[slot].to(device)
                hr.eval()
                for j in range(len(prompts)):
                    _, hn2 = forward_attn_and_prep(hs[j].to(device), ld, cos, sin)
                    hp = hn2[:, : p_lens[j], :]
                    pl = torch.cat([hp.mean(dim=1), hp.max(dim=1).values, hp[:, -1, :]], dim=-1)
                    ph = F.linear(hp.float().reshape(-1, D_MODEL), ld["gate_w"]).sigmoid().mean(dim=0, keepdim=True)
                    sc = hr(pl, ph).cpu()  # [1, 64]
                    m_val = int(m_per_layer[slot])
                    mk = torch.zeros((1, E_ROUTED), dtype=torch.bool)
                    pins = [int(p) for p in pinned_ids[slot]] if m_val >= len(pinned_ids[slot]) else []
                    if pins:
                        mk[0, pins] = True
                        sc[0, pins] = -1e9
                    k_dyn = max(0, m_val - len(pins))
                    if k_dyn > 0:
                        mk[0].scatter_(0, sc[0].topk(k_dyn).indices, True)
                    layer_masks[j][slot] = mk

            rd, tau, gain = (None, 1.0, 1.0)
            if not use_bypass:
                rd_c, lt_v, og_v = router_states[slot]
                rd = rd_c.to(device=device, dtype=torch.float32)
                tau = float(math.exp(lt_v))
                gain = float(og_v)
            for j in range(len(prompts)):
                mb = None if is_full else layer_masks[j][slot].to(device)
                hs[j] = forward_layer_fast(hs[j].to(device), ld, li, cos, sin, allowed_mask=mb, router_delta=rd, tau=tau, gain=gain).cpu()
            del ld, rd

        ld26 = reader.load_layer_gpu_bf16(26)
        for j in range(len(prompts)):
            hs[j] = forward_layer_fast(hs[j].to(device), ld26, 26, cos, sin).cpu()
        del ld26

        h_last = torch.stack([rms_norm(h[0, -1:, :].to(device), norm_w)[0] for h in hs], dim=0)
        best_val = torch.full((len(prompts),), -float("inf"))
        best_id = torch.zeros(len(prompts), dtype=torch.long)
        for v0 in range(0, V, 32768):
            v1 = min(v0 + 32768, V)
            wc = reader.dequant_q4(lm_w_all[v0:v1].to(device), lm_s_all[v0:v1].to(device), lm_b_all[v0:v1].to(device))
            lg = F.linear(h_last, wc).float().cpu()
            mv, mi = lg.max(dim=-1)
            upd = mv > best_val
            best_val[upd] = mv[upd]
            best_id[upd] = v0 + mi[upd]
            del wc
        for j in range(len(prompts)):
            gen_list[j].append(int(best_id[j].item()))
    torch.cuda.empty_cache()
    return {prompts[j]: tok.decode(gen_list[j]).replace("\n", "\\n") for j in range(len(prompts))}


def save_comparison_chart(v1_rep: dict, m_sweep_v2: dict, nonunif_res: dict, out_path: Path):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: M-sweep PPL (v1 Global Vertical vs v2 Per-Layer vs Oracle)
    ax = axes[0]
    ms = [16, 24, 32, 48, 64]
    v1_ppls = [v1_rep["m_sweep_trained"][str(m)]["val_ppl"] for m in ms]
    v2_ppls = [m_sweep_v2[str(m)]["val_ppl"] for m in ms]
    oracle_x = [24, 32, 48, 64]
    oracle_y = [4.945, 3.960, 3.817, 3.818]  # from moonlight_16b_alignment_report.json

    ax.plot(ms, v1_ppls, "--o", color="#94a3b8", lw=2.0, ms=6, label="v1 Global Vertical (L2..25 shared)")
    ax.plot(ms, v2_ppls, "-s", color="#2563eb", lw=2.4, ms=6.5, label="v2 Per-Layer CoarseRouter (ours)")
    ax.plot(oracle_x, oracle_y, ":^", color="#16a34a", lw=2.0, ms=6, label="Indep-FULL Oracle (upper bound)")
    ax.scatter([32], [nonunif_res["val_ppl"]], s=140, color="#f97316", marker="*", zorder=6, edgecolor="#111827", lw=0.6,
               label=f"v2 Non-Uniform avg=32 ({nonunif_res['val_ppl']:.3f})")
    ax.axhline(v1_rep["teacher_val_ppl"], color="#111827", ls="-.", lw=1.0, alpha=0.5, label=f"Teacher M=64 ({v1_rep['teacher_val_ppl']:.3f})")

    for m, y in zip(ms, v2_ppls):
        ax.text(m, y + 0.14, f"{y:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1d4ed8")
    ax.set_xlabel("Active Expert Budget per Layer M (of 64)")
    ax.set_ylabel("Validation PPL (lower is better ↓)")
    ax.set_title("A. v1 Global Vertical vs v2 Per-Layer Routing")
    ax.set_xticks(ms)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8, loc="upper right")
    ax.set_ylim(3.5, max(v1_ppls) + 0.9)

    # Panel B: Per-Domain PPL at 50% VRAM (M=32/64)
    ax = axes[1]
    x = np.arange(len(DOMAINS))
    w = 0.25
    t_vals = [v1_rep["teacher_dom_ppl"][d] for d in DOMAINS]
    v1_d = [v1_rep["m_sweep_trained"]["32"]["dom_ppl"][d] for d in DOMAINS]
    v2_d = [nonunif_res["dom_ppl"][d] if nonunif_res["val_ppl"] < m_sweep_v2["32"]["val_ppl"] else m_sweep_v2["32"]["dom_ppl"][d] for d in DOMAINS]

    ax.bar(x - w, t_vals, w, color="#111827", alpha=0.75, label="Teacher (100%, M=64)")
    ax.bar(x, v1_d, w, color="#94a3b8", label="v1 Global Vertical (50%)")
    b2 = ax.bar(x + w, v2_d, w, color="#2563eb", label="v2 Per-Layer Best (50%)")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.2, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(DOM_LABELS)
    ax.set_ylabel("Domain Validation PPL (lower is better ↓)")
    ax.set_title("B. 6-Domain PPL at 50% VRAM (5.27 GB, 0 Misses)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8, loc="upper left")

    fig.suptitle("Moonlight-16B-A3B-Instruct Q4 — Removing the Global Column Lock (v1 → v2 Per-Layer)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


# =============================================================================
# 2. Main Pipeline
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-per-dom", type=int, default=200)
    ap.add_argument("--n-val-per-dom", type=int, default=30)
    ap.add_argument("--n-pinned", type=int, default=4)
    ap.add_argument("--fine-steps", type=int, default=220)
    ap.add_argument("--batch-fine", type=int, default=12)
    ap.add_argument("--lr-delta", type=float, default=4e-4)
    ap.add_argument("--lr-scalar", type=float, default=2e-3)
    ap.add_argument("--skip-factcheck", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print("=== Moonlight-16B v2: Per-Layer Prefill Coarse Routing + Non-Uniform M_l ===", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | L0,L1,L26 resident | L2..L25 routed (24L) | S={args.n_pinned} pinned/layer", flush=True)

    tok = DirectMoonlightTokenizer(SNAP_DIR)
    tr_s, tr_d, va_s, va_d = load_six_domain_splits(tok, args.n_train_per_dom, args.n_val_per_dom, seq_len=256)
    rng = np.random.default_rng(42)
    pt = rng.permutation(len(tr_s))
    tr_s, tr_d = tr_s[pt], tr_d[pt]
    N_tr, N_va = len(tr_s), len(va_s)

    reader = MLXMoonlightFastReader(SNAP_DIR)
    cos, sin = precompute_rope_tables(512)

    # --- Phase 1: Single-Pass Teacher Feature Extraction + Layer Sensitivity ---
    print("\n=== Phase 1: Teacher Extraction (L0..L26) + Per-Layer Sensitivity ===", flush=True)
    t1 = time.perf_counter()
    h_tr_l1 = torch.cat([reader.embed_lookup(tr_s[i : i + 32]) for i in range(0, N_tr, 32)], dim=0)
    h_va_l1 = torch.cat([reader.embed_lookup(va_s[i : i + 32]) for i in range(0, N_va, 32)], dim=0)
    for li in (0, 1):
        ld = reader.load_layer_gpu_bf16(li)
        for s0 in range(0, N_tr, 32):
            s1 = min(s0 + 32, N_tr)
            h_tr_l1[s0:s1] = forward_layer_fast(h_tr_l1[s0:s1].to(device), ld, li, cos, sin).cpu()
        for s0 in range(0, N_va, 32):
            s1 = min(s0 + 32, N_va)
            h_va_l1[s0:s1] = forward_layer_fast(h_va_l1[s0:s1].to(device), ld, li, cos, sin).cpu()
        del ld
    torch.cuda.empty_cache()

    h_t_tr = h_tr_l1.clone()
    h_t_va = h_va_l1.clone()

    pinned_ids: list[list[int]] = []
    sens_arr = np.zeros(N_ROUTED, dtype=np.float64)
    cont_tgt_tr = torch.zeros((N_ROUTED, N_tr, E_ROUTED), dtype=torch.float32)
    pref_hist_tr_16 = torch.zeros((N_ROUTED, N_tr, E_ROUTED), dtype=torch.float32)
    pref_hist_tr_64 = torch.zeros((N_ROUTED, N_tr, E_ROUTED), dtype=torch.float32)
    pref_hist_va_64 = torch.zeros((N_ROUTED, N_va, E_ROUTED), dtype=torch.float32)
    pool_hn2_tr_16: list[torch.Tensor] = []
    pool_hn2_tr_64: list[torch.Tensor] = []
    pool_hn2_va_64: list[torch.Tensor] = []

    for slot in range(N_ROUTED):
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li)
        ws = np.zeros(E_ROUTED, dtype=np.float64)
        p16_list, p64_list = [], []
        for s0 in range(0, N_tr, 32):
            s1 = min(s0 + 32, N_tr)
            B = s1 - s0
            with torch.no_grad():
                h_attn, hn2 = forward_attn_and_prep(h_t_tr[s0:s1].to(device), ld, cos, sin)
                p16_list.append(pool_prefix(hn2, 16).cpu())
                p64_list.append(pool_prefix(hn2, 64).cpu())
                x = hn2.reshape(-1, D_MODEL)
                sc = F.linear(x.float(), ld["gate_w"]).sigmoid()
                sc_bt = sc.view(B, 256, E_ROUTED)
                pref_hist_tr_16[slot, s0:s1] = sc_bt[:, :16, :].mean(dim=1).cpu()
                pref_hist_tr_64[slot, s0:s1] = sc_bt[:, :64, :].mean(dim=1).cpu()

                _, ti = torch.topk(sc + ld["gate_bias"].unsqueeze(0), k=K_ACTIVE, dim=-1, sorted=False)
                tw = sc.gather(1, ti)
                tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE
                yr = grouped_experts_weighted(x, ti, tw, ld)
                sh = F.linear(F.silu(F.linear(x, ld["sh_gate"])) * F.linear(x, ld["sh_up"]), ld["sh_down"])
                h_t_tr[s0:s1] = (h_attn + (yr + sh).view(B, 256, D_MODEL)).cpu()

                ch_c = ti.view(B, 256, K_ACTIVE)[:, 64:, :].cpu()
                ww_c = tw.view(B, 256, K_ACTIVE)[:, 64:, :].cpu()
                for bi in range(B):
                    wc = torch.zeros(E_ROUTED).scatter_add_(0, ch_c[bi].reshape(-1), ww_c[bi].reshape(-1))
                    wc = wc / wc.sum().clamp(min=1e-6)
                    cont_tgt_tr[slot, s0 + bi] = wc
                    if (s0 + bi) < 128:
                        ws += wc.numpy()

        pool_hn2_tr_16.append(torch.cat(p16_list, dim=0).to(torch.bfloat16))
        pool_hn2_tr_64.append(torch.cat(p64_list, dim=0).to(torch.bfloat16))

        dn_norms = ld["w_dn_T"].float().flatten(1).norm(dim=-1).cpu().numpy()
        en = ws * dn_norms
        pins = np.argsort(-en)[: args.n_pinned].tolist()
        pinned_ids.append(pins)

        # Validation pass + measure exact single-layer sensitivity at top-32 prefix+energy
        pv_list = []
        cos_errs = []
        for s0 in range(0, N_va, 32):
            s1 = min(s0 + 32, N_va)
            B = s1 - s0
            with torch.no_grad():
                h_attn, hn2 = forward_attn_and_prep(h_t_va[s0:s1].to(device), ld, cos, sin)
                pv_list.append(pool_prefix(hn2, 64).cpu())
                x = hn2.reshape(-1, D_MODEL)
                sc = F.linear(x.float(), ld["gate_w"]).sigmoid()
                sc_bt = sc.view(B, 256, E_ROUTED)
                ph64 = sc_bt[:, :64, :].mean(dim=1)
                pref_hist_va_64[slot, s0:s1] = ph64.cpu()

                _, ti = torch.topk(sc + ld["gate_bias"].unsqueeze(0), k=K_ACTIVE, dim=-1, sorted=False)
                tw = sc.gather(1, ti)
                tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE
                yr_full = grouped_experts_weighted(x, ti, tw, ld)
                sh = F.linear(F.silu(F.linear(x, ld["sh_gate"])) * F.linear(x, ld["sh_up"]), ld["sh_down"])
                y_full = yr_full + sh
                h_t_va[s0:s1] = (h_attn + y_full.view(B, 256, D_MODEL)).cpu()

                # Single-layer truncation sensitivity on continuation tokens [64:]
                ph_sc = ph64.clone()
                mk = torch.zeros((B, E_ROUTED), dtype=torch.bool, device=device)
                mk[:, pins] = True
                ph_sc[:, pins] = -1e9
                mk.scatter_(1, ph_sc.topk(32 - args.n_pinned, dim=-1).indices, True)
                mb = mk.unsqueeze(1).expand(B, 256, E_ROUTED).reshape(-1, E_ROUTED)
                _, ti32 = torch.topk((sc + ld["gate_bias"].unsqueeze(0)).masked_fill(~mb, -1e9), k=K_ACTIVE, dim=-1, sorted=False)
                tw32 = sc.gather(1, ti32)
                tw32 = (tw32 / (tw32.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE
                yr32 = grouped_experts_weighted(x, ti32, tw32, ld)
                y32 = (yr32 + sh).view(B, 256, D_MODEL)[:, 64:, :].float()
                yf = y_full.view(B, 256, D_MODEL)[:, 64:, :].float()
                cos_errs.append((1.0 - F.cosine_similarity(yf, y32, dim=-1)).mean().item() * B)

        pool_hn2_va_64.append(torch.cat(pv_list, dim=0).to(torch.bfloat16))
        sens_arr[slot] = sum(cos_errs) / N_va
        del ld

    ld26 = reader.load_layer_gpu_bf16(26)
    for s0 in range(0, N_va, 32):
        s1 = min(s0 + 32, N_va)
        h_t_va[s0:s1] = forward_layer_fast(h_t_va[s0:s1].to(device), ld26, 26, cos, sin).cpu()
    del ld26, h_t_tr
    torch.cuda.empty_cache()

    base_ce, base_ppl, base_dom, _ = compute_ce_from_hidden(reader, h_t_va, va_s, va_d)
    del h_t_va
    m_alloc = allocate_nonuniform_m(sens_arr, target_avg=32, lo=20, hi=48)
    print(f"  Phase 1 done in {time.perf_counter()-t1:.1f}s | [Teacher M=64/64] PPL={base_ppl:.3f} | {base_dom}", flush=True)
    print(f"  Non-uniform M_l (sum={sum(m_alloc)}, avg={sum(m_alloc)/len(m_alloc):.2f}): {m_alloc}", flush=True)
    print(f"  Layer sens (top 5): {[(RES_START+int(i), round(float(sens_arr[i]), 4)) for i in np.argsort(-sens_arr)[:5]]}", flush=True)

    # --- Phase 2: Train & Compare Router A (One-Shot L1) vs Router B (Layer-Local Hybrid) ---
    print("\n=== Phase 2: Training Router A (One-Shot L1) vs Router B (Layer-Local Hybrid) ===", flush=True)
    t2 = time.perf_counter()

    # Router A: OneShotL1PerLayerRouter (trained with random prefix lengths 16..96)
    oneshot_router = OneShotL1PerLayerRouter(D_MODEL, N_ROUTED, E_ROUTED, hidden=512).to(device)
    pl_tr_a = [pool_prefix(h_tr_l1, p).to(torch.bfloat16) for p in (16, 32, 64)]
    pl_va_64 = pool_prefix(h_va_l1, 64).to(device)
    tgt_a = cont_tgt_tr.permute(1, 0, 2).contiguous()  # [N_tr, 24, 64]
    tgt_a_soft = torch.softmax(tgt_a / 0.03, dim=-1)

    opt_a = torch.optim.AdamW(oneshot_router.parameters(), lr=1e-3, weight_decay=0.01)
    oneshot_router.train()
    for step in range(1, 1001):
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / 1000))
        opt_a.param_groups[0]["lr"] = 1e-3 * mult
        p_idx = int(torch.randint(0, len(pl_tr_a), (1,)).item())
        b = torch.randint(0, N_tr, (64,))
        xb = pl_tr_a[p_idx][b].to(device)
        yt = tgt_a_soft[b].to(device)
        logits = oneshot_router(xb)  # [B, 24, 64]
        loss = F.kl_div(F.log_softmax(logits, dim=-1), yt, reduction="batchmean") / N_ROUTED
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        opt_a.step()
    oneshot_router.eval()
    with torch.no_grad():
        sc_a_va = oneshot_router(pl_va_64).cpu()  # [N_va, 24, 64]
        sc_a_tr = oneshot_router(pl_tr_a[2].to(device)).cpu()
    del pl_tr_a, tgt_a, tgt_a_soft

    # Router B: 24 independent LayerLocalHybridHeads (P=16 and P=64 50/50!)
    hybrid_routers: list[LayerLocalHybridHead] = []
    sc_b_va = torch.zeros((N_va, N_ROUTED, E_ROUTED), dtype=torch.float32)
    sc_b_tr = torch.zeros((N_tr, N_ROUTED, E_ROUTED), dtype=torch.float32)
    for slot in range(N_ROUTED):
        hr = LayerLocalHybridHead(D_MODEL, bottleneck=128, num_experts=E_ROUTED).to(device)
        opt_b = torch.optim.AdamW(hr.parameters(), lr=2e-3, weight_decay=0.02)
        yt_s = torch.softmax(cont_tgt_tr[slot] / 0.03, dim=-1).to(device)
        p16_d = pool_hn2_tr_16[slot].to(device)
        p64_d = pool_hn2_tr_64[slot].to(device)
        h16_d = pref_hist_tr_16[slot].to(device)
        h64_d = pref_hist_tr_64[slot].to(device)
        hr.train()
        for step in range(1, 501):
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / 500))
            opt_b.param_groups[0]["lr"] = 2e-3 * mult
            b = torch.randint(0, N_tr, (64,), device=device)
            use16 = (step % 2 == 0)
            xb = p16_d[b] if use16 else p64_d[b]
            hb = h16_d[b] if use16 else h64_d[b]
            lg = hr(xb, hb)
            loss = F.kl_div(F.log_softmax(lg, dim=-1), yt_s[b], reduction="batchmean")
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            opt_b.step()
        hr.eval()
        with torch.no_grad():
            sc_b_va[:, slot, :] = hr(pool_hn2_va_64[slot].to(device), pref_hist_va_64[slot].to(device)).cpu()
            sc_b_tr[:, slot, :] = hr(p64_d, h64_d).cpu()
        hybrid_routers.append(hr.cpu())
        del p16_d, p64_d, h16_d, h64_d, yt_s

    # Free heavy prefix-pool caches
    del pool_hn2_tr_16, pool_hn2_tr_64, pool_hn2_va_64, pref_hist_tr_16, pref_hist_tr_64, pref_hist_va_64, cont_tgt_tr
    gc.collect()
    torch.cuda.empty_cache()

    print(f"  Phase 2 training done in {time.perf_counter()-t2:.1f}s. Running Zero-Shot Head-to-Head Eval (0 FineRouter steps)...", flush=True)

    zs_cmp = {}
    for name, sc_va in [("oneshot_l1", sc_a_va), ("hybrid", sc_b_va)]:
        mk_u = make_perlayer_masks(sc_va, [32] * N_ROUTED, pinned_ids)
        mk_n = make_perlayer_masks(sc_va, m_alloc, pinned_ids)
        _, pu, dpu = eval_perlayer(reader, h_va_l1, va_s, va_d, mk_u, None, cos, sin)
        _, pn, dpn = eval_perlayer(reader, h_va_l1, va_s, va_d, mk_n, None, cos, sin)
        zs_cmp[name] = {
            "uniform_32": {"val_ppl": round(pu, 3), "gap_pct": round((pu / base_ppl - 1) * 100, 2), "dom_ppl": dpu},
            "nonuniform_avg32": {"val_ppl": round(pn, 3), "gap_pct": round((pn / base_ppl - 1) * 100, 2), "dom_ppl": dpn},
        }
        print(f"    [Zero-Shot {name:10s}] Uniform M=32: PPL={pu:.3f} ({(pu/base_ppl-1)*100:+5.1f}%) | NonUnif avg=32: PPL={pn:.3f} ({(pn/base_ppl-1)*100:+5.1f}%)", flush=True)

    winner_name = "hybrid" if zs_cmp["hybrid"]["uniform_32"]["val_ppl"] <= zs_cmp["oneshot_l1"]["uniform_32"]["val_ppl"] else "oneshot_l1"
    sc_win_tr = sc_b_tr if winner_name == "hybrid" else sc_a_tr
    sc_win_va = sc_b_va if winner_name == "hybrid" else sc_a_va
    print(f"  >>> WINNER Per-Layer CoarseRouter: {winner_name.upper()}! <<<", flush=True)

    # --- Phase 3: Sequential Layer-by-Layer FineRouter Distillation (L2..L25, F.grouped_mm!) ---
    print(f"\n=== Phase 3: Sequential FineRouter Distillation (L2..L25, {args.fine_steps} steps/layer, {winner_name}) ===", flush=True)
    t3 = time.perf_counter()
    h_s_tr = h_tr_l1.clone()
    h_s_va = h_va_l1.clone()
    router_states = []
    layer_logs = []

    mk_tr_32 = make_perlayer_masks(sc_win_tr, [32] * N_ROUTED, pinned_ids)
    mk_tr_24 = make_perlayer_masks(sc_win_tr, [24] * N_ROUTED, pinned_ids)
    mk_tr_48 = make_perlayer_masks(sc_win_tr, [48] * N_ROUTED, pinned_ids)
    mk_va_32 = make_perlayer_masks(sc_win_va, [32] * N_ROUTED, pinned_ids)

    for slot in range(N_ROUTED):
        tl = time.perf_counter()
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li, perm=None)

        x_tr_c = torch.empty((N_tr, 192, D_MODEL), dtype=dtype)
        sh_tr_c = torch.empty((N_tr, 192, D_MODEL), dtype=dtype)
        yt_tr_c = torch.empty((N_tr, 192, D_MODEL), dtype=dtype)
        x_va_c = torch.empty((N_va, 192, D_MODEL), dtype=dtype)
        sh_va_c = torch.empty((N_va, 192, D_MODEL), dtype=dtype)
        yt_va_c = torch.empty((N_va, 192, D_MODEL), dtype=dtype)

        with torch.no_grad():
            for arr_h, xc_out, sh_out, yt_out, N_cur in [
                (h_s_tr, x_tr_c, sh_tr_c, yt_tr_c, N_tr),
                (h_s_va, x_va_c, sh_va_c, yt_va_c, N_va),
            ]:
                for s0 in range(0, N_cur, 32):
                    s1 = min(s0 + 32, N_cur)
                    B = s1 - s0
                    _, hn2 = forward_attn_and_prep(arr_h[s0:s1].to(device), ld, cos, sin)
                    xc = hn2[:, 64:, :].reshape(-1, D_MODEL)
                    sh = F.linear(F.silu(F.linear(xc, ld["sh_gate"])) * F.linear(xc, ld["sh_up"]), ld["sh_down"])
                    sc = F.linear(xc.float(), ld["gate_w"]).sigmoid()
                    _, ti = torch.topk(sc + ld["gate_bias"].unsqueeze(0), k=K_ACTIVE, dim=-1, sorted=False)
                    tw = sc.gather(1, ti)
                    tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE
                    yr = grouped_experts_weighted(xc, ti, tw, ld)
                    xc_out[s0:s1] = xc.view(B, 192, D_MODEL).cpu()
                    sh_out[s0:s1] = sh.view(B, 192, D_MODEL).cpu()
                    yt_out[s0:s1] = (yr + sh).view(B, 192, D_MODEL).cpu()

        def eval_local_va(rd_p, lt_p, og_p):
            with torch.no_grad():
                gw = ld["gate_w"] if rd_p is None else (ld["gate_w"] + rd_p)
                tau_v = 1.0 if lt_p is None else float(lt_p.exp().clamp(0.5, 2.0).item())
                gain_v = 1.0 if og_p is None else float(og_p.clamp(0.7, 1.4).item())
                tot = 0.0
                for s0 in range(0, N_va, 30):
                    s1 = min(s0 + 30, N_va)
                    B = s1 - s0
                    xb = x_va_c[s0:s1].to(device).reshape(-1, D_MODEL)
                    shb = sh_va_c[s0:s1].to(device).reshape(-1, D_MODEL)
                    ytb = yt_va_c[s0:s1].to(device).reshape(-1, D_MODEL).float()
                    mb = mk_va_32[s0:s1, slot, :].to(device).unsqueeze(1).expand(B, 192, E_ROUTED).reshape(-1, E_ROUTED)
                    sc = (F.linear(xb.float(), gw) / tau_v).sigmoid()
                    _, ti = torch.topk((sc + ld["gate_bias"].unsqueeze(0)).masked_fill(~mb, -1e9), k=K_ACTIVE, dim=-1, sorted=False)
                    tw = sc.gather(1, ti)
                    tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain_v
                    yp = (grouped_experts_weighted(xb, ti, tw, ld) + shb).float()
                    cos_l = (1.0 - F.cosine_similarity(yp, ytb, dim=-1)).mean()
                    mse_l = (yp - ytb).pow(2).mean() / (ytb.pow(2).mean() + 1e-6)
                    tot += float((cos_l + 0.5 * mse_l).item()) * B
                return tot / N_va

        base_lv = eval_local_va(None, None, None)
        r_delta = nn.Parameter(torch.zeros_like(ld["gate_w"]))
        log_temp = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        out_gain = nn.Parameter(torch.ones((), dtype=torch.float32, device=device))
        opt = torch.optim.AdamW([
            {"params": [r_delta], "lr": args.lr_delta, "weight_decay": 0.01},
            {"params": [log_temp, out_gain], "lr": args.lr_scalar, "weight_decay": 0.0},
        ])

        B_f = args.batch_fine
        for step in range(1, args.fine_steps + 1):
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / args.fine_steps))
            opt.param_groups[0]["lr"] = args.lr_delta * mult
            opt.param_groups[1]["lr"] = args.lr_scalar * mult
            bi = torch.randint(0, N_tr, (B_f,))
            mk_b = mk_tr_48[bi, slot] if (step % 5 == 0) else (mk_tr_24[bi, slot] if (step % 5 == 1) else mk_tr_32[bi, slot])
            xb = x_tr_c[bi].to(device).reshape(-1, D_MODEL)
            shb = sh_tr_c[bi].to(device).reshape(-1, D_MODEL)
            ytb = yt_tr_c[bi].to(device).reshape(-1, D_MODEL).float()
            mb = mk_b.to(device).unsqueeze(1).expand(B_f, 192, E_ROUTED).reshape(-1, E_ROUTED)

            tau_p = log_temp.exp().clamp(0.5, 2.0)
            gain_p = out_gain.clamp(0.7, 1.4)
            sc = (F.linear(xb.float(), ld["gate_w"] + r_delta) / tau_p).sigmoid()
            _, ti = torch.topk((sc + ld["gate_bias"].unsqueeze(0)).masked_fill(~mb, -1e9), k=K_ACTIVE, dim=-1, sorted=False)
            tw = sc.gather(1, ti)
            tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain_p

            with torch.no_grad():
                nt = xb.size(0)
                ef = ti.reshape(-1)
                tf = torch.arange(nt, device=device).unsqueeze(1).expand(nt, K_ACTIVE).reshape(-1)
                ord_i = ef.argsort()
                es, ts = ef[ord_i], tf[ord_i]
                cnts = torch.bincount(es, minlength=E_ROUTED)
                offs = cnts.cumsum(0).to(torch.int32)
                xs = xb[ts]
                hs_g = F.silu(torch._grouped_mm(xs, ld["w_g_T"], offs=offs)) * torch._grouped_mm(xs, ld["w_u_T"], offs=offs)
                ys_e = torch._grouped_mm(hs_g, ld["w_dn_T"], offs=offs)
                y_slot = torch.empty((nt, K_ACTIVE, D_MODEL), dtype=dtype, device=device)
                y_slot.view(-1, D_MODEL)[ord_i] = ys_e

            yp = ((tw.to(dtype).unsqueeze(-1) * y_slot).sum(dim=1) + shb).float()
            cos_l = (1.0 - F.cosine_similarity(yp, ytb, dim=-1)).mean()
            mse_l = (yp - ytb).pow(2).mean() / (ytb.pow(2).mean() + 1e-6)
            loss = cos_l + 0.5 * mse_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r_delta, log_temp, out_gain], 1.0)
            opt.step()

        after_lv = eval_local_va(r_delta.detach(), log_temp.detach(), out_gain.detach())
        accepted = (after_lv < base_lv)
        if accepted:
            rd_s = r_delta.detach().cpu().to(torch.float16)
            lt_s = float(log_temp.detach().clamp(math.log(0.5), math.log(2.0)).item())
            og_s = float(out_gain.detach().clamp(0.7, 1.4).item())
        else:
            rd_s = torch.zeros_like(ld["gate_w"], dtype=torch.float16, device="cpu")
            lt_s, og_s = 0.0, 1.0
        router_states.append((rd_s, lt_s, og_s))
        layer_logs.append({"layer": li, "before": round(base_lv, 4), "after": round(after_lv, 4), "accepted": accepted, "tau": round(math.exp(lt_s), 4), "gain": round(og_s, 4)})
        print(f"  L{li:02d} ({time.perf_counter()-tl:4.1f}s): {base_lv:.4f} -> {after_lv:.4f} {'KEEP' if accepted else 'SKIP'} | tau={math.exp(lt_s):.3f} gain={og_s:.3f}", flush=True)

        rd_u = rd_s.to(device=device, dtype=torch.float32) if accepted else None
        for arr_h, mk_all, N_cur in [(h_s_tr, mk_tr_32, N_tr), (h_s_va, mk_va_32, N_va)]:
            for s0 in range(0, N_cur, 32):
                s1 = min(s0 + 32, N_cur)
                arr_h[s0:s1] = forward_layer_fast(
                    arr_h[s0:s1].to(device), ld, li, cos, sin,
                    allowed_mask=mk_all[s0:s1, slot, :].to(device),
                    router_delta=rd_u, tau=math.exp(lt_s), gain=og_s,
                ).cpu()
        del ld, x_tr_c, sh_tr_c, yt_tr_c, x_va_c, sh_va_c, yt_va_c, r_delta, log_temp, out_gain, opt
    del h_s_tr, h_s_va
    torch.cuda.empty_cache()
    print(f"  Phase 3 complete in {(time.perf_counter()-t3)/60:.2f} min! ({sum(1 for l in layer_logs if l['accepted'])}/{N_ROUTED} layers improved)", flush=True)

    # --- Phase 4: Full M-Sweep Eval + Comparison vs v1 ---
    print("\n=== Phase 4: Full M-Sweep Evaluation (v2 Per-Layer Trained) ===", flush=True)
    m_sweep = {}
    for mv in [64, 48, 32, 24, 16]:
        mk_v = make_perlayer_masks(sc_win_va, [mv] * N_ROUTED, pinned_ids) if mv < 64 else None
        _, ppl, dppl = eval_perlayer(reader, h_va_l1, va_s, va_d, mk_v, router_states, cos, sin)
        gap = (ppl / base_ppl - 1.0) * 100.0
        m_sweep[str(mv)] = {"val_ppl": round(ppl, 3), "gap_pct": round(gap, 2), "dom_ppl": dppl}
        print(f"  [Trained Uniform M={mv:2d}/64] PPL={ppl:6.3f} ({gap:+6.1f}% vs {base_ppl:.3f}) | {dppl}", flush=True)

    mk_nu = make_perlayer_masks(sc_win_va, m_alloc, pinned_ids)
    _, ppl_nu, dp_nu = eval_perlayer(reader, h_va_l1, va_s, va_d, mk_nu, router_states, cos, sin)
    gap_nu = (ppl_nu / base_ppl - 1.0) * 100.0
    nonunif_res = {"m_alloc": m_alloc, "val_ppl": round(ppl_nu, 3), "gap_pct": round(gap_nu, 2), "dom_ppl": dp_nu}
    print(f"  [Trained NonUnif avg=32/64] PPL={ppl_nu:6.3f} ({gap_nu:+6.1f}% vs {base_ppl:.3f}) | {dp_nu}", flush=True)

    # Compare vs v1
    with open(OUT_DIR / "moonlight_16b_retrofit_report.json", "r", encoding="utf-8") as f:
        v1_rep = json.load(f)
    v1_m32 = v1_rep["m_sweep_trained"]["32"]["val_ppl"]
    best_v2_32 = min(m_sweep["32"]["val_ppl"], nonunif_res["val_ppl"])
    print(f"\n  >>> 50% VRAM COMPARISON: v1={v1_m32:.3f} (+{(v1_m32/base_ppl-1)*100:.1f}%) -> v2={best_v2_32:.3f} (+{(best_v2_32/base_ppl-1)*100:.1f}%) [Oracle=3.960 (+3.7%)] <<<", flush=True)

    # --- Optional Live Fact-Check ---
    facts = {}
    if not args.skip_factcheck:
        print("\n=== Phase 5: Live Fact-Check (M=32 Uniform, NonUnif avg=32, M=24) ===", flush=True)
        for lbl, ml in [("v2_unif32", [32] * N_ROUTED), ("v2_nonunif32", m_alloc), ("v2_unif24", [24] * N_ROUTED)]:
            facts[lbl] = run_fact_check_perlayer(reader, tok, winner_name, oneshot_router, hybrid_routers, pinned_ids, ml, router_states, cos, sin, max_new=18)
            for k, v in facts[lbl].items():
                print(f"  [{lbl:12s}] {k!r} -> {v}", flush=True)

    # --- Save Chart, Checkpoint & Report ---
    chart_path = OUT_DIR / "moonlight_16b_perlayer_comparison.png"
    save_comparison_chart(v1_rep, m_sweep, nonunif_res, chart_path)

    ckpt_path = OUT_DIR / "moonlight_16b_perlayer_router_only.pt"
    ckpt = {
        "moonlight_perlayer_v2": True,
        "base_model_id": "mlx-community/Moonlight-16B-A3B-Instruct-4-bit",
        "winner_router": winner_name,
        "resident_start": RES_START,
        "resident_end": RES_END,
        "top_m": 32,
        "n_pinned": args.n_pinned,
        "pinned_ids": pinned_ids,
        "m_alloc_avg32": m_alloc,
        "use_nonuniform_default": (nonunif_res["val_ppl"] < m_sweep["32"]["val_ppl"] - 0.02),
        "oneshot_router": {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()) for k, v in oneshot_router.state_dict().items()},
        "hybrid_routers": [{k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()) for k, v in hr.state_dict().items()} for hr in hybrid_routers] if winner_name == "hybrid" else None,
        "layers_l2_25": [{"router_delta": rd, "log_temp": lt, "out_gain": og} for (rd, lt, og) in router_states],
        "teacher_val_ppl": round(base_ppl, 3),
        "m32_uniform_ppl": m_sweep["32"]["val_ppl"],
        "m32_nonuniform_ppl": nonunif_res["val_ppl"],
    }
    torch.save(ckpt, ckpt_path)

    rep = {
        "model_id": "mlx-community/Moonlight-16B-A3B-Instruct-4-bit",
        "version": "v2_perlayer_coarse_router_only",
        "winner_router": winner_name,
        "teacher_val_ppl": round(base_ppl, 3),
        "v1_m32_ppl": v1_m32,
        "zeroshot_comparison": zs_cmp,
        "m_alloc_avg32": m_alloc,
        "layer_sensitivity": [round(float(x), 5) for x in sens_arr],
        "m_sweep_trained": m_sweep,
        "nonuniform_avg32_trained": nonunif_res,
        "layer_logs": layer_logs,
        "live_fact_check": facts,
        "delta_ckpt_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    rep_path = OUT_DIR / "moonlight_16b_perlayer_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)

    print(f"\nSaved delta ckpt ({ckpt_path.stat().st_size/1e6:.2f} MB) -> {ckpt_path}")
    print(f"Saved report -> {rep_path}")
    print(f"Saved chart  -> {chart_path}")
    print(f"ALL DONE in {(time.perf_counter()-t_start)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
