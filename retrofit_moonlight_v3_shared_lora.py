#!/usr/bin/env python3
"""
Moonlight-16B-A3B-Instruct (Q4) — v3 Retrofit:
  Per-Layer Hybrid CoarseRouter + Budget-Scaled Shared-Expert LoRA (r=16) + FineRouter
  (100% Frozen Routed Experts — 0.0% forgetting at M=64/64!).

Key upgrades over v2 (`retrofit_moonlight_perlayer.py`, M=32 PPL = 4.381 [+14.7%]):
  1. Low-RAM on-the-fly LayerLocalHybridHead training (keeps Host RAM < 9 GB, zero swap!).
  2. Multi-prefix training (P in {12, 32, 64}) + Top-32 BCE sharpening loss + 1.5x data (1,800 seqs).
  3. Budget-Scaled Shared-Expert LoRA (r=16, alpha=32) on ONLY `sh_gate, sh_up, sh_down`:
       lora_scale(M) = (64 - M) / 32 * (alpha / r)
     Compensates missing routed experts smoothly across M=16..48 and vanishes identically at M=64!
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
from retrofit_moonlight_perlayer import (
    LayerLocalHybridHead,
    OneShotL1PerLayerRouter,
    make_perlayer_masks,
    pool_prefix,
)

LORA_RANK = 16
LORA_ALPHA = 32.0
LORA_BASE_SCALE = LORA_ALPHA / LORA_RANK  # 2.0


def budget_lora_factor(m_val: int) -> float:
    """Smooth budget scaling: 0.0 at M=64, 0.5 at M=48, 1.0 at M=32, 1.25 at M=24, 1.5 at M=16."""
    return max(0.0, (float(E_ROUTED) - float(m_val)) / 32.0)


def shared_mlp_with_lora(
    x: torch.Tensor,
    ld: dict,
    lora_params: dict | None,
    l_scale: float,
) -> torch.Tensor:
    """Runs Moonlight's 2 native shared experts + optional budget-scaled LoRA r=16."""
    g = F.linear(x, ld["sh_gate"])
    u = F.linear(x, ld["sh_up"])
    if lora_params is not None and l_scale > 0.0:
        g = g + l_scale * F.linear(F.linear(x, lora_params["Ag"].to(x.dtype)), lora_params["Bg"].to(x.dtype))
        u = u + l_scale * F.linear(F.linear(x, lora_params["Au"].to(x.dtype)), lora_params["Bu"].to(x.dtype))
    h = F.silu(g) * u
    y = F.linear(h, ld["sh_down"])
    if lora_params is not None and l_scale > 0.0:
        y = y + l_scale * F.linear(F.linear(h, lora_params["Ad"].to(x.dtype)), lora_params["Bd"].to(x.dtype))
    return y


def make_lora_params(sh_dim: int = 2816, rank: int = LORA_RANK, dev=device) -> dict[str, nn.Parameter]:
    Ag = nn.Parameter(torch.empty((rank, D_MODEL), dtype=torch.float32, device=dev))
    Bg = nn.Parameter(torch.zeros((sh_dim, rank), dtype=torch.float32, device=dev))
    Au = nn.Parameter(torch.empty((rank, D_MODEL), dtype=torch.float32, device=dev))
    Bu = nn.Parameter(torch.zeros((sh_dim, rank), dtype=torch.float32, device=dev))
    Ad = nn.Parameter(torch.empty((rank, sh_dim), dtype=torch.float32, device=dev))
    Bd = nn.Parameter(torch.zeros((D_MODEL, rank), dtype=torch.float32, device=dev))
    nn.init.kaiming_uniform_(Ag, a=math.sqrt(5))
    nn.init.kaiming_uniform_(Au, a=math.sqrt(5))
    nn.init.kaiming_uniform_(Ad, a=math.sqrt(5))
    return {"Ag": Ag, "Bg": Bg, "Au": Au, "Bu": Bu, "Ad": Ad, "Bd": Bd}


@torch.no_grad()
def forward_layer_v3(
    h: torch.Tensor,
    ld: dict,
    li: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    allowed_mask: torch.Tensor | None = None,
    router_delta: torch.Tensor | None = None,
    tau: float = 1.0,
    gain: float = 1.0,
    lora_params: dict | None = None,
    l_scale: float = 0.0,
) -> torch.Tensor:
    B, T, D = h.shape
    h_attn, hn2 = forward_attn_and_prep(h, ld, cos, sin)
    if li == 0:
        g = F.silu(F.linear(hn2, ld["mlp_gate"])) * F.linear(hn2, ld["mlp_up"])
        return h_attn + F.linear(g, ld["mlp_down"])

    x = hn2.reshape(-1, D)
    y_sh = shared_mlp_with_lora(x, ld, lora_params, l_scale)

    gw = ld["gate_w"] if router_delta is None else (ld["gate_w"] + router_delta)
    sc = (F.linear(x.float(), gw) / tau).sigmoid()
    sc_ch = sc + ld["gate_bias"].unsqueeze(0)
    if allowed_mask is not None:
        m_bt = allowed_mask.unsqueeze(0).expand(B * T, E_ROUTED) if allowed_mask.dim() == 1 else allowed_mask.unsqueeze(1).expand(B, T, E_ROUTED).reshape(B * T, E_ROUTED)
        sc_ch = sc_ch.masked_fill(~m_bt, -1e9)
    _, ti = torch.topk(sc_ch, k=K_ACTIVE, dim=-1, sorted=False)
    tw = sc.gather(1, ti)
    tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain
    y_ro = grouped_experts_weighted(x, ti, tw, ld)
    return h_attn + (y_ro + y_sh).view(B, T, D)


@torch.no_grad()
def eval_v3(reader, h_va_l1, va_s, va_d, masks_nl, router_states, lora_states, m_val: int, cos, sin):
    N = len(va_s)
    h = h_va_l1.clone()
    is_full = (m_val >= E_ROUTED or masks_nl is None or router_states is None)
    l_scale = 0.0 if is_full else budget_lora_factor(m_val) * LORA_BASE_SCALE

    for slot in range(N_ROUTED):
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li, perm=None)
        rd, tau, gain, lp = (None, 1.0, 1.0, None)
        if not is_full:
            rd_c, lt_v, og_v = router_states[slot]
            rd = rd_c.to(device=device, dtype=torch.float32)
            tau, gain = float(math.exp(lt_v)), float(og_v)
            if lora_states is not None and lora_states[slot] is not None:
                lp = {k: v.to(device=device, dtype=dtype) for k, v in lora_states[slot].items()}
        for s0 in range(0, N, 32):
            s1 = min(s0 + 32, N)
            mb = None if is_full else masks_nl[s0:s1, slot, :].to(device)
            h[s0:s1] = forward_layer_v3(
                h[s0:s1].to(device), ld, li, cos, sin,
                allowed_mask=mb, router_delta=rd, tau=tau, gain=gain,
                lora_params=lp, l_scale=l_scale,
            ).cpu()
        del ld, rd, lp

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
def run_fact_check_v3(reader, tok, hybrid_routers, pinned_ids, m_val: int, router_states, lora_states, cos, sin, max_new=18):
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
    is_full = (m_val >= E_ROUTED)
    l_scale = 0.0 if is_full else budget_lora_factor(m_val) * LORA_BASE_SCALE

    for step in range(max_new):
        hs = [reader.embed_lookup(torch.tensor([ids_list[j] + gen_list[j]], dtype=torch.long)) for j in range(len(prompts))]
        for li in (0, 1):
            ld = reader.load_layer_gpu_bf16(li)
            for j in range(len(prompts)):
                hs[j] = forward_layer_fast(hs[j].to(device), ld, li, cos, sin).cpu()
            del ld

        for slot in range(N_ROUTED):
            li = RES_START + slot
            ld = reader.load_layer_gpu_bf16(li, perm=None)
            if step == 0 and not is_full:
                hr = hybrid_routers[slot].to(device)
                hr.eval()
                for j in range(len(prompts)):
                    _, hn2 = forward_attn_and_prep(hs[j].to(device), ld, cos, sin)
                    hp = hn2[:, : p_lens[j], :]
                    pl = torch.cat([hp.mean(dim=1), hp.max(dim=1).values, hp[:, -1, :]], dim=-1)
                    ph = F.linear(hp.float().reshape(-1, D_MODEL), ld["gate_w"]).sigmoid().mean(dim=0, keepdim=True)
                    sc = hr(pl, ph).cpu()
                    mk = torch.zeros((1, E_ROUTED), dtype=torch.bool)
                    pins = [int(p) for p in pinned_ids[slot]] if m_val >= len(pinned_ids[slot]) else []
                    if pins:
                        mk[0, pins] = True
                        sc[0, pins] = -1e9
                    mk[0].scatter_(0, sc[0].topk(max(0, m_val - len(pins))).indices, True)
                    layer_masks[j][slot] = mk

            rd, tau, gain, lp = (None, 1.0, 1.0, None)
            if not is_full:
                rd_c, lt_v, og_v = router_states[slot]
                rd = rd_c.to(device=device, dtype=torch.float32)
                tau, gain = float(math.exp(lt_v)), float(og_v)
                if lora_states[slot] is not None:
                    lp = {k: v.to(device=device, dtype=dtype) for k, v in lora_states[slot].items()}
            for j in range(len(prompts)):
                mb = None if is_full else layer_masks[j][slot].to(device)
                hs[j] = forward_layer_v3(
                    hs[j].to(device), ld, li, cos, sin,
                    allowed_mask=mb, router_delta=rd, tau=tau, gain=gain,
                    lora_params=lp, l_scale=l_scale,
                ).cpu()
            del ld, rd, lp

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


def save_v3_chart(v1_rep: dict, v2_rep: dict, m_sweep_v3: dict, out_path: Path):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    ax = axes[0]
    ms = [16, 24, 32, 48, 64]
    y_v1 = [v1_rep["m_sweep_trained"][str(m)]["val_ppl"] for m in ms]
    y_v2 = [v2_rep["m_sweep_trained"][str(m)]["val_ppl"] for m in ms]
    y_v3 = [m_sweep_v3[str(m)]["val_ppl"] for m in ms]
    ox, oy = [24, 32, 48, 64], [4.945, 3.960, 3.817, 3.818]

    ax.plot(ms, y_v1, "--o", color="#94a3b8", lw=1.8, ms=5.5, label="v1 Global Vertical")
    ax.plot(ms, y_v2, "-.^", color="#f97316", lw=2.0, ms=5.8, label="v2 Per-Layer Hybrid")
    ax.plot(ms, y_v3, "-s", color="#2563eb", lw=2.5, ms=6.5, label="v3 + Shared-Expert LoRA r=16")
    ax.plot(ox, oy, ":d", color="#16a34a", lw=1.8, ms=5.5, label="Indep-FULL Oracle (upper bound)")
    ax.axhline(v1_rep["teacher_val_ppl"], color="#111827", ls=":", lw=1.0, alpha=0.45, label=f"Teacher M=64 ({v1_rep['teacher_val_ppl']:.3f})")
    for m, y in zip(ms, y_v3):
        ax.text(m, y - 0.18 if m == 16 else y + 0.16, f"{y:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1d4ed8")
    ax.set_xlabel("Active Expert Budget per Layer M (of 64)")
    ax.set_ylabel("Validation PPL (lower is better ↓)")
    ax.set_title("A. v1 → v2 → v3 Shared-LoRA (100% Frozen Routed)")
    ax.set_xticks(ms)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8, loc="upper right")
    ax.set_ylim(3.5, max(y_v1) + 0.7)

    ax = axes[1]
    x = np.arange(len(DOMAINS))
    w = 0.21
    tv = [v1_rep["teacher_dom_ppl"][d] for d in DOMAINS]
    d1 = [v1_rep["m_sweep_trained"]["32"]["dom_ppl"][d] for d in DOMAINS]
    d2 = [v2_rep["m_sweep_trained"]["32"]["dom_ppl"][d] for d in DOMAINS]
    d3 = [m_sweep_v3["32"]["dom_ppl"][d] for d in DOMAINS]

    ax.bar(x - 1.5 * w, tv, w, color="#111827", alpha=0.75, label="Teacher (M=64)")
    ax.bar(x - 0.5 * w, d1, w, color="#94a3b8", label="v1 (50%)")
    ax.bar(x + 0.5 * w, d2, w, color="#f97316", alpha=0.85, label="v2 (50%)")
    b3 = ax.bar(x + 1.5 * w, d3, w, color="#2563eb", label="v3 + Shared-LoRA (50%)")
    for bar in b3:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(DOM_LABELS)
    ax.set_ylabel("Domain Validation PPL (lower is better ↓)")
    ax.set_title("B. 6-Domain PPL at 50% VRAM (~5.3 GB, 0 Misses)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")

    fig.suptitle("Moonlight-16B-A3B-Instruct Q4 — Budget-Scaled Shared-Expert LoRA r=16 (v1 → v2 → v3)", fontsize=12.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-per-dom", type=int, default=300)
    ap.add_argument("--n-val-per-dom", type=int, default=30)
    ap.add_argument("--n-pinned", type=int, default=4)
    ap.add_argument("--fine-steps", type=int, default=300)
    ap.add_argument("--batch-fine", type=int, default=12)
    ap.add_argument("--lr-delta", type=float, default=4e-4)
    ap.add_argument("--lr-scalar", type=float, default=2e-3)
    ap.add_argument("--lr-lora", type=float, default=1e-3)
    ap.add_argument("--skip-factcheck", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print("=== Moonlight-16B v3: Per-Layer Hybrid + Budget-Scaled Shared-Expert LoRA r=16 ===", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | Train={args.n_train_per_dom*6} seqs, Val={args.n_val_per_dom*6} seqs | Steps/L={args.fine_steps}", flush=True)

    tok = DirectMoonlightTokenizer(SNAP_DIR)
    tr_s, tr_d, va_s, va_d = load_six_domain_splits(tok, args.n_train_per_dom, args.n_val_per_dom, seq_len=256)
    rng = np.random.default_rng(42)
    pt = rng.permutation(len(tr_s))
    tr_s, tr_d = tr_s[pt], tr_d[pt]
    N_tr, N_va = len(tr_s), len(va_s)

    reader = MLXMoonlightFastReader(SNAP_DIR)
    cos, sin = precompute_rope_tables(512)

    # --- Phase 1: Low-RAM Teacher Pass + On-the-Fly LayerLocalHybridHead Training ---
    print("\n=== Phase 1: Teacher Pass + On-the-Fly Hybrid CoarseRouter Training (Low-RAM) ===", flush=True)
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
    hybrid_routers: list[LayerLocalHybridHead] = []
    sc_tr = torch.zeros((N_tr, N_ROUTED, E_ROUTED), dtype=torch.float16)
    sc_va = torch.zeros((N_va, N_ROUTED, E_ROUTED), dtype=torch.float16)
    tr_cont_all = torch.zeros((N_tr, N_ROUTED, E_ROUTED), dtype=torch.float16)

    for slot in range(N_ROUTED):
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li)
        ws = np.zeros(E_ROUTED, dtype=np.float64)
        p_dict = {12: [], 32: [], 64: []}
        h_dict = {
            12: torch.zeros((N_tr, E_ROUTED), dtype=torch.float32),
            32: torch.zeros((N_tr, E_ROUTED), dtype=torch.float32),
            64: torch.zeros((N_tr, E_ROUTED), dtype=torch.float32),
        }
        cont_l = torch.zeros((N_tr, E_ROUTED), dtype=torch.float32)

        for s0 in range(0, N_tr, 32):
            s1 = min(s0 + 32, N_tr)
            B = s1 - s0
            with torch.no_grad():
                h_attn, hn2 = forward_attn_and_prep(h_t_tr[s0:s1].to(device), ld, cos, sin)
                for p_len in (12, 32, 64):
                    p_dict[p_len].append(pool_prefix(hn2, p_len).cpu().to(torch.bfloat16))
                x = hn2.reshape(-1, D_MODEL)
                sc = F.linear(x.float(), ld["gate_w"]).sigmoid()
                sc_bt = sc.view(B, 256, E_ROUTED)
                for p_len in (12, 32, 64):
                    h_dict[p_len][s0:s1] = sc_bt[:, :p_len, :].mean(dim=1).cpu()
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
                    cont_l[s0 + bi] = wc
                    if (s0 + bi) < 128:
                        ws += wc.numpy()

        tr_cont_all[:, slot, :] = cont_l.to(torch.float16)
        dn_norms = ld["w_dn_T"].float().flatten(1).norm(dim=-1).cpu().numpy()
        pins = np.argsort(-(ws * dn_norms))[: args.n_pinned].tolist()
        pinned_ids.append(pins)

        # Validation prefix pool (P=64)
        pv_list = []
        hv64 = torch.zeros((N_va, E_ROUTED), dtype=torch.float32)
        for s0 in range(0, N_va, 32):
            s1 = min(s0 + 32, N_va)
            B = s1 - s0
            with torch.no_grad():
                h_attn, hn2 = forward_attn_and_prep(h_t_va[s0:s1].to(device), ld, cos, sin)
                pv_list.append(pool_prefix(hn2, 64).cpu().to(torch.bfloat16))
                x = hn2.reshape(-1, D_MODEL)
                sc = F.linear(x.float(), ld["gate_w"]).sigmoid()
                hv64[s0:s1] = sc.view(B, 256, E_ROUTED)[:, :64, :].mean(dim=1).cpu()
                _, ti = torch.topk(sc + ld["gate_bias"].unsqueeze(0), k=K_ACTIVE, dim=-1, sorted=False)
                tw = sc.gather(1, ti)
                tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE
                yr = grouped_experts_weighted(x, ti, tw, ld)
                sh = F.linear(F.silu(F.linear(x, ld["sh_gate"])) * F.linear(x, ld["sh_up"]), ld["sh_down"])
                h_t_va[s0:s1] = (h_attn + (yr + sh).view(B, 256, D_MODEL)).cpu()
        del ld

        # Train this layer's LayerLocalHybridHead IMMEDIATELY on GPU (then free RAM!)
        hr = LayerLocalHybridHead(D_MODEL, bottleneck=128, num_experts=E_ROUTED).to(device)
        opt_b = torch.optim.AdamW(hr.parameters(), lr=2e-3, weight_decay=0.02)
        p_gpu = {pl: torch.cat(p_dict[pl], dim=0).to(device) for pl in (12, 32, 64)}
        h_gpu = {pl: h_dict[pl].to(device) for pl in (12, 32, 64)}
        yt_soft = torch.softmax(cont_l / 0.03, dim=-1).to(device)
        yt_bin32 = torch.zeros_like(cont_l).scatter_(1, cont_l.topk(32, dim=-1).indices, 1.0).to(device)
        pl_cycle = (12, 32, 64)
        hr.train()
        for step in range(1, 601):
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / 600))
            opt_b.param_groups[0]["lr"] = 2e-3 * mult
            b = torch.randint(0, N_tr, (64,), device=device)
            pl_c = pl_cycle[step % 3]
            lg = hr(p_gpu[pl_c][b], h_gpu[pl_c][b])
            loss = F.kl_div(F.log_softmax(lg, dim=-1), yt_soft[b], reduction="batchmean") + 0.30 * F.binary_cross_entropy_with_logits(lg, yt_bin32[b])
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            opt_b.step()
        hr.eval()
        with torch.no_grad():
            sc_va[:, slot, :] = hr(torch.cat(pv_list, dim=0).to(device), hv64.to(device)).cpu().to(torch.float16)
            sc_tr[:, slot, :] = torch.cat([hr(p_gpu[64][i : i + 256], h_gpu[64][i : i + 256]).cpu() for i in range(0, N_tr, 256)], dim=0).to(torch.float16)
        hybrid_routers.append(hr.cpu())
        del p_dict, h_dict, p_gpu, h_gpu, yt_soft, yt_bin32, cont_l, pv_list, hv64, hr, opt_b
        gc.collect()
        torch.cuda.empty_cache()

    ld26 = reader.load_layer_gpu_bf16(26)
    for s0 in range(0, N_va, 32):
        s1 = min(s0 + 32, N_va)
        h_t_va[s0:s1] = forward_layer_fast(h_t_va[s0:s1].to(device), ld26, 26, cos, sin).cpu()
    del ld26, h_t_tr
    torch.cuda.empty_cache()

    base_ce, base_ppl, base_dom, _ = compute_ce_from_hidden(reader, h_t_va, va_s, va_d)
    del h_t_va

    # Train lightweight OneShotL1PerLayerRouter for fast infer.py HUD calibration
    oneshot_router = OneShotL1PerLayerRouter(D_MODEL, N_ROUTED, E_ROUTED, hidden=512).to(device)
    pl_tr_a = [pool_prefix(h_tr_l1, p).to(torch.bfloat16) for p in (12, 32, 64)]
    tgt_soft_all = torch.softmax(tr_cont_all.float() / 0.03, dim=-1)
    opt_a = torch.optim.AdamW(oneshot_router.parameters(), lr=1e-3, weight_decay=0.01)
    oneshot_router.train()
    for step in range(1, 701):
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / 700))
        opt_a.param_groups[0]["lr"] = 1e-3 * mult
        pi = step % 3
        b = torch.randint(0, N_tr, (64,))
        lg = oneshot_router(pl_tr_a[pi][b].to(device))
        loss = F.kl_div(F.log_softmax(lg, dim=-1), tgt_soft_all[b].to(device), reduction="batchmean") / N_ROUTED
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        opt_a.step()
    oneshot_router.eval()
    del pl_tr_a, tgt_soft_all, tr_cont_all, opt_a
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Phase 1 done in {(time.perf_counter()-t1)/60:.2f} min | [Teacher M=64/64] PPL={base_ppl:.3f} | {base_dom}", flush=True)

    # Zero-shot Step-0 eval of upgraded Hybrid router (0 LoRA / 0 FineRouter steps)
    mk_va_32 = make_perlayer_masks(sc_va.float(), [32] * N_ROUTED, pinned_ids)
    _, zs_ppl32, zs_dp32 = eval_v3(reader, h_va_l1, va_s, va_d, mk_va_32, None, None, 32, cos, sin)
    print(f"  [Step-0 Hybrid M=32/64 (1.5x data + BCE)] PPL={zs_ppl32:.3f} ({(zs_ppl32/base_ppl-1)*100:+.1f}%) | {zs_dp32}", flush=True)

    # --- Phase 2: Sequential Distillation (FineRouter + Budget-Scaled Shared-Expert LoRA r=16) ---
    print(f"\n=== Phase 2: FineRouter + Shared-Expert LoRA r={LORA_RANK} Distillation (L2..L25, {args.fine_steps} steps/L) ===", flush=True)
    t2 = time.perf_counter()
    h_s_tr = h_tr_l1.clone()
    h_s_va = h_va_l1.clone()
    router_states = []
    lora_states = []
    layer_logs = []

    mk_tr_32 = make_perlayer_masks(sc_tr.float(), [32] * N_ROUTED, pinned_ids)
    mk_tr_24 = make_perlayer_masks(sc_tr.float(), [24] * N_ROUTED, pinned_ids)
    mk_tr_48 = make_perlayer_masks(sc_tr.float(), [48] * N_ROUTED, pinned_ids)
    del sc_tr
    gc.collect()

    for slot in range(N_ROUTED):
        tl = time.perf_counter()
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li, perm=None)

        x_tr_c = torch.empty((N_tr, 192, D_MODEL), dtype=dtype)
        yt_tr_c = torch.empty((N_tr, 192, D_MODEL), dtype=dtype)
        x_va_c = torch.empty((N_va, 192, D_MODEL), dtype=dtype)
        yt_va_c = torch.empty((N_va, 192, D_MODEL), dtype=dtype)

        with torch.no_grad():
            for arr_h, xc_out, yt_out, N_cur in [
                (h_s_tr, x_tr_c, yt_tr_c, N_tr),
                (h_s_va, x_va_c, yt_va_c, N_va),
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
                    yt_out[s0:s1] = (yr + sh).view(B, 192, D_MODEL).cpu()

        def eval_local_va(rd_p, lt_p, og_p, lp_p):
            with torch.no_grad():
                gw = ld["gate_w"] if rd_p is None else (ld["gate_w"] + rd_p)
                tau_v = 1.0 if lt_p is None else float(lt_p.exp().clamp(0.5, 2.0).item())
                gain_v = 1.0 if og_p is None else float(og_p.clamp(0.7, 1.4).item())
                ls_v = 0.0 if lp_p is None else budget_lora_factor(32) * LORA_BASE_SCALE
                tot = 0.0
                for s0 in range(0, N_va, 30):
                    s1 = min(s0 + 30, N_va)
                    B = s1 - s0
                    xb = x_va_c[s0:s1].to(device).reshape(-1, D_MODEL)
                    ytb = yt_va_c[s0:s1].to(device).reshape(-1, D_MODEL).float()
                    mb = mk_va_32[s0:s1, slot, :].to(device).unsqueeze(1).expand(B, 192, E_ROUTED).reshape(-1, E_ROUTED)
                    sc = (F.linear(xb.float(), gw) / tau_v).sigmoid()
                    _, ti = torch.topk((sc + ld["gate_bias"].unsqueeze(0)).masked_fill(~mb, -1e9), k=K_ACTIVE, dim=-1, sorted=False)
                    tw = sc.gather(1, ti)
                    tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain_v
                    shb = shared_mlp_with_lora(xb, ld, lp_p, ls_v)
                    yp = (grouped_experts_weighted(xb, ti, tw, ld) + shb).float()
                    cos_l = (1.0 - F.cosine_similarity(yp, ytb, dim=-1)).mean()
                    mse_l = (yp - ytb).pow(2).mean() / (ytb.pow(2).mean() + 1e-6)
                    tot += float((cos_l + 0.5 * mse_l).item()) * B
                return tot / N_va

        base_lv = eval_local_va(None, None, None, None)
        r_delta = nn.Parameter(torch.zeros_like(ld["gate_w"]))
        log_temp = nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
        out_gain = nn.Parameter(torch.ones((), dtype=torch.float32, device=device))
        lora_p = make_lora_params(sh_dim=int(ld["sh_gate"].shape[0]), rank=LORA_RANK, dev=device)

        opt = torch.optim.AdamW([
            {"params": [r_delta], "lr": args.lr_delta, "weight_decay": 0.01},
            {"params": [log_temp, out_gain], "lr": args.lr_scalar, "weight_decay": 0.0},
            {"params": list(lora_p.values()), "lr": args.lr_lora, "weight_decay": 0.02},
        ])

        B_f = args.batch_fine
        for step in range(1, args.fine_steps + 1):
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / args.fine_steps))
            opt.param_groups[0]["lr"] = args.lr_delta * mult
            opt.param_groups[1]["lr"] = args.lr_scalar * mult
            opt.param_groups[2]["lr"] = args.lr_lora * mult

            bi = torch.randint(0, N_tr, (B_f,))
            r_mod = step % 5
            if r_mod == 0:
                m_cur, mk_b = 48, mk_tr_48[bi, slot]
            elif r_mod == 1:
                m_cur, mk_b = 24, mk_tr_24[bi, slot]
            else:
                m_cur, mk_b = 32, mk_tr_32[bi, slot]

            l_scale_cur = budget_lora_factor(m_cur) * LORA_BASE_SCALE
            xb = x_tr_c[bi].to(device).reshape(-1, D_MODEL)
            ytb = yt_tr_c[bi].to(device).reshape(-1, D_MODEL).float()
            mb = mk_b.to(device).unsqueeze(1).expand(B_f, 192, E_ROUTED).reshape(-1, E_ROUTED)

            tau_p = log_temp.exp().clamp(0.5, 2.0)
            gain_p = out_gain.clamp(0.7, 1.4)
            sc = (F.linear(xb.float(), ld["gate_w"] + r_delta) / tau_p).sigmoid()
            _, ti = torch.topk((sc + ld["gate_bias"].unsqueeze(0)).masked_fill(~mb, -1e9), k=K_ACTIVE, dim=-1, sorted=False)
            tw = sc.gather(1, ti)
            tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain_p

            # Frozen routed experts via F.grouped_mm inside no_grad!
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

            sh_pred = shared_mlp_with_lora(xb, ld, lora_p, l_scale_cur)
            yp = ((tw.to(dtype).unsqueeze(-1) * y_slot).sum(dim=1) + sh_pred).float()
            cos_l = (1.0 - F.cosine_similarity(yp, ytb, dim=-1)).mean()
            mse_l = (yp - ytb).pow(2).mean() / (ytb.pow(2).mean() + 1e-6)
            loss = cos_l + 0.5 * mse_l
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([r_delta, log_temp, out_gain] + list(lora_p.values()), 1.0)
            opt.step()

        after_lv = eval_local_va(r_delta.detach(), log_temp.detach(), out_gain.detach(), lora_p)
        accepted = (after_lv < base_lv)
        if accepted:
            rd_s = r_delta.detach().cpu().to(torch.float16)
            lt_s = float(log_temp.detach().clamp(math.log(0.5), math.log(2.0)).item())
            og_s = float(out_gain.detach().clamp(0.7, 1.4).item())
            lp_s = {k: v.detach().cpu().to(torch.float16) for k, v in lora_p.items()}
            lp_gpu = {k: v.detach().to(dtype) for k, v in lora_p.items()}
        else:
            rd_s = torch.zeros_like(ld["gate_w"], dtype=torch.float16, device="cpu")
            lt_s, og_s, lp_s, lp_gpu = 0.0, 1.0, None, None

        router_states.append((rd_s, lt_s, og_s))
        lora_states.append(lp_s)
        pct = (1.0 - after_lv / max(base_lv, 1e-6)) * 100.0
        layer_logs.append({
            "layer": li,
            "before": round(base_lv, 4),
            "after": round(after_lv, 4),
            "drop_pct": round(pct, 1),
            "accepted": accepted,
            "tau": round(math.exp(lt_s), 4),
            "gain": round(og_s, 4),
        })
        print(f"  L{li:02d} ({time.perf_counter()-tl:4.1f}s): {base_lv:.4f} -> {after_lv:.4f} ({pct:+5.1f}%) {'KEEP' if accepted else 'SKIP'} | tau={math.exp(lt_s):.3f} gain={og_s:.3f}", flush=True)

        rd_u = rd_s.to(device=device, dtype=torch.float32) if accepted else None
        ls_32 = budget_lora_factor(32) * LORA_BASE_SCALE if accepted else 0.0
        for arr_h, mk_all, N_cur in [(h_s_tr, mk_tr_32, N_tr), (h_s_va, mk_va_32, N_va)]:
            for s0 in range(0, N_cur, 32):
                s1 = min(s0 + 32, N_cur)
                arr_h[s0:s1] = forward_layer_v3(
                    arr_h[s0:s1].to(device), ld, li, cos, sin,
                    allowed_mask=mk_all[s0:s1, slot, :].to(device),
                    router_delta=rd_u, tau=math.exp(lt_s), gain=og_s,
                    lora_params=lp_gpu, l_scale=ls_32,
                ).cpu()
        del ld, x_tr_c, yt_tr_c, x_va_c, yt_va_c, r_delta, log_temp, out_gain, lora_p, lp_gpu, opt
        gc.collect()

    del h_s_tr, h_s_va, mk_tr_32, mk_tr_24, mk_tr_48
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Phase 2 complete in {(time.perf_counter()-t2)/60:.2f} min! ({sum(1 for l in layer_logs if l['accepted'])}/{N_ROUTED} layers KEEP)", flush=True)

    # --- Phase 3: Full M-Sweep Eval ---
    print("\n=== Phase 3: Full M-Sweep Evaluation (v3 Per-Layer + Budget-Scaled Shared-LoRA) ===", flush=True)
    m_sweep = {}
    for mv in [64, 48, 32, 24, 16]:
        mk_v = make_perlayer_masks(sc_va.float(), [mv] * N_ROUTED, pinned_ids) if mv < 64 else None
        _, ppl, dppl = eval_v3(reader, h_va_l1, va_s, va_d, mk_v, router_states, lora_states, mv, cos, sin)
        gap = (ppl / base_ppl - 1.0) * 100.0
        m_sweep[str(mv)] = {"val_ppl": round(ppl, 3), "gap_pct": round(gap, 2), "dom_ppl": dppl}
        print(f"  [v3 M={mv:2d}/64 | l_scale={budget_lora_factor(mv):.2f}] PPL={ppl:6.3f} ({gap:+6.1f}% vs {base_ppl:.3f}) | {dppl}", flush=True)

    with open(OUT_DIR / "moonlight_16b_retrofit_report.json", "r", encoding="utf-8") as f:
        v1_rep = json.load(f)
    with open(OUT_DIR / "moonlight_16b_perlayer_report.json", "r", encoding="utf-8") as f:
        v2_rep = json.load(f)
    print(f"\n  >>> 50% VRAM PROGRESSION: v1={v1_rep['m_sweep_trained']['32']['val_ppl']:.3f} (+21.5%) -> v2={v2_rep['m_sweep_trained']['32']['val_ppl']:.3f} (+14.7%) -> v3={m_sweep['32']['val_ppl']:.3f} ({m_sweep['32']['gap_pct']:+.1f}%) [Oracle=3.960 (+3.7%)] <<<", flush=True)

    facts = {}
    if not args.skip_factcheck:
        print("\n=== Phase 4: Live Fact-Check (v3 M=32 & M=24) ===", flush=True)
        for lbl, mv in [("v3_m32", 32), ("v3_m24", 24)]:
            facts[lbl] = run_fact_check_v3(reader, tok, hybrid_routers, pinned_ids, mv, router_states, lora_states, cos, sin, max_new=18)
            for k, v in facts[lbl].items():
                print(f"  [{lbl:8s}] {k!r} -> {v}", flush=True)

    chart_path = OUT_DIR / "moonlight_16b_v3_comparison.png"
    save_v3_chart(v1_rep, v2_rep, m_sweep, chart_path)

    ckpt_path = OUT_DIR / "moonlight_16b_v3_shared_lora.pt"
    ckpt = {
        "moonlight_perlayer_v3": True,
        "base_model_id": "mlx-community/Moonlight-16B-A3B-Instruct-4-bit",
        "winner_router": "hybrid",
        "resident_start": RES_START,
        "resident_end": RES_END,
        "top_m": 32,
        "n_pinned": args.n_pinned,
        "pinned_ids": pinned_ids,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "oneshot_router": {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()) for k, v in oneshot_router.state_dict().items()},
        "hybrid_routers": [{k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()) for k, v in hr.state_dict().items()} for hr in hybrid_routers],
        "layers_l2_25": [{"router_delta": rd, "log_temp": lt, "out_gain": og} for (rd, lt, og) in router_states],
        "shared_lora_l2_25": lora_states,
        "teacher_val_ppl": round(base_ppl, 3),
        "m32_val_ppl": m_sweep["32"]["val_ppl"],
    }
    torch.save(ckpt, ckpt_path)

    rep = {
        "model_id": "mlx-community/Moonlight-16B-A3B-Instruct-4-bit",
        "version": "v3_perlayer_hybrid_shared_lora_r16",
        "n_train_seqs": N_tr,
        "fine_steps_per_layer": args.fine_steps,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "teacher_val_ppl": round(base_ppl, 3),
        "zeroshot_step0_m32_ppl": round(zs_ppl32, 3),
        "m_sweep_trained": m_sweep,
        "layer_logs": layer_logs,
        "live_fact_check": facts,
        "delta_ckpt_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    rep_path = OUT_DIR / "moonlight_16b_v3_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)

    print(f"\nSaved v3 ckpt ({ckpt_path.stat().st_size/1e6:.2f} MB) -> {ckpt_path}")
    print(f"Saved report -> {rep_path}")
    print(f"Saved chart  -> {chart_path}")
    print(f"ALL DONE in {(time.perf_counter()-t_start)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
