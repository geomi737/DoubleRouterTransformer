#!/usr/bin/env python3
"""
[BETA PROOF-OF-CONCEPT] 20M DoubleRouter + Jointly Trained Loss-Aware SwitchGate.

Tests whether a tiny SwitchGate (~28K params) built directly on top of CoarseRouter can be
trained jointly with a 20M DoubleRouter model (from scratch, zero domain labels!) using
Counterfactual Loss-Gain:
    L_gate = g_t * (lambda_io - sg(L_keep - L_switch))

So that the detector fires ONLY when keeping old experts genuinely raises loss by more than
`lambda_io` nats — staying silent on:
  1. Pure 1-domain sequences
  2. Short 8-token cross-domain inserts ("heuristic trap": brief foreign snippet then back to original domain)
While firing sharply on:
  3. True sustained domain switches (Domain A -> Domain B)

Runs in ~3-4 minutes on a single RTX 4060 (no Colab CU required).
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import DoubleRouterLM, ModelConfig

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "beta" / "results_20m_switch"


class SwitchGateHead(nn.Module):
    """
    Lightweight (~28K param) Loss-Aware Switch Detector built on top of CoarseRouter.
    Uses CoarseRouter's own pooled representation + comparison of current router probabilities
    inside vs outside the currently loaded column mask.
    """

    def __init__(self, d_model: int, num_experts: int, top_m: int):
        super().__init__()
        self.top_m = top_m
        self.ctx_proj = nn.Linear(3 * d_model, 32)
        in_dim = 32 + 2 * top_m + 6
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        # Mild negative bias at init so gate starts conservative (~0.25)
        nn.init.constant_(self.mlp[-1].bias, -1.0)

    def forward(
        self,
        pooled: torch.Tensor,          # [B, 3*D] from CoarseRouter.in_norm(cat[mean, max, last])
        cur_probs: torch.Tensor,       # [B, E] sigmoid probs from CoarseRouter on current window
        loaded_mask: torch.Tensor,     # [B, E] bool mask of currently loaded columns
    ) -> torch.Tensor:
        B, E = cur_probs.shape
        M = self.top_m

        # Top-M scores inside currently loaded columns vs outside
        in_masked = cur_probs.masked_fill(~loaded_mask, -1.0)
        out_masked = cur_probs.masked_fill(loaded_mask, -1.0)
        top_in = torch.topk(in_masked, k=M, dim=-1).values.clamp(min=0.0)     # [B, M]
        top_out = torch.topk(out_masked, k=M, dim=-1).values.clamp(min=0.0)   # [B, M]

        # Fraction of desired Top-M columns that are currently missing from loaded_mask
        want_topm = torch.topk(cur_probs, k=M, dim=-1).indices
        oop_frac = 1.0 - torch.gather(loaded_mask.float(), dim=-1, index=want_topm).mean(dim=-1, keepdim=True)

        # Invariant gap/coverage summaries
        mean_in = top_in.mean(dim=-1, keepdim=True)
        max_in = top_in[:, :1]
        mean_out = top_out.mean(dim=-1, keepdim=True)
        max_out = top_out[:, :1]
        gap_mean = mean_out - mean_in
        gap_max = max_out - max_in

        ctx = F.silu(self.ctx_proj(pooled.float()))  # [B, 32]
        feats = torch.cat([ctx, top_in, top_out, oop_frac, mean_in, max_in, mean_out, gap_mean, gap_max], dim=-1)
        return self.mlp(feats).squeeze(-1)  # [B] switch logits


def coarse_route_window(
    coarse_router,
    h_win: torch.Tensor,            # [B, Tw, D]
    active_top_m: int | None = None,
    allowed_mask: torch.Tensor | None = None,
    update_bias: bool = True,
):
    """Runs CoarseRouter on a causal window h_win and also returns `pooled` for SwitchGateHead."""
    B, Tw, D = h_win.shape
    h_mean = h_win.mean(dim=1)
    h_max = h_win.max(dim=1).values
    h_last = h_win[:, -1, :]
    pooled = coarse_router.in_norm(torch.cat([h_mean, h_max, h_last], dim=-1))

    pooled_n = F.normalize(pooled.float(), dim=-1)
    w_n = F.normalize(coarse_router.linear.weight.float(), dim=-1)
    scale = coarse_router.logit_scale.float().clamp(2.0, 12.0)
    logits = F.linear(pooled_n, w_n) * scale

    if allowed_mask is not None:
        logits = logits.masked_fill(~allowed_mask.unsqueeze(0), -1e9)

    probs = torch.sigmoid(logits)
    m = active_top_m if active_top_m is not None else coarse_router.top_m
    if allowed_mask is not None:
        m = min(m, int(allowed_mask.sum().item()))

    sel_scores = probs.detach() + coarse_router.expert_bias.unsqueeze(0)
    if allowed_mask is not None:
        sel_scores = sel_scores.masked_fill(~allowed_mask.unsqueeze(0), -1e9)

    top_m_idx = torch.topk(sel_scores, k=m, dim=-1).indices
    coarse_w = torch.gather(probs, dim=-1, index=top_m_idx)
    coarse_scale = (coarse_w / coarse_w.mean(dim=-1, keepdim=True).clamp(min=1e-6)).to(h_win.dtype)

    aux_loss = logits.new_zeros(())
    if coarse_router.training and allowed_mask is None:
        norm_p = F.softmax(logits, dim=-1)
        counts = torch.bincount(top_m_idx.reshape(-1), minlength=coarse_router.num_experts).float()
        load = counts / (B * m)
        aux_loss = coarse_router.num_experts * (load.detach() * norm_p.mean(dim=0)).sum()
        with torch.no_grad():
            coarse_router.ema_load.mul_(0.95).add_(load, alpha=0.05)
            if update_bias:
                target = 1.0 / coarse_router.num_experts
                coarse_router.expert_bias.add_(torch.sign(target - coarse_router.ema_load) * coarse_router.bias_update_speed)
                coarse_router.expert_bias.sub_(coarse_router.expert_bias.mean())
                coarse_router.expert_bias.clamp_(-0.08, 0.08)

    return top_m_idx, coarse_scale, probs, aux_loss, pooled


def run_moe_blocks_full(model: DoubleRouterLM, h_dense: torch.Tensor, c_idx: torch.Tensor, c_scale: torch.Tensor, update_bias: bool = True):
    x = h_dense
    fine_aux = x.new_zeros(())
    for block in model.blocks[model.cfg.n_dense_layers :]:
        x, aux_l, _ = block(x, model.rope_cos, model.rope_sin, coarse_idx=c_idx, coarse_scale=c_scale, update_bias=update_bias)
        fine_aux = fine_aux + aux_l
    logits = model.lm_head(model.final_norm(x))
    return logits, fine_aux


def run_moe_blocks_two_phase(
    model: DoubleRouterLM,
    h_dense: torch.Tensor,       # [B, T, D]
    split_t: int,                # boundary where experts may change (e.g. 144)
    c_idx_1: torch.Tensor,       # [B, M] for [0..split_t-1]
    c_scale_1: torch.Tensor,     # [B, M]
    c_idx_2: torch.Tensor,       # [B, M] for [split_t..T-1]
    c_scale_2: torch.Tensor,     # [B, M]
):
    """
    Exact causal forward where MoE layers use (c_idx_1, c_scale_1) for tokens [0..split_t-1]
    and (c_idx_2, c_scale_2) for tokens [split_t..T-1], with standard causal attention across all T tokens!
    """
    B, T, D = h_dense.shape
    x = h_dense
    fine_aux = x.new_zeros(())
    for block in model.blocks[model.cfg.n_dense_layers :]:
        x = x + block.attn(block.norm1(x), model.rope_cos, model.rope_sin)
        nx = block.norm2(x)
        f1, aux1, _ = block.ffn(nx[:, :split_t, :], coarse_idx=c_idx_1, coarse_scale=c_scale_1, update_bias=False)
        f2, aux2, _ = block.ffn(nx[:, split_t:, :], coarse_idx=c_idx_2, coarse_scale=c_scale_2, update_bias=False)
        x = x + torch.cat([f1, f2], dim=1)
        fine_aux = fine_aux + 0.5 * (aux1 + aux2)
    logits = model.lm_head(model.final_norm(x))
    return logits, fine_aux


def build_mixed_batch(
    seqs: np.ndarray,
    doms: np.ndarray,
    dom_buckets: dict[int, np.ndarray],
    batch_size: int,
    rng: np.random.Generator,
):
    """
    Builds a mixed batch of seq_len=257 (x:256, y:256) with 3 realistic regimes (split_t = 144):
      - 45% Pure 1-Domain (type=0): [0..256] all Domain A
      - 20% Brief 8-token Insert Trap (type=1): [0..127] A + [128..135] B + [136..256] A
            (causally detectable at t=144: window [128..143] has 8 tok B then 8 tok back in A!)
      - 35% Real Domain Switch (type=2): [0..127] A + [128..256] B (A != B)
            (window [128..143] is pure B, continuation [144..255] is pure B!)
    """
    out = np.empty((batch_size, 257), dtype=np.int64)
    types = np.empty(batch_size, dtype=np.int64)
    n_doms = len(dom_buckets)

    for b in range(batch_size):
        u = rng.random()
        da = int(rng.integers(0, n_doms))
        ia = int(rng.choice(dom_buckets[da]))
        if u < 0.45:
            out[b] = seqs[ia]
            types[b] = 0
        elif u < 0.65:
            db = (da + int(rng.integers(1, n_doms))) % n_doms
            ib = int(rng.choice(dom_buckets[db]))
            s = seqs[ia].copy()
            s[128:136] = seqs[ib, 64:72]  # 8-token foreign insert, then back to original doc A!
            out[b] = s
            types[b] = 1
        else:
            db = (da + int(rng.integers(1, n_doms))) % n_doms
            ib = int(rng.choice(dom_buckets[db]))
            s = np.concatenate([seqs[ia, :128], seqs[ib, 64:193]])  # 128 + 129 = 257
            out[b] = s
            types[b] = 2

    t = torch.from_numpy(out).to(DEVICE, non_blocking=True)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous(), types


@torch.no_grad()
def evaluate_all(
    model: DoubleRouterLM,
    switch_head: SwitchGateHead,
    val_seqs: np.ndarray,
    val_doms: np.ndarray,
    switch_seqs: np.ndarray,
    lambda_io: float,
):
    model.eval()
    switch_head.eval()
    rng = np.random.default_rng(777)
    dom_buckets = {d: np.where(val_doms == d)[0] for d in range(4)}
    E = model.cfg.num_experts
    M = model.cfg.coarse_top_m
    split_t = 144

    # 1. Pure 1-domain eval (1600 seqs) -> Val PPL, Purity, -75% pruning, WORST-4 anti-pruning
    dom_counts = np.zeros((4, E), dtype=np.float64)
    pure_ce_sum = 0.0
    for s0 in range(0, len(val_seqs), 32):
        b = torch.from_numpy(val_seqs[s0 : s0 + 32].astype(np.int64)).to(DEVICE)
        x, y = b[:, :-1], b[:, 1:]
        p = torch.full((len(x),), 64, device=DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, ce, _, info = model(x, targets=y, prefix_lens=p, update_bias=False, return_routing_info=True)
        pure_ce_sum += ce.item() * len(x)
        c_idx = info["coarse_idx"].cpu().numpy()
        for bi, d in enumerate(val_doms[s0 : s0 + len(x)]):
            for col in c_idx[bi]:
                dom_counts[d, col] += 1
    pure_ppl = math.exp(pure_ce_sum / len(val_seqs))
    col_tot = dom_counts.sum(axis=0)
    alive = int((col_tot > 0).sum())
    purity = float(dom_counts.max(axis=0).sum() / max(col_tot.sum(), 1.0))

    # -75% pruning & anti-pruning check per domain
    prune_deltas, anti_deltas = [], []
    for d in range(4):
        idxs = dom_buckets[d][:200]
        b = torch.from_numpy(val_seqs[idxs].astype(np.int64)).to(DEVICE)
        x, y = b[:, :-1], b[:, 1:]
        p = torch.full((len(x),), 64, device=DEVICE, dtype=torch.long)
        order = np.argsort(-dom_counts[d])
        best_mask = torch.zeros(E, dtype=torch.bool, device=DEVICE)
        best_mask[order[:M]] = True
        worst_mask = torch.zeros(E, dtype=torch.bool, device=DEVICE)
        worst_mask[order[-M:]] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, ce_full, _, _ = model(x, targets=y, prefix_lens=p, update_bias=False)
            _, ce_best, _, _ = model(x, targets=y, prefix_lens=p, allowed_columns=best_mask, update_bias=False)
            _, ce_worst, _, _ = model(x, targets=y, prefix_lens=p, allowed_columns=worst_mask, update_bias=False)
        pf, pb, pw = math.exp(ce_full.item()), math.exp(ce_best.item()), math.exp(ce_worst.item())
        prune_deltas.append(100.0 * (pb - pf) / pf)
        anti_deltas.append(100.0 * (pw - pf) / pf)

    # 2. Build 3 clean held-out switch/trap test sets (360 seqs each):
    #    - Pure Val (360 seqs)
    #    - Brief 8-token Insert Trap (360 seqs)
    #    - Real Domain Switch (360 seqs, [0..127] A + [128..256] B, matching split_t=144)
    pure_360 = val_seqs[rng.choice(len(val_seqs), 360, replace=False)]
    trap_360 = []
    real_360 = []
    for i in range(360):
        da = i % 4
        db = (da + 1 + (i // 4) % 3) % 4
        ia = int(rng.choice(dom_buckets[da]))
        ib = int(rng.choice(dom_buckets[db]))
        st = val_seqs[ia].copy()
        st[128:136] = val_seqs[ib, 64:72]
        trap_360.append(st)
        real_360.append(np.concatenate([val_seqs[ia, :128], val_seqs[ib, 64:193]]))
    trap_360 = np.stack(trap_360)
    real_360 = np.stack(real_360)

    def eval_regime(arr):
        ce_keep_all, ce_sw_all, gate_p_all, oop_all = [], [], [], []
        for s0 in range(0, len(arr), 30):
            b = torch.from_numpy(arr[s0 : s0 + 30].astype(np.int64)).to(DEVICE)
            x, y = b[:, :-1], b[:, 1:]
            B = len(x)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.tok_emb(x)
                for i in range(model.cfg.n_dense_layers):
                    h = model.blocks[i](h, model.rope_cos, model.rope_sin)[0]
                c_old, s_old, _, _, _ = coarse_route_window(model.coarse_router, h[:, :64, :], update_bias=False)
                c_new, s_new, p_new, _, pool_new = coarse_route_window(model.coarse_router, h[:, 128:split_t, :], update_bias=False)

                loaded_mask = torch.zeros((B, E), dtype=torch.bool, device=DEVICE)
                loaded_mask.scatter_(1, c_old, True)
                g_prob = torch.sigmoid(switch_head(pool_new, p_new, loaded_mask))
                oop = 1.0 - torch.gather(loaded_mask.float(), dim=-1, index=c_new).mean(dim=-1)

                logits_keep, _ = run_moe_blocks_full(model, h, c_old, s_old, update_bias=False)
                logits_sw, _ = run_moe_blocks_two_phase(model, h, split_t, c_old, s_old, c_new, s_new)

            V = logits_keep.size(-1)
            lk = F.cross_entropy(logits_keep[:, split_t:].float().reshape(-1, V), y[:, split_t:].reshape(-1), reduction="none").view(B, -1).mean(dim=-1)
            ls = F.cross_entropy(logits_sw[:, split_t:].float().reshape(-1, V), y[:, split_t:].reshape(-1), reduction="none").view(B, -1).mean(dim=-1)
            ce_keep_all.append(lk.cpu().numpy())
            ce_sw_all.append(ls.cpu().numpy())
            gate_p_all.append(g_prob.float().cpu().numpy())
            oop_all.append(oop.float().cpu().numpy())

        lk = np.concatenate(ce_keep_all)
        ls = np.concatenate(ce_sw_all)
        gp = np.concatenate(gate_p_all)
        oop = np.concatenate(oop_all)
        gain = lk - ls  # positive means switching reduces CE loss!
        return lk, ls, gp, oop, gain

    res_sets = {
        "Pure (1-Dom)": eval_regime(pure_360),
        "Trap (8-tok insert)": eval_regime(trap_360),
        "Real Switch (A->B)": eval_regime(real_360),
    }

    # Compare policies across all 3 regimes + combined mixed stream
    policies = {
        "Static M=4 (never switch)":       lambda gp, oop, gain: np.zeros_like(gp, dtype=bool),
        "Always Switch (100%)":            lambda gp, oop, gain: np.ones_like(gp, dtype=bool),
        "Heuristic CoarseOOP (>=0.50)":    lambda gp, oop, gain: oop >= 0.50,
        "Heuristic CoarseOOP (>=0.75)":    lambda gp, oop, gain: oop >= 0.75,
        "Learned SwitchGate (g >= 0.50)":  lambda gp, oop, gain: gp >= 0.50,
        "Oracle (true dL > lambda_io)":    lambda gp, oop, gain: gain > lambda_io,
    }

    summary = {
        "pure_ppl_1600": round(pure_ppl, 2),
        "alive_cols": alive,
        "purity": round(purity, 3),
        "avg_best4_prune_delta_pct": round(float(np.mean(prune_deltas)), 2),
        "avg_worst4_anti_delta_pct": round(float(np.mean(anti_deltas)), 2),
        "mean_loss_gain_by_regime": {k: round(float(v[4].mean()), 4) for k, v in res_sets.items()},
        "policies": {},
    }

    print("\n" + "=" * 106)
    print(f"20M JOINT MODEL QUALITY: Pure Val PPL={pure_ppl:.2f} | Alive={alive}/{E} | Purity={purity:.3f} | "
          f"BEST-4 Prune={np.mean(prune_deltas):+.2f}% | WORST-4 Anti={np.mean(anti_deltas):+.1f}%")
    print(f"True mean dL (L_keep - L_switch): "
          f"Pure={res_sets['Pure (1-Dom)'][4].mean():+.4f} | "
          f"Trap={res_sets['Trap (8-tok insert)'][4].mean():+.4f} | "
          f"RealSwitch={res_sets['Real Switch (A->B)'][4].mean():+.4f}  (lambda_io={lambda_io:.2f})")
    print("=" * 106)
    print(f"{'Policy':<32s} | {'Pure Trig':>9s} | {'Trap Trig':>9s} | {'Real Trig':>9s} | {'Real PPL':>8s} | {'Mix Cost(CE+λ)':>14s}")
    print("-" * 106)

    for pname, fn in policies.items():
        p_out = {}
        mix_cost = 0.0
        weights = {"Pure (1-Dom)": 0.45, "Trap (8-tok insert)": 0.20, "Real Switch (A->B)": 0.35}
        for rname, (lk, ls, gp, oop, gain) in res_sets.items():
            dec = fn(gp, oop, gain)
            eff_ce = np.where(dec, ls, lk)
            cost = float((eff_ce + lambda_io * dec.astype(np.float32)).mean())
            mix_cost += weights[rname] * cost
            p_out[rname] = {
                "trig_pct": round(100.0 * float(dec.mean()), 1),
                "ppl": round(float(np.exp(eff_ce.mean())), 2),
                "cost": round(cost, 4),
            }
        p_out["mix_cost"] = round(mix_cost, 4)
        summary["policies"][pname] = p_out
        print(
            f"{pname:<32s} | {p_out['Pure (1-Dom)']['trig_pct']:8.1f}% | "
            f"{p_out['Trap (8-tok insert)']['trig_pct']:8.1f}% | "
            f"{p_out['Real Switch (A->B)']['trig_pct']:8.1f}% | "
            f"{p_out['Real Switch (A->B)']['ppl']:8.2f} | {mix_cost:14.4f}"
        )

    model.train()
    switch_head.train()
    return summary


def main():
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_float32_matmul_precision("high")

    train_seqs = np.load(DATA_DIR / "train_seqs.npy")
    train_doms = np.load(DATA_DIR / "train_doms.npy")
    val_seqs = np.load(DATA_DIR / "val_seqs.npy")
    val_doms = np.load(DATA_DIR / "val_doms.npy")
    switch_seqs = np.load(DATA_DIR / "switch_seqs.npy")
    dom_buckets = {d: np.where(train_doms == d)[0] for d in range(4)}

    # ~20.5M DoubleRouter config (compact 4-domain prototype)
    cfg = ModelConfig(
        arch="double_router",
        vocab_size=8192,
        max_seq_len=256,
        d_model=256,
        n_heads=4,
        n_layers=8,
        n_dense_layers=2,
        d_ff_dense=768,
        d_ff_shared=192,
        d_ff_expert=192,
        num_experts=16,
        coarse_top_m=4,
        fine_top_k=2,
        bias_update_speed=0.001,
        coarse_aux_weight=0.02,
        fine_aux_weight=1e-3,
    )
    model = DoubleRouterLM(cfg).to(DEVICE)
    switch_head = SwitchGateHead(cfg.d_model, cfg.num_experts, cfg.coarse_top_m).to(DEVICE)

    tot_p, act_p = model.count_params()
    gate_p = sum(p.numel() for p in switch_head.parameters())
    print(f"Model: total={tot_p/1e6:.2f}M, active={act_p/1e6:.2f}M | SwitchGateHead={gate_p/1e3:.1f}K params")

    steps = 1400
    phase1_end = 500        # Phase 1: pure column specialization (M: 8->4 anneal in first 150 steps)
    lambda_io = 0.12        # Fire ONLY if staying raises chunk CE by > 0.12 nats (~+12.7% PPL)
    batch_size = 32
    split_t = 144

    opt = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": 1.2e-3, "weight_decay": 0.1},
            {"params": list(switch_head.parameters()), "lr": 2.0e-3, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    rng = np.random.default_rng(42)
    n_train = len(train_seqs)
    order = rng.permutation(n_train)
    cursor = 0

    for step in range(1, steps + 1):
        # Cosine schedule
        warmup = 60
        if step <= warmup:
            mult = step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = 1.2e-3 * mult
        opt.param_groups[1]["lr"] = 2.0e-3 * mult

        opt.zero_grad(set_to_none=True)
        update_bias = step < int(steps * 0.85)

        if step <= phase1_end:
            # Phase 1: standard DoubleRouter training on pure sequences to form clean domain columns
            if cursor + batch_size > n_train:
                order = rng.permutation(n_train)
                cursor = 0
            idxs = order[cursor : cursor + batch_size]
            cursor += batch_size
            b = torch.from_numpy(train_seqs[idxs].astype(np.int64)).to(DEVICE, non_blocking=True)
            x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
            p = torch.from_numpy(rng.integers(48, 129, size=batch_size)).to(DEVICE, non_blocking=True)
            active_m = 8 if step <= 150 else 4

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, ce_loss, tot_loss, _ = model(x, targets=y, prefix_lens=p, active_top_m=active_m, update_bias=update_bias)
            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            g_loss_val = 0.0
        else:
            # Phase 2: Joint Backbone + Counterfactual Loss-Aware SwitchGate!
            x, y, b_types = build_mixed_batch(train_seqs, train_doms, dom_buckets, batch_size, rng)
            B = x.size(0)
            E = cfg.num_experts

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 1. Always-resident Dense prefix
                h = model.tok_emb(x)
                for i in range(cfg.n_dense_layers):
                    h = model.blocks[i](h, model.rope_cos, model.rope_sin)[0]

                # 2. Prefill CoarseRouter [0..64) -> old loaded pool
                c_old, s_old, _, aux_old, _ = coarse_route_window(model.coarse_router, h[:, :64, :], update_bias=update_bias)
                # 3. Mid-sequence CoarseRouter [128..144) -> candidate refreshed pool
                c_new, s_new, p_new, aux_new, pool_new = coarse_route_window(model.coarse_router, h[:, 128:split_t, :], update_bias=False)

                # 4. Main backbone forward: Phase 1 uses c_old [0..144), Phase 2 uses c_new [144..256)
                logits_sw, fine_aux = run_moe_blocks_two_phase(model, h, split_t, c_old, s_old, c_new, s_new)
                V = logits_sw.size(-1)
                ce_main = F.cross_entropy(logits_sw[:, 64:].float().reshape(-1, V), y[:, 64:].reshape(-1))

                # 5. Counterfactual NO-GRAD keep pass on [144..256) to measure exact L_keep vs L_switch!
                with torch.no_grad():
                    logits_keep, _ = run_moe_blocks_full(model, h.detach(), c_old.detach(), s_old.detach(), update_bias=False)
                    l_keep = F.cross_entropy(
                        logits_keep[:, split_t:].float().reshape(-1, V), y[:, split_t:].reshape(-1), reduction="none"
                    ).view(B, -1).mean(dim=-1)
                    l_sw = F.cross_entropy(
                        logits_sw[:, split_t:].detach().float().reshape(-1, V), y[:, split_t:].reshape(-1), reduction="none"
                    ).view(B, -1).mean(dim=-1)
                    delta_loss = l_keep - l_sw  # exact counterfactual loss reduction from switching!

                # 6. SwitchGateHead predicts g_t from CoarseRouter's detached pooled + probs vs loaded_mask
                loaded_mask = torch.zeros((B, E), dtype=torch.bool, device=DEVICE)
                loaded_mask.scatter_(1, c_old.detach(), True)
                g_logit = switch_head(pool_new.detach(), p_new.detach(), loaded_mask)
                g_prob = torch.sigmoid(g_logit)

                # Exact Cost-Aware Expected Loss: g * (lambda_io - delta_loss)
                # Optimum: g -> 1 iff delta_loss > lambda_io, g -> 0 iff delta_loss < lambda_io!
                gate_loss = (g_prob * (lambda_io - delta_loss)).mean()
                # Small entropy-free calibration term (cost-weighted BCE) for crisp probabilities
                target_y = (delta_loss > lambda_io).float()
                weight_w = (delta_loss - lambda_io).abs().clamp(min=0.05)
                bce_cal = (F.binary_cross_entropy_with_logits(g_logit, target_y, reduction="none") * weight_w).mean()

                tot_loss = (
                    ce_main
                    + cfg.coarse_aux_weight * 0.5 * (aux_old + aux_new)
                    + cfg.fine_aux_weight * fine_aux
                    + 1.0 * (gate_loss + 0.5 * bce_cal)
                )

            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(switch_head.parameters()), 1.0)
            opt.step()
            ce_loss = ce_main
            g_loss_val = gate_loss.item()

        if step % 200 == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            loads = model.coarse_router.ema_load.cpu().numpy()
            alive = int((loads > 0.01).sum())
            print(f"step {step:4d}/{steps} ({elapsed:5.1f}s) | ce={ce_loss.item():.4f} | gate_loss={g_loss_val:+.4f} | alive={alive}/{cfg.num_experts}", flush=True)

    summary = evaluate_all(model, switch_head, val_seqs, val_doms, switch_seqs, lambda_io=lambda_io)
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    summary["total_params_m"] = round(tot_p / 1e6, 2)
    summary["active_params_m"] = round(act_p / 1e6, 2)
    summary["switch_head_params_k"] = round(gate_p / 1e3, 1)
    summary["lambda_io"] = lambda_io

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "report_20m_switch.json", "w") as f:
        json.dump(summary, f, indent=2)
    torch.save(
        {"cfg": cfg.__dict__, "model": model.state_dict(), "switch_head": switch_head.state_dict(), "summary": summary},
        OUT_DIR / "double_router_20m_switch.pt",
    )
    print(f"\nSaved beta checkpoint & report -> {OUT_DIR} (total {summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
