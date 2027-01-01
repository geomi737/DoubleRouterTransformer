#!/usr/bin/env python3
"""
Granite-3.1-1B-A400M DoubleRouter Retrofit v2 (RTX 4060 8 GB):
  Upgrades over v1 (`retrofit_granite_distill.py`, which reached PPL 10.44 vs Teacher 3.52 in 200 steps):
    1. Unsupervised Pinned Super-Columns (`S=6` virtual Shared Expert):
       Auto-detects the top-S highest-load aligned vertical columns and pins them ALWAYS-ON,
       preventing load-balancing `aux_loss` from ever dropping Granite's core syntax/fact experts!
       CoarseRouter routes strictly over the remaining (32 - S = 26) domain-specialized columns.
    2. Hybrid Self-Distillation (`0.75 * Top32-KL(T=2.0) + 0.25 * CE`) with smooth M-annealing (24 -> 20 -> 16),
       larger 6-domain corpus (4,800 seqs = 1.23M tokens), stronger adapters (expert LoRA r=12 + attn o_proj LoRA r=8),
       and 500 steps (~30-35 min on RTX 4060, ~5.5 GB VRAM).
    3. Adaptive M Evaluation (`M = 12, 16, 20, 24, 32`) zero-shot post-retrofit.
    4. Loss-Aware `SwitchGateHead` trained via Counterfactual Loss-Gain on Granite's CoarseRouter
       (Pure 1-Dom vs 8-token Insert Trap vs Real 6-Dom Switch A -> B) + 3-panel heatmap.
    5. Side-by-side Live Factual & Code Generation Check (Frozen Teacher M=32 vs Student M=16 & M=20).
"""

import argparse
import json
import math
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_real_moe_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "ibm-granite/granite-3.1-1b-a400m-base"
DOMAINS = ["en_chat", "ru_chat", "code", "math", "medical", "legal"]
DOM_LABELS = ["EN", "RU", "CODE", "MATH", "MED", "LEG"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32


# =============================================================================
# 1. Data Loading (Strictly Disjoint 6-Domain Train & Held-Out Val)
# =============================================================================

def load_six_domain_splits(tokenizer, n_train_per_dom=800, n_val_per_dom=60, seq_len=256):
    raw_path = ROOT / "data_colab" / "sft_raw_48k.pkl"
    with open(raw_path, "rb") as f:
        raw = pickle.load(f)

    def pack(is_val: bool, per_dom: int):
        seqs, doms = [], []
        for dom_idx, d in enumerate(DOMAINS):
            items = raw[d]
            split_pt = int(len(items) * 0.85)
            subset = items[split_pt:] if is_val else items[:split_pt]
            buf, got = [], 0
            for u, a in subset:
                txt = f"{u}\n\n{a}".strip()
                ids = tokenizer.encode(txt, add_special_tokens=False)
                if len(ids) < 24:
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
        return torch.tensor(seqs, dtype=torch.long), np.array(doms, dtype=np.int64)

    tr_s, tr_d = pack(False, n_train_per_dom)
    va_s, va_d = pack(True, n_val_per_dom)
    return tr_s, tr_d, va_s, va_d


# =============================================================================
# 2. Pinned-Super-Column CoarseRouter + SwitchGateHead + LoRA Adapters
# =============================================================================

class PinnedCoarseColumnRouter(nn.Module):
    """
    Level-1 Cosine-Sigmoid Coarse Router with `S` always-resident Pinned Super-Columns
    (acting as a virtual Shared Expert for Granite-3.1!).
    Only the remaining (E - S) domain-specialized columns are dynamically selected and load-balanced.
    """

    def __init__(self, d_model: int, num_experts: int, pinned_cols: list[int], hidden: int = 512):
        super().__init__()
        self.num_experts = num_experts
        self.n_pinned = len(pinned_cols)
        pinned_mask = torch.zeros(num_experts, dtype=torch.bool)
        if pinned_cols:
            pinned_mask[pinned_cols] = True
        self.register_buffer("pinned_mask", pinned_mask)
        self.register_buffer("pinned_idx", torch.tensor(pinned_cols, dtype=torch.long))
        routable_cols = [c for c in range(num_experts) if c not in set(pinned_cols)]
        self.register_buffer("routable_idx", torch.tensor(routable_cols, dtype=torch.long))
        self.n_routable = len(routable_cols)

        self.proj = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Dropout(0.05),
            nn.Linear(3 * d_model, hidden),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden, d_model),
        )
        self.centroids = nn.Parameter(torch.randn(num_experts, d_model) * (d_model ** -0.5))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        self.scale_strength = nn.Parameter(torch.tensor(0.15))
        self.register_buffer("expert_bias", torch.zeros(num_experts))

    @staticmethod
    def pool_prefix(h: torch.Tensor, prefix_lens: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        pos = torch.arange(T, device=h.device).unsqueeze(0)
        mask = pos < prefix_lens.unsqueeze(1)
        mask_f = mask.unsqueeze(-1).to(h.dtype)
        mean_h = (h * mask_f).sum(dim=1) / prefix_lens.clamp(min=1).unsqueeze(1).to(h.dtype)
        max_h = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        last_idx = (prefix_lens - 1).clamp(min=0, max=T - 1)
        last_h = h[torch.arange(B, device=h.device), last_idx]
        return torch.cat([mean_h, max_h, last_h], dim=-1)

    @staticmethod
    def pool_window(h_win: torch.Tensor) -> torch.Tensor:
        return torch.cat([h_win.mean(dim=1), h_win.max(dim=1).values, h_win[:, -1, :]], dim=-1)

    def forward_from_pooled(self, pooled: torch.Tensor, top_m: int, update_bias: bool = False):
        B = pooled.size(0)
        with torch.amp.autocast("cuda", enabled=False):
            q = F.normalize(self.proj(pooled.float()), dim=-1)
            c = F.normalize(self.centroids.float(), dim=-1)
            scale = self.logit_scale.float().exp().clamp(1.0, 20.0)
            raw_logits = (q @ c.T) * scale  # [B, E]
            raw_probs = torch.sigmoid(raw_logits)  # [B, E]

            # Select `k_dyn = top_m - n_pinned` columns strictly from routable (non-pinned) columns!
            k_dyn = max(0, min(top_m - self.n_pinned, self.n_routable))
            sel_logits = raw_logits + self.expert_bias.float().unsqueeze(0)
            if self.n_pinned > 0:
                sel_logits = sel_logits.masked_fill(self.pinned_mask.unsqueeze(0), -1e9)

            if k_dyn > 0:
                _, dyn_cols = sel_logits.topk(k_dyn, dim=-1)  # [B, k_dyn]
            else:
                dyn_cols = torch.empty((B, 0), dtype=torch.long, device=pooled.device)

            if self.n_pinned > 0:
                pin_exp = self.pinned_idx.unsqueeze(0).expand(B, -1)
                top_cols = torch.cat([pin_exp, dyn_cols], dim=-1)  # [B, top_m]
            else:
                top_cols = dyn_cols

            # Mean-1.0 scaling ONLY on dynamically routed columns (pinned super-columns stay at exact 1.0x!)
            col_mask = torch.zeros((B, self.num_experts), dtype=torch.bool, device=pooled.device)
            col_mask.scatter_(1, top_cols, True)
            col_scale_dense = torch.zeros((B, self.num_experts), dtype=torch.float32, device=pooled.device)
            if self.n_pinned > 0:
                col_scale_dense.scatter_(1, pin_exp, 1.0)
            if k_dyn > 0:
                dyn_probs = raw_probs.gather(1, dyn_cols)
                norm_p = dyn_probs / dyn_probs.mean(dim=-1, keepdim=True).clamp(min=1e-4)
                alpha = self.scale_strength.float().clamp(0.05, 1.0)
                dyn_scales = 1.0 + alpha * (norm_p - 1.0)
                col_scale_dense.scatter_(1, dyn_cols, dyn_scales)

            # Load-balancing aux_loss STRICTLY on the routable (non-pinned) columns!
            routable_probs = raw_probs[:, self.routable_idx]  # [B, E - S]
            load = routable_probs.mean(dim=0)
            aux_loss = ((load - load.mean()) ** 2).mean() * float(self.n_routable)

            if update_bias and self.training and k_dyn > 0:
                with torch.no_grad():
                    counts = torch.zeros(self.num_experts, device=pooled.device)
                    counts.scatter_add_(0, dyn_cols.reshape(-1), torch.ones(dyn_cols.numel(), device=pooled.device))
                    freq = counts[self.routable_idx] / max(dyn_cols.numel(), 1)
                    target = 1.0 / self.n_routable
                    self.expert_bias[self.routable_idx] += 0.015 * (target - freq)
                    self.expert_bias[self.routable_idx] -= self.expert_bias[self.routable_idx].mean()
                    self.expert_bias[self.routable_idx].clamp_(-1.0, 1.0)
                    if self.n_pinned > 0:
                        self.expert_bias[self.pinned_idx] = 0.0

            return top_cols, dyn_cols, col_mask, col_scale_dense, raw_logits, raw_probs, aux_loss


class GraniteSwitchGateHead(nn.Module):
    """Lightweight (~45K param) Loss-Aware SwitchGate built on top of Granite's PinnedCoarseColumnRouter."""

    def __init__(self, d_model: int, k_dyn: int):
        super().__init__()
        self.k_dyn = k_dyn
        self.ctx_proj = nn.Linear(3 * d_model, 32)
        in_dim = 32 + 2 * k_dyn + 6
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.mlp[-1].bias, -1.0)

    def forward(self, pooled: torch.Tensor, cur_probs: torch.Tensor, loaded_mask: torch.Tensor, pinned_mask: torch.Tensor):
        # Evaluate in/out coverage strictly over the ROUTABLE (non-pinned) columns!
        routable = ~pinned_mask.unsqueeze(0)
        in_m = loaded_mask & routable
        out_m = (~loaded_mask) & routable
        K = self.k_dyn

        in_p = cur_probs.masked_fill(~in_m, -1.0)
        out_p = cur_probs.masked_fill(~out_m, -1.0)
        top_in = torch.topk(in_p, k=K, dim=-1).values.clamp(min=0.0)
        top_out = torch.topk(out_p, k=K, dim=-1).values.clamp(min=0.0)

        want_routable = cur_probs.masked_fill(~routable, -1e9)
        want_top = torch.topk(want_routable, k=K, dim=-1).indices
        oop_frac = 1.0 - torch.gather(loaded_mask.float(), dim=-1, index=want_top).mean(dim=-1, keepdim=True)

        mean_in = top_in.mean(dim=-1, keepdim=True)
        max_in = top_in[:, :1]
        mean_out = top_out.mean(dim=-1, keepdim=True)
        max_out = top_out[:, :1]
        gap_mean = mean_out - mean_in
        gap_max = max_out - max_in

        ctx = F.silu(self.ctx_proj(pooled.float()))
        feats = torch.cat([ctx, top_in, top_out, oop_frac, mean_in, max_in, mean_out, gap_mean, gap_max], dim=-1)
        return self.mlp(feats).squeeze(-1)


class LoRALinear(nn.Module):
    """Mergeable LoRA wrapper for frozen attention o_proj."""

    def __init__(self, orig_linear: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = orig_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, orig_linear.in_features))
        self.B = nn.Parameter(torch.zeros(orig_linear.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale
        return out + delta


class LoRAGraniteMoE(nn.Module):
    """Drop-in replacement for GraniteMoeMoE (layers 2..23) with column masking, coarse scaling & mergeable expert LoRA."""

    def __init__(self, orig_moe, rank: int = 12, alpha: float = 24.0):
        super().__init__()
        self.num_experts = orig_moe.experts.num_experts
        self.hidden_dim = orig_moe.experts.hidden_dim
        self.intermediate_dim = orig_moe.experts.intermediate_dim
        self.top_k = orig_moe.router.top_k
        self.act_fn = orig_moe.experts.act_fn
        self.scale = alpha / rank

        self.router_weight = nn.Parameter(orig_moe.router.weight.detach().float().clone())
        self.register_buffer("gate_up_proj", orig_moe.experts.gate_up_proj.detach().clone())
        self.register_buffer("down_proj", orig_moe.experts.down_proj.detach().clone())

        self.gu_A = nn.Parameter(torch.empty(self.num_experts, rank, self.hidden_dim))
        self.gu_B = nn.Parameter(torch.zeros(self.num_experts, 2 * self.intermediate_dim, rank))
        self.dn_A = nn.Parameter(torch.empty(self.num_experts, rank, self.intermediate_dim))
        self.dn_B = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim, rank))
        nn.init.kaiming_uniform_(self.gu_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.dn_A, a=math.sqrt(5))
        self.ctx = None

    def forward(self, layer_input: torch.Tensor) -> torch.Tensor:
        B, T, D = layer_input.shape
        x = layer_input.reshape(-1, D)
        logits = F.linear(x.float(), self.router_weight)  # [B*T, E]

        col_mask = self.ctx.get("col_mask") if self.ctx is not None else None
        col_scale = self.ctx.get("col_scale") if self.ctx is not None else None
        split_t = self.ctx.get("split_t") if self.ctx is not None else None

        if split_t is not None and T > split_t:
            # Two-phase forward for SwitchGate counterfactual evaluation!
            m1 = self.ctx["col_mask_1"].unsqueeze(1).expand(B, split_t, self.num_experts)
            m2 = self.ctx["col_mask_2"].unsqueeze(1).expand(B, T - split_t, self.num_experts)
            m_full = torch.cat([m1, m2], dim=1).reshape(B * T, self.num_experts)
            logits = logits.masked_fill(~m_full, -1e9)
            s1 = self.ctx["col_scale_1"].unsqueeze(1).expand(B, split_t, self.num_experts)
            s2 = self.ctx["col_scale_2"].unsqueeze(1).expand(B, T - split_t, self.num_experts)
            sc_full = torch.cat([s1, s2], dim=1).reshape(B * T, self.num_experts)
        else:
            if col_mask is not None:
                m = col_mask.unsqueeze(1).expand(B, T, self.num_experts).reshape(B * T, self.num_experts)
                logits = logits.masked_fill(~m, -1e9)
            sc_full = col_scale.unsqueeze(1).expand(B, T, self.num_experts).reshape(B * T, self.num_experts) if col_scale is not None else None

        top_k_logits, top_k_index = logits.topk(self.top_k, dim=-1)
        top_k_weights = torch.softmax(top_k_logits, dim=-1)
        if sc_full is not None:
            top_k_weights = top_k_weights * sc_full.gather(1, top_k_index)
        top_k_weights = top_k_weights.to(x.dtype)

        final_out = torch.zeros_like(x)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()

        for e in expert_hit:
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = x[token_idx]
            gu = F.linear(cur, self.gate_up_proj[e]) + F.linear(
                F.linear(cur, self.gu_A[e].to(cur.dtype)), self.gu_B[e].to(cur.dtype)
            ) * self.scale
            gate, up = gu.chunk(2, dim=-1)
            h_e = self.act_fn(gate) * up
            out_e = F.linear(h_e, self.down_proj[e]) + F.linear(
                F.linear(h_e, self.dn_A[e].to(h_e.dtype)), self.dn_B[e].to(h_e.dtype)
            ) * self.scale
            out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
            final_out.index_add_(0, token_idx, out_e.to(final_out.dtype))

        return final_out.view(B, T, D)


# =============================================================================
# 3. Teacher Cache + Uncentered Hungarian Alignment + Pinned Super-Column Discovery
# =============================================================================

@torch.no_grad()
def collect_teacher_cache(model, tr_seqs, va_seqs, va_doms, prefix_len=64, top_k_logits=32, batch_size=8, n_align_seqs=600):
    model.eval()
    layers = model.model.layers
    L = len(layers)
    E = model.config.num_local_experts

    hook_state = {"l1_out": None, "choices": [None] * L}
    handles = [layers[1].register_forward_hook(lambda _m, _i, o: hook_state.__setitem__("l1_out", (o[0] if isinstance(o, tuple) else o).detach()))]

    orig_fwds = []
    for l_idx, layer in enumerate(layers):
        r = layer.block_sparse_moe.router
        orig = r.forward
        orig_fwds.append((r, orig))

        def make_f(orig_fn, li):
            def fn(hs):
                rl, tw, ti = orig_fn(hs)
                hook_state["choices"][li] = ti.detach().cpu()
                return rl, tw, ti
            return fn
        r.forward = make_f(orig, l_idx)

    # 1) Held-out Teacher Val PPL
    N_val, T = va_seqs.shape
    val_nll, val_tok = 0.0, 0
    dom_nll = [0.0] * len(DOMAINS)
    dom_tok = [0] * len(DOMAINS)
    for start in range(0, N_val, batch_size):
        x = va_seqs[start : start + batch_size].to(device)
        B = x.size(0)
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(input_ids=x, use_cache=False).logits
        sl = logits[:, prefix_len - 1 : -1, :].float()
        sy = x[:, prefix_len:]
        losses = F.cross_entropy(sl.reshape(-1, sl.size(-1)), sy.reshape(-1), reduction="none").view(B, -1)
        for bi in range(B):
            d = int(va_doms[start + bi])
            s = float(losses[bi].sum().item())
            val_nll += s
            val_tok += sy.size(1)
            dom_nll[d] += s
            dom_tok[d] += sy.size(1)
    teacher_val_ce = val_nll / val_tok
    teacher_val_ppl = math.exp(teacher_val_ce)
    teacher_dom_ppl = {DOMAINS[d]: round(math.exp(dom_nll[d] / dom_tok[d]), 2) for d in range(len(DOMAINS))}
    print(f"  [Teacher M=32/32] val_ce={teacher_val_ce:.4f} (PPL={teacher_val_ppl:.2f}) | {teacher_dom_ppl}", flush=True)

    # 2) Cache Top-32 Teacher Logits + L1 features + L2..L23 activation profiles
    N_tr = tr_seqs.size(0)
    n_cont = T - prefix_len
    top_vals = torch.empty((N_tr, n_cont, top_k_logits), dtype=torch.float16)
    top_idx = torch.empty((N_tr, n_cont, top_k_logits), dtype=torch.int32)
    l1_pooled = torch.empty((N_tr, 3 * model.config.hidden_size), dtype=torch.float16)
    tr_act_l2_23 = torch.zeros((L - 2, E, N_tr), dtype=torch.float32)

    p_lens_full = torch.full((batch_size,), prefix_len, dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for start in range(0, N_tr, batch_size):
        end = min(start + batch_size, N_tr)
        x = tr_seqs[start:end].to(device)
        B = x.size(0)
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(input_ids=x, use_cache=False).logits
        sl = logits[:, prefix_len - 1 : -1, :].float()
        tv, ti = sl.topk(top_k_logits, dim=-1)
        top_vals[start:end] = tv.to(torch.float16).cpu()
        top_idx[start:end] = ti.to(torch.int32).cpu()

        pooled = PinnedCoarseColumnRouter.pool_prefix(hook_state["l1_out"], p_lens_full[:B])
        l1_pooled[start:end] = pooled.to(torch.float16).cpu()

        for l_idx in range(2, L):
            ch = hook_state["choices"][l_idx].view(B, T, -1)
            for bi in range(B):
                cnt = torch.bincount(ch[bi].reshape(-1), minlength=E).float()
                tr_act_l2_23[l_idx - 2, :, start + bi] = cnt / cnt.sum().clamp(min=1.0)

    print(f"  Cached {N_tr} teacher seqs (Top-{top_k_logits} = {top_vals.numel()*6/1e6:.1f} MB RAM) in {time.perf_counter()-t0:.1f}s", flush=True)

    for h in handles:
        h.remove()
    for r, orig in orig_fwds:
        r.forward = orig

    # 3) Uncentered Hungarian Vertical Alignment across Layers 2..23 (100% unlabeled!)
    rng = np.random.default_rng(42)
    align_ids = rng.choice(N_tr, size=min(n_align_seqs, N_tr), replace=False)
    prof = F.normalize(tr_act_l2_23[:, :, align_ids], dim=2)
    L_sub = prof.size(0)
    perms = [np.arange(E, dtype=np.int64) for _ in range(L_sub)]

    def mean_sim(cur_p):
        al = torch.stack([prof[l, cur_p[l]] for l in range(L_sub)], dim=0)
        sims = [(al[i] * al[j]).sum(dim=-1).mean().item() for i in range(L_sub) for j in range(i + 1, L_sub)]
        return float(np.mean(sims))

    sim_b = mean_sim(perms)
    for _ in range(12):
        for l in range(L_sub):
            others = F.normalize(torch.stack([prof[j, perms[j]] for j in range(L_sub) if j != l], dim=0).mean(dim=0), dim=-1)
            row_ind, col_ind = linear_sum_assignment(-(prof[l] @ others.T).numpy())
            new_p = np.empty(E, dtype=np.int64)
            for orig_e, tc in zip(row_ind, col_ind):
                new_p[tc] = orig_e
            perms[l] = new_p
    sim_a = mean_sim(perms)
    print(f"  Uncentered Hungarian Alignment (L2..L23): cross-layer cosine {sim_b:+.4f} -> {sim_a:+.4f}", flush=True)

    aligned_col_usage = torch.stack([tr_act_l2_23[l, perms[l]] for l in range(L_sub)], dim=0).mean(dim=0).T  # [N_tr, 32]
    return {
        "teacher_val_ce": teacher_val_ce,
        "teacher_val_ppl": teacher_val_ppl,
        "teacher_dom_ppl": teacher_dom_ppl,
        "top_vals": top_vals,
        "top_idx": top_idx,
        "l1_pooled": l1_pooled,
        "aligned_col_usage": aligned_col_usage,
        "perms": perms,
        "sim_before": sim_b,
        "sim_after": sim_a,
    }


def discover_pinned_super_columns(aligned_col_usage: torch.Tensor, n_pinned: int = 6) -> list[int]:
    """
    100% Unsupervised Super-Column Discovery:
    Ranks columns by their *consistent cross-sequence* activity (high mean AND low CV / high 25th-percentile load),
    identifying Granite's implicit universal "shared experts" so they are never dropped!
    """
    if n_pinned <= 0:
        return []
    mean_u = aligned_col_usage.mean(dim=0)                   # [E]
    p25_u = torch.quantile(aligned_col_usage, 0.25, dim=0)   # [E] active even in the bottom quartile of prompts!
    score = 0.5 * (mean_u / mean_u.max()) + 0.5 * (p25_u / p25_u.max().clamp(min=1e-6))
    pinned = torch.topk(score, k=n_pinned).indices.tolist()
    print(f"  Discovered {n_pinned} Pinned Super-Columns (virtual Shared Expert): {pinned}")
    for c in pinned:
        print(f"    C{c:02d}: mean_load={mean_u[c].item()*100:.2f}%, p25_load={p25_u[c].item()*100:.2f}%")
    return pinned


def apply_l2_23_permutations(model, perms):
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers[2:]):
            p = torch.tensor(perms[i], dtype=torch.long, device=device)
            moe = layer.block_sparse_moe
            moe.router.weight.data.copy_(moe.router.weight.data[p])
            moe.experts.gate_up_proj.data.copy_(moe.experts.gate_up_proj.data[p])
            moe.experts.down_proj.data.copy_(moe.experts.down_proj.data[p])


def warmstart_pinned_coarse_router(coarse_router: PinnedCoarseColumnRouter, l1_pooled, aligned_col_usage, top_m=16, steps=250):
    """Self-supervised warm-start strictly on the routable (non-pinned) columns!"""
    coarse_router.train()
    opt = torch.optim.AdamW(coarse_router.parameters(), lr=2e-3, weight_decay=0.01)
    N = l1_pooled.size(0)
    k_dyn = top_m - coarse_router.n_pinned
    r_idx = coarse_router.routable_idx.cpu()

    # Binary multi-label targets over the routable columns only
    routable_usage = aligned_col_usage[:, r_idx]  # [N, E - S]
    targets_r = torch.zeros_like(routable_usage)
    _, top_r = routable_usage.topk(k_dyn, dim=-1)
    targets_r.scatter_(1, top_r, 1.0)

    t0 = time.perf_counter()
    for _ in range(steps):
        b = torch.randint(0, N, (128,))
        x = l1_pooled[b].to(device)
        y = targets_r[b].to(device)
        _, _, _, _, raw_logits, _, aux = coarse_router.forward_from_pooled(x, top_m=top_m, update_bias=False)
        rl_r = raw_logits[:, coarse_router.routable_idx]
        loss = F.binary_cross_entropy_with_logits(rl_r, y) + 0.005 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        x = l1_pooled[:512].to(device)
        y = targets_r[:512].to(device)
        _, dyn_cols, _, _, _, _, _ = coarse_router.forward_from_pooled(x, top_m=top_m, update_bias=False)
        full_pred = torch.zeros((512, coarse_router.num_experts), device=device).scatter_(1, dyn_cols, 1.0)
        pred_r = full_pred[:, coarse_router.routable_idx]
        overlap = (pred_r * y).sum(dim=-1).mean().item() / max(k_dyn, 1)
    print(f"  Warm-started PinnedCoarseRouter in {time.perf_counter()-t0:.1f}s | Routable Top-{k_dyn} teacher overlap = {overlap*100:.1f}%", flush=True)


# =============================================================================
# 4. Controller + Evaluation + Live Fact-Check
# =============================================================================

class DoubleRouterGraniteV2Controller:
    def __init__(self, model, coarse_router: PinnedCoarseColumnRouter, lora_rank: int = 12, attn_lora_rank: int = 8):
        self.model = model
        self.coarse_router = coarse_router
        self.ctx = {
            "prefix_lens": None, "top_m": 16, "update_bias": False,
            "col_mask": None, "col_scale": None, "aux_loss": None,
            "top_cols": None, "dyn_cols": None, "forced_mask": None,
            "l1_out": None, "bypass_hook": False,
            "split_t": None, "col_mask_1": None, "col_scale_1": None, "col_mask_2": None, "col_scale_2": None,
        }
        self.lora_moes = []
        self.attn_loras = []

        for p in model.parameters():
            p.requires_grad_(False)

        for layer in model.model.layers[2:]:
            lmoe = LoRAGraniteMoE(layer.block_sparse_moe, rank=lora_rank, alpha=2.0 * lora_rank).to(device)
            lmoe.ctx = self.ctx
            layer.block_sparse_moe = lmoe
            self.lora_moes.append(lmoe)

            if attn_lora_rank > 0:
                olora = LoRALinear(layer.self_attn.o_proj, rank=attn_lora_rank, alpha=2.0 * attn_lora_rank).to(device)
                layer.self_attn.o_proj = olora
                self.attn_loras.append(olora)

        def l1_post_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.ctx["l1_out"] = h
            if self.ctx["bypass_hook"]:
                return
            B, T, _ = h.shape
            p_lens = self.ctx["prefix_lens"]
            if p_lens is None:
                p_lens = torch.full((B,), T, dtype=torch.long, device=h.device)
            pooled = PinnedCoarseColumnRouter.pool_prefix(h, p_lens)
            top_cols, dyn_cols, col_mask, col_scale, _, _, aux_loss = self.coarse_router.forward_from_pooled(
                pooled, top_m=self.ctx["top_m"], update_bias=self.ctx["update_bias"]
            )
            if self.ctx["forced_mask"] is not None:
                fm = self.ctx["forced_mask"]
                col_mask = fm.unsqueeze(0).expand(B, -1).to(h.device) if fm.dim() == 1 else fm.to(h.device)
                col_scale = None
            self.ctx["top_cols"] = top_cols
            self.ctx["dyn_cols"] = dyn_cols
            self.ctx["col_mask"] = col_mask
            self.ctx["col_scale"] = col_scale
            self.ctx["aux_loss"] = aux_loss

        self.handle = model.model.layers[1].register_forward_hook(l1_post_hook)

    def trainable_param_groups(self, lr_router: float, lr_lora: float):
        router_params = list(self.coarse_router.parameters()) + [m.router_weight for m in self.lora_moes]
        lora_params = []
        for m in self.lora_moes:
            lora_params.extend([m.gu_A, m.gu_B, m.dn_A, m.dn_B])
        for al in self.attn_loras:
            lora_params.extend([al.A, al.B])
        n_r = sum(p.numel() for p in router_params)
        n_l = sum(p.numel() for p in lora_params)
        print(f"  Trainable: routers={n_r/1e6:.2f}M (lr={lr_router:.1e}) | MoE+Attn LoRA={n_l/1e6:.2f}M (lr={lr_lora:.1e}) | total={(n_r+n_l)/1e6:.2f}M", flush=True)
        return [
            {"params": router_params, "lr": lr_router, "weight_decay": 0.01},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
        ]


@torch.no_grad()
def evaluate_student(ctrl: DoubleRouterGraniteV2Controller, va_seqs, va_doms, top_m=16, prefix_len=64, batch_size=8, forced_mask=None):
    ctrl.model.eval()
    ctrl.coarse_router.eval()
    N = va_seqs.size(0)
    E = ctrl.coarse_router.num_experts
    total_nll, total_tok = 0.0, 0
    dom_nll = [0.0] * len(DOMAINS)
    dom_tok = [0] * len(DOMAINS)
    picks = torch.zeros((N, E), dtype=torch.float32)

    ctrl.ctx["top_m"] = top_m
    ctrl.ctx["update_bias"] = False
    ctrl.ctx["forced_mask"] = forced_mask
    ctrl.ctx["bypass_hook"] = False
    ctrl.ctx["split_t"] = None

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x = va_seqs[start:end].to(device)
        B = x.size(0)
        ctrl.ctx["prefix_lens"] = torch.full((B,), prefix_len, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = ctrl.model(input_ids=x, use_cache=False).logits
        sl = logits[:, prefix_len - 1 : -1, :].float()
        sy = x[:, prefix_len:]
        losses = F.cross_entropy(sl.reshape(-1, sl.size(-1)), sy.reshape(-1), reduction="none").view(B, -1)
        tc = ctrl.ctx["top_cols"].cpu()
        for bi in range(B):
            d = int(va_doms[start + bi])
            s = float(losses[bi].sum().item())
            total_nll += s
            total_tok += sy.size(1)
            dom_nll[d] += s
            dom_tok[d] += sy.size(1)
            picks[start + bi, tc[bi]] = 1.0

    ctrl.ctx["forced_mask"] = None
    val_ce = total_nll / max(total_tok, 1)
    dom_ppl = {DOMAINS[d]: round(math.exp(dom_nll[d] / max(dom_tok[d], 1)), 2) for d in range(len(DOMAINS))}
    freq = np.zeros((len(DOMAINS), E), dtype=np.float32)
    for d in range(len(DOMAINS)):
        m = (va_doms == d)
        if m.any():
            freq[d] = picks[m].mean(dim=0).numpy()
    # Measure purity strictly on the ROUTABLE columns (pinned columns are 1.0 everywhere by design)
    r_idx = ctrl.coarse_router.routable_idx.cpu().numpy()
    freq_r = freq[:, r_idx]
    col_sums_r = freq_r.sum(axis=0)
    alive_r = col_sums_r > 0.01
    purity_routable = float(np.mean(freq_r[:, alive_r].max(axis=0) / col_sums_r[alive_r])) if alive_r.any() else 0.0
    alive_total = int((freq.sum(axis=0) > 0.01).sum())
    return {
        "val_ce": val_ce,
        "val_ppl": math.exp(val_ce),
        "dom_ppl": dom_ppl,
        "purity_routable": purity_routable,
        "alive": alive_total,
        "freq": freq,
    }


@torch.no_grad()
def run_live_fact_check(model, tokenizer, ctrl: DoubleRouterGraniteV2Controller | None, top_m: int = 16, max_new: int = 36):
    """Greedy generation on crisp factual/code/math/RU prompts to verify real world knowledge retention."""
    prompts = [
        "The capital of France is",
        "The chemical symbol for gold is",
        "Столица России — это город",
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n",
        "Question: What is 15 + 27?\nAnswer:",
    ]
    model.eval()
    outputs = {}
    for p_str in prompts:
        ids = tokenizer.encode(p_str, return_tensors="pt").to(device)
        p_len = ids.size(1)
        gen = ids.clone()
        if ctrl is not None:
            ctrl.ctx["top_m"] = top_m
            ctrl.ctx["update_bias"] = False
            ctrl.ctx["forced_mask"] = None
            ctrl.ctx["bypass_hook"] = False
            ctrl.ctx["split_t"] = None
        for step in range(max_new):
            if ctrl is not None:
                # Lock coarse routing strictly on original prompt prefix!
                ctrl.ctx["prefix_lens"] = torch.tensor([p_len], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = model(input_ids=gen, use_cache=False).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            gen = torch.cat([gen, nxt], dim=1)
            if int(nxt.item()) == tokenizer.eos_token_id:
                break
        ans = tokenizer.decode(gen[0, p_len:], skip_special_tokens=True).replace("\n", "\\n")
        outputs[p_str] = ans
    return outputs


# =============================================================================
# 5. Post-Retrofit Loss-Aware SwitchGateHead Training & 3-Panel Heatmap on Granite
# =============================================================================

def train_and_eval_granite_switchgate(
    ctrl: DoubleRouterGraniteV2Controller,
    tr_seqs: torch.Tensor,
    tr_doms: np.ndarray,
    va_seqs: torch.Tensor,
    va_doms: np.ndarray,
    top_m: int = 16,
    lambda_io: float = 0.15,
    steps: int = 160,
):
    """
    Trains a lightweight (~45K param) Loss-Aware SwitchGateHead on top of Granite's frozen
    PinnedCoarseColumnRouter using exact Counterfactual Loss-Gain:
        L_gate = g_t * (lambda_io - sg(L_keep - L_switch))
    Evaluates Pure 1-Dom, 8-Token Insert Trap, and Real 6-Dom Switches (A -> B).
    """
    print(f"\n=== Step 5: Training Loss-Aware SwitchGateHead on Granite-3.1 (lambda_io={lambda_io:.2f}, {steps} steps) ===", flush=True)
    ctrl.model.eval()
    ctrl.coarse_router.eval()
    k_dyn = top_m - ctrl.coarse_router.n_pinned
    switch_head = GraniteSwitchGateHead(ctrl.model.config.hidden_size, k_dyn).to(device)
    opt = torch.optim.AdamW(switch_head.parameters(), lr=3e-3, weight_decay=0.01)

    tr_buckets = {d: np.where(tr_doms == d)[0] for d in range(len(DOMAINS))}
    va_buckets = {d: np.where(va_doms == d)[0] for d in range(len(DOMAINS))}
    split_t = 144
    rng = np.random.default_rng(42)

    def make_batch_sw(seqs_t, buckets, bs):
        out = torch.empty((bs, 256), dtype=torch.long)
        for b in range(bs):
            u = rng.random()
            da = int(rng.integers(0, len(DOMAINS)))
            ia = int(rng.choice(buckets[da]))
            if u < 0.40:
                out[b] = seqs_t[ia]
            elif u < 0.60:
                db = (da + int(rng.integers(1, len(DOMAINS)))) % len(DOMAINS)
                ib = int(rng.choice(buckets[db]))
                s = seqs_t[ia].clone()
                s[128:136] = seqs_t[ib, 64:72]  # 8-token foreign insert trap!
                out[b] = s
            else:
                db = (da + int(rng.integers(1, len(DOMAINS)))) % len(DOMAINS)
                ib = int(rng.choice(buckets[db]))
                out[b] = torch.cat([seqs_t[ia, :128], seqs_t[ib, 64:192]])
        return out.to(device)

    @torch.no_grad()
    def get_counterfactual(x: torch.Tensor):
        B = x.size(0)
        # Pass 1: Keep old columns (prefill [0..64))
        ctrl.ctx["bypass_hook"] = False
        ctrl.ctx["split_t"] = None
        ctrl.ctx["forced_mask"] = None
        ctrl.ctx["update_bias"] = False
        ctrl.ctx["top_m"] = top_m
        ctrl.ctx["prefix_lens"] = torch.full((B,), 64, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=dtype):
            log_keep = ctrl.model(input_ids=x, use_cache=False).logits
        h_l1 = ctrl.ctx["l1_out"].detach()
        m_old = ctrl.ctx["col_mask"].detach()
        s_old = ctrl.ctx["col_scale"].detach()

        # Route mid-sequence window [128..144)
        pool_new = PinnedCoarseColumnRouter.pool_window(h_l1[:, 128:split_t, :])
        _, dyn_new, m_new, s_new, _, p_new, _ = ctrl.coarse_router.forward_from_pooled(pool_new, top_m=top_m, update_bias=False)

        # Pass 2: Two-phase switch at split_t=144
        ctrl.ctx["bypass_hook"] = True
        ctrl.ctx["split_t"] = split_t
        ctrl.ctx["col_mask_1"] = m_old
        ctrl.ctx["col_scale_1"] = s_old
        ctrl.ctx["col_mask_2"] = m_new
        ctrl.ctx["col_scale_2"] = s_new
        with torch.amp.autocast("cuda", dtype=dtype):
            log_sw = ctrl.model(input_ids=x, use_cache=False).logits
        ctrl.ctx["bypass_hook"] = False
        ctrl.ctx["split_t"] = None

        V = log_keep.size(-1)
        lk = F.cross_entropy(log_keep[:, split_t - 1 : -1].float().reshape(-1, V), x[:, split_t:].reshape(-1), reduction="none").view(B, -1).mean(-1)
        ls = F.cross_entropy(log_sw[:, split_t - 1 : -1].float().reshape(-1, V), x[:, split_t:].reshape(-1), reduction="none").view(B, -1).mean(-1)
        oop = 1.0 - torch.gather(m_old.float(), dim=-1, index=dyn_new).mean(dim=-1)
        return pool_new.detach(), p_new.detach(), m_old, lk, ls, oop

    # Collect compact counterfactual training pool (240 seqs = 30 forward pairs -> ~25s on RTX 4060!)
    t_sw = time.perf_counter()
    pools, probs_l, masks_l, lk_l, ls_l = [], [], [], [], []
    n_sw_tr = 320
    for _ in range(n_sw_tr // 8):
        xb = make_batch_sw(tr_seqs, tr_buckets, 8)
        pn, pr, mo, lk, ls, _ = get_counterfactual(xb)
        pools.append(pn.cpu()); probs_l.append(pr.cpu()); masks_l.append(mo.cpu()); lk_l.append(lk.cpu()); ls_l.append(ls.cpu())
    pools_t = torch.cat(pools)
    probs_t = torch.cat(probs_l)
    masks_t = torch.cat(masks_l)
    dl_t = torch.cat(lk_l) - torch.cat(ls_l)
    print(f"  Collected {n_sw_tr} counterfactual Granite switch samples in {time.perf_counter()-t_sw:.1f}s | mean dL={dl_t.mean().item():+.4f}", flush=True)

    # Train SwitchGateHead in < 1 second!
    switch_head.train()
    pinned_m = ctrl.coarse_router.pinned_mask
    for _ in range(steps):
        idx = torch.randint(0, n_sw_tr, (64,))
        pn = pools_t[idx].to(device)
        pr = probs_t[idx].to(device)
        mo = masks_t[idx].to(device)
        dl = dl_t[idx].to(device)
        g_logit = switch_head(pn, pr, mo, pinned_m)
        g_prob = torch.sigmoid(g_logit)
        gate_loss = (g_prob * (lambda_io - dl)).mean()
        tgt = (dl > lambda_io).float()
        w = (dl - lambda_io).abs().clamp(min=0.05)
        bce = (F.binary_cross_entropy_with_logits(g_logit, tgt, reduction="none") * w).mean()
        loss = gate_loss + 0.5 * bce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    switch_head.eval()

    # Evaluate on held-out Pure (120), Trap (120), Real Switch (120) + 6x6 domain-pair matrix
    rng_ev = np.random.default_rng(777)
    pure_arr = va_seqs[rng_ev.choice(len(va_seqs), 120, replace=False)]
    trap_list, real_list = [], []
    for i in range(120):
        da = i % len(DOMAINS)
        db = (da + 1 + (i // len(DOMAINS)) % (len(DOMAINS) - 1)) % len(DOMAINS)
        ia = int(rng_ev.choice(va_buckets[da]))
        ib = int(rng_ev.choice(va_buckets[db]))
        st = va_seqs[ia].clone()
        st[128:136] = va_seqs[ib, 64:72]
        trap_list.append(st)
        real_list.append(torch.cat([va_seqs[ia, :128], va_seqs[ib, 64:192]]))
    trap_arr = torch.stack(trap_list)
    real_arr = torch.stack(real_list)

    def eval_sw_set(arr_t):
        lks, lss, gps, oops = [], [], [], []
        for s0 in range(0, len(arr_t), 8):
            xb = arr_t[s0 : s0 + 8].to(device)
            pn, pr, mo, lk, ls, oop = get_counterfactual(xb)
            with torch.no_grad():
                gp = torch.sigmoid(switch_head(pn, pr, mo, pinned_m))
            lks.append(lk.cpu().numpy()); lss.append(ls.cpu().numpy()); gps.append(gp.cpu().numpy()); oops.append(oop.cpu().numpy())
        lk, ls, gp, oop = np.concatenate(lks), np.concatenate(lss), np.concatenate(gps), np.concatenate(oops)
        return lk, ls, gp, oop, lk - ls

    regimes = {
        "Pure (1-Dom)": eval_sw_set(pure_arr),
        "Trap (8-tok insert)": eval_sw_set(trap_arr),
        "Real Switch (A->B)": eval_sw_set(real_arr),
    }

    policies = {
        "Static M=16 (never switch)":     lambda gp, oop, g: np.zeros_like(gp, dtype=bool),
        "Always Switch (100%)":           lambda gp, oop, g: np.ones_like(gp, dtype=bool),
        "Heuristic CoarseOOP (>=0.50)":   lambda gp, oop, g: oop >= 0.50,
        "Heuristic CoarseOOP (>=0.70)":   lambda gp, oop, g: oop >= 0.70,
        "Learned SwitchGate (g >= 0.50)": lambda gp, oop, g: gp >= 0.50,
        "Oracle (true dL > lambda_io)":   lambda gp, oop, g: g > lambda_io,
    }
    print(f"\n  [Granite SwitchGate Eval | lambda_io={lambda_io:.2f}] True dL: "
          f"Pure={regimes['Pure (1-Dom)'][4].mean():+.4f} | Trap={regimes['Trap (8-tok insert)'][4].mean():+.4f} | Real={regimes['Real Switch (A->B)'][4].mean():+.4f}")
    print(f"  {'Policy':<32s} | {'Pure Trig':>9s} | {'Trap Trig':>9s} | {'Real Trig':>9s} | {'Real PPL':>8s} | {'Mix Cost':>9s}")
    print("  " + "-" * 90)
    sw_report = {"lambda_io": lambda_io, "mean_dl": {k: round(float(v[4].mean()), 4) for k, v in regimes.items()}, "policies": {}}
    weights = {"Pure (1-Dom)": 0.40, "Trap (8-tok insert)": 0.20, "Real Switch (A->B)": 0.40}
    for pname, fn in policies.items():
        mc = 0.0
        po = {}
        for rname, (lk, ls, gp, oop, gain) in regimes.items():
            dec = fn(gp, oop, gain)
            eff = np.where(dec, ls, lk)
            c = float((eff + lambda_io * dec.astype(np.float32)).mean())
            mc += weights[rname] * c
            po[rname] = {"trig_pct": round(100.0 * float(dec.mean()), 1), "ppl": round(float(np.exp(eff.mean())), 2)}
        po["mix_cost"] = round(mc, 4)
        sw_report["policies"][pname] = po
        print(f"  {pname:<32s} | {po['Pure (1-Dom)']['trig_pct']:8.1f}% | {po['Trap (8-tok insert)']['trig_pct']:8.1f}% | "
              f"{po['Real Switch (A->B)']['trig_pct']:8.1f}% | {po['Real Switch (A->B)']['ppl']:8.2f} | {mc:9.4f}")

    # 6x6 Domain-Pair Matrix (8 pairs per cell) for 3-panel heatmap!
    n_d = len(DOMAINS)
    fire_mat = np.zeros((n_d, n_d))
    dl_mat = np.zeros((n_d, n_d))
    for da in range(n_d):
        for db in range(n_d):
            cell = []
            for _ in range(8):
                ia = int(rng_ev.choice(va_buckets[da]))
                if da == db:
                    cell.append(va_seqs[ia])
                else:
                    ib = int(rng_ev.choice(va_buckets[db]))
                    cell.append(torch.cat([va_seqs[ia, :128], va_seqs[ib, 64:192]]))
            xb = torch.stack(cell).to(device)
            pn, pr, mo, lk, ls, _ = get_counterfactual(xb)
            with torch.no_grad():
                gp = torch.sigmoid(switch_head(pn, pr, mo, pinned_m))
            fire_mat[da, db] = float((gp >= 0.5).float().mean().item())
            dl_mat[da, db] = float((lk - ls).mean().item())

    return switch_head, sw_report, fire_mat, dl_mat


def save_3panel_heatmap(freq, pinned_cols, purity_r, fire_mat, dl_mat, lambda_io, out_path: Path):
    E = freq.shape[1]
    pinned_set = set(pinned_cols)
    routable = [c for c in range(E) if c not in pinned_set]
    freq_r = freq[:, routable]
    r_order = [routable[i] for i in np.lexsort((-freq_r.max(axis=0), freq_r.argmax(axis=0)))]
    col_order = list(pinned_cols) + r_order
    mat = freq[:, col_order]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 4.8), dpi=160, gridspec_kw={"width_ratios": [2.5, 1.0, 1.0]})

    ax = axes[0]
    im0 = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(DOM_LABELS)))
    ax.set_yticklabels(DOM_LABELS, fontweight="bold", fontsize=10)
    ax.set_xticks(range(E))
    labels = [f"P{c}" if c in pinned_set else f"C{c}" for c in col_order]
    ax.set_xticklabels(labels, rotation=55, fontsize=7.5)
    if pinned_cols:
        ax.axvline(len(pinned_cols) - 0.5, color="#111111", linewidth=2.0, linestyle="--")
    ax.set_title(f"A. Granite-3.1 v2 Columns ({len(pinned_cols)} Pinned [P*] + 10 Routed = M=16/32)\nRoutable Purity = {purity_r:.3f}", fontsize=10.5, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= 0.25:
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] > 0.58 else "black", fontsize=6)
    fig.colorbar(im0, ax=ax, fraction=0.02, pad=0.015)

    ax = axes[1]
    ax.imshow(fire_mat * 100.0, cmap="Blues", vmin=0.0, vmax=100.0)
    ax.set_xticks(range(len(DOM_LABELS))); ax.set_xticklabels(DOM_LABELS, fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(len(DOM_LABELS))); ax.set_yticklabels(DOM_LABELS, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Next Domain (B)"); ax.set_ylabel("Loaded Domain (A)")
    ax.set_title("B. SwitchGate Fire Rate (%)\nP(g >= 0.50 | A -> B)", fontsize=10, fontweight="bold")
    for i in range(len(DOM_LABELS)):
        for j in range(len(DOM_LABELS)):
            v = 100.0 * fire_mat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color="white" if v > 50 else "black", fontsize=8, fontweight="bold")

    ax = axes[2]
    ax.imshow(dl_mat, cmap="RdYlGn", vmin=-0.05, vmax=0.60)
    ax.set_xticks(range(len(DOM_LABELS))); ax.set_xticklabels(DOM_LABELS, fontsize=8.5, fontweight="bold")
    ax.set_yticks(range(len(DOM_LABELS))); ax.set_yticklabels(DOM_LABELS, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Next Domain (B)")
    ax.set_title(f"C. True Loss Gain dL (nats)\n(lambda_io = +{lambda_io:.2f})", fontsize=10, fontweight="bold")
    for i in range(len(DOM_LABELS)):
        for j in range(len(DOM_LABELS)):
            v = dl_mat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color="white" if v > 0.42 else "black", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# =============================================================================
# 6. Main Training & Diagnostics Pipeline
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--top-m", type=int, default=16)
    ap.add_argument("--n-pinned", type=int, default=6)
    ap.add_argument("--lora-rank", type=int, default=12)
    ap.add_argument("--attn-lora-rank", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-router", type=float, default=1.5e-4)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4)
    ap.add_argument("--kl-weight", type=float, default=0.80)
    ap.add_argument("--ce-weight", type=float, default=0.20)
    ap.add_argument("--kl-temp", type=float, default=1.0)
    ap.add_argument("--no-anneal", action="store_true")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--n-train-per-dom", type=int, default=800)
    ap.add_argument("--switch-lambda", type=float, default=0.15)
    args = ap.parse_args()

    t_start = time.perf_counter()
    print(f"=== Granite-3.1-1B-A400M DoubleRouter Retrofit v2 (Pinned S={args.n_pinned} + Routed {args.top_m-args.n_pinned} = M={args.top_m}/32) ===", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | steps={args.steps} | eff_bs={args.micro_batch*args.grad_accum} | "
          f"LoRA r={args.lora_rank}+attn r={args.attn_lora_rank} | loss={args.kl_weight}*KL(T={args.kl_temp})+{args.ce_weight}*CE\n", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    tr_seqs, tr_doms, va_seqs, va_doms = load_six_domain_splits(tokenizer, n_train_per_dom=args.n_train_per_dom, n_val_per_dom=60, seq_len=256)
    print(f"Loaded splits: train={len(tr_seqs)} seqs ({len(tr_seqs)*256/1e6:.2f}M tok), val={len(va_seqs)} seqs", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True).to(device)
    model.config.use_cache = False

    print("\n=== Step 0: Frozen Teacher Live Fact-Check Baseline (M=32/32) ===", flush=True)
    teacher_facts = run_live_fact_check(model, tokenizer, ctrl=None, max_new=32)
    for k, v in teacher_facts.items():
        print(f"  [TEACHER] {k!r} -> {v}", flush=True)

    print("\n=== Step 1: Collect Teacher Top-32 Logits, Uncentered Hungarian Alignment & Super-Columns ===", flush=True)
    cache = collect_teacher_cache(model, tr_seqs, va_seqs, va_doms, prefix_len=64, top_k_logits=32, batch_size=8)
    apply_l2_23_permutations(model, cache["perms"])
    pinned_cols = discover_pinned_super_columns(cache["aligned_col_usage"], n_pinned=args.n_pinned)

    print("\n=== Step 2: Attach PinnedCoarseColumnRouter & Self-Supervised Warm-Start ===", flush=True)
    coarse_router = PinnedCoarseColumnRouter(
        d_model=model.config.hidden_size, num_experts=32, pinned_cols=pinned_cols, hidden=512
    ).to(device)
    warmstart_pinned_coarse_router(coarse_router, cache["l1_pooled"], cache["aligned_col_usage"], top_m=args.top_m, steps=250)

    ctrl = DoubleRouterGraniteV2Controller(model, coarse_router, lora_rank=args.lora_rank, attn_lora_rank=args.attn_lora_rank)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Zero-shot eval right after warm-start (Step 0)
    zs0 = evaluate_student(ctrl, va_seqs, va_doms, top_m=args.top_m, prefix_len=64)
    gap0 = (zs0["val_ppl"] / cache["teacher_val_ppl"] - 1.0) * 100.0
    print(f"  [Step   0 Zero-Shot M={args.top_m}/32 (v1 was 93.13!)] val_ppl={zs0['val_ppl']:6.2f} ({gap0:+6.1f}% vs Teacher {cache['teacher_val_ppl']:.2f}) | "
          f"purity_r={zs0['purity_routable']:.3f} alive={zs0['alive']}/32", flush=True)
    print(f"    per-domain: {zs0['dom_ppl']}\n", flush=True)

    print(f"=== Step 3: Hybrid Self-Distillation (KL+CE, M: 24->20->{args.top_m} anneal, {args.steps} steps) ===", flush=True)
    param_groups = ctrl.trainable_param_groups(args.lr_router, args.lr_lora)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
    N_tr = tr_seqs.size(0)
    T_kl = args.kl_temp
    history = [{"step": 0, "val_ppl": round(zs0["val_ppl"], 3), "val_ce": round(zs0["val_ce"], 4), "purity_r": round(zs0["purity_routable"], 3), "dom_ppl": zs0["dom_ppl"]}]

    t_train = time.perf_counter()
    for step in range(1, args.steps + 1):
        # Optional brief M anneal (only if not --no-anneal); with Pinned Super-Columns Step 0 is already 8.5 PPL at M=16!
        if args.no_anneal:
            cur_m = args.top_m
        elif step <= int(args.steps * 0.15):
            cur_m = max(args.top_m, 20)
        else:
            cur_m = args.top_m

        # Warmup + cosine LR
        warmup = max(20, int(args.steps * 0.06))
        if step <= warmup:
            lr_mult = step / warmup
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr_router * lr_mult
        opt.param_groups[1]["lr"] = args.lr_lora * lr_mult

        model.train()
        coarse_router.train()
        opt.zero_grad(set_to_none=True)
        kl_acc = ce_acc = aux_acc = 0.0
        # Keep expert_bias frozen (0.0) so warm-started 32/32 columns stay alive without aggressive bias drift!
        update_b = False

        for acc_i in range(args.grad_accum):
            b_idx = torch.randint(0, N_tr, (args.micro_batch,))
            x = tr_seqs[b_idx].to(device)
            t_vals = cache["top_vals"][b_idx].to(device=device, dtype=torch.float32)  # [B, 192, 32]
            t_idx = cache["top_idx"][b_idx].to(device=device, dtype=torch.long)
            p_teacher = torch.softmax(t_vals / T_kl, dim=-1)

            p_lens = torch.randint(32, 65, (args.micro_batch,), device=device)
            ctrl.ctx["prefix_lens"] = p_lens
            ctrl.ctx["top_m"] = cur_m
            ctrl.ctx["update_bias"] = (update_b and acc_i == args.grad_accum - 1)
            ctrl.ctx["forced_mask"] = None
            ctrl.ctx["bypass_hook"] = False
            ctrl.ctx["split_t"] = None

            with torch.amp.autocast("cuda", dtype=dtype):
                logits = model(input_ids=x, use_cache=False).logits
            sl = logits[:, 63:-1, :].float()  # [B, 192, V]
            sy = x[:, 64:]

            # Temperature-scaled Top-32 KL (scaled by T^2 per Hinton et al.)
            log_p_s_T = F.log_softmax(sl / T_kl, dim=-1)
            g_log_p_s = log_p_s_T.gather(-1, t_idx)
            kl_loss = (p_teacher * (torch.log(p_teacher.clamp(min=1e-9)) - g_log_p_s)).sum(dim=-1).mean() * (T_kl * T_kl)

            # Ground-truth CE anchor
            ce_loss = F.cross_entropy(sl.reshape(-1, sl.size(-1)), sy.reshape(-1))
            aux_loss = ctrl.ctx["aux_loss"]

            loss = (args.kl_weight * kl_loss + args.ce_weight * ce_loss + 0.005 * aux_loss) / args.grad_accum
            loss.backward()

            kl_acc += kl_loss.item() / args.grad_accum
            ce_acc += ce_loss.item() / args.grad_accum
            aux_acc += aux_loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()

        if step % 15 == 0 or step == 1:
            el = time.perf_counter() - t_train
            sps = step / max(el, 1e-6)
            eta = (args.steps - step) / max(sps, 1e-6)
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [KL+CE] step {step:3d}/{args.steps} (M={cur_m:2d}) | kl={kl_acc:.4f} ce={ce_acc:.4f} aux={aux_acc:.4f} | "
                  f"{sps:.2f} st/s | ETA {eta/60:.1f}m | VRAM {vram:.2f}GB", flush=True)

        if step % args.val_every == 0 or step == args.steps:
            ev = evaluate_student(ctrl, va_seqs, va_doms, top_m=args.top_m, prefix_len=64)
            gap = (ev["val_ppl"] / cache["teacher_val_ppl"] - 1.0) * 100.0
            print(f"    >>> VAL step {step:3d} (M={args.top_m}/32) | val_ppl={ev['val_ppl']:6.2f} ({gap:+5.1f}% vs Teacher {cache['teacher_val_ppl']:.2f}) | "
                  f"purity_r={ev['purity_routable']:.3f} alive={ev['alive']}/32 | {ev['dom_ppl']}", flush=True)
            history.append({"step": step, "val_ppl": round(ev["val_ppl"], 3), "val_ce": round(ev["val_ce"], 4), "purity_r": round(ev["purity_routable"], 3), "dom_ppl": ev["dom_ppl"]})

    # Step 4: Adaptive M Sweep + Pruning + Live Fact Check!
    print(f"\n=== Step 4: Adaptive M Sweep (Zero-Shot), Static -50% Pruning & Live Fact-Check ===", flush=True)
    m_sweep = {}
    for mv in [12, 16, 20, 24, 32]:
        evm = evaluate_student(ctrl, va_seqs, va_doms, top_m=mv, prefix_len=64)
        gm = (evm["val_ppl"] / cache["teacher_val_ppl"] - 1.0) * 100.0
        m_sweep[str(mv)] = {"val_ppl": round(evm["val_ppl"], 3), "gap_pct": round(gm, 2), "dom_ppl": evm["dom_ppl"]}
        print(f"  [Adaptive M={mv:2d}/32] val_ppl={evm['val_ppl']:6.2f} ({gm:+5.1f}% vs Teacher {cache['teacher_val_ppl']:.2f}) | {evm['dom_ppl']}", flush=True)

    final_ev = evaluate_student(ctrl, va_seqs, va_doms, top_m=args.top_m, prefix_len=64)
    final_gap = (final_ev["val_ppl"] / cache["teacher_val_ppl"] - 1.0) * 100.0

    # Calibrate static pruning bundles on train subset
    tr_sub = torch.arange(0, len(tr_seqs), max(1, len(tr_seqs) // 360))[:360]
    cal_freq = evaluate_student(ctrl, tr_seqs[tr_sub], tr_doms[tr_sub.numpy()], top_m=args.top_m, prefix_len=64)["freq"]
    pruning_report = {}
    for d_idx, d_name in enumerate(DOMAINS):
        sub_m = (va_doms == d_idx)
        order = np.argsort(-cal_freq[d_idx])
        best_m = torch.zeros(32, dtype=torch.bool); best_m[order[:args.top_m]] = True
        worst_m = torch.zeros(32, dtype=torch.bool); worst_m[order[-args.top_m:]] = True
        rb = evaluate_student(ctrl, va_seqs[sub_m], va_doms[sub_m], top_m=args.top_m, prefix_len=64, forced_mask=best_m)
        rw = evaluate_student(ctrl, va_seqs[sub_m], va_doms[sub_m], top_m=args.top_m, prefix_len=64, forced_mask=worst_m)
        fp = final_ev["dom_ppl"][d_name]
        db = (rb["val_ppl"] / fp - 1.0) * 100.0
        dw = (rw["val_ppl"] / fp - 1.0) * 100.0
        pruning_report[d_name] = {
            "teacher_ppl": cache["teacher_dom_ppl"][d_name],
            "retrofit_full_ppl": fp,
            "best_m_ppl": round(rb["val_ppl"], 2),
            "best_m_delta_pct": round(db, 2),
            "worst_m_ppl": round(rw["val_ppl"], 2),
            "worst_m_delta_pct": round(dw, 2),
        }
        print(f"  [{d_name:7s}] Teacher: {cache['teacher_dom_ppl'][d_name]:5.2f} | DR-v2: {fp:5.2f} | BEST-{args.top_m}: {rb['val_ppl']:5.2f} ({db:+6.2f}%) | WORST-{args.top_m}: {rw['val_ppl']:7.2f} ({dw:+8.1f}%)", flush=True)

    # Live Factual & Code Comparison!
    print("\n  --- Live Generation Fact-Check (Teacher M=32 vs Student M=16 & M=20) ---", flush=True)
    facts_m16 = run_live_fact_check(model, tokenizer, ctrl=ctrl, top_m=16, max_new=32)
    facts_m20 = run_live_fact_check(model, tokenizer, ctrl=ctrl, top_m=20, max_new=32)
    for k in teacher_facts:
        print(f"  PROMPT: {k!r}", flush=True)
        print(f"    Teacher (32): {teacher_facts[k]}", flush=True)
        print(f"    DR-v2   (16): {facts_m16[k]}", flush=True)
        print(f"    DR-v2   (20): {facts_m20[k]}", flush=True)

    # Step 5: Train & Eval Loss-Aware SwitchGateHead on Granite!
    switch_head, sw_report, fire_mat, dl_mat = train_and_eval_granite_switchgate(
        ctrl, tr_seqs, tr_doms, va_seqs, va_doms, top_m=args.top_m, lambda_io=args.switch_lambda, steps=200
    )

    hm_path = OUT_DIR / "granite_3.1_v2_3panel_heatmap.png"
    save_3panel_heatmap(final_ev["freq"], pinned_cols, final_ev["purity_routable"], fire_mat, dl_mat, args.switch_lambda, hm_path)

    # Save compact delta checkpoint + report
    delta_ckpt = {
        "granite_retrofit_v2": True,
        "base_model_id": MODEL_ID,
        "top_m": args.top_m,
        "pinned_cols": pinned_cols,
        "lora_rank": args.lora_rank,
        "attn_lora_rank": args.attn_lora_rank,
        "steps": args.steps,
        "perms": [p.tolist() for p in cache["perms"]],
        "coarse_router": {k: v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu() for k, v in coarse_router.state_dict().items()},
        "switch_head": {k: v.detach().cpu().to(torch.float32) for k, v in switch_head.state_dict().items()},
        "layers_l2_23": [
            {
                "router_weight": m.router_weight.detach().cpu().to(torch.bfloat16),
                "gu_A": m.gu_A.detach().cpu().to(torch.bfloat16),
                "gu_B": m.gu_B.detach().cpu().to(torch.bfloat16),
                "dn_A": m.dn_A.detach().cpu().to(torch.bfloat16),
                "dn_B": m.dn_B.detach().cpu().to(torch.bfloat16),
            }
            for m in ctrl.lora_moes
        ],
        "attn_o_loras_l2_23": [
            {"A": a.A.detach().cpu().to(torch.bfloat16), "B": a.B.detach().cpu().to(torch.bfloat16)}
            for a in ctrl.attn_loras
        ],
        "teacher_val_ppl": round(cache["teacher_val_ppl"], 3),
        "retrofit_val_ppl": round(final_ev["val_ppl"], 3),
        "purity_routable": round(final_ev["purity_routable"], 3),
    }
    ckpt_path = OUT_DIR / "granite_3.1_double_router_v2_m16.pt"
    torch.save(delta_ckpt, ckpt_path)

    report = {
        "model_id": MODEL_ID,
        "version": "v2_pinned_klce_switchgate",
        "top_m": args.top_m,
        "pinned_cols": pinned_cols,
        "steps": args.steps,
        "lora_rank": args.lora_rank,
        "attn_lora_rank": args.attn_lora_rank,
        "kl_weight": args.kl_weight,
        "ce_weight": args.ce_weight,
        "kl_temp": args.kl_temp,
        "teacher_val_ppl": round(cache["teacher_val_ppl"], 3),
        "teacher_dom_ppl": cache["teacher_dom_ppl"],
        "zeroshot_m16_ppl": round(zs0["val_ppl"], 3),
        "retrofit_val_ppl": round(final_ev["val_ppl"], 3),
        "retrofit_gap_pct": round(final_gap, 2),
        "retrofit_dom_ppl": final_ev["dom_ppl"],
        "purity_routable": round(final_ev["purity_routable"], 3),
        "alive": final_ev["alive"],
        "m_sweep": m_sweep,
        "history": history,
        "pruning": pruning_report,
        "switch_gate": sw_report,
        "live_fact_check": {"teacher": teacher_facts, "m16": facts_m16, "m20": facts_m20},
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    rep_path = OUT_DIR / "granite_3.1_v2_report.json"
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved delta ckpt ({ckpt_path.stat().st_size/1e6:.1f} MB) -> {ckpt_path}", flush=True)
    print(f"Saved report -> {rep_path}", flush=True)
    print(f"Saved 3-panel heatmap -> {hm_path}", flush=True)
    print(f"ALL DONE in {(time.perf_counter()-t_start)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
