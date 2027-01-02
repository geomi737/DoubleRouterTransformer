#!/usr/bin/env python3
"""
Granite-3.1-1B-A400M DoubleRouter Retrofit v3 — Pure Router-Only (100% Frozen Experts!)
RTX 4060 8 GB:
  - ALL 768 Granite experts, Attention, Embeddings, LayerNorms, and LM Head are 100% FROZEN.
  - Zero forgetting of 10T-token knowledge; at M=32/32, exact mathematical identity with Teacher (PPL=3.524).
  - Compact delta checkpoint (~4-5 MB: CoarseRouter + SwitchGate + 20 FineRouter deltas).

Key upgrades over v1/v2:
  1. Per-Layer Energy-Based Super-Expert Pinning (`w * ||out||_2`, S=6 per layer independently)
     -> guarantees capturing hidden massive-activation super-experts like L05 E04 (69.6x norm!),
        L02 E26 (13.8x energy), L23 E16 (10.3x energy).
  2. Centered Weighted Hungarian Vertical Alignment on the remaining (32 - S = 26) routable experts.
  3. Resident end-layers L0..L2 + L23 (only 4/24 layers full; L3..L22 vertically routed).
  4. Zero-Distortion Straight-Through Identity Gate in CoarseRouter (exact 1.0x in forward!).
  5. Online Teacher-Student Self-Distillation (0% CE!):
       Full-Vocab KL + Relative Layer-wise MoE Output MSE + Predictive Continuation Coarse KL
     with native Adaptive-M training (70% M=16, 30% M=20).
  6. Loss-Aware SwitchGateHead trained on Layer-2 pooled window via Counterfactual Loss-Gain.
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
OUT_DIR = ROOT / "results_real_moe_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "ibm-granite/granite-3.1-1b-a400m-base"
DOMAINS = ["en_chat", "ru_chat", "code", "math", "medical", "legal"]
DOM_LABELS = ["EN", "RU", "CODE", "MATH", "MED", "LEG"]

RESIDENT_START = 3   # L0, L1, L2 are resident (unmasked)
RESIDENT_END = 23    # L23 is resident (unmasked); routed layers are L3..L22 (20 layers)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32


# =============================================================================
# 1. Data Loading (Exact Apples-to-Apples Held-Out Val Split with v1/v2)
# =============================================================================

def load_six_domain_splits(tokenizer, n_train_per_dom=1200, n_val_per_dom=60, seq_len=256):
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
# 2. PinnedCoarseRouterV3 + SwitchGateHead + FrozenExpertRouterV3
# =============================================================================

class PinnedCoarseRouterV3(nn.Module):
    """
    Level-1 Cosine-Sigmoid Coarse Router hooked at Layer-2 output.
    Columns `0..n_pinned-1` are per-layer Energy-Pinned Super-Experts (always resident).
    Columns `n_pinned..31` are vertically aligned domain columns dynamically selected.

    Uses Zero-Distortion Straight-Through Identity Gate:
      - In forward: EXACT 1.0x scaling (zero softmax distortion at Step 0!).
      - In backward (train only): smooth gradient flows into CoarseRouter logits.
    """

    def __init__(self, d_model: int = 1024, num_experts: int = 32, n_pinned: int = 6, hidden: int = 512):
        super().__init__()
        self.num_experts = num_experts
        self.n_pinned = n_pinned
        pinned_cols = list(range(n_pinned))
        routable_cols = list(range(n_pinned, num_experts))

        pinned_mask = torch.zeros(num_experts, dtype=torch.bool)
        if pinned_cols:
            pinned_mask[pinned_cols] = True
        self.register_buffer("pinned_mask", pinned_mask)
        self.register_buffer("pinned_idx", torch.tensor(pinned_cols, dtype=torch.long))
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

    def forward_from_pooled(self, pooled: torch.Tensor, top_m: int, use_ste: bool = True):
        B = pooled.size(0)
        with torch.amp.autocast("cuda", enabled=False):
            q = F.normalize(self.proj(pooled.float()), dim=-1)
            c = F.normalize(self.centroids.float(), dim=-1)
            scale = self.logit_scale.float().exp().clamp(1.0, 20.0)
            raw_logits = (q @ c.T) * scale   # [B, E]
            raw_probs = torch.sigmoid(raw_logits)

            k_dyn = max(0, min(top_m - self.n_pinned, self.n_routable))
            sel_logits = raw_logits + self.expert_bias.float().unsqueeze(0)
            if self.n_pinned > 0:
                sel_logits = sel_logits.masked_fill(self.pinned_mask.unsqueeze(0), -1e9)

            if k_dyn > 0:
                _, dyn_cols = sel_logits.topk(k_dyn, dim=-1)
            else:
                dyn_cols = torch.empty((B, 0), dtype=torch.long, device=pooled.device)

            if self.n_pinned > 0:
                pin_exp = self.pinned_idx.unsqueeze(0).expand(B, -1)
                top_cols = torch.cat([pin_exp, dyn_cols], dim=-1)
            else:
                top_cols = dyn_cols

            col_mask = torch.zeros((B, self.num_experts), dtype=torch.bool, device=pooled.device)
            col_mask.scatter_(1, top_cols, True)

            # Zero-Distortion STE Identity Gate!
            if use_ste and k_dyn > 0:
                col_scale_dense = torch.ones((B, self.num_experts), dtype=torch.float32, device=pooled.device)
                dyn_probs = raw_probs.gather(1, dyn_cols)
                norm_p = dyn_probs / dyn_probs.mean(dim=-1, keepdim=True).clamp(min=1e-4)
                dyn_ste = 1.0 + 0.25 * (norm_p - norm_p.detach())  # exact 1.0 in forward!
                col_scale_dense.scatter_(1, dyn_cols, dyn_ste)
            else:
                col_scale_dense = None

            # Gentle load-balancing aux_loss strictly on routable columns
            routable_probs = raw_probs[:, self.routable_idx]
            load = routable_probs.mean(dim=0)
            aux_loss = ((load - load.mean()) ** 2).mean() * float(self.n_routable)

            return top_cols, dyn_cols, col_mask, col_scale_dense, raw_logits, raw_probs, aux_loss


class GraniteSwitchGateHead(nn.Module):
    """Lightweight (~45K param) Loss-Aware SwitchGate on top of Granite's PinnedCoarseRouterV3."""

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


class FrozenExpertRouterV3(nn.Module):
    """
    Drop-in replacement for GraniteMoeMoE (layers 3..22):
      - Base expert tensors (`gate_up_proj`, `down_proj`) and `orig_router_weight` are 100% FROZEN buffers.
      - ONLY trainable params (~32.8K per layer, ~655K total across 20 layers):
          router_delta [32, 1024]  (zero-init -> exact identity at Step 0!)
          log_temp     [1]         (tau = exp(log_temp).clamp(0.5, 2.0))
          out_gain     [1]         (clamped [0.7, 1.4])
    """

    def __init__(self, orig_moe, layer_slot: int):
        super().__init__()
        self.layer_slot = layer_slot
        self.num_experts = orig_moe.experts.num_experts
        self.hidden_dim = orig_moe.experts.hidden_dim
        self.intermediate_dim = orig_moe.experts.intermediate_dim
        self.top_k = orig_moe.router.top_k
        self.act_fn = orig_moe.experts.act_fn

        # Frozen original weights
        self.register_buffer("orig_router_weight", orig_moe.router.weight.detach().float().clone())
        self.register_buffer("gate_up_proj", orig_moe.experts.gate_up_proj.detach().clone())
        self.register_buffer("down_proj", orig_moe.experts.down_proj.detach().clone())

        # Tiny trainable router delta (exact identity at Step 0!)
        self.router_delta = nn.Parameter(torch.zeros_like(self.orig_router_weight))
        self.log_temp = nn.Parameter(torch.zeros(1))
        self.out_gain = nn.Parameter(torch.ones(1))
        self.ctx = None

    def _dispatch_experts(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        final_out = torch.zeros_like(x)
        w_cast = top_k_weights.to(x.dtype)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()

        for e in expert_hit:
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = x[token_idx]
            gate, up = F.linear(cur, self.gate_up_proj[e]).chunk(2, dim=-1)
            out_e = F.linear(self.act_fn(gate) * up, self.down_proj[e])
            out_e = out_e * w_cast[token_idx, top_k_pos, None]
            final_out.index_add_(0, token_idx, out_e.to(final_out.dtype))
        return final_out

    def forward(self, layer_input: torch.Tensor) -> torch.Tensor:
        B, T, D = layer_input.shape
        x = layer_input.reshape(-1, D)
        ctx = self.ctx

        # 1) Online Teacher pass (exact frozen original Granite router & experts!)
        if ctx is not None and ctx.get("teacher_mode", False):
            with torch.no_grad():
                logits = F.linear(x.float(), self.orig_router_weight)
                top_k_logits, top_k_index = logits.topk(self.top_k, dim=-1)
                top_k_weights = torch.softmax(top_k_logits, dim=-1)
                out = self._dispatch_experts(x, top_k_index, top_k_weights).view(B, T, D)
                if ctx.get("record_teacher_outs", False):
                    ctx["teacher_moe_outs"][self.layer_slot] = out.detach()
                return out

        col_mask = ctx.get("col_mask") if ctx is not None else None
        col_scale = ctx.get("col_scale") if ctx is not None else None
        split_t = ctx.get("split_t") if ctx is not None else None

        # 2) Exact M=32 bypass (bit-for-bit identical to original Teacher!)
        if split_t is None and (col_mask is None or bool(col_mask.all().item())):
            logits = F.linear(x.float(), self.orig_router_weight)
            top_k_logits, top_k_index = logits.topk(self.top_k, dim=-1)
            top_k_weights = torch.softmax(top_k_logits, dim=-1)
            return self._dispatch_experts(x, top_k_index, top_k_weights).view(B, T, D)

        # 3) Student masked mode with learned FineRouter delta, temperature & gain
        logits = F.linear(x.float(), self.orig_router_weight + self.router_delta)
        if split_t is not None and T > split_t:
            m1 = ctx["col_mask_1"].unsqueeze(1).expand(B, split_t, self.num_experts)
            m2 = ctx["col_mask_2"].unsqueeze(1).expand(B, T - split_t, self.num_experts)
            m_full = torch.cat([m1, m2], dim=1).reshape(B * T, self.num_experts)
            logits = logits.masked_fill(~m_full, -1e9)
            sc_full = None
        else:
            m = col_mask.unsqueeze(1).expand(B, T, self.num_experts).reshape(B * T, self.num_experts)
            logits = logits.masked_fill(~m, -1e9)
            sc_full = col_scale.unsqueeze(1).expand(B, T, self.num_experts).reshape(B * T, self.num_experts) if col_scale is not None else None

        top_k_logits, top_k_index = logits.topk(self.top_k, dim=-1)
        tau = self.log_temp.float().exp().clamp(0.5, 2.0)
        top_k_weights = torch.softmax(top_k_logits / tau, dim=-1)
        if sc_full is not None:
            top_k_weights = top_k_weights * sc_full.gather(1, top_k_index)
        gain = self.out_gain.float().clamp(0.7, 1.4)
        top_k_weights = top_k_weights * gain

        out = self._dispatch_experts(x, top_k_index, top_k_weights).view(B, T, D)
        if ctx is not None and ctx.get("record_student_outs", False):
            ctx["student_moe_outs"][self.layer_slot] = out
        return out


# =============================================================================
# 3. Balanced Calibration: Per-Layer Energy Pinning + Centered Weighted Hungarian
# =============================================================================

def centered_hungarian_align(act_sub: torch.Tensor, n_iters: int = 12):
    """act_sub: [L_sub, E_rem, N_align]. Centered along sequence dim -> maximizes domain correlation."""
    L_sub, E_rem, _ = act_sub.shape
    prof = act_sub - act_sub.mean(dim=2, keepdim=True)
    prof = F.normalize(prof, dim=2)
    perms = [np.arange(E_rem, dtype=np.int64) for _ in range(L_sub)]
    for _ in range(n_iters):
        for l in range(L_sub):
            others = F.normalize(
                torch.stack([prof[j, perms[j]] for j in range(L_sub) if j != l], dim=0).mean(dim=0),
                dim=-1,
            )
            row_ind, col_ind = linear_sum_assignment(-(prof[l] @ others.T).numpy())
            new_p = np.empty(E_rem, dtype=np.int64)
            for orig_e, tc in zip(row_ind, col_ind):
                new_p[tc] = orig_e
            perms[l] = new_p
    return perms


def mean_cross_layer_sim(act_sub: torch.Tensor, perms: list[np.ndarray], centered: bool = True) -> float:
    L_sub = act_sub.size(0)
    prof = act_sub - act_sub.mean(dim=2, keepdim=True) if centered else act_sub
    prof = F.normalize(prof, dim=2)
    al = torch.stack([prof[l, perms[l]] for l in range(L_sub)], dim=0)
    sims = [(al[i] * al[j]).sum(dim=-1).mean().item() for i in range(L_sub) for j in range(i + 1, L_sub)]
    return float(np.mean(sims))


@torch.no_grad()
def evaluate_raw_teacher(model, va_seqs, va_doms, prefix_len=64, batch_size=8):
    model.eval()
    N_val = va_seqs.size(0)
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
    ce = val_nll / max(val_tok, 1)
    dom_ppl = {DOMAINS[d]: round(math.exp(dom_nll[d] / max(dom_tok[d], 1)), 2) for d in range(len(DOMAINS))}
    return ce, math.exp(ce), dom_ppl


@torch.no_grad()
def calibrate_and_align_granite(
    model,
    tr_seqs: torch.Tensor,
    tr_doms: np.ndarray,
    va_seqs: torch.Tensor,
    va_doms: np.ndarray,
    n_pinned: int = 6,
    n_align_per_dom: int = 100,
    n_norm_per_dom: int = 20,
    prefix_len: int = 64,
    batch_size: int = 8,
):
    """
    1. Evaluates unpermuted Teacher held-out val PPL.
    2. Runs a balanced 6-domain calibration pass to compute per-expert `mean_norm[l, e]` (using dim=-1!)
       and per-expert energy `w_sum[l, e] * mean_norm[l, e]`.
    3. Per-layer independently pins the top-S highest-energy experts into columns `0..S-1`.
    4. Runs Centered Weighted Hungarian on the remaining `32 - S` experts across L3..L22.
    5. Applies permutations in-place and verifies exact mathematical equivalence.
    6. Collects `tr_l2_pooled` (FP16) and `tr_cont_energy` (FP32) across ALL train seqs for predictive CoarseRouter.
    """
    model.eval()
    layers = model.model.layers
    L = len(layers)
    E = model.config.num_local_experts
    K = model.config.num_experts_per_tok
    D = model.config.hidden_size
    L_sub = RESIDENT_END - RESIDENT_START  # 20

    # 1) Baseline Teacher eval
    t_ce_b, t_ppl_b, t_dom_ppl = evaluate_raw_teacher(model, va_seqs, va_doms, prefix_len=prefix_len, batch_size=batch_size)
    print(f"  [Teacher M=32/32] val_ce={t_ce_b:.4f} (PPL={t_ppl_b:.3f}) | {t_dom_ppl}", flush=True)

    # 2) Build strictly balanced shuffled calibration subsets
    rng = np.random.default_rng(42)
    align_idx_list, norm_idx_list = [], []
    for d_idx in range(len(DOMAINS)):
        pool = np.where(tr_doms == d_idx)[0]
        chosen = rng.choice(pool, size=min(n_align_per_dom, len(pool)), replace=False)
        align_idx_list.append(chosen)
        norm_idx_list.append(chosen[: min(n_norm_per_dom, len(chosen))])
    align_idx = np.concatenate(align_idx_list)
    rng.shuffle(align_idx)
    norm_set = set(np.concatenate(norm_idx_list).tolist())
    # Ensure norm seqs are processed cleanly
    norm_idx = np.concatenate(norm_idx_list)
    rng.shuffle(norm_idx)
    align_seqs = tr_seqs[align_idx]
    norm_seqs = tr_seqs[norm_idx]

    hook_state = {"choices": [None] * L, "weights": [None] * L, "inps": {}}
    orig_fwds = []
    for l_idx, layer in enumerate(layers):
        r = layer.block_sparse_moe.router
        orig = r.forward
        orig_fwds.append((r, orig))

        def make_f(orig_fn, li):
            def fn(hs):
                rl, tw, ti = orig_fn(hs)
                hook_state["weights"][li] = tw.detach().float().cpu()
                hook_state["choices"][li] = ti.detach().cpu()
                return rl, tw, ti
            return fn
        r.forward = make_f(orig, l_idx)

    # 2a) Compute balanced expert output norms & energies using `oe.norm(dim=-1)`!
    sum_norm = torch.zeros((L, E), dtype=torch.float32)
    cnt_tok = torch.zeros((L, E), dtype=torch.float32)
    w_sum = torch.zeros((L, E), dtype=torch.float32)
    pre_handles = []
    for l_idx, layer in enumerate(layers):
        def make_pre(li):
            def pre(_m, inp):
                hook_state["inps"][li] = inp[0].detach()
            return pre
        pre_handles.append(layer.block_sparse_moe.register_forward_pre_hook(make_pre(l_idx)))

    t0 = time.perf_counter()
    for start in range(0, len(norm_seqs), batch_size):
        x = norm_seqs[start : start + batch_size].to(device)
        B, T = x.shape
        with torch.amp.autocast("cuda", dtype=dtype):
            _ = model(input_ids=x, use_cache=False)
        for li in range(L):
            ch = hook_state["choices"][li].view(B * T, K).to(device)
            ww = hook_state["weights"][li].view(B * T, K).to(device)
            ix = hook_state["inps"][li].reshape(-1, D)
            ex = layers[li].block_sparse_moe.experts
            with torch.amp.autocast("cuda", dtype=dtype):
                for e in range(E):
                    pk = (ch == e)
                    tm = pk.any(dim=-1)
                    nt = int(tm.sum().item())
                    if nt == 0:
                        continue
                    g, u = F.linear(ix[tm], ex.gate_up_proj[e]).chunk(2, dim=-1)
                    oe = F.linear(ex.act_fn(g) * u, ex.down_proj[e]).float()
                    we = (ww[tm] * pk[tm].float()).sum(dim=-1)
                    sum_norm[li, e] += oe.norm(dim=-1).sum().cpu()  # CRITICAL: keyword dim=-1!
                    cnt_tok[li, e] += nt
                    w_sum[li, e] += we.sum().cpu()

    for h in pre_handles:
        h.remove()

    assert int(cnt_tok.min().item()) > 0, f"Found zero-count expert in norm calibration! min={cnt_tok.min().item()}"
    mean_norm = sum_norm / cnt_tok
    assert float(mean_norm.min().item()) > 0.0, f"mean_norm has zero entries! min={mean_norm.min().item()}"
    energy = w_sum * mean_norm

    l5_ratio = float((mean_norm[5].max() / mean_norm[5].median()).item())
    l5_top_e = int(mean_norm[5].argmax().item())
    print(f"  Balanced norm profile ({len(norm_seqs)} seqs, min_tok={int(cnt_tok.min().item())}) in {time.perf_counter()-t0:.1f}s | "
          f"L05 max/med norm={l5_ratio:.1f}x (E{l5_top_e:02d})", flush=True)

    # 2b) Collect weighted routing profiles `cal_w` on `align_seqs` for Centered Hungarian
    N_al = len(align_seqs)
    cal_w = torch.zeros((L_sub, E, N_al), dtype=torch.float32)
    for start in range(0, N_al, batch_size):
        end = min(start + batch_size, N_al)
        x = align_seqs[start:end].to(device)
        B, T = x.shape
        with torch.amp.autocast("cuda", dtype=dtype):
            _ = model(input_ids=x, use_cache=False)
        for i in range(L_sub):
            li = RESIDENT_START + i
            ch = hook_state["choices"][li].view(B, T, K)
            ww = hook_state["weights"][li].view(B, T, K)
            for bi in range(B):
                wf = torch.zeros(E).scatter_add_(0, ch[bi].reshape(-1), ww[bi].reshape(-1))
                cal_w[i, :, start + bi] = wf / wf.sum().clamp(min=1e-6)

    # 3) Per-Layer Energy Pinning FIRST -> Centered Weighted Hungarian on remaining (32 - S) experts!
    pinned_per_layer, rem_per_layer = [], []
    for i in range(L_sub):
        li = RESIDENT_START + i
        order = torch.argsort(energy[li], descending=True).tolist()
        pinned_per_layer.append(order[:n_pinned])
        rem_per_layer.append(order[n_pinned:])

    rem_act = torch.stack([cal_w[i, rem_per_layer[i]] for i in range(L_sub)], dim=0)  # [20, 26, N_al]
    sim_b = mean_cross_layer_sim(rem_act, [np.arange(E - n_pinned) for _ in range(L_sub)], centered=True)
    rem_perms = centered_hungarian_align(rem_act, n_iters=12)
    sim_a = mean_cross_layer_sim(rem_act, rem_perms, centered=True)

    perms = []
    for i in range(L_sub):
        full_p = np.array(pinned_per_layer[i] + [rem_per_layer[i][j] for j in rem_perms[i]], dtype=np.int64)
        perms.append(full_p)

    l5_pin = pinned_per_layer[5 - RESIDENT_START]
    l23_msg = "resident"
    print(f"  Per-layer Energy Pinning (S={n_pinned}): L05 pinned={l5_pin} (E04 pinned={4 in l5_pin}) | L23={l23_msg}", flush=True)
    print(f"  Centered Weighted Hungarian (26 routable cols, L3..L22): cross-layer cosine {sim_b:+.4f} -> {sim_a:+.4f}", flush=True)

    # Remove router hooks before permuting weights
    for r, orig in orig_fwds:
        r.forward = orig

    # 4) Apply permutations in-place to L3..L22 and verify exact Teacher equivalence!
    with torch.no_grad():
        for i in range(L_sub):
            li = RESIDENT_START + i
            p = torch.tensor(perms[i], dtype=torch.long, device=device)
            moe = layers[li].block_sparse_moe
            moe.router.weight.data.copy_(moe.router.weight.data[p])
            moe.experts.gate_up_proj.data.copy_(moe.experts.gate_up_proj.data[p])
            moe.experts.down_proj.data.copy_(moe.experts.down_proj.data[p])

    t_ce_a, t_ppl_a, _ = evaluate_raw_teacher(model, va_seqs, va_doms, prefix_len=prefix_len, batch_size=batch_size)
    equiv_d = abs(t_ce_a - t_ce_b)
    print(f"  Exact equivalence check after perm: Δval_ce={equiv_d:.6f} (PPL {t_ppl_b:.3f} -> {t_ppl_a:.3f})", flush=True)
    assert equiv_d < 5e-3, f"Permutation equivalence check failed! Δval_ce={equiv_d}"

    # Aligned mean_norm for L3..L22
    aligned_mean_norm = torch.stack([mean_norm[RESIDENT_START + i, perms[i]] for i in range(L_sub)], dim=0)  # [20, 32]

    # 5) Collect `tr_l2_pooled` (FP16) & `tr_cont_energy` (FP32) on ALL train seqs (for predictive CoarseRouter!)
    l2_box = {"out": None}
    h_l2 = layers[RESIDENT_START - 1].register_forward_hook(
        lambda _m, _i, o: l2_box.__setitem__("out", (o[0] if isinstance(o, tuple) else o).detach())
    )
    orig_fwds2 = []
    for i in range(L_sub):
        li = RESIDENT_START + i
        r = layers[li].block_sparse_moe.router
        orig = r.forward
        orig_fwds2.append((r, orig))

        def make_f2(orig_fn, slot):
            def fn(hs):
                rl, tw, ti = orig_fn(hs)
                hook_state["weights"][slot] = tw.detach().float().cpu()
                hook_state["choices"][slot] = ti.detach().cpu()
                return rl, tw, ti
            return fn
        r.forward = make_f2(orig, i)

    N_tr = tr_seqs.size(0)
    tr_l2_pooled = torch.empty((N_tr, 3 * D), dtype=torch.float16)
    tr_cont_energy = torch.zeros((N_tr, E), dtype=torch.float32)
    p_lens_full = torch.full((batch_size,), prefix_len, dtype=torch.long, device=device)

    t1 = time.perf_counter()
    for start in range(0, N_tr, batch_size):
        end = min(start + batch_size, N_tr)
        x = tr_seqs[start:end].to(device)
        B, T = x.shape
        with torch.amp.autocast("cuda", dtype=dtype):
            _ = model(input_ids=x, use_cache=False)
        pooled = PinnedCoarseRouterV3.pool_prefix(l2_box["out"], p_lens_full[:B])
        tr_l2_pooled[start:end] = pooled.to(torch.float16).cpu()

        for i in range(L_sub):
            ch_c = hook_state["choices"][i].view(B, T, K)[:, prefix_len:, :]
            ww_c = hook_state["weights"][i].view(B, T, K)[:, prefix_len:, :]
            mn_i = aligned_mean_norm[i]  # [E]
            for bi in range(B):
                wf = torch.zeros(E).scatter_add_(0, ch_c[bi].reshape(-1), ww_c[bi].reshape(-1))
                ef = wf * mn_i
                tr_cont_energy[start + bi] += ef / ef.sum().clamp(min=1e-6)
    tr_cont_energy /= float(L_sub)
    h_l2.remove()
    for r, orig in orig_fwds2:
        r.forward = orig

    print(f"  Collected Layer-2 prefix features & continuation energy targets for {N_tr} seqs in {time.perf_counter()-t1:.1f}s", flush=True)
    return {
        "teacher_val_ce": t_ce_b,
        "teacher_val_ppl": t_ppl_b,
        "teacher_dom_ppl": t_dom_ppl,
        "perms": perms,
        "pinned_per_layer": pinned_per_layer,
        "sim_before": sim_b,
        "sim_after": sim_a,
        "equiv_delta_ce": equiv_d,
        "l5_norm_ratio": l5_ratio,
        "tr_l2_pooled": tr_l2_pooled,
        "tr_cont_energy": tr_cont_energy,
    }


def warmstart_predictive_coarse_router(
    coarse_router: PinnedCoarseRouterV3,
    tr_l2_pooled: torch.Tensor,
    tr_cont_energy: torch.Tensor,
    top_m: int = 16,
    steps: int = 300,
):
    """Predictive warm-start: Layer-2 prefix `[0..P)` -> continuation energy `[P..T)` over routable cols."""
    coarse_router.train()
    opt = torch.optim.AdamW(coarse_router.parameters(), lr=2e-3, weight_decay=0.01)
    N = tr_l2_pooled.size(0)
    r_idx = coarse_router.routable_idx.cpu()
    k_dyn = top_m - coarse_router.n_pinned

    cont_r = tr_cont_energy[:, r_idx]  # [N, 26]
    # Normalize over routable cols for clean KL distribution
    cont_dist = cont_r / cont_r.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    targets_bin = torch.zeros_like(cont_r)
    _, top_r = cont_r.topk(k_dyn, dim=-1)
    targets_bin.scatter_(1, top_r, 1.0)

    t0 = time.perf_counter()
    for _ in range(steps):
        b = torch.randint(0, N, (128,))
        x = tr_l2_pooled[b].to(device)
        p_tgt = torch.softmax(cont_dist[b].to(device) / 0.05, dim=-1)
        y_bin = targets_bin[b].to(device)
        _, _, _, _, raw_logits, _, aux = coarse_router.forward_from_pooled(x, top_m=top_m, use_ste=False)
        rl_r = raw_logits[:, coarse_router.routable_idx]
        kl_p = F.kl_div(F.log_softmax(rl_r, dim=-1), p_tgt, reduction="batchmean")
        bce = F.binary_cross_entropy_with_logits(rl_r, y_bin)
        loss = kl_p + 0.5 * bce + 0.005 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        coarse_router.eval()
        x = tr_l2_pooled[: min(512, N)].to(device)
        y_bin = targets_bin[: min(512, N)].to(device)
        _, dyn_cols, _, _, _, _, _ = coarse_router.forward_from_pooled(x, top_m=top_m, use_ste=False)
        full_pred = torch.zeros((x.size(0), coarse_router.num_experts), device=device).scatter_(1, dyn_cols, 1.0)
        pred_r = full_pred[:, coarse_router.routable_idx]
        overlap = (pred_r * y_bin).sum(dim=-1).mean().item() / max(k_dyn, 1)
    print(f"  Predictive warm-start ({steps} steps) in {time.perf_counter()-t0:.1f}s | "
          f"Routable Top-{k_dyn} continuation overlap = {overlap*100:.1f}%", flush=True)
    return overlap


# =============================================================================
# 4. Controller + Evaluation + Live Fact-Check
# =============================================================================

class DoubleRouterGraniteV3Controller:
    def __init__(self, model, coarse_router: PinnedCoarseRouterV3):
        self.model = model
        self.coarse_router = coarse_router
        self.n_routed = RESIDENT_END - RESIDENT_START
        self.ctx = {
            "teacher_mode": False,
            "record_teacher_outs": False,
            "record_student_outs": False,
            "teacher_moe_outs": [None] * self.n_routed,
            "student_moe_outs": [None] * self.n_routed,
            "prefix_lens": None,
            "top_m": 16,
            "use_ste": False,
            "col_mask": None,
            "col_scale": None,
            "raw_logits": None,
            "aux_loss": None,
            "top_cols": None,
            "dyn_cols": None,
            "forced_mask": None,
            "bypass_hook": False,
            "l2_out": None,
            "split_t": None,
            "col_mask_1": None,
            "col_mask_2": None,
        }
        self.router_moes = []

        # Freeze 100% of base Granite parameters!
        for p in model.parameters():
            p.requires_grad_(False)

        # Replace L3..L22 with FrozenExpertRouterV3 (L0..L2 and L23 stay 100% untouched & resident!)
        for slot, layer in enumerate(model.model.layers[RESIDENT_START:RESIDENT_END]):
            rmoe = FrozenExpertRouterV3(layer.block_sparse_moe, layer_slot=slot).to(device)
            rmoe.ctx = self.ctx
            layer.block_sparse_moe = rmoe
            self.router_moes.append(rmoe)

        # Hook Layer 2 output -> PinnedCoarseRouterV3
        def l2_post_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.ctx["l2_out"] = h
            if self.ctx["teacher_mode"] or self.ctx["bypass_hook"]:
                return
            B, T, _ = h.shape
            p_lens = self.ctx["prefix_lens"]
            if p_lens is None:
                p_lens = torch.full((B,), T, dtype=torch.long, device=h.device)
            pooled = PinnedCoarseRouterV3.pool_prefix(h, p_lens)
            top_cols, dyn_cols, col_mask, col_scale, raw_logits, _, aux_loss = self.coarse_router.forward_from_pooled(
                pooled, top_m=self.ctx["top_m"], use_ste=self.ctx["use_ste"]
            )
            if self.ctx["forced_mask"] is not None:
                fm = self.ctx["forced_mask"]
                col_mask = fm.unsqueeze(0).expand(B, -1).to(h.device) if fm.dim() == 1 else fm.to(h.device)
                col_scale = None
            elif self.ctx["top_m"] >= self.coarse_router.num_experts:
                col_mask = torch.ones((B, self.coarse_router.num_experts), dtype=torch.bool, device=h.device)
                col_scale = None
            self.ctx["top_cols"] = top_cols
            self.ctx["dyn_cols"] = dyn_cols
            self.ctx["col_mask"] = col_mask
            self.ctx["col_scale"] = col_scale
            self.ctx["raw_logits"] = raw_logits
            self.ctx["aux_loss"] = aux_loss

        self.handle = model.model.layers[RESIDENT_START - 1].register_forward_hook(l2_post_hook)

    def trainable_param_groups(self, lr_coarse: float, lr_delta: float, lr_scalar: float):
        coarse_params = list(self.coarse_router.parameters())
        delta_params = [m.router_delta for m in self.router_moes]
        scalar_params = [p for m in self.router_moes for p in (m.log_temp, m.out_gain)]
        n_c = sum(p.numel() for p in coarse_params)
        n_d = sum(p.numel() for p in delta_params)
        n_s = sum(p.numel() for p in scalar_params)
        print(f"  Trainable (EXPERTS 100% FROZEN): CoarseRouter={n_c/1e6:.2f}M (lr={lr_coarse:.1e}) | "
              f"router_delta={n_d/1e6:.2f}M (lr={lr_delta:.1e}) | temp/gain={n_s} (lr={lr_scalar:.1e}, wd=0)", flush=True)
        return [
            {"params": coarse_params, "lr": lr_coarse, "weight_decay": 0.01},
            {"params": delta_params, "lr": lr_delta, "weight_decay": 0.01},
            {"params": scalar_params, "lr": lr_scalar, "weight_decay": 0.0},
        ]


@torch.no_grad()
def evaluate_student(ctrl: DoubleRouterGraniteV3Controller, va_seqs, va_doms, top_m=16, prefix_len=64, batch_size=8, forced_mask=None):
    ctrl.model.eval()
    ctrl.coarse_router.eval()
    N = va_seqs.size(0)
    E = ctrl.coarse_router.num_experts
    total_nll, total_tok = 0.0, 0
    dom_nll = [0.0] * len(DOMAINS)
    dom_tok = [0] * len(DOMAINS)
    picks = torch.zeros((N, E), dtype=torch.float32)

    ctrl.ctx["teacher_mode"] = False
    ctrl.ctx["use_ste"] = False
    ctrl.ctx["record_teacher_outs"] = False
    ctrl.ctx["record_student_outs"] = False
    ctrl.ctx["top_m"] = top_m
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
def run_live_fact_check(model, tokenizer, ctrl: DoubleRouterGraniteV3Controller | None, top_m: int = 16, max_new: int = 32):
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
            ctrl.ctx["teacher_mode"] = (top_m >= 32)
            ctrl.ctx["record_teacher_outs"] = False
            ctrl.ctx["record_student_outs"] = False
            ctrl.ctx["top_m"] = top_m
            ctrl.ctx["forced_mask"] = None
            ctrl.ctx["bypass_hook"] = False
            ctrl.ctx["split_t"] = None
        for _ in range(max_new):
            if ctrl is not None and top_m < 32:
                ctrl.ctx["prefix_lens"] = torch.tensor([p_len], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = model(input_ids=gen, use_cache=False).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            gen = torch.cat([gen, nxt], dim=1)
            if int(nxt.item()) == tokenizer.eos_token_id:
                break
        if ctrl is not None:
            ctrl.ctx["teacher_mode"] = False
        ans = tokenizer.decode(gen[0, p_len:], skip_special_tokens=True).replace("\n", "\\n")
        outputs[p_str] = ans
    return outputs


# =============================================================================
# 5. Loss-Aware SwitchGateHead on Layer-2 Pooled Window + 3-Panel Heatmap
# =============================================================================

def train_and_eval_granite_switchgate(
    ctrl: DoubleRouterGraniteV3Controller,
    tr_seqs: torch.Tensor,
    tr_doms: np.ndarray,
    va_seqs: torch.Tensor,
    va_doms: np.ndarray,
    top_m: int = 16,
    lambda_io: float = 0.15,
    steps: int = 200,
):
    print(f"\n=== Step 5: Training Loss-Aware SwitchGateHead (Layer-2, lambda_io={lambda_io:.2f}, {steps} steps) ===", flush=True)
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
                s[128:136] = seqs_t[ib, 64:72]
                out[b] = s
            else:
                db = (da + int(rng.integers(1, len(DOMAINS)))) % len(DOMAINS)
                ib = int(rng.choice(buckets[db]))
                out[b] = torch.cat([seqs_t[ia, :128], seqs_t[ib, 64:192]])
        return out.to(device)

    @torch.no_grad()
    def get_counterfactual(x: torch.Tensor):
        B = x.size(0)
        ctrl.ctx["teacher_mode"] = False
        ctrl.ctx["record_teacher_outs"] = False
        ctrl.ctx["record_student_outs"] = False
        ctrl.ctx["bypass_hook"] = False
        ctrl.ctx["split_t"] = None
        ctrl.ctx["forced_mask"] = None
        ctrl.ctx["top_m"] = top_m
        ctrl.ctx["prefix_lens"] = torch.full((B,), 64, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=dtype):
            log_keep = ctrl.model(input_ids=x, use_cache=False).logits
        h_l2 = ctrl.ctx["l2_out"].detach()
        m_old = ctrl.ctx["col_mask"].detach()

        pool_new = PinnedCoarseRouterV3.pool_window(h_l2[:, 128:split_t, :])
        _, dyn_new, m_new, _, _, p_new, _ = ctrl.coarse_router.forward_from_pooled(pool_new, top_m=top_m, use_ste=False)

        ctrl.ctx["bypass_hook"] = True
        ctrl.ctx["split_t"] = split_t
        ctrl.ctx["col_mask_1"] = m_old
        ctrl.ctx["col_mask_2"] = m_new
        with torch.amp.autocast("cuda", dtype=dtype):
            log_sw = ctrl.model(input_ids=x, use_cache=False).logits
        ctrl.ctx["bypass_hook"] = False
        ctrl.ctx["split_t"] = None

        V = log_keep.size(-1)
        lk = F.cross_entropy(log_keep[:, split_t - 1 : -1].float().reshape(-1, V), x[:, split_t:].reshape(-1), reduction="none").view(B, -1).mean(-1)
        ls = F.cross_entropy(log_sw[:, split_t - 1 : -1].float().reshape(-1, V), x[:, split_t:].reshape(-1), reduction="none").view(B, -1).mean(-1)
        oop = 1.0 - torch.gather(m_old.float(), dim=-1, index=dyn_new).mean(dim=-1)
        return pool_new.detach(), p_new.detach(), m_old, lk, ls, oop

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
    print(f"  Collected {n_sw_tr} counterfactual switch samples in {time.perf_counter()-t_sw:.1f}s | mean dL={dl_t.mean().item():+.4f}", flush=True)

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
    print(f"\n  [Granite v3 SwitchGate Eval | lambda_io={lambda_io:.2f}] True dL: "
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

    # 6x6 Domain-Pair Matrix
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


def save_3panel_heatmap(freq, n_pinned, purity_r, fire_mat, dl_mat, lambda_io, out_path: Path):
    E = freq.shape[1]
    pinned_cols = list(range(n_pinned))
    routable = list(range(n_pinned, E))
    freq_r = freq[:, routable]
    r_order = [routable[i] for i in np.lexsort((-freq_r.max(axis=0), freq_r.argmax(axis=0)))]
    col_order = pinned_cols + r_order
    mat = freq[:, col_order]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 4.8), dpi=160, gridspec_kw={"width_ratios": [2.5, 1.0, 1.0]})

    ax = axes[0]
    im0 = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(DOM_LABELS)))
    ax.set_yticklabels(DOM_LABELS, fontweight="bold", fontsize=10)
    ax.set_xticks(range(E))
    labels = [f"P{c}" if c < n_pinned else f"C{c}" for c in col_order]
    ax.set_xticklabels(labels, rotation=55, fontsize=7.5)
    if n_pinned > 0:
        ax.axvline(n_pinned - 0.5, color="#111111", linewidth=2.0, linestyle="--")
    ax.set_title(f"A. Granite-3.1 v3 Router-Only ({n_pinned} Energy-Pinned [P*] + {16-n_pinned} Routed = M=16/32)\nRoutable Purity = {purity_r:.3f} (Experts 100% Frozen)", fontsize=10.0, fontweight="bold")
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
# 6. Main Pipeline
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--top-m", type=int, default=16)
    ap.add_argument("--n-pinned", type=int, default=6)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-coarse", type=float, default=1e-4)
    ap.add_argument("--lr-delta", type=float, default=3e-5)
    ap.add_argument("--lr-scalar", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--n-train-per-dom", type=int, default=1200)
    ap.add_argument("--switch-lambda", type=float, default=0.15)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--skip-switch", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print(f"=== Granite-3.1-1B-A400M DoubleRouter Retrofit v3 (PURE ROUTER-ONLY, EXPERTS 100% FROZEN) ===", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | steps={args.steps} | eff_bs={args.micro_batch*args.grad_accum} | "
          f"L0..2+L23 resident | S={args.n_pinned} Energy-Pinned | Online Layer-MSE + Full-Vocab KL (0% CE!)\n", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    tr_seqs, tr_doms, va_seqs, va_doms = load_six_domain_splits(tokenizer, n_train_per_dom=args.n_train_per_dom, n_val_per_dom=60, seq_len=256)
    print(f"Loaded splits: train={len(tr_seqs)} seqs ({len(tr_seqs)*256/1e6:.2f}M tok), val={len(va_seqs)} seqs", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True).to(device)
    model.config.use_cache = False

    print("\n=== Step 0: Frozen Teacher Live Fact-Check Baseline (M=32/32) ===", flush=True)
    teacher_facts = run_live_fact_check(model, tokenizer, ctrl=None, max_new=32)
    for k, v in teacher_facts.items():
        print(f"  [TEACHER] {k!r} -> {v}", flush=True)

    print("\n=== Step 1: Balanced Calibration, Per-Layer Energy Pinning & Centered Weighted Hungarian ===", flush=True)
    n_al_pd = min(100, args.n_train_per_dom)
    n_nm_pd = min(20, args.n_train_per_dom)
    cal = calibrate_and_align_granite(
        model, tr_seqs, tr_doms, va_seqs, va_doms,
        n_pinned=args.n_pinned, n_align_per_dom=n_al_pd, n_norm_per_dom=n_nm_pd,
        prefix_len=64, batch_size=8,
    )

    print("\n=== Step 2: Attach PinnedCoarseRouterV3 (Layer 2) & FrozenExpertRouterV3 (L3..L22) ===", flush=True)
    coarse_router = PinnedCoarseRouterV3(
        d_model=model.config.hidden_size, num_experts=32, n_pinned=args.n_pinned, hidden=512
    ).to(device)
    ws_overlap = warmstart_predictive_coarse_router(
        coarse_router, cal["tr_l2_pooled"], cal["tr_cont_energy"], top_m=args.top_m, steps=300
    )

    ctrl = DoubleRouterGraniteV3Controller(model, coarse_router)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Zero-Shot Step-0 Eval across M = 16, 20, 24, 32!
    print("\n  --- Zero-Shot Step-0 Eval (BEFORE any training step!) ---", flush=True)
    zs_step0 = {}
    for mv in [16, 20, 24, 32]:
        ev0 = evaluate_student(ctrl, va_seqs, va_doms, top_m=mv, prefix_len=64)
        g0 = (ev0["val_ppl"] / cal["teacher_val_ppl"] - 1.0) * 100.0
        zs_step0[str(mv)] = {"val_ppl": round(ev0["val_ppl"], 3), "gap_pct": round(g0, 2), "purity_r": round(ev0["purity_routable"], 3), "dom_ppl": ev0["dom_ppl"]}
        print(f"    [Step 0 M={mv:2d}/32] val_ppl={ev0['val_ppl']:6.3f} ({g0:+5.1f}% vs Teacher {cal['teacher_val_ppl']:.3f}) | "
              f"purity_r={ev0['purity_routable']:.3f} alive={ev0['alive']}/32 | {ev0['dom_ppl']}", flush=True)

    print(f"\n=== Step 3: Online Pure-Self-Distillation ({args.steps} steps, Full-Vocab KL + Layer-Cosine + Pred-KL, 0% CE, model.eval()!) ===", flush=True)
    param_groups = ctrl.trainable_param_groups(args.lr_coarse, args.lr_delta, args.lr_scalar)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
    N_tr = tr_seqs.size(0)
    r_idx_d = coarse_router.routable_idx
    history = [{
        "step": 0,
        "m16_ppl": zs_step0["16"]["val_ppl"],
        "m20_ppl": zs_step0["20"]["val_ppl"],
        "purity_r": zs_step0["16"]["purity_r"],
        "dom_ppl_m16": zs_step0["16"]["dom_ppl"],
    }]

    def snapshot_router_state():
        return {
            "coarse": {k: v.detach().cpu().clone() for k, v in coarse_router.state_dict().items()},
            "fine": [
                (m.router_delta.detach().cpu().clone(), m.log_temp.detach().cpu().clone(), m.out_gain.detach().cpu().clone())
                for m in ctrl.router_moes
            ],
        }

    def restore_router_state(snap):
        coarse_router.load_state_dict({k: v.to(device) for k, v in snap["coarse"].items()})
        with torch.no_grad():
            for m, (rd, lt, og) in zip(ctrl.router_moes, snap["fine"]):
                m.router_delta.copy_(rd.to(device))
                m.log_temp.copy_(lt.to(device))
                m.out_gain.copy_(og.to(device))

    best_m16_ppl = zs_step0["16"]["val_ppl"]
    best_step = 0
    best_snap = snapshot_router_state()

    # CRITICAL: Keep model in eval() ALWAYS to disable Granite's attention_dropout=0.1!
    model.eval()
    t_train = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        warmup = max(15, int(args.steps * 0.06))
        if step <= warmup:
            lr_mult = step / warmup
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr_coarse * lr_mult
        opt.param_groups[1]["lr"] = args.lr_delta * lr_mult
        opt.param_groups[2]["lr"] = args.lr_scalar * lr_mult

        model.eval()
        coarse_router.train()
        opt.zero_grad(set_to_none=True)
        kl_acc = lcos_acc = cpred_acc = aux_acc = 0.0

        for _ in range(args.grad_accum):
            b_idx = torch.randint(0, N_tr, (args.micro_batch,))
            x = tr_seqs[b_idx].to(device)
            cont_en = cal["tr_cont_energy"][b_idx].to(device)  # [B, 32]
            cont_r = cont_en[:, r_idx_d]
            cont_dist = cont_r / cont_r.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            p_tgt_coarse = torch.softmax(cont_dist / 0.05, dim=-1)

            # 1) Online Teacher pass (exact frozen M=32/32, NO dropout!)
            ctrl.ctx["teacher_mode"] = True
            ctrl.ctx["use_ste"] = False
            ctrl.ctx["record_teacher_outs"] = (not args.grad_ckpt)
            ctrl.ctx["record_student_outs"] = False
            ctrl.ctx["teacher_moe_outs"] = [None] * ctrl.n_routed
            ctrl.ctx["student_moe_outs"] = [None] * ctrl.n_routed
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                t_logits = model(input_ids=x, use_cache=False).logits
            t_sl = t_logits[:, 63:-1, :].float()
            t_prob = F.softmax(t_sl, dim=-1)
            t_outs = list(ctrl.ctx["teacher_moe_outs"])

            # 2) Student pass (70% M=16, 30% M=20 for native Adaptive-M, NO dropout!)
            cur_m = 16 if (torch.rand(1).item() < 0.70) else 20
            p_lens = torch.randint(32, 65, (args.micro_batch,), device=device)
            ctrl.ctx["teacher_mode"] = False
            ctrl.ctx["use_ste"] = True
            ctrl.ctx["record_teacher_outs"] = False
            ctrl.ctx["record_student_outs"] = (not args.grad_ckpt)
            ctrl.ctx["bypass_hook"] = False
            ctrl.ctx["forced_mask"] = None
            ctrl.ctx["split_t"] = None
            ctrl.ctx["top_m"] = cur_m
            ctrl.ctx["prefix_lens"] = p_lens

            with torch.amp.autocast("cuda", dtype=dtype):
                s_logits = model(input_ids=x, use_cache=False).logits
            s_sl = s_logits[:, 63:-1, :].float()

            # Exact Full-Vocab KL(p_teacher || p_student) on continuation tokens [64..255]
            kl_loss = F.kl_div(F.log_softmax(s_sl, dim=-1), t_prob, reduction="none").sum(dim=-1).mean()

            # Scale-invariant directional cosine layer loss on continuation tokens [64..255]
            if not args.grad_ckpt:
                s_outs = ctrl.ctx["student_moe_outs"]
                lcos_sum = kl_loss.new_zeros(())
                for i in range(ctrl.n_routed):
                    so = s_outs[i][:, 64:, :].float()
                    to = t_outs[i][:, 64:, :].float()
                    lcos_sum = lcos_sum + (1.0 - F.cosine_similarity(so, to, dim=-1).mean())
                layer_cos = lcos_sum / float(ctrl.n_routed)
            else:
                layer_cos = kl_loss.new_zeros(())

            # Predictive continuation KL for CoarseRouter
            rl_r = ctrl.ctx["raw_logits"][:, r_idx_d]
            cpred_loss = F.kl_div(F.log_softmax(rl_r, dim=-1), p_tgt_coarse, reduction="batchmean")
            aux_loss = ctrl.ctx["aux_loss"]

            loss = (1.0 * kl_loss + 0.20 * layer_cos + 0.10 * cpred_loss + 0.005 * aux_loss) / args.grad_accum
            loss.backward()

            # Immediately free intermediate MoE activations!
            ctrl.ctx["teacher_moe_outs"] = [None] * ctrl.n_routed
            ctrl.ctx["student_moe_outs"] = [None] * ctrl.n_routed
            del t_outs, t_logits, t_sl, t_prob, s_logits, s_sl

            kl_acc += kl_loss.item() / args.grad_accum
            lcos_acc += layer_cos.item() / args.grad_accum
            cpred_acc += cpred_loss.item() / args.grad_accum
            aux_acc += aux_loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()

        if step % 25 == 0 or step == 1:
            el = time.perf_counter() - t_train
            sps = step / max(el, 1e-6)
            eta = (args.steps - step) / max(sps, 1e-6)
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [R-ONLY] step {step:3d}/{args.steps} | kl={kl_acc:.4f} lcos={lcos_acc:.4f} cpred={cpred_acc:.4f} aux={aux_acc:.4f} | "
                  f"{sps:.2f} st/s | ETA {eta/60:.1f}m | VRAM {vram:.2f}GB", flush=True)

        if step == 25 or step % args.val_every == 0 or step == args.steps:
            ev16 = evaluate_student(ctrl, va_seqs, va_doms, top_m=16, prefix_len=64)
            ev20 = evaluate_student(ctrl, va_seqs, va_doms, top_m=20, prefix_len=64)
            g16 = (ev16["val_ppl"] / cal["teacher_val_ppl"] - 1.0) * 100.0
            g20 = (ev20["val_ppl"] / cal["teacher_val_ppl"] - 1.0) * 100.0
            mean_d = float(np.mean([m.router_delta.detach().abs().mean().item() for m in ctrl.router_moes]))
            mean_t = float(np.mean([m.log_temp.detach().float().exp().clamp(0.5, 2.0).item() for m in ctrl.router_moes]))
            mean_g = float(np.mean([m.out_gain.detach().float().clamp(0.7, 1.4).item() for m in ctrl.router_moes]))
            tag_best = ""
            if ev16["val_ppl"] < best_m16_ppl:
                best_m16_ppl = ev16["val_ppl"]
                best_step = step
                best_snap = snapshot_router_state()
                tag_best = " *BEST*"
            print(f"    >>> VAL step {step:3d} | M=16: {ev16['val_ppl']:6.3f} ({g16:+5.1f}%){tag_best} | M=20: {ev20['val_ppl']:6.3f} ({g20:+5.1f}%) | "
                  f"|d|={mean_d:.5f} tau={mean_t:.3f} gain={mean_g:.3f} | purity_r={ev16['purity_routable']:.3f}", flush=True)
            print(f"        per-dom M=16: {ev16['dom_ppl']}", flush=True)
            history.append({
                "step": step,
                "m16_ppl": round(ev16["val_ppl"], 3),
                "m20_ppl": round(ev20["val_ppl"], 3),
                "mean_abs_delta": round(mean_d, 6),
                "mean_tau": round(mean_t, 4),
                "mean_gain": round(mean_g, 4),
                "purity_r": round(ev16["purity_routable"], 3),
                "dom_ppl_m16": ev16["dom_ppl"],
            })

    # Restore best val checkpoint before Step 4 diagnostics & saving!
    restore_router_state(best_snap)
    print(f"\n  Restored best router state from step {best_step} (M=16 val_ppl={best_m16_ppl:.3f})", flush=True)

    # Step 4: Full Adaptive-M Sweep, Static Pruning & Live Fact-Check
    print(f"\n=== Step 4: Adaptive M Sweep, Static -50% Pruning & Live Fact-Check ===", flush=True)
    m_sweep = {}
    for mv in [12, 16, 20, 24, 32]:
        evm = evaluate_student(ctrl, va_seqs, va_doms, top_m=mv, prefix_len=64)
        gm = (evm["val_ppl"] / cal["teacher_val_ppl"] - 1.0) * 100.0
        m_sweep[str(mv)] = {"val_ppl": round(evm["val_ppl"], 3), "gap_pct": round(gm, 2), "dom_ppl": evm["dom_ppl"]}
        print(f"  [Adaptive M={mv:2d}/32] val_ppl={evm['val_ppl']:6.3f} ({gm:+5.1f}% vs Teacher {cal['teacher_val_ppl']:.3f}) | {evm['dom_ppl']}", flush=True)

    final_ev = evaluate_student(ctrl, va_seqs, va_doms, top_m=args.top_m, prefix_len=64)
    final_gap = (final_ev["val_ppl"] / cal["teacher_val_ppl"] - 1.0) * 100.0

    # Calibrate static pruning bundles strictly on train subset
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
            "teacher_ppl": cal["teacher_dom_ppl"][d_name],
            "retrofit_full_ppl": fp,
            "best_m_ppl": round(rb["val_ppl"], 2),
            "best_m_delta_pct": round(db, 2),
            "worst_m_ppl": round(rw["val_ppl"], 2),
            "worst_m_delta_pct": round(dw, 2),
        }
        print(f"  [{d_name:7s}] Teacher: {cal['teacher_dom_ppl'][d_name]:5.2f} | DR-v3: {fp:5.2f} | BEST-{args.top_m}: {rb['val_ppl']:5.2f} ({db:+6.2f}%) | WORST-{args.top_m}: {rw['val_ppl']:7.2f} ({dw:+8.1f}%)", flush=True)

    # Live Factual & Code Comparison
    print("\n  --- Live Generation Fact-Check (Teacher vs v3 M=16 / M=20 / M=32) ---", flush=True)
    facts_m16 = run_live_fact_check(model, tokenizer, ctrl=ctrl, top_m=16, max_new=32)
    facts_m20 = run_live_fact_check(model, tokenizer, ctrl=ctrl, top_m=20, max_new=32)
    facts_m32 = run_live_fact_check(model, tokenizer, ctrl=ctrl, top_m=32, max_new=32)
    for k in teacher_facts:
        print(f"  PROMPT: {k!r}", flush=True)
        print(f"    Teacher (32): {teacher_facts[k]}", flush=True)
        print(f"    DR-v3   (32): {facts_m32[k]}", flush=True)
        print(f"    DR-v3   (20): {facts_m20[k]}", flush=True)
        print(f"    DR-v3   (16): {facts_m16[k]}", flush=True)

    # Step 5: SwitchGateHead
    switch_head = None
    sw_report = None
    if not args.skip_switch:
        switch_head, sw_report, fire_mat, dl_mat = train_and_eval_granite_switchgate(
            ctrl, tr_seqs, tr_doms, va_seqs, va_doms, top_m=args.top_m, lambda_io=args.switch_lambda, steps=200
        )
        hm_path = OUT_DIR / "granite_3.1_v3_3panel_heatmap.png"
        save_3panel_heatmap(final_ev["freq"], args.n_pinned, final_ev["purity_routable"], fire_mat, dl_mat, args.switch_lambda, hm_path)
        print(f"Saved 3-panel heatmap -> {hm_path}", flush=True)

    # Save ultra-compact delta checkpoint (~4-5 MB, NO expert weights / NO LoRA!)
    delta_ckpt = {
        "granite_retrofit_v3": True,
        "base_model_id": MODEL_ID,
        "resident_start": RESIDENT_START,
        "resident_end": RESIDENT_END,
        "top_m": args.top_m,
        "n_pinned": args.n_pinned,
        "pinned_cols": list(range(args.n_pinned)),
        "pinned_per_layer": cal["pinned_per_layer"],
        "steps": args.steps,
        "perms": [p.tolist() for p in cal["perms"]],
        "coarse_router": {
            k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
            for k, v in coarse_router.state_dict().items()
        },
        "switch_head": (
            {k: v.detach().cpu().to(torch.float32) for k, v in switch_head.state_dict().items()}
            if switch_head is not None else None
        ),
        "layers_l3_22": [
            {
                "router_delta": m.router_delta.detach().cpu().to(torch.bfloat16),
                "log_temp": m.log_temp.detach().cpu().to(torch.float32),
                "out_gain": m.out_gain.detach().cpu().to(torch.float32),
            }
            for m in ctrl.router_moes
        ],
        "teacher_val_ppl": round(cal["teacher_val_ppl"], 3),
        "retrofit_val_ppl": round(final_ev["val_ppl"], 3),
        "purity_routable": round(final_ev["purity_routable"], 3),
    }
    ckpt_path = OUT_DIR / "granite_3.1_double_router_v3_router_only.pt"
    torch.save(delta_ckpt, ckpt_path)

    report = {
        "model_id": MODEL_ID,
        "version": "v3_pure_router_only_frozen_experts",
        "resident_start": RESIDENT_START,
        "resident_end": RESIDENT_END,
        "top_m": args.top_m,
        "n_pinned": args.n_pinned,
        "pinned_cols": list(range(args.n_pinned)),
        "steps": args.steps,
        "best_step": best_step,
        "n_train_seqs": len(tr_seqs),
        "lr_coarse": args.lr_coarse,
        "lr_delta": args.lr_delta,
        "lr_scalar": args.lr_scalar,
        "l5_norm_ratio": round(cal["l5_norm_ratio"], 2),
        "equiv_delta_ce": round(cal["equiv_delta_ce"], 6),
        "alignment_sim_before": round(cal["sim_before"], 4),
        "alignment_sim_after": round(cal["sim_after"], 4),
        "warmstart_overlap": round(ws_overlap, 4),
        "teacher_val_ppl": round(cal["teacher_val_ppl"], 3),
        "teacher_dom_ppl": cal["teacher_dom_ppl"],
        "zeroshot_step0": zs_step0,
        "retrofit_val_ppl": round(final_ev["val_ppl"], 3),
        "retrofit_gap_pct": round(final_gap, 2),
        "retrofit_dom_ppl": final_ev["dom_ppl"],
        "purity_routable": round(final_ev["purity_routable"], 3),
        "alive": final_ev["alive"],
        "m_sweep": m_sweep,
        "history": history,
        "pruning": pruning_report,
        "switch_gate": sw_report,
        "live_fact_check": {"teacher": teacher_facts, "m32": facts_m32, "m20": facts_m20, "m16": facts_m16},
        "delta_ckpt_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    rep_path = OUT_DIR / "granite_3.1_v3_report.json"
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved ultra-compact delta ckpt ({ckpt_path.stat().st_size/1e6:.2f} MB) -> {ckpt_path}", flush=True)
    print(f"Saved report -> {rep_path}", flush=True)
    print(f"ALL DONE in {(time.perf_counter()-t_start)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
