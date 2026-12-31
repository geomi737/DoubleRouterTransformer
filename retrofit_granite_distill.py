#!/usr/bin/env python3
"""
PURE-KL Self-Distillation Retrofit on Real 10T-Token Open-Weights MoE:
  `ibm-granite/granite-3.1-1b-a400m-base` (1.33B / 400M active, 24 MoE layers, E=32, K=8)
  -> DoubleRouter (Layers 0..1 resident prefix, Layers 2..23 locked to M=16/32 vertical columns = -50% experts!)

Strict scientific controls:
  - ZERO domain labels used for Hungarian Vertical Alignment or CoarseRouter warm-start.
  - ZERO ground-truth cross-entropy loss (`kl_weight = 1.0`, `ce_weight = 0.0` — PURE-KL from frozen Teacher logits!).
  - Fits in 8 GB VRAM (RTX 4060) via offline Top-32 Teacher logit caching + per-expert LoRA (mergeable with 0 overhead).
  - Saves compact delta checkpoint (~55 MB) loadable directly by `infer.py`!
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
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_real_moe"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "ibm-granite/granite-3.1-1b-a400m-base"
DOMAINS = ["en_chat", "ru_chat", "code", "math", "medical", "legal"]
DOM_LABELS = ["EN", "RU", "CODE", "MATH", "MEDICAL", "LEGAL"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32


def load_six_domain_splits(tokenizer, n_train_per_dom=400, n_val_per_dom=60, seq_len=256):
    """Build strictly disjoint train & held-out val splits from data_colab/sft_raw_48k.pkl."""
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


class CoarseColumnRouter(nn.Module):
    """Level-1 Cosine-Sigmoid Coarse Router (DoubleRouter v4 recipe) reading Layer-1 prefix summary."""

    def __init__(self, d_model: int = 1024, num_experts: int = 32, hidden: int = 512):
        super().__init__()
        self.num_experts = num_experts
        self.proj = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Dropout(0.1),
            nn.Linear(3 * d_model, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, d_model),
        )
        self.centroids = nn.Parameter(torch.randn(num_experts, d_model) * (d_model ** -0.5))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        self.scale_strength = nn.Parameter(torch.tensor(0.20))
        self.register_buffer("expert_bias", torch.zeros(num_experts))

    @staticmethod
    def pool_prefix(h: torch.Tensor, prefix_lens: torch.Tensor) -> torch.Tensor:
        """Strictly causal concat(mean, max, last) over h[:, :P, :]."""
        B, T, D = h.shape
        pos = torch.arange(T, device=h.device).unsqueeze(0)
        mask = pos < prefix_lens.unsqueeze(1)  # [B, T]
        mask_f = mask.unsqueeze(-1).to(h.dtype)
        mean_h = (h * mask_f).sum(dim=1) / prefix_lens.clamp(min=1).unsqueeze(1).to(h.dtype)
        max_h = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        last_idx = (prefix_lens - 1).clamp(min=0, max=T - 1)
        last_h = h[torch.arange(B, device=h.device), last_idx]
        return torch.cat([mean_h, max_h, last_h], dim=-1)

    def forward_from_pooled(self, pooled: torch.Tensor, top_m: int, update_bias: bool = False):
        with torch.amp.autocast("cuda", enabled=False):
            q = F.normalize(self.proj(pooled.float()), dim=-1)
            c = F.normalize(self.centroids.float(), dim=-1)
            scale = self.logit_scale.float().exp().clamp(1.0, 20.0)
            raw_logits = (q @ c.T) * scale  # [B, E]
            sel_logits = raw_logits + self.expert_bias.float().unsqueeze(0)

            _, top_cols = sel_logits.topk(top_m, dim=-1)  # [B, M]
            raw_probs = torch.sigmoid(raw_logits)  # [B, E]
            selected_probs = raw_probs.gather(1, top_cols)  # [B, M]
            # Mean-1.0 locked scaling with learnable strength (preserves pretrained Granite norms at step 0!)
            norm_p = selected_probs / selected_probs.mean(dim=-1, keepdim=True).clamp(min=1e-4)
            alpha = self.scale_strength.float().clamp(0.05, 1.0)
            coarse_scales = 1.0 + alpha * (norm_p - 1.0)

            # Gentle batch-level load balancing diversity loss
            load = raw_probs.mean(dim=0)  # [E]
            aux_loss = ((load - load.mean()) ** 2).mean() * 32.0

            if update_bias and self.training:
                with torch.no_grad():
                    counts = torch.zeros(self.num_experts, device=pooled.device)
                    counts.scatter_add_(0, top_cols.reshape(-1), torch.ones(top_cols.numel(), device=pooled.device))
                    freq = counts / max(top_cols.numel(), 1)
                    target = 1.0 / self.num_experts
                    self.expert_bias.add_(0.02 * (target - freq))
                    self.expert_bias.clamp_(-1.5, 1.5)

            # Build dense per-sequence scale tensor [B, E] (0 for excluded, coarse_scales for selected)
            col_mask = torch.zeros((pooled.size(0), self.num_experts), dtype=torch.bool, device=pooled.device)
            col_mask.scatter_(1, top_cols, True)
            col_scale_dense = torch.zeros((pooled.size(0), self.num_experts), dtype=torch.float32, device=pooled.device)
            col_scale_dense.scatter_(1, top_cols, coarse_scales.float())
            return top_cols, col_mask, col_scale_dense, raw_logits, aux_loss


class LoRAGraniteMoE(nn.Module):
    """Drop-in replacement for GraniteMoeMoE (layers 2..23) with column masking, coarse scaling & mergeable expert LoRA."""

    def __init__(self, orig_moe, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.num_experts = orig_moe.experts.num_experts
        self.hidden_dim = orig_moe.experts.hidden_dim
        self.intermediate_dim = orig_moe.experts.intermediate_dim
        self.top_k = orig_moe.router.top_k
        self.act_fn = orig_moe.experts.act_fn
        self.scale = alpha / rank

        # Keep trainable FP32 fine router, frozen BF16 base expert tensors
        self.router_weight = nn.Parameter(orig_moe.router.weight.detach().float().clone())
        self.register_buffer("gate_up_proj", orig_moe.experts.gate_up_proj.detach().clone())
        self.register_buffer("down_proj", orig_moe.experts.down_proj.detach().clone())

        # Per-expert mergeable LoRA adapters (FP32)
        self.gu_A = nn.Parameter(torch.empty(self.num_experts, rank, self.hidden_dim))
        self.gu_B = nn.Parameter(torch.zeros(self.num_experts, 2 * self.intermediate_dim, rank))
        self.dn_A = nn.Parameter(torch.empty(self.num_experts, rank, self.intermediate_dim))
        self.dn_B = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim, rank))
        nn.init.kaiming_uniform_(self.gu_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.dn_A, a=math.sqrt(5))

        # Shared state pointer set per forward by the parent controller
        self.ctx = None

    def forward(self, layer_input: torch.Tensor) -> torch.Tensor:
        B, T, D = layer_input.shape
        x = layer_input.reshape(-1, D)  # [B*T, D]
        logits = F.linear(x.float(), self.router_weight)  # [B*T, E]

        col_mask = self.ctx.get("col_mask") if self.ctx is not None else None
        col_scale = self.ctx.get("col_scale") if self.ctx is not None else None

        if col_mask is not None:
            m = col_mask.unsqueeze(1).expand(B, T, self.num_experts).reshape(B * T, self.num_experts)
            logits = logits.masked_fill(~m, -1e9)

        top_k_logits, top_k_index = logits.topk(self.top_k, dim=-1)
        top_k_weights = torch.softmax(top_k_logits, dim=-1)  # [B*T, K] in FP32

        if col_scale is not None:
            sc_exp = col_scale.unsqueeze(1).expand(B, T, self.num_experts).reshape(B * T, self.num_experts)
            tok_scale = sc_exp.gather(1, top_k_index)  # [B*T, K]
            top_k_weights = top_k_weights * tok_scale

        top_k_weights = top_k_weights.to(x.dtype)

        final_out = torch.zeros_like(x)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)  # [E, K, B*T]
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()

        for e in expert_hit:
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = x[token_idx]  # [n_tok, D]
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


@torch.no_grad()
def collect_teacher_cache(model, tr_seqs, va_seqs, va_doms, prefix_len=64, top_k_logits=32, batch_size=8, n_align_seqs=480):
    """
    Runs the frozen original Granite-3.1 Teacher ONCE:
      1. Records unlabeled activation profiles `[24, 32, n_align_seqs]` for Uncentered Hungarian Alignment.
      2. Caches Layer-1 pooled prefix features `[N_tr, 3072]` & teacher mean column activations `[N_tr, 32]` (after perm).
      3. Caches exact Top-32 teacher logits + indices on continuation tokens `[prefix_len..T-1]` (~55 MB RAM!).
      4. Computes exact Teacher held-out val PPL (`M=32/32`).
    """
    model.eval()
    layers = model.model.layers
    L = len(layers)
    E = model.config.num_local_experts

    # Temporary hooks to record Layer-1 output and per-layer router choices
    hook_state = {"l1_out": None, "choices": [None] * L}
    handles = []

    def l1_hook(_mod, _inp, out):
        hook_state["l1_out"] = (out[0] if isinstance(out, tuple) else out).detach()

    handles.append(layers[1].register_forward_hook(l1_hook))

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

    # 1) Evaluate Teacher on held-out val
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
    print(f"  [Teacher M=32/32] val_ce={teacher_val_ce:.4f} (PPL={teacher_val_ppl:.2f}) | {teacher_dom_ppl}")

    # 2) Pass over train sequences: collect Top-32 teacher logits, Layer-1 prefix features, and activation profiles
    N_tr = tr_seqs.size(0)
    n_cont = T - prefix_len
    top_vals = torch.empty((N_tr, n_cont, top_k_logits), dtype=torch.float16)
    top_idx = torch.empty((N_tr, n_cont, top_k_logits), dtype=torch.int32)
    l1_pooled = torch.empty((N_tr, 3 * model.config.hidden_size), dtype=torch.float16)
    # Activation profiles for all N_tr seqs across layers 2..23 (for alignment + router warm-start!)
    tr_act_l2_23 = torch.zeros((L - 2, E, N_tr), dtype=torch.float32)

    p_lens_full = torch.full((batch_size,), prefix_len, dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for start in range(0, N_tr, batch_size):
        end = min(start + batch_size, N_tr)
        x = tr_seqs[start:end].to(device)
        B = x.size(0)
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(input_ids=x, use_cache=False).logits
        sl = logits[:, prefix_len - 1 : -1, :].float()  # [B, n_cont, V]
        tv, ti = sl.topk(top_k_logits, dim=-1)
        top_vals[start:end] = tv.to(torch.float16).cpu()
        top_idx[start:end] = ti.to(torch.int32).cpu()

        pooled = CoarseColumnRouter.pool_prefix(hook_state["l1_out"], p_lens_full[:B])
        l1_pooled[start:end] = pooled.to(torch.float16).cpu()

        for l_idx in range(2, L):
            ch = hook_state["choices"][l_idx].view(B, T, -1)
            for bi in range(B):
                cnt = torch.bincount(ch[bi].reshape(-1), minlength=E).float()
                tr_act_l2_23[l_idx - 2, :, start + bi] = cnt / cnt.sum().clamp(min=1.0)

    print(f"  Cached {N_tr} teacher sequences (Top-{top_k_logits} logits = {top_vals.numel()*6/1e6:.1f} MB RAM) in {time.perf_counter()-t0:.1f}s")

    # Clean up hooks
    for h in handles:
        h.remove()
    for r, orig in orig_fwds:
        r.forward = orig

    # 3) Uncentered Hungarian Vertical Alignment across Layers 2..23 (unlabeled!)
    rng = np.random.default_rng(42)
    align_ids = rng.choice(N_tr, size=min(n_align_seqs, N_tr), replace=False)
    act_sub = tr_act_l2_23[:, :, align_ids]  # [22, 32, n_align]
    prof = F.normalize(act_sub, dim=2)
    L_sub = prof.size(0)
    perms = [np.arange(E, dtype=np.int64) for _ in range(L_sub)]

    def mean_sim(cur_p):
        al = torch.stack([prof[l, cur_p[l]] for l in range(L_sub)], dim=0)
        sims = []
        for i in range(L_sub):
            for j in range(i + 1, L_sub):
                sims.append((al[i] * al[j]).sum(dim=-1).mean().item())
        return float(np.mean(sims))

    sim_b = mean_sim(perms)
    for _ in range(12):
        for l in range(L_sub):
            others = torch.stack([prof[j, perms[j]] for j in range(L_sub) if j != l], dim=0).mean(dim=0)
            others = F.normalize(others, dim=-1)
            row_ind, col_ind = linear_sum_assignment(-(prof[l] @ others.T).numpy())
            new_p = np.empty(E, dtype=np.int64)
            for orig_e, tc in zip(row_ind, col_ind):
                new_p[tc] = orig_e
            perms[l] = new_p
    sim_a = mean_sim(perms)
    print(f"  Uncentered Hungarian Alignment (L2..L23): cross-layer cosine {sim_b:+.4f} -> {sim_a:+.4f}")

    # Compute aligned teacher mean column usage [N_tr, 32] for self-supervised CoarseRouter warm-start
    aligned_col_usage = torch.stack([tr_act_l2_23[l, perms[l]] for l in range(L_sub)], dim=0).mean(dim=0).T  # [N_tr, 32]

    return {
        "teacher_val_ce": teacher_val_ce,
        "teacher_val_ppl": teacher_val_ppl,
        "teacher_dom_ppl": teacher_dom_ppl,
        "top_vals": top_vals,
        "top_idx": top_idx,
        "l1_pooled": l1_pooled,
        "aligned_col_usage": aligned_col_usage,
        "perms": perms,  # list of 22 arrays for layers 2..23
        "sim_before": sim_b,
        "sim_after": sim_a,
    }


def apply_l2_23_permutations(model, perms):
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers[2:]):
            p = torch.tensor(perms[i], dtype=torch.long, device=device)
            moe = layer.block_sparse_moe
            moe.router.weight.data.copy_(moe.router.weight.data[p])
            moe.experts.gate_up_proj.data.copy_(moe.experts.gate_up_proj.data[p])
            moe.experts.down_proj.data.copy_(moe.experts.down_proj.data[p])


def warmstart_coarse_router(coarse_router, l1_pooled, aligned_col_usage, top_m=16, steps=200):
    """Self-supervised 2-second warm-start of CoarseRouter on unlabeled aligned teacher column usage."""
    coarse_router.train()
    opt = torch.optim.AdamW(coarse_router.parameters(), lr=2e-3, weight_decay=0.01)
    N = l1_pooled.size(0)
    # Binary target: top_m most active aligned columns for each sequence
    targets = torch.zeros_like(aligned_col_usage)
    _, top_idx = aligned_col_usage.topk(top_m, dim=-1)
    targets.scatter_(1, top_idx, 1.0)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        b = torch.randint(0, N, (128,))
        x = l1_pooled[b].to(device)
        y = targets[b].to(device)
        _, _, _, raw_logits, aux = coarse_router.forward_from_pooled(x, top_m=top_m, update_bias=False)
        loss = F.binary_cross_entropy_with_logits(raw_logits, y) + 0.01 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        x = l1_pooled[:512].to(device)
        y = targets[:512].to(device)
        tc, _, _, _, _ = coarse_router.forward_from_pooled(x, top_m=top_m, update_bias=False)
        pred = torch.zeros_like(y).scatter_(1, tc, 1.0)
        overlap = (pred * y).sum(dim=-1).mean().item() / top_m
    print(f"  Warm-started CoarseRouter in {time.perf_counter()-t0:.1f}s | Top-{top_m} teacher overlap = {overlap*100:.1f}%")


class DoubleRouterGraniteController:
    """Attaches CoarseRouter after Layer 1 and passes locked Top-M column mask & scale to Layers 2..23."""

    def __init__(self, model, coarse_router: CoarseColumnRouter, lora_rank: int = 8):
        self.model = model
        self.coarse_router = coarse_router
        self.ctx = {"prefix_lens": None, "top_m": 16, "update_bias": False, "col_mask": None, "col_scale": None, "aux_loss": None, "top_cols": None, "forced_mask": None}
        self.lora_moes = []

        # Freeze entire base Granite model first
        for p in model.parameters():
            p.requires_grad_(False)

        # Replace Layers 2..23 MoE blocks with LoRAGraniteMoE
        for layer in model.model.layers[2:]:
            lmoe = LoRAGraniteMoE(layer.block_sparse_moe, rank=lora_rank, alpha=2.0 * lora_rank).to(device)
            lmoe.ctx = self.ctx
            layer.block_sparse_moe = lmoe
            self.lora_moes.append(lmoe)

        # Hook Layer 1 output -> compute CoarseRouter once per forward!
        def l1_post_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            B, T, _ = h.shape
            p_lens = self.ctx["prefix_lens"]
            if p_lens is None:
                p_lens = torch.full((B,), T, dtype=torch.long, device=h.device)
            pooled = CoarseColumnRouter.pool_prefix(h, p_lens)
            top_cols, col_mask, col_scale, _, aux_loss = self.coarse_router.forward_from_pooled(
                pooled, top_m=self.ctx["top_m"], update_bias=self.ctx["update_bias"]
            )
            if self.ctx["forced_mask"] is not None:
                fm = self.ctx["forced_mask"]
                if fm.dim() == 1:
                    col_mask = fm.unsqueeze(0).expand(B, -1).to(h.device)
                else:
                    col_mask = fm.to(h.device)
                col_scale = None  # clean static pruning eval
            self.ctx["top_cols"] = top_cols
            self.ctx["col_mask"] = col_mask
            self.ctx["col_scale"] = col_scale
            self.ctx["aux_loss"] = aux_loss

        self.handle = model.model.layers[1].register_forward_hook(l1_post_hook)

    def trainable_param_groups(self, lr_router: float, lr_lora: float):
        router_params = list(self.coarse_router.parameters()) + [m.router_weight for m in self.lora_moes]
        lora_params = []
        for m in self.lora_moes:
            lora_params.extend([m.gu_A, m.gu_B, m.dn_A, m.dn_B])
        n_r = sum(p.numel() for p in router_params)
        n_l = sum(p.numel() for p in lora_params)
        print(f"  Trainable params: routers={n_r/1e6:.2f}M (lr={lr_router:.1e}) | expert LoRA={n_l/1e6:.2f}M (lr={lr_lora:.1e}) | total={(n_r+n_l)/1e6:.2f}M")
        return [
            {"params": router_params, "lr": lr_router, "weight_decay": 0.01},
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
        ]


@torch.no_grad()
def evaluate_student(ctrl: DoubleRouterGraniteController, va_seqs, va_doms, top_m=16, prefix_len=64, batch_size=8, forced_mask=None):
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
    col_sums = freq.sum(axis=0)
    alive = col_sums > 0.01
    purity = float(np.mean(freq[:, alive].max(axis=0) / col_sums[alive])) if alive.any() else 0.0
    return {
        "val_ce": val_ce,
        "val_ppl": math.exp(val_ce),
        "dom_ppl": dom_ppl,
        "purity": purity,
        "alive": int(alive.sum()),
        "freq": freq,
    }


def save_heatmap(freq: np.ndarray, purity: float, title: str, out_path: Path):
    order = np.lexsort((-freq.max(axis=0), freq.argmax(axis=0)))
    mat = freq[:, order]
    fig, ax = plt.subplots(figsize=(14, 4.4), dpi=160)
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_yticks(range(len(DOM_LABELS)))
    ax.set_yticklabels(DOM_LABELS, fontweight="bold", fontsize=10)
    ax.set_xticks(range(32))
    ax.set_xticklabels([f"C{c}" for c in order], rotation=50, fontsize=8)
    ax.set_title(f"{title} — purity={purity:.3f}", fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= 0.20:
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        color=("white" if mat[i, j] > 0.58 else "black"), fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--top-m", type=int, default=16)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-router", type=float, default=6e-4)
    ap.add_argument("--lr-lora", type=float, default=3e-4)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--n-train-per-dom", type=int, default=400)
    args = ap.parse_args()

    t_start = time.perf_counter()
    print(f"=== Granite-3.1-1B-A400M PURE-KL DoubleRouter Retrofit (M={args.top_m}/32, 0% CE!) ===")
    print(f"Device: {torch.cuda.get_device_name(0)} | steps={args.steps} | eff_bs={args.micro_batch*args.grad_accum} | LoRA r={args.lora_rank}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    tr_seqs, tr_doms, va_seqs, va_doms = load_six_domain_splits(tokenizer, n_train_per_dom=args.n_train_per_dom, n_val_per_dom=60, seq_len=256)
    print(f"Loaded splits: train={len(tr_seqs)} seqs ({len(tr_seqs)*256/1e6:.2f}M tok), val={len(va_seqs)} seqs")

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype, local_files_only=True).to(device)
    model.config.use_cache = False

    print("\n=== Step 1: Collect Teacher Top-32 Logits & Uncentered Hungarian Alignment ===")
    cache = collect_teacher_cache(model, tr_seqs, va_seqs, va_doms, prefix_len=64, top_k_logits=32, batch_size=8)

    # Apply alignment in-place on layers 2..23
    apply_l2_23_permutations(model, cache["perms"])

    print("\n=== Step 2: Attach DoubleRouter CoarseRouter & Self-Supervised Warm-Start ===")
    coarse_router = CoarseColumnRouter(d_model=model.config.hidden_size, num_experts=32, hidden=512).to(device)
    warmstart_coarse_router(coarse_router, cache["l1_pooled"], cache["aligned_col_usage"], top_m=args.top_m, steps=150)

    ctrl = DoubleRouterGraniteController(model, coarse_router, lora_rank=args.lora_rank)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Zero-shot eval right after warm-start (Step 0, BEFORE any KL distillation!)
    zs0 = evaluate_student(ctrl, va_seqs, va_doms, top_m=args.top_m, prefix_len=64)
    gap0 = (zs0["val_ppl"] / cache["teacher_val_ppl"] - 1.0) * 100.0
    print(f"  [Step   0 Zero-Shot M={args.top_m}/32] val_ppl={zs0['val_ppl']:6.2f} ({gap0:+6.1f}% vs Teacher {cache['teacher_val_ppl']:.2f}) | purity={zs0['purity']:.3f} alive={zs0['alive']}/32")
    print(f"    per-domain: {zs0['dom_ppl']}\n")

    print(f"=== Step 3: Strict PURE-KL Self-Distillation (0% CE!, {args.steps} steps, M=20->16 anneal) ===")
    param_groups = ctrl.trainable_param_groups(args.lr_router, args.lr_lora)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
    N_tr = tr_seqs.size(0)
    history = [{"step": 0, "val_ppl": round(zs0["val_ppl"], 3), "val_ce": round(zs0["val_ce"], 4), "purity": round(zs0["purity"], 3), "dom_ppl": zs0["dom_ppl"]}]

    t_train = time.perf_counter()
    for step in range(1, args.steps + 1):
        # Short M anneal: 20 -> 16 over first 20% of steps
        cur_m = 20 if step <= int(args.steps * 0.20) else args.top_m
        # Warmup + cosine LR
        if step <= 20:
            lr_mult = step / 20.0
        else:
            prog = (step - 20) / max(args.steps - 20, 1)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr_router * lr_mult
        opt.param_groups[1]["lr"] = args.lr_lora * lr_mult

        model.train()
        coarse_router.train()
        opt.zero_grad(set_to_none=True)
        kl_accum = 0.0
        aux_accum = 0.0

        for _ in range(args.grad_accum):
            b_idx = torch.randint(0, N_tr, (args.micro_batch,))
            x = tr_seqs[b_idx].to(device)
            t_vals = cache["top_vals"][b_idx].to(device=device, dtype=torch.float32)  # [B, 192, 32]
            t_idx = cache["top_idx"][b_idx].to(device=device, dtype=torch.long)       # [B, 192, 32]
            p_teacher = torch.softmax(t_vals, dim=-1)  # exact probability mass over Top-32 teacher tokens

            # Random prefix in [32, 64] so CoarseRouter generalizes across short & medium prompts!
            p_lens = torch.randint(32, 65, (args.micro_batch,), device=device)
            ctrl.ctx["prefix_lens"] = p_lens
            ctrl.ctx["top_m"] = cur_m
            ctrl.ctx["update_bias"] = True
            ctrl.ctx["forced_mask"] = None

            with torch.amp.autocast("cuda", dtype=dtype):
                logits = model(input_ids=x, use_cache=False).logits
            sl = logits[:, 63:-1, :].float()  # [B, 192, V]
            log_p_s = F.log_softmax(sl, dim=-1)
            gathered_log_p_s = log_p_s.gather(-1, t_idx)  # [B, 192, 32]
            # Exact KL(p_teacher || p_student) = sum p_t * (log p_t - log p_s)
            kl_loss = (p_teacher * (torch.log(p_teacher.clamp(min=1e-9)) - gathered_log_p_s)).sum(dim=-1).mean()
            aux_loss = ctrl.ctx["aux_loss"]
            loss = (kl_loss + 0.01 * aux_loss) / args.grad_accum
            loss.backward()

            kl_accum += kl_loss.item() / args.grad_accum
            aux_accum += aux_loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"]], 1.0
        )
        opt.step()

        if step % 25 == 0 or step == 1:
            el = time.perf_counter() - t_train
            sps = step / max(el, 1e-6)
            eta = (args.steps - step) / max(sps, 1e-6)
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [PURE-KL] step {step:3d}/{args.steps} (M={cur_m:2d}) | kl={kl_accum:.4f} | aux={aux_accum:.4f} | {sps:.2f} step/s | ETA {eta/60:.1f}m | VRAM {vram:.2f}GB", flush=True)

        if step % args.val_every == 0 or step == args.steps:
            ev = evaluate_student(ctrl, va_seqs, va_doms, top_m=args.top_m, prefix_len=64)
            gap = (ev["val_ppl"] / cache["teacher_val_ppl"] - 1.0) * 100.0
            print(f"    >>> VAL step {step:3d} (M={args.top_m}/32) | val_ppl={ev['val_ppl']:6.2f} ({gap:+5.2f}% vs Teacher {cache['teacher_val_ppl']:.2f}) | purity={ev['purity']:.3f} alive={ev['alive']}/32 | {ev['dom_ppl']}", flush=True)
            history.append({"step": step, "val_ppl": round(ev["val_ppl"], 3), "val_ce": round(ev["val_ce"], 4), "purity": round(ev["purity"], 3), "dom_ppl": ev["dom_ppl"]})

    # Final evaluation + Static Pruning & Anti-Pruning on Held-Out Val!
    print(f"\n=== Step 4: Final Post-Retrofit Diagnostics & Static -50% Pruning (M={args.top_m}/32) ===")
    final_ev = evaluate_student(ctrl, va_seqs, va_doms, top_m=args.top_m, prefix_len=64)
    final_gap = (final_ev["val_ppl"] / cache["teacher_val_ppl"] - 1.0) * 100.0
    print(f"  Teacher (M=32/32)          : PPL={cache['teacher_val_ppl']:.2f} | {cache['teacher_dom_ppl']}")
    print(f"  Retrofitted (M={args.top_m}/32, -50%) : PPL={final_ev['val_ppl']:.2f} ({final_gap:+.2f}%) | purity={final_ev['purity']:.3f} alive={final_ev['alive']}/32 | {final_ev['dom_ppl']}")

    # Calibrate domain top-M bundles strictly on TRAIN sequences (no val leakage!)
    tr_sub_idx = torch.arange(0, len(tr_seqs), max(1, len(tr_seqs) // 360))[:360]
    tr_ev = evaluate_student(ctrl, tr_seqs[tr_sub_idx], tr_doms[tr_sub_idx.numpy()], top_m=args.top_m, prefix_len=64)
    cal_freq = tr_ev["freq"]  # [6, 32]

    pruning_report = {}
    for d_idx, d_name in enumerate(DOMAINS):
        sub_mask = (va_doms == d_idx)
        order = np.argsort(-cal_freq[d_idx])
        best_m = torch.zeros(32, dtype=torch.bool); best_m[order[:args.top_m]] = True
        worst_m = torch.zeros(32, dtype=torch.bool); worst_m[order[-args.top_m:]] = True
        rb = evaluate_student(ctrl, va_seqs[sub_mask], va_doms[sub_mask], top_m=args.top_m, prefix_len=64, forced_mask=best_m)
        rw = evaluate_student(ctrl, va_seqs[sub_mask], va_doms[sub_mask], top_m=args.top_m, prefix_len=64, forced_mask=worst_m)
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
        print(f"  [{d_name:7s}] Teacher: {cache['teacher_dom_ppl'][d_name]:5.2f} | DR-Full: {fp:5.2f} | BEST-{args.top_m} (-50%): {rb['val_ppl']:5.2f} ({db:+6.2f}%) | WORST-{args.top_m}: {rw['val_ppl']:7.2f} ({dw:+8.1f}%)")

    # Save heatmap + JSON report + compact delta checkpoint (~55 MB) for infer.py!
    hm_path = OUT_DIR / "granite_3.1_retrofitted_heatmap.png"
    save_heatmap(final_ev["freq"], final_ev["purity"], f"Retrofitted Granite-3.1-1B-A400M (PURE-KL 0% CE, M={args.top_m}/32)", hm_path)

    delta_ckpt = {
        "granite_retrofit": True,
        "base_model_id": MODEL_ID,
        "top_m": args.top_m,
        "lora_rank": args.lora_rank,
        "lora_alpha": 2.0 * args.lora_rank,
        "steps": args.steps,
        "perms": [p.tolist() for p in cache["perms"]],
        "coarse_router": {k: v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu() for k, v in coarse_router.state_dict().items()},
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
        "teacher_val_ppl": round(cache["teacher_val_ppl"], 3),
        "retrofit_val_ppl": round(final_ev["val_ppl"], 3),
        "purity": round(final_ev["purity"], 3),
    }
    ckpt_path = OUT_DIR / "granite_3.1_double_router_m16.pt"
    torch.save(delta_ckpt, ckpt_path)
    print(f"\nSaved compact delta checkpoint -> {ckpt_path} ({ckpt_path.stat().st_size/1e6:.1f} MB)")

    report = {
        "model_id": MODEL_ID,
        "top_m": args.top_m,
        "steps": args.steps,
        "lora_rank": args.lora_rank,
        "kl_only": True,
        "teacher_val_ppl": round(cache["teacher_val_ppl"], 3),
        "teacher_dom_ppl": cache["teacher_dom_ppl"],
        "zeroshot_m16_ppl": round(zs0["val_ppl"], 3),
        "retrofit_val_ppl": round(final_ev["val_ppl"], 3),
        "retrofit_gap_pct": round(final_gap, 2),
        "retrofit_dom_ppl": final_ev["dom_ppl"],
        "purity": round(final_ev["purity"], 3),
        "alive": final_ev["alive"],
        "alignment_sim_before": round(cache["sim_before"], 4),
        "alignment_sim_after": round(cache["sim_after"], 4),
        "history": history,
        "pruning": pruning_report,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    rep_path = OUT_DIR / "granite_3.1_retrofit_distill_report.json"
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report -> {rep_path}")
    print(f"Saved heatmap -> {hm_path}")
    print(f"ALL DONE in {(time.perf_counter()-t_start)/60:.2f} min!")


if __name__ == "__main__":
    main()
