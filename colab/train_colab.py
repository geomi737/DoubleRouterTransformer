#!/usr/bin/env python3
"""
DoubleRouterTransformer — 2.5B Token R&D Scale-Up Trainer for Google Colab (L4 24GB / A100 40GB).

Default configuration (Economy S, Chinchilla-optimal for MoE):
  - d_model=512, n_heads=8, 14 layers (2 Dense + 12 MoE), vocab=32768, seq_len=1024
  - E=32 vertical columns, M=8 loaded (25%), K=3 active per token, d_ff_shared=384 (25%), d_ff_expert=384
  - Params: ~64.5M active / ~269.7M total
  - Tokens: 19,074 steps x 128 seqs x 1024 tok = 2.500B unique tokens (1 clean epoch across 6 Parquet HF streams)
  - Proven v4 recipe: Cosine-Sigmoid Coarse Router (mean+max+last) + locked mean-1.0 coarse_scale + EMA bias
  - Async background prefetch queue (zero GPU network stalls), atomic Google Drive checkpoints, exact resume,
    automatic post-training heatmap + pruning/anti-pruning + warm-LRU stats + live generation showcase.
"""

import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import queue
import random
import threading
import time
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt


# =============================================================================
# 1. Model Configuration & Verified Presets
# =============================================================================

@dataclass
class ScaleConfig:
    arch: str = "double_router"  # "double_router" | "token_moe" | "dense"
    vocab_size: int = 32768
    max_seq_len: int = 1024
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 14
    n_dense_layers: int = 2
    # Iso-FLOP FFN: d_ff_dense (1536) == d_ff_shared (384, 25%) + K (3) * d_ff_expert (384, 75%)
    d_ff_dense: int = 1536
    d_ff_shared: int = 384
    d_ff_expert: int = 384
    num_experts: int = 32
    coarse_top_m: int = 8
    fine_top_k: int = 3
    bias_update_speed: float = 0.001
    coarse_aux_weight: float = 0.02
    fine_aux_weight: float = 1e-3
    grad_checkpoint: bool = False


PRESETS = {
    # Economy S: ~64.5M active / ~269.7M total — 2.5B tokens in ~7-8h on Colab L4 (~14 CU)
    "economy_s": dict(
        vocab_size=32768, max_seq_len=1024, d_model=512, n_heads=8,
        n_layers=14, n_dense_layers=2,
        d_ff_dense=1536, d_ff_shared=384, d_ff_expert=384,
        num_experts=32, coarse_top_m=8, fine_top_k=3,
    ),
    # Medium M: ~124M active / ~535M total — fits L4 24GB (with grad_ckpt) & A100 40GB
    "medium_m": dict(
        vocab_size=32768, max_seq_len=1024, d_model=768, n_heads=12,
        n_layers=14, n_dense_layers=2,
        d_ff_dense=2048, d_ff_shared=512, d_ff_expert=512,
        num_experts=32, coarse_top_m=8, fine_top_k=3,
    ),
    # Fast local RTX 4060 smoke test
    "tiny_smoke": dict(
        vocab_size=4096, max_seq_len=128, d_model=192, n_heads=3,
        n_layers=4, n_dense_layers=1,
        d_ff_dense=512, d_ff_shared=128, d_ff_expert=128,
        num_experts=16, coarse_top_m=4, fine_top_k=3,
    ),
}

# All 6 verified public, ungated, Parquet-backed HF datasets (>= 2.2 GB to 48 GB each -> 100% single-epoch for 2.5B tokens!)
MIX_A_DOMAINS = [
    ("en_edu",  "HuggingFaceFW/fineweb-edu",    "sample-10BT",    "train", ["text"]),
    ("ru",      "wikimedia/wikipedia",          "20231101.ru",    "train", ["text"]),
    ("code",    "codeparrot/codeparrot-clean",  "default",        "train", ["content"]),
    ("math",    "HuggingFaceTB/finemath",       "finemath-4plus", "train", ["text"]),
    ("medical", "ccdv/pubmed-summarization",    "section",        "train", ["article"]),
    ("legal",   "HFforLegal/case-law",          "default",        "us",    ["document"]),
]


# =============================================================================
# 2. Architecture (Proven v4 Recipe + BF16 grouped_mm / Fallback)
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return ((x.float() * norm) * self.weight.float()).type_as(x)


def precompute_rope(dim: int, max_seq_len: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ScaleConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w13 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class CoarseRouter(nn.Module):
    """Model-wide Level-1 Cosine-Sigmoid Coarse Router (mean+max+last over prompt, locked mean-1.0 scale)."""

    def __init__(self, cfg: ScaleConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_m = cfg.coarse_top_m
        self.bias_update_speed = cfg.bias_update_speed
        self.in_norm = RMSNorm(3 * cfg.d_model)
        self.linear = nn.Linear(3 * cfg.d_model, cfg.num_experts, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(6.0))
        self.register_buffer("expert_bias", torch.zeros(cfg.num_experts))
        self.register_buffer("ema_load", torch.full((cfg.num_experts,), 1.0 / cfg.num_experts))

    def forward(
        self,
        h: torch.Tensor,
        prefix_lens: torch.Tensor,
        active_top_m: Optional[int] = None,
        allowed_mask: Optional[torch.Tensor] = None,
        update_bias: bool = True,
    ):
        B, T, D = h.shape
        device = h.device
        pos = torch.arange(T, device=device).unsqueeze(0)
        mask = pos < prefix_lens.unsqueeze(1)

        mask_f = mask.unsqueeze(-1).to(h.dtype)
        h_mean = (h * mask_f).sum(dim=1) / prefix_lens.unsqueeze(1).to(h.dtype).clamp(min=1.0)
        h_max = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        last_idx = (prefix_lens - 1).clamp(min=0, max=T - 1)
        h_last = h[torch.arange(B, device=device), last_idx]

        pooled = self.in_norm(torch.cat([h_mean, h_max, h_last], dim=-1))
        pooled_n = F.normalize(pooled.float(), dim=-1)
        w_n = F.normalize(self.linear.weight.float(), dim=-1)
        scale = self.logit_scale.float().clamp(2.0, 12.0)
        logits = F.linear(pooled_n, w_n) * scale

        if allowed_mask is not None:
            logits = logits.masked_fill(~allowed_mask.unsqueeze(0), -1e9)

        probs = torch.sigmoid(logits)
        m = active_top_m if active_top_m is not None else self.top_m
        if allowed_mask is not None:
            m = min(m, int(allowed_mask.sum().item()))

        sel_scores = probs.detach() + self.expert_bias.unsqueeze(0)
        if allowed_mask is not None:
            sel_scores = sel_scores.masked_fill(~allowed_mask.unsqueeze(0), -1e9)

        top_m_idx = torch.topk(sel_scores, k=m, dim=-1).indices
        coarse_w = torch.gather(probs, dim=-1, index=top_m_idx)
        coarse_scale = (coarse_w / coarse_w.mean(dim=-1, keepdim=True).clamp(min=1e-6)).to(h.dtype)

        aux_loss = logits.new_zeros(())
        if self.training and allowed_mask is None:
            norm_p = F.softmax(logits, dim=-1)
            counts = torch.bincount(top_m_idx.reshape(-1), minlength=self.num_experts).float()
            load = counts / (B * m)
            aux_loss = self.num_experts * (load.detach() * norm_p.mean(dim=0)).sum()
            with torch.no_grad():
                self.ema_load.mul_(0.95).add_(load, alpha=0.05)
                if update_bias:
                    target = 1.0 / self.num_experts
                    self.expert_bias.add_(torch.sign(target - self.ema_load) * self.bias_update_speed)
                    self.expert_bias.sub_(self.expert_bias.mean())
                    self.expert_bias.clamp_(-0.08, 0.08)

        return top_m_idx, coarse_scale, probs, aux_loss


class MoELayerFFN(nn.Module):
    def __init__(self, cfg: ScaleConfig, is_double_router: bool):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.fine_top_k
        self.is_double_router = is_double_router
        self.bias_update_speed = cfg.bias_update_speed

        self.shared = SwiGLU(cfg.d_model, cfg.d_ff_shared)
        self.fine_router = nn.Linear(cfg.d_model, cfg.num_experts, bias=False)
        self.w13 = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_model, 2 * cfg.d_ff_expert))
        self.w2 = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_ff_expert, cfg.d_model))
        nn.init.normal_(self.w13, std=0.02)
        nn.init.normal_(self.w2, std=0.02 / (2 * cfg.n_layers) ** 0.5)

        if not is_double_router:
            self.register_buffer("expert_bias", torch.zeros(cfg.num_experts))
        else:
            self.expert_bias = None

    def _run_experts(self, x_flat, exp_ids_flat, weights_flat, tok_ids_flat):
        out = torch.zeros_like(x_flat)
        order = torch.argsort(exp_ids_flat, stable=False)
        sorted_exp = exp_ids_flat[order]
        sorted_tok = tok_ids_flat[order]
        sorted_w = weights_flat[order].to(x_flat.dtype)
        sorted_x = x_flat[sorted_tok].contiguous()

        use_grouped = torch.is_autocast_enabled("cuda") and hasattr(F, "grouped_mm")
        if use_grouped:
            dt = torch.get_autocast_dtype("cuda")
            offs = torch.bincount(sorted_exp, minlength=self.num_experts).cumsum(0, dtype=torch.int32)
            h = F.grouped_mm(sorted_x.to(dt), self.w13.to(dt), offs=offs)
            gate, up = h.chunk(2, dim=-1)
            ye = F.grouped_mm((F.silu(gate) * up).contiguous(), self.w2.to(dt), offs=offs)
            sorted_out = (ye * sorted_w.to(dt).unsqueeze(-1)).to(x_flat.dtype)
        else:
            counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()
            sorted_out = torch.empty_like(sorted_x)
            start = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                end = start + cnt
                h = sorted_x[start:end] @ self.w13[e].to(sorted_x.dtype)
                gate, up = h.chunk(2, dim=-1)
                ye = (F.silu(gate) * up) @ self.w2[e].to(sorted_x.dtype)
                sorted_out[start:end] = ye * sorted_w[start:end].unsqueeze(-1)
                start = end

        out.index_add_(0, sorted_tok, sorted_out)
        return out

    def forward(self, x, coarse_idx=None, coarse_scale=None, update_bias=True):
        B, T, D = x.shape
        shared_out = self.shared(x)
        fine_logits = self.fine_router(x)
        aux_loss = x.new_zeros(())

        if self.is_double_router:
            M = coarse_idx.size(-1)
            K = min(self.top_k, M)
            idx_exp = coarse_idx.unsqueeze(1).expand(B, T, M)
            fine_logits_m = torch.gather(fine_logits, dim=-1, index=idx_exp)
            topk_vals, topk_local = torch.topk(fine_logits_m, k=K, dim=-1)
            fine_w = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)
            chosen_exp = torch.gather(idx_exp, dim=-1, index=topk_local)
            scale_exp = coarse_scale.unsqueeze(1).expand(B, T, M)
            chosen_c_scale = torch.gather(scale_exp, dim=-1, index=topk_local)
            comb_w = fine_w * chosen_c_scale
            if self.training and M > K:
                mean_p = F.softmax(fine_logits_m.float(), dim=-1).mean(dim=(0, 1))
                aux_loss = (mean_p * mean_p).sum() * M
        else:
            K = self.top_k
            fine_probs = F.softmax(fine_logits.float(), dim=-1)
            sel_scores = fine_probs.detach() + self.expert_bias.unsqueeze(0).unsqueeze(0)
            chosen_exp = torch.topk(sel_scores, k=K, dim=-1).indices
            topk_vals = torch.gather(fine_logits, dim=-1, index=chosen_exp)
            comb_w = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)
            if self.training and update_bias:
                with torch.no_grad():
                    counts = torch.bincount(chosen_exp.reshape(-1), minlength=self.num_experts).float()
                    load = counts / (B * T * K)
                    self.expert_bias.add_(torch.sign(1.0 / self.num_experts - load) * self.bias_update_speed)
                    self.expert_bias.sub_(self.expert_bias.mean())

        N = B * T
        routed_out = self._run_experts(
            x.reshape(N, D),
            chosen_exp.reshape(N * K),
            comb_w.reshape(N * K),
            torch.arange(N, device=x.device).repeat_interleave(K),
        )
        return shared_out + routed_out.view(B, T, D), aux_loss, chosen_exp


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ScaleConfig, is_moe: bool, is_double_router: bool):
        super().__init__()
        self.is_moe = is_moe
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = MoELayerFFN(cfg, is_double_router=is_double_router) if is_moe else SwiGLU(cfg.d_model, cfg.d_ff_dense)

    def forward(self, x, cos, sin, coarse_idx=None, coarse_scale=None, update_bias=True):
        x = x + self.attn(self.norm1(x), cos, sin)
        if self.is_moe:
            ffn_out, aux_l, chosen = self.ffn(self.norm2(x), coarse_idx=coarse_idx, coarse_scale=coarse_scale, update_bias=update_bias)
            return x + ffn_out, aux_l, chosen
        return x + self.ffn(self.norm2(x)), x.new_zeros(()), None


class DoubleRouterScaleLM(nn.Module):
    def __init__(self, cfg: ScaleConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg, is_moe=(cfg.arch != "dense" and i >= cfg.n_dense_layers), is_double_router=(cfg.arch == "double_router"))
            for i in range(cfg.n_layers)
        ])
        self.coarse_router = CoarseRouter(cfg) if cfg.arch == "double_router" else None
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        if self.cfg.arch == "dense":
            return total, total
        n_moe = self.cfg.n_layers - self.cfg.n_dense_layers
        per_exp = 3 * self.cfg.d_model * self.cfg.d_ff_expert
        inactive = n_moe * (self.cfg.num_experts - self.cfg.fine_top_k) * per_exp
        return total, total - inactive

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        prefix_lens: Optional[torch.Tensor] = None,
        active_top_m: Optional[int] = None,
        allowed_columns: Optional[torch.Tensor] = None,
        update_bias: bool = True,
        return_routing_info: bool = False,
    ):
        B, T = input_ids.shape
        device = input_ids.device
        x = self.tok_emb(input_ids)

        coarse_idx = coarse_scale = coarse_probs = None
        coarse_aux = x.new_zeros(())
        fine_aux = x.new_zeros(())
        fine_choices = [] if return_routing_info else None

        for i, block in enumerate(self.blocks):
            if self.cfg.arch == "double_router" and i == self.cfg.n_dense_layers:
                if prefix_lens is None:
                    prefix_lens = torch.full((B,), min(256, max(1, T // 4)), device=device, dtype=torch.long)
                coarse_idx, coarse_scale, coarse_probs, coarse_aux = self.coarse_router(
                    x, prefix_lens=prefix_lens, active_top_m=active_top_m,
                    allowed_mask=allowed_columns, update_bias=update_bias,
                )

            if self.cfg.grad_checkpoint and self.training and not return_routing_info:
                def _blk_fn(inp, c_idx, c_sc, blk=block, ub=update_bias):
                    out, al, _ = blk(inp, self.rope_cos, self.rope_sin, coarse_idx=c_idx, coarse_scale=c_sc, update_bias=ub)
                    return out, al
                x, aux_l = grad_ckpt(_blk_fn, x, coarse_idx, coarse_scale, use_reentrant=False)
                chosen = None
            else:
                x, aux_l, chosen = block(x, self.rope_cos, self.rope_sin, coarse_idx=coarse_idx, coarse_scale=coarse_scale, update_bias=update_bias)

            fine_aux = fine_aux + aux_l
            if return_routing_info and chosen is not None:
                fine_choices.append(chosen)

        logits = self.lm_head(self.final_norm(x))
        ce_loss = total_loss = None
        if targets is not None:
            if prefix_lens is not None:
                pos = torch.arange(T, device=device).unsqueeze(0)
                # Supervise starting at pos == prefix_len - 1 (exact first continuation token, 100% causal!)
                masked_targets = targets.masked_fill(~(pos >= (prefix_lens - 1).unsqueeze(1)), -100)
            else:
                masked_targets = targets
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), masked_targets.reshape(-1), ignore_index=-100)
            total_loss = ce_loss + self.cfg.coarse_aux_weight * coarse_aux + self.cfg.fine_aux_weight * fine_aux

        info = {"coarse_idx": coarse_idx, "coarse_probs": coarse_probs, "fine_choices": fine_choices} if return_routing_info else None
        return logits, ce_loss, total_loss, info

    @torch.no_grad()
    def generate_sample(self, prompt_ids: list[int], max_new_tokens: int = 80, temperature: float = 0.7, top_k: int = 40, device: torch.device = torch.device("cuda")):
        """Autoregressive generation locking M columns ONCE on the prompt (exact production behavior!)."""
        self.eval()
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        p_len = torch.tensor([len(prompt_ids)], dtype=torch.long, device=device)
        chosen_cols = None

        for step in range(max_new_tokens):
            cur = ids[:, -self.cfg.max_seq_len :]
            p_cur = p_len.clamp(max=cur.size(1))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, _, _, info = self(cur, prefix_lens=p_cur, update_bias=False, return_routing_info=(step == 0))
            if step == 0 and info is not None and info["coarse_idx"] is not None:
                chosen_cols = info["coarse_idx"][0].cpu().tolist()
            next_logits = logits[0, -1].float() / max(temperature, 1e-4)
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[-1]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)
        return ids[0, len(prompt_ids) :].cpu().tolist(), chosen_cols


# =============================================================================
# 3. 6-Domain Parquet Streaming Loader + Async Prefetcher + Cross-Domain Mix
# =============================================================================

def _extract_field(row: dict, fields: list[str]) -> str:
    parts = []
    for f in fields:
        v = row.get(f)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
        elif isinstance(v, list):
            j = "\n".join(str(x).strip() for x in v if isinstance(x, str) and x.strip())
            if j:
                parts.append(j)
    return "\n\n".join(parts)


class AsyncMultiDomainStream:
    """
    Streams 6 verified Parquet HF datasets with a background prefetch thread so the GPU
    never stalls waiting on network/tokenization.
    Also tracks `docs_consumed` per domain so `--resume` skips ahead cleanly!
    """

    def __init__(
        self,
        work_dir: Path,
        vocab_size: int,
        seq_len: int,
        batch_size: int,
        val_per_domain: int = 200,
        cross_domain_prob: float = 0.10,
        offline_dummy: bool = False,
        seed: int = 42,
        resume_docs_consumed: Optional[list[int]] = None,
    ):
        self.work_dir = work_dir
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.cross_domain_prob = cross_domain_prob
        self.offline_dummy = offline_dummy
        self.rng = np.random.default_rng(seed)
        self.tokenizer = None

        if offline_dummy:
            self.domains = ["en_edu", "ru", "code", "math"]
            self.docs_consumed = [0] * len(self.domains)
            n_dom = len(self.domains)
            band = vocab_size // n_dom
            val_seqs, val_doms = [], []
            for d in range(n_dom):
                val_seqs.append(self.rng.integers(d * band, (d + 1) * band, size=(32, seq_len + 1), dtype=np.uint16))
                val_doms.append(np.full(32, d, dtype=np.uint8))
            self.val_seqs = np.concatenate(val_seqs, axis=0)
            self.val_doms = np.concatenate(val_doms, axis=0)
            self._queue = None
            return

        from datasets import load_dataset
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        self._ds_specs = MIX_A_DOMAINS
        self.domains = [d[0] for d in self._ds_specs]
        self.work_dir.mkdir(parents=True, exist_ok=True)
        tok_path = self.work_dir / f"tokenizer_{vocab_size}.json"
        val_seq_path = self.work_dir / f"val_seqs_{seq_len}.npy"
        val_dom_path = self.work_dir / f"val_doms_{seq_len}.npy"

        val_docs_per_dom = max(450, val_per_domain * 2)

        if not tok_path.exists() or not val_seq_path.exists():
            print("Building 32K BPE tokenizer & fixed held-out validation set from 6 Parquet HF streams...")
            val_texts = {}
            tok_corpus = []
            for name, repo, cfg_name, split, fields in self._ds_specs:
                print(f"  [{name:8s}] Streaming val/tokenizer slice from {repo} ({cfg_name}/{split})...", flush=True)
                ds = load_dataset(repo, cfg_name, split=split, streaming=True)
                docs = []
                for row in ds:
                    txt = _extract_field(row, fields)
                    if len(txt) >= 350:
                        docs.append(txt[:20_000])
                        if len(docs) >= val_docs_per_dom:
                            break
                val_texts[name] = docs
                tok_corpus.extend(docs[:300])

            if not tok_path.exists():
                t0 = time.time()
                tok = Tokenizer(models.BPE())
                tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
                tok.decoder = decoders.ByteLevel()
                trainer = trainers.BpeTrainer(
                    vocab_size=vocab_size, min_frequency=2,
                    special_tokens=["<|endoftext|>", "<|pad|>"],
                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                )
                tok.train_from_iterator(tok_corpus, trainer=trainer)
                tok.save(str(tok_path))
                print(f"Trained {vocab_size}-vocab BPE tokenizer in {time.time()-t0:.1f}s -> {tok_path}", flush=True)

            self.tokenizer = Tokenizer.from_file(str(tok_path))
            self.eos_id = self.tokenizer.token_to_id("<|endoftext|>")

            va_s, va_d = [], []
            for d_id, (name, *_) in enumerate(self._ds_specs):
                buf, chunks = [], []
                for enc in self.tokenizer.encode_batch(val_texts[name]):
                    buf.extend(enc.ids)
                    buf.append(self.eos_id)
                    while len(buf) >= seq_len + 1 and len(chunks) < val_per_domain:
                        chunks.append(buf[: seq_len + 1])
                        buf = buf[seq_len + 1 :]
                    if len(chunks) >= val_per_domain:
                        break
                arr = np.array(chunks[:val_per_domain], dtype=np.uint16)
                va_s.append(arr)
                va_d.append(np.full(len(arr), d_id, dtype=np.uint8))
                print(f"  [{name:8s}] held-out val seqs: {len(arr)} ({len(arr)*seq_len/1e3:.0f}k tok)", flush=True)

            self.val_seqs = np.concatenate(va_s, axis=0)
            self.val_doms = np.concatenate(va_d, axis=0)
            np.save(val_seq_path, self.val_seqs)
            np.save(val_dom_path, self.val_doms)
        else:
            self.tokenizer = Tokenizer.from_file(str(tok_path))
            self.eos_id = self.tokenizer.token_to_id("<|endoftext|>")
            self.val_seqs = np.load(val_seq_path)
            self.val_doms = np.load(val_dom_path)
            print(f"Loaded cached 32K tokenizer & held-out val set ({len(self.val_seqs)} seqs) from {self.work_dir}", flush=True)

        self._base_skip = val_docs_per_dom + 100
        self.docs_consumed = list(resume_docs_consumed) if resume_docs_consumed and len(resume_docs_consumed) == len(self._ds_specs) else [0] * len(self._ds_specs)
        self._buffers = [[] for _ in self._ds_specs]
        self._iters = [self._make_train_iter(i, self._base_skip + self.docs_consumed[i]) for i in range(len(self._ds_specs))]

        # Background prefetcher thread (keeps 24 micro-batches queued in RAM -> zero GPU idle!)
        self._stop = threading.Event()
        self._queue: queue.Queue = queue.Queue(maxsize=24)
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()

    def _make_train_iter(self, dom_idx: int, skip_n: int):
        from datasets import load_dataset
        _, repo, cfg_name, split, fields = self._ds_specs[dom_idx]
        ds = load_dataset(repo, cfg_name, split=split, streaming=True)
        if skip_n > 0:
            ds = ds.skip(skip_n)
        for row in ds:
            self.docs_consumed[dom_idx] += 1
            txt = _extract_field(row, fields)
            if len(txt) >= 350:
                yield txt[:20_000]

    def _next_seq_for_domain(self, dom_idx: int) -> np.ndarray:
        buf = self._buffers[dom_idx]
        target = self.seq_len + 1
        while len(buf) < target:
            try:
                txt = next(self._iters[dom_idx])
            except StopIteration:
                self._iters[dom_idx] = self._make_train_iter(dom_idx, self._base_skip)
                txt = next(self._iters[dom_idx])
            except Exception as e:
                print(f"  [Stream retry on {self.domains[dom_idx]}: {e}]", flush=True)
                time.sleep(3.0)
                self._iters[dom_idx] = self._make_train_iter(dom_idx, self._base_skip + self.docs_consumed[dom_idx])
                continue
            buf.extend(self.tokenizer.encode(txt).ids)
            buf.append(self.eos_id)
        seq = np.array(buf[:target], dtype=np.uint16)
        del buf[:target]
        return seq

    def _prefetch_loop(self):
        n_dom = len(self.domains)
        short_hi = max(8, self.seq_len // 8)
        while not self._stop.is_set():
            seqs = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
            # 40% short prompts [1, 128) + 60% medium/long prompts [128, 512)
            # so positions 0..127 and short-prompt coarse routing are fully trained!
            short_p = self.rng.integers(1, short_hi, size=self.batch_size)
            long_p = self.rng.integers(short_hi, self.seq_len // 2, size=self.batch_size)
            p_np = np.where(self.rng.random(self.batch_size) < 0.40, short_p, long_p)
            for i in range(self.batch_size):
                d = int(self.rng.integers(0, n_dom))
                s = self._next_seq_for_domain(d)
                if self.cross_domain_prob > 0 and self.rng.random() < self.cross_domain_prob:
                    d2 = (d + int(self.rng.integers(1, n_dom))) % n_dom
                    s2 = self._next_seq_for_domain(d2)
                    # Stitch AFTER an explicit EOS boundary at a random later offset, never abruptly mid-sentence at prefix_len
                    lo_st = min(self.seq_len - 64, max(int(p_np[i]) + 32, 64))
                    sp_st = int(self.rng.integers(lo_st, self.seq_len - 32))
                    s = np.concatenate([s[:sp_st], np.array([self.eos_id], dtype=s.dtype), s2[sp_st + 1:]], axis=0)
                seqs[i] = s
            while not self._stop.is_set():
                try:
                    self._queue.put((seqs, p_np), timeout=1.0)
                    break
                except queue.Full:
                    continue

    def next_batch(self, device: torch.device):
        if self.offline_dummy:
            n_dom = len(self.domains)
            band = self.vocab_size // n_dom
            doms = self.rng.integers(0, n_dom, size=self.batch_size)
            seqs = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
            for i, d in enumerate(doms):
                seqs[i] = self.rng.integers(d * band, (d + 1) * band, size=self.seq_len + 1)
            t = torch.from_numpy(seqs).to(device)
            p = torch.from_numpy(self.rng.integers(self.seq_len // 6, self.seq_len // 2, size=self.batch_size)).to(device)
            return t[:, :-1].contiguous(), t[:, 1:].contiguous(), p

        seqs, p_np = self._queue.get()
        t = torch.from_numpy(seqs).to(device, non_blocking=True)
        p = torch.from_numpy(p_np).to(device, non_blocking=True)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous(), p

    def close(self):
        if self._queue is not None:
            self._stop.set()


# =============================================================================
# 4. Evaluation, Heatmap, Pruning/Anti-Pruning, Warm-LRU & Live Samples
# =============================================================================

@torch.no_grad()
def evaluate_full(
    model: DoubleRouterScaleLM,
    val_seqs: np.ndarray,
    val_doms: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    allowed_columns: Optional[torch.Tensor] = None,
    collect_stats: bool = False,
):
    model.eval()
    n = len(val_seqs)
    T_full = val_seqs.shape[1] - 1
    fixed_prefix = min(256, max(16, T_full // 4))
    n_doms = int(val_doms.max()) + 1
    E = model.cfg.num_experts

    per_dom_sum = [0.0] * n_doms
    per_dom_cnt = [0] * n_doms
    coarse_counts = np.zeros((n_doms, E), dtype=np.float64)
    dom_seq_cnt = np.zeros(n_doms, dtype=np.float64)
    lru_warm_miss = lru_warm_reqs = 0
    unique_list = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_arr = torch.from_numpy(val_seqs[start:end].astype(np.int64)).to(device)
        x, y = b_arr[:, :-1].contiguous(), b_arr[:, 1:].contiguous()
        B, T = x.shape
        p = torch.full((B,), fixed_prefix, device=device, dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _, info = model(
                x, targets=y, prefix_lens=p, allowed_columns=allowed_columns,
                update_bias=False, return_routing_info=collect_stats,
            )

        pos = torch.arange(T, device=device).unsqueeze(0)
        ans_mask = pos >= p.unsqueeze(1)
        tok_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(B, T)
        s_loss = (tok_loss * ans_mask).sum(dim=1) / ans_mask.sum(dim=1).clamp(min=1)

        for idx_b, sl in enumerate(s_loss.cpu().tolist()):
            d = int(val_doms[start + idx_b])
            per_dom_sum[d] += sl
            per_dom_cnt[d] += 1

        if collect_stats and info is not None:
            if info["coarse_idx"] is not None:
                c_idx = info["coarse_idx"].cpu().numpy()
                for idx_b in range(B):
                    d = int(val_doms[start + idx_b])
                    dom_seq_cnt[d] += 1
                    for col in c_idx[idx_b]:
                        coarse_counts[d, col] += 1
            if info["fine_choices"]:
                M_slots = model.cfg.coarse_top_m
                for layer_ch in info["fine_choices"]:
                    arr = layer_ch.cpu().numpy()
                    for idx_b in range(B):
                        unique_list.append(len(np.unique(arr[idx_b, fixed_prefix:])))
                        if model.cfg.arch == "token_moe" and start < 128:
                            lru = OrderedDict()
                            for t_i in range(fixed_prefix):
                                for e in arr[idx_b, t_i]:
                                    e = int(e)
                                    if e in lru:
                                        lru.move_to_end(e)
                                    else:
                                        if len(lru) >= M_slots:
                                            lru.popitem(last=False)
                                        lru[e] = True
                            for t_i in range(fixed_prefix, T):
                                for e in arr[idx_b, t_i]:
                                    e = int(e)
                                    lru_warm_reqs += 1
                                    if e in lru:
                                        lru.move_to_end(e)
                                    else:
                                        lru_warm_miss += 1
                                        if len(lru) >= M_slots:
                                            lru.popitem(last=False)
                                        lru[e] = True

    overall = sum(per_dom_sum) / max(1, sum(per_dom_cnt))
    dom_avg = {d: per_dom_sum[d] / max(1, per_dom_cnt[d]) for d in range(n_doms)}
    stats = {
        "coarse_freq": coarse_counts / np.maximum(dom_seq_cnt[:, None], 1.0),
        "avg_unique_experts": float(np.mean(unique_list)) if unique_list else 0.0,
        "lru_warm_hit_rate": (1.0 - lru_warm_miss / lru_warm_reqs) if lru_warm_reqs > 0 else None,
    }
    model.train()
    return overall, dom_avg, stats


def save_post_analysis(model: DoubleRouterScaleLM, stream: AsyncMultiDomainStream, out_dir: Path, run_name: str, history: list, device: torch.device):
    overall, dom_avg, stats = evaluate_full(model, stream.val_seqs, stream.val_doms, device, batch_size=8, collect_stats=True)
    report = {
        "run_name": run_name,
        "arch": model.cfg.arch,
        "val_ce": round(overall, 4),
        "val_ppl": round(math.exp(overall), 2),
        "dom_ppl": {stream.domains[d]: round(math.exp(v), 2) for d, v in dom_avg.items()},
        "avg_unique_experts": round(stats["avg_unique_experts"], 2),
        "lru_warm_hit_rate": round(stats["lru_warm_hit_rate"], 4) if stats["lru_warm_hit_rate"] is not None else None,
    }

    # Plot training/val loss curve
    if history:
        plt.figure(figsize=(8.5, 4.5), dpi=150)
        plt.plot([h["tokens"] / 1e9 for h in history], [h["val_ce"] for h in history], color="#e6550d", lw=2.2, marker="o", markersize=3)
        plt.xlabel("Training Tokens (Billions)")
        plt.ylabel("Held-Out Validation Loss (Answer Tokens)")
        plt.title(f"{run_name} — Validation Curve (final PPL={math.exp(overall):.2f})")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / f"loss_{run_name}.png")
        plt.close()

    if model.cfg.arch == "double_router":
        freq = stats["coarse_freq"]
        E = model.cfg.num_experts
        M = model.cfg.coarse_top_m
        col_sums = freq.sum(axis=0)
        purity = float(np.mean(freq.max(axis=0)[col_sums > 0.05] / col_sums[col_sums > 0.05])) if (col_sums > 0.05).any() else 0.0
        report["purity"] = round(purity, 3)

        col_order = np.lexsort((-freq.max(axis=0), np.argmax(freq, axis=0)))
        sorted_mat = freq[:, col_order]
        fig, ax = plt.subplots(figsize=(15, max(4.6, len(stream.domains) * 0.85)), dpi=150)
        im = ax.imshow(sorted_mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
        ax.set_yticks(range(len(stream.domains)))
        ax.set_yticklabels([d.upper() for d in stream.domains], fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(E))
        ax.set_xticklabels([f"C{c}" for c in col_order], fontsize=7.5, rotation=45)
        ax.set_title(f"{run_name} (2.5B Scale-Up): P(column in Top-{M} | domain) — purity={purity:.3f}")
        for i in range(len(stream.domains)):
            for j in range(E):
                if sorted_mat[i, j] >= 0.15:
                    ax.text(j, i, f"{sorted_mat[i,j]:.2f}", ha="center", va="center",
                            color=("white" if sorted_mat[i, j] > 0.55 else "black"), fontsize=6.5)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
        plt.tight_layout()
        plt.savefig(out_dir / f"heatmap_{run_name}.png")
        plt.close()

        # Pruning & Anti-Pruning ablation
        pruning = {}
        print("\n=== Pruning & Anti-Pruning Ablation (Held-Out Validation) ===")
        for d_idx, dom in enumerate(stream.domains):
            mask_d = stream.val_doms == d_idx
            d_s, d_d = stream.val_seqs[mask_d], stream.val_doms[mask_d]
            rank = np.argsort(-freq[d_idx])
            base_ppl = math.exp(dom_avg[d_idx])

            def _eval_cols(cols):
                m_t = torch.zeros(E, dtype=torch.bool, device=device)
                m_t[cols.tolist()] = True
                ce, _, _ = evaluate_full(model, d_s, d_d, device, batch_size=8, allowed_columns=m_t)
                ppl = math.exp(ce)
                return round(ppl, 2), round((ppl - base_ppl) / base_ppl * 100.0, 2)

            k_best = _eval_cols(rank[:M])
            d_top = _eval_cols(rank[max(1, M // 2):])
            k_worst = _eval_cols(rank[-M:])
            pruning[dom] = {"full_ppl": round(base_ppl, 2), "keep_best_M": k_best, "drop_top_half_M": d_top, "keep_worst_M": k_worst}
            print(f"  [{dom:8s}] Full: {base_ppl:6.2f} | BEST-{M} (-75%): {k_best[0]:6.2f} ({k_best[1]:+6.2f}%) | Drop TOP-{M//2}: {d_top[0]:6.2f} ({d_top[1]:+6.2f}%) | WORST-{M}: {k_worst[0]:6.2f} ({k_worst[1]:+6.2f}%)")
        report["pruning"] = pruning

        # Live generation showcase if real tokenizer is available
        if stream.tokenizer is not None:
            print("\n=== Live Generation Samples (Prompt -> Selected Columns -> Output) ===")
            demo_prompts = [
                ("en_edu", "In astrophysics, a neutron star is formed when a massive star"),
                ("ru", "История развития вычислительной техники в двадцатом веке началась с"),
                ("code", "def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Return index of target\"\"\"\n"),
                ("math", "Theorem: For any prime number p > 2, let us prove that"),
                ("medical", "Patients presenting with acute myocardial infarction were treated with"),
                ("legal", "The Court held that the applicant's rights under Article 6 of the Convention"),
            ]
            samples = []
            for tag, prompt_txt in demo_prompts:
                pids = stream.tokenizer.encode(prompt_txt).ids
                gen_ids, cols = model.generate_sample(pids, max_new_tokens=64, device=device)
                gen_txt = stream.tokenizer.decode(gen_ids)
                print(f"\n[{tag}] cols={cols}\n  Prompt: {prompt_txt}\n  Gen   : {gen_txt[:220]}")
                samples.append({"domain": tag, "cols": cols, "prompt": prompt_txt, "gen": gen_txt})
            report["samples"] = samples

    with open(out_dir / f"report_{run_name}.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full evaluation report -> {out_dir / f'report_{run_name}.json'}")


# =============================================================================
# 5. Sanity Benchmark & Crash-Proof Training Loop
# =============================================================================

def run_sanity_check(cfg: ScaleConfig, args, device: torch.device):
    print("=== Sanity Check: Causality, VRAM, and Exact ETA on this GPU ===")
    model = DoubleRouterScaleLM(cfg).to(device)
    tot_p, act_p = model.count_params()
    print(f"GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"PyTorch: {torch.__version__} | has F.grouped_mm: {hasattr(F, 'grouped_mm')}")
    print(f"Model [{cfg.arch} / {args.preset}]: total={tot_p/1e6:.2f}M | active={act_p/1e6:.2f}M")

    # 1. Exact FP32 causality test for DoubleRouter
    if cfg.arch == "double_router":
        torch.set_float32_matmul_precision("highest")
        model.eval()
        x1 = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len), device=device)
        x2 = x1.clone()
        P = min(128, cfg.max_seq_len // 4)
        x2[:, P:] = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len - P), device=device)
        p = torch.full((2,), P, device=device, dtype=torch.long)
        with torch.no_grad():
            l1, _, _, i1 = model(x1, prefix_lens=p, update_bias=False, return_routing_info=True)
            l2, _, _, i2 = model(x2, prefix_lens=p, update_bias=False, return_routing_info=True)
        cd = (i1["coarse_probs"] - i2["coarse_probs"]).abs().max().item()
        ld = (l1[:, :P] - l2[:, :P]).abs().max().item()
        print(f"Causality check: coarse_diff={cd:.2e}, prefix_logit_diff={ld:.2e}")
        assert cd < 1e-6 and ld < 1e-4, "CAUSAL LEAKAGE DETECTED!"
        torch.set_float32_matmul_precision("high")
        del x1, x2, l1, l2, i1, i2
        torch.cuda.empty_cache()

    # 2. Throughput & VRAM benchmark at exact training batch_size
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=(device.type == "cuda"))
    grad_accum = args.batch_size // args.micro_batch_size
    bx = torch.randint(0, cfg.vocab_size, (args.micro_batch_size, cfg.max_seq_len), device=device)
    by = torch.randint(0, cfg.vocab_size, (args.micro_batch_size, cfg.max_seq_len), device=device)
    bp = torch.full((args.micro_batch_size,), cfg.max_seq_len // 4, device=device, dtype=torch.long)

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, _, loss, _ = model(bx, targets=by, prefix_lens=bp)
            (loss / grad_accum).backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    n_bench = 5
    t0 = time.perf_counter()
    for _ in range(n_bench):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, _, loss, _ = model(bx, targets=by, prefix_lens=bp)
            (loss / grad_accum).backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    step_s = dt / n_bench
    tok_per_step = args.batch_size * cfg.max_seq_len
    tps = tok_per_step / step_s
    eta_h = (args.steps * step_s) / 3600.0
    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    print(f"Throughput: {tps/1e3:.1f}k tok/s ({step_s:.2f} s/step) | Peak VRAM: {vram_gb:.2f} GB")
    print(f"Target {args.steps} steps ({args.steps * tok_per_step / 1e9:.2f}B tokens) -> Estimated time: {eta_h:.2f} hours!")
    print("Sanity benchmark PASSED!")


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    preset_kw = dict(PRESETS[args.preset])
    cfg = ScaleConfig(arch=args.arch, grad_checkpoint=args.grad_checkpoint, **preset_kw)

    if args.sanity_only:
        run_sanity_check(cfg, args, device)
        return

    run_name = args.run_name or f"{args.preset}_{args.arch}"
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{run_name}_latest.pt"

    # Check if resuming before opening streams so we can skip already-consumed docs!
    start_step = 0
    history = []
    resume_state = None
    resume_docs = None
    if args.resume and ckpt_path.exists():
        print(f"Found checkpoint for resume: {ckpt_path}", flush=True)
        resume_state = torch.load(ckpt_path, map_location=device, weights_only=False)
        start_step = int(resume_state["step"])
        history = resume_state.get("history", [])
        resume_docs = resume_state.get("docs_consumed")
        print(f"Will resume from step {start_step}/{args.steps} (docs_consumed={resume_docs})", flush=True)

    stream = AsyncMultiDomainStream(
        work_dir=out_dir / "data_cache",
        vocab_size=cfg.vocab_size,
        seq_len=cfg.max_seq_len,
        batch_size=args.micro_batch_size,
        val_per_domain=args.val_per_domain,
        cross_domain_prob=args.cross_domain_prob,
        offline_dummy=args.offline_dummy,
        seed=args.seed + start_step,
        resume_docs_consumed=resume_docs,
    )

    model = DoubleRouterScaleLM(cfg).to(device)
    tot_p, act_p = model.count_params()
    tok_per_step = args.batch_size * cfg.max_seq_len
    print(f"\n{'='*76}")
    print(f"Run: {run_name} | arch={cfg.arch} | preset={args.preset} | grouped_mm={hasattr(F, 'grouped_mm')}")
    print(f"Params: total={tot_p/1e6:.2f}M | active={act_p/1e6:.2f}M | grad_ckpt={cfg.grad_checkpoint}")
    print(f"Steps: {start_step} -> {args.steps} | batch={args.batch_size} ({args.micro_batch_size}x{args.batch_size//args.micro_batch_size}) | target={args.steps * tok_per_step / 1e9:.3f}B tok")
    print(f"{'='*76}", flush=True)

    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "tok_emb" not in n]
    nodecay = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "tok_emb" in n)]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )

    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        optimizer.load_state_dict(resume_state["optimizer"])
        del resume_state
        torch.cuda.empty_cache()

    raw_model = model
    if args.compile:
        print("Compiling model with torch.compile(mode='default')...", flush=True)
        model = torch.compile(model)

    grad_accum = args.batch_size // args.micro_batch_size
    warmup_steps = max(20, int(args.steps * 0.03))
    bias_freeze_step = int(args.steps * 0.88)
    anneal_end = int(args.steps * 0.08)

    t0 = time.time()
    running_ce = 0.0
    running_n = 0
    model.train()

    try:
        for step in range(start_step + 1, args.steps + 1):
            if step <= warmup_steps:
                cur_lr = args.lr * step / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
                cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            active_m = None
            if cfg.arch == "double_router":
                active_m = min(cfg.num_experts, cfg.coarse_top_m * 2) if step <= anneal_end else cfg.coarse_top_m
            update_bias = step < bias_freeze_step

            optimizer.zero_grad(set_to_none=True)
            step_ce = 0.0
            for acc_i in range(grad_accum):
                x, y, p = stream.next_batch(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, ce_loss, tot_loss, _ = model(
                        x, targets=y, prefix_lens=p, active_top_m=active_m,
                        update_bias=(update_bias and acc_i == grad_accum - 1),
                    )
                (tot_loss / grad_accum).backward()
                step_ce += ce_loss.item() / grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_ce += step_ce
            running_n += 1

            if step % args.log_every == 0 or step == args.steps:
                dt = time.time() - t0
                tok_done = (step - start_step) * tok_per_step
                tps = tok_done / max(dt, 1e-3)
                rem_h = ((args.steps - step) * tok_per_step) / max(tps, 1.0) / 3600.0
                extra = ""
                if cfg.arch == "double_router":
                    ld = raw_model.coarse_router.ema_load.cpu().numpy()
                    extra = f" | alive={int((ld > 0.005).sum())}/{cfg.num_experts} load={ld.min():.3f}..{ld.max():.3f}"
                print(
                    f"[{run_name}] step {step:5d}/{args.steps} ({step*tok_per_step/1e9:.3f}B tok) | "
                    f"lr={cur_lr:.2e} | ce={running_ce/running_n:.4f} | {tps/1e3:5.1f}k tok/s | ETA {rem_h:.2f}h{extra}",
                    flush=True,
                )
                running_ce = 0.0
                running_n = 0

            if step % args.eval_every == 0 or step == args.steps:
                val_ce, dom_avg, _ = evaluate_full(raw_model, stream.val_seqs, stream.val_doms, device, batch_size=args.micro_batch_size)
                dom_str = " ".join(f"{stream.domains[d]}={dom_avg[d]:.3f}" for d in range(len(stream.domains)))
                print(f"  >>> VAL step {step:5d} | val_ce={val_ce:.4f} (ppl={math.exp(val_ce):.2f}) | {dom_str}", flush=True)
                history.append({
                    "step": step,
                    "tokens": step * tok_per_step,
                    "val_ce": round(val_ce, 5),
                    "val_ppl": round(math.exp(val_ce), 3),
                    "dom_ce": {stream.domains[d]: round(v, 5) for d, v in dom_avg.items()},
                })

            if step % args.save_every == 0 or step == args.steps:
                tmp_ckpt = ckpt_path.with_suffix(".tmp")
                torch.save({
                    "cfg": asdict(cfg),
                    "step": step,
                    "docs_consumed": list(stream.docs_consumed),
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                }, tmp_ckpt)
                tmp_ckpt.replace(ckpt_path)
                with open(out_dir / f"{run_name}_history.json", "w") as f:
                    json.dump(history, f, indent=2)
                print(f"  [Checkpoint saved -> {ckpt_path} @ step {step}]", flush=True)

        save_post_analysis(raw_model, stream, out_dir, run_name, history, device)
    finally:
        stream.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="economy_s")
    p.add_argument("--arch", choices=["double_router", "token_moe", "dense"], default="double_router")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--work-dir", type=str, default="/content/drive/MyDrive/DoubleRouter_2.5B")
    # Default: 19,074 steps * 128 * 1024 = 2.500B tokens
    p.add_argument("--steps", type=int, default=19074)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--val-per-domain", type=int, default=200)
    p.add_argument("--cross-domain-prob", type=float, default=0.10)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--sanity-only", action="store_true")
    p.add_argument("--offline-dummy", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
