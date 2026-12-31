#!/usr/bin/env python3
"""
Attention-Ready DoubleRouterTransformer (Phase 1):
Demonstrates full orthogonality between modern sub-quadratic / bounded-KV Attention
and Two-Level Vertical-Column MoE (DoubleRouter FFN).

Supported Attention Backends (all with exact O(1)/bounded-state batch=1 KV-cache decode):
  - "mha"        : Standard Multi-Head Attention (O(N^2) prefill, O(N) decode & KV-cache)
  - "gqa_swa"    : Grouped-Query Attention (4:1 KV reduction) + Sliding Window Attention
                   (W=256 local window on 3/4 layers, global GQA every 4th layer — Gemma-2/Mistral style)
  - "linear_gla" : Gated Linear Attention (strictly O(N) prefill, strictly O(1) state & decode per token)

Supported FFN Architectures:
  - "dense"          : Standard SwiGLU Dense FFN
  - "token_moe"      : Classic Token-level MoE (top-K from all E experts every token)
  - "double_router"  : Level-1 Coarse Router (once/request) -> M vertical columns -> Level-2 Fine Router (top-K)
                       Supports physical weight pruning (export_pruned_model) removing (E - M) columns from RAM/disk.
"""

from dataclasses import dataclass, replace
import math
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FastDRConfig:
    arch: str = "double_router"      # "dense" | "token_moe" | "double_router"
    attn_type: str = "gqa_swa"       # "mha" | "gqa_swa" | "linear_gla"
    vocab_size: int = 32768
    max_seq_len: int = 4096
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2              # Used by gqa_swa (4:1 GQA); ignored by mha (uses n_heads)
    swa_window: int = 256            # Sliding window size for local gqa_swa layers
    global_attn_every: int = 4       # In gqa_swa, every N-th layer is global GQA (0 = all local)
    n_layers: int = 14
    n_dense_layers: int = 2
    # FFN dims
    d_ff_dense: int = 1536
    d_ff_shared: int = 384
    d_ff_expert: int = 384
    num_experts: int = 32
    coarse_top_m: int = 8
    fine_top_k: int = 3
    bias_update_speed: float = 0.001
    coarse_aux_weight: float = 0.02
    fine_aux_weight: float = 1e-3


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


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0) -> torch.Tensor:
    # x: [B, H, T, Dh]
    T = x.size(2)
    c = cos[offset : offset + T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[offset : offset + T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


# =============================================================================
# 1. Attention Backends (MHA, GQA + Sliding Window, Gated Linear Attention)
# =============================================================================

class StandardOrGQASWAAttention(nn.Module):
    """
    Unified MHA / GQA + Sliding Window Attention with real KV-cache decode.
    For local SWA layers, KV-cache is strictly bounded to `swa_window` tokens (O(1) decode).
    """

    def __init__(self, cfg: FastDRConfig, layer_idx: int):
        super().__init__()
        self.attn_type = cfg.attn_type
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        if cfg.attn_type == "mha":
            self.n_kv_heads = cfg.n_heads
            self.window = None
        else:
            self.n_kv_heads = cfg.n_kv_heads
            is_global = (cfg.global_attn_every > 0) and ((layer_idx + 1) % cfg.global_attn_every == 0)
            self.window = None if is_global else cfg.swa_window

        self.kv_repeat = self.n_heads // self.n_kv_heads
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.wq = nn.Linear(cfg.d_model, q_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, kv_dim, bias=False)
        self.wo = nn.Linear(q_dim, cfg.d_model, bias=False)

    def _build_swa_mask(self, T_q: int, T_k: int, offset: int, device: torch.device) -> torch.Tensor:
        q_pos = torch.arange(offset, offset + T_q, device=device).unsqueeze(1)
        k_pos = torch.arange(T_k, device=device).unsqueeze(0)
        # Causal AND within sliding window
        diff = q_pos - k_pos
        return (diff >= 0) & (diff < self.window)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[dict] = None,
    ):
        B, T, D = x.shape
        offset = 0 if cache is None else cache["pos"]

        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin, offset=offset)
        k = apply_rope(k, cos, sin, offset=offset)

        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)

        k_exp = k.repeat_interleave(self.kv_repeat, dim=1) if self.kv_repeat > 1 else k
        v_exp = v.repeat_interleave(self.kv_repeat, dim=1) if self.kv_repeat > 1 else v

        T_k = k_exp.size(2)
        if T == 1 and cache is not None:
            # Single-token decode: restrict to last `window` keys if sliding window
            if self.window is not None and T_k > self.window:
                k_use = k_exp[:, :, -self.window :, :]
                v_use = v_exp[:, :, -self.window :, :]
            else:
                k_use, v_use = k_exp, v_exp
            out = F.scaled_dot_product_attention(q, k_use, v_use, is_causal=False)
        elif self.window is not None and T_k > self.window:
            q_pos = torch.arange(offset, offset + T, device=x.device).unsqueeze(1)
            k_start = offset + T - T_k
            k_pos = torch.arange(k_start, k_start + T_k, device=x.device).unsqueeze(0)
            diff = q_pos - k_pos
            mask = (diff >= 0) & (diff < self.window)
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=(T > 1))

        if cache is not None:
            # Enforce bounded KV-cache AFTER computing attention for this chunk!
            if self.window is not None and k.size(2) > self.window:
                k = k[:, :, -self.window :, :].contiguous()
                v = v[:, :, -self.window :, :].contiguous()
            cache["k"] = k
            cache["v"] = v
            cache["pos"] = offset + T

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(out)


class GatedLinearAttention(nn.Module):
    """
    Strictly O(N) prefill / O(1) decode Gated Linear Attention (GLA-style).
    Maintains a fixed-size recurrent state S: [B, H, Dh, Dh] and normalizer z: [B, H, Dh].
    Zero KV-cache growth with sequence length N!
    """

    def __init__(self, cfg: FastDRConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wg = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)   # Per-head data-dependent decay gate
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_norm = RMSNorm(self.head_dim)
        # Initialize forget gate bias around +2.0 -> sigmoid ~ 0.88 (healthy memory retention)
        nn.init.constant_(self.wg.bias, 2.0)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[dict] = None,
    ):
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        q = F.elu(self.wq(x).view(B, T, H, Dh)) + 1.0          # [B, T, H, Dh] positive kernel
        k = F.elu(self.wk(x).view(B, T, H, Dh)) + 1.0
        v = self.wv(x).view(B, T, H, Dh)
        decay = torch.sigmoid(self.wg(x)).view(B, T, H, 1)      # [B, T, H, 1]

        if cache is not None and "S" in cache:
            S = cache["S"]  # [B, H, Dh, Dh]
            z = cache["z"]  # [B, H, Dh]
        else:
            S = x.new_zeros((B, H, Dh, Dh))
            z = x.new_zeros((B, H, Dh))

        if T == 1:
            # Fast O(1) single-token recurrent decode step!
            q_t = q[:, 0]              # [B, H, Dh]
            k_t = k[:, 0]              # [B, H, Dh]
            v_t = v[:, 0]              # [B, H, Dh]
            g_t = decay[:, 0].unsqueeze(-1)  # [B, H, 1, 1]
            S = S * g_t + torch.einsum("bhd,bhe->bhde", k_t, v_t)
            z = z * decay[:, 0] + k_t
            num = torch.einsum("bhd,bhde->bhe", q_t, S)
            den = torch.einsum("bhd,bhd->bh", q_t, z).unsqueeze(-1).clamp(min=1e-4)
            out = self.out_norm(num / den).reshape(B, 1, D)
            if cache is not None:
                cache["S"] = S
                cache["z"] = z
                cache["pos"] = cache.get("pos", 0) + 1
            return self.wo(out)

        # Chunked O(N) scan (chunk_size=64) for fast prefill & training
        chunk = 64
        outs = []
        for s0 in range(0, T, chunk):
            s1 = min(T, s0 + chunk)
            for t in range(s0, s1):
                q_t = q[:, t]
                k_t = k[:, t]
                v_t = v[:, t]
                g_t = decay[:, t]
                S = S * g_t.unsqueeze(-1) + torch.einsum("bhd,bhe->bhde", k_t, v_t)
                z = z * g_t + k_t
                num = torch.einsum("bhd,bhde->bhe", q_t, S)
                den = torch.einsum("bhd,bhd->bh", q_t, z).unsqueeze(-1).clamp(min=1e-4)
                outs.append(self.out_norm(num / den))
        out = torch.stack(outs, dim=1).reshape(B, T, D)
        if cache is not None:
            cache["S"] = S
            cache["z"] = z
            cache["pos"] = cache.get("pos", 0) + T
        return self.wo(out)


# =============================================================================
# 2. FFN & DoubleRouter Modules (with Physical Pruning & Fast CPU Decode)
# =============================================================================

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w13 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class CoarseRouter(nn.Module):
    def __init__(self, cfg: FastDRConfig):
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
    def __init__(self, cfg: FastDRConfig, is_double_router: bool):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.fine_top_k
        self.d_model = cfg.d_model
        self.d_ff_expert = cfg.d_ff_expert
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
        N, D = x_flat.shape
        # Fast path for batch=1 single-token CPU/GPU decode (N == 1): zero argsort/bincount overhead!
        if N == 1 and not self.training:
            x0 = x_flat[0]  # [D]
            out0 = torch.zeros_like(x0)
            for k in range(exp_ids_flat.numel()):
                e = int(exp_ids_flat[k].item())
                w = weights_flat[k].to(x0.dtype)
                h = x0 @ self.w13[e]
                gate, up = h.chunk(2, dim=-1)
                ye = (F.silu(gate) * up) @ self.w2[e]
                out0 = out0 + ye * w
            return out0.unsqueeze(0)

        out = torch.zeros_like(x_flat)
        order = torch.argsort(exp_ids_flat, stable=False)
        sorted_exp = exp_ids_flat[order]
        sorted_tok = tok_ids_flat[order]
        sorted_w = weights_flat[order].to(x_flat.dtype)
        sorted_x = x_flat[sorted_tok].contiguous()

        use_grouped = x_flat.is_cuda and torch.is_autocast_enabled("cuda") and hasattr(F, "grouped_mm")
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
            if self.training:
                norm_p = F.softmax(fine_logits_m.float(), dim=-1)
                local_counts = torch.bincount(topk_local.reshape(-1), minlength=M).float()
                load = local_counts / (B * T * K)
                aux_loss = M * (load.detach() * norm_p.mean(dim=(0, 1))).sum()
        else:
            K = self.top_k
            probs = F.softmax(fine_logits.float(), dim=-1)
            sel = probs.detach() + self.expert_bias.view(1, 1, -1)
            chosen_exp = torch.topk(sel, k=K, dim=-1).indices
            raw_w = torch.gather(probs, dim=-1, index=chosen_exp)
            comb_w = (raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)
            if self.training:
                counts = torch.bincount(chosen_exp.reshape(-1), minlength=self.num_experts).float()
                load = counts / (B * T * K)
                aux_loss = self.num_experts * (load.detach() * probs.mean(dim=(0, 1))).sum()
                if update_bias:
                    with torch.no_grad():
                        self.expert_bias.add_(torch.sign(1.0 / self.num_experts - load) * self.bias_update_speed)
                        self.expert_bias.sub_(self.expert_bias.mean())
                        self.expert_bias.clamp_(-0.25, 0.25)

        tok_ids = torch.arange(B * T, device=x.device).unsqueeze(1).expand(B * T, K).reshape(-1)
        routed = self._run_experts(x.reshape(B * T, D), chosen_exp.reshape(-1), comb_w.reshape(-1), tok_ids).view(B, T, D)
        return shared_out + routed, aux_loss, chosen_exp


class FastBlock(nn.Module):
    def __init__(self, cfg: FastDRConfig, layer_idx: int, is_moe: bool, is_double_router: bool):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        if cfg.attn_type == "linear_gla":
            self.attn = GatedLinearAttention(cfg)
        else:
            self.attn = StandardOrGQASWAAttention(cfg, layer_idx=layer_idx)
        self.norm2 = RMSNorm(cfg.d_model)
        self.is_moe = is_moe
        self.ffn = MoELayerFFN(cfg, is_double_router) if is_moe else SwiGLU(cfg.d_model, cfg.d_ff_dense)

    def forward(self, x, cos, sin, coarse_idx=None, coarse_scale=None, update_bias=True, cache=None, timings=None):
        t0 = time.perf_counter() if timings is not None else 0.0
        x = x + self.attn(self.norm1(x), cos, sin, cache=cache)
        if timings is not None:
            t1 = time.perf_counter()
            timings["attn"] += (t1 - t0)
        if self.is_moe:
            ff, aux_l, chosen = self.ffn(self.norm2(x), coarse_idx=coarse_idx, coarse_scale=coarse_scale, update_bias=update_bias)
            x = x + ff
        else:
            x = x + self.ffn(self.norm2(x))
            aux_l = x.new_zeros(())
            chosen = None
        if timings is not None:
            timings["ffn"] += (time.perf_counter() - t1)
        return x, aux_l, chosen


class FastDoubleRouterLM(nn.Module):
    def __init__(self, cfg: FastDRConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([
            FastBlock(
                cfg,
                layer_idx=i,
                is_moe=(cfg.arch != "dense" and i >= cfg.n_dense_layers),
                is_double_router=(cfg.arch == "double_router"),
            )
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
            if m.bias is not None and not hasattr(m, "_keep_bias"):
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        # Re-init GLA forget gate bias to +2.0 after generic init
        if isinstance(m, GatedLinearAttention):
            nn.init.constant_(m.wg.bias, 2.0)

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        if self.cfg.arch == "dense":
            return total, total
        n_moe = self.cfg.n_layers - self.cfg.n_dense_layers
        per_exp = 3 * self.cfg.d_model * self.cfg.d_ff_expert
        inactive = n_moe * (self.cfg.num_experts - self.cfg.fine_top_k) * per_exp
        return total, total - inactive

    def init_kv_cache(self):
        return {
            "layers": [{"pos": 0} for _ in range(self.cfg.n_layers)],
            "coarse_idx": None,
            "coarse_scale": None,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        prefix_lens: Optional[torch.Tensor] = None,
        active_top_m: Optional[int] = None,
        allowed_columns: Optional[torch.Tensor] = None,
        update_bias: bool = True,
        return_routing_info: bool = False,
        kv_cache: Optional[dict] = None,
        timings: Optional[dict] = None,
    ):
        B, T = input_ids.shape
        device = input_ids.device

        t_emb0 = time.perf_counter() if timings is not None else 0.0
        x = self.tok_emb(input_ids)
        if timings is not None:
            timings["embed_lm"] += (time.perf_counter() - t_emb0)

        coarse_idx = coarse_scale = coarse_probs = None
        coarse_aux = x.new_zeros(())
        fine_aux = x.new_zeros(())
        fine_choices = [] if return_routing_info else None

        for i, block in enumerate(self.blocks):
            if self.cfg.arch == "double_router" and i == self.cfg.n_dense_layers:
                if kv_cache is not None and kv_cache["coarse_idx"] is not None:
                    # Locked once during prefill! Zero coarse routing cost during decode!
                    coarse_idx = kv_cache["coarse_idx"]
                    coarse_scale = kv_cache["coarse_scale"]
                else:
                    t_c0 = time.perf_counter() if timings is not None else 0.0
                    if prefix_lens is None:
                        prefix_lens = torch.full((B,), T, device=device, dtype=torch.long)
                    coarse_idx, coarse_scale, coarse_probs, coarse_aux = self.coarse_router(
                        x, prefix_lens=prefix_lens, active_top_m=active_top_m,
                        allowed_mask=allowed_columns, update_bias=update_bias,
                    )
                    if timings is not None:
                        timings["coarse"] += (time.perf_counter() - t_c0)
                    if kv_cache is not None:
                        kv_cache["coarse_idx"] = coarse_idx
                        kv_cache["coarse_scale"] = coarse_scale

            layer_cache = kv_cache["layers"][i] if kv_cache is not None else None
            x, aux_l, chosen = block(
                x, self.rope_cos, self.rope_sin,
                coarse_idx=coarse_idx, coarse_scale=coarse_scale,
                update_bias=update_bias, cache=layer_cache, timings=timings,
            )
            fine_aux = fine_aux + aux_l
            if return_routing_info and chosen is not None:
                fine_choices.append(chosen)

        t_lm0 = time.perf_counter() if timings is not None else 0.0
        logits = self.lm_head(self.final_norm(x))
        if timings is not None:
            timings["embed_lm"] += (time.perf_counter() - t_lm0)

        ce_loss = total_loss = None
        if targets is not None:
            if prefix_lens is not None:
                pos = torch.arange(T, device=device).unsqueeze(0)
                masked_targets = targets.masked_fill(~(pos >= (prefix_lens - 1).unsqueeze(1)), -100)
            else:
                masked_targets = targets
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), masked_targets.reshape(-1), ignore_index=-100)
            total_loss = ce_loss + self.cfg.coarse_aux_weight * coarse_aux + self.cfg.fine_aux_weight * fine_aux

        info = {"coarse_idx": coarse_idx, "coarse_probs": coarse_probs, "fine_choices": fine_choices} if return_routing_info else None
        return logits, ce_loss, total_loss, info

    def export_pruned_model(self, keep_cols: list[int]) -> "FastDoubleRouterLM":
        """
        Physically slice out (E - M) unwanted vertical columns from every MoE layer and routers,
        returning a standalone smaller model with num_experts == len(keep_cols).
        """
        assert self.cfg.arch == "double_router"
        idx = torch.tensor(keep_cols, dtype=torch.long)
        M_new = len(keep_cols)
        new_cfg = replace(self.cfg, num_experts=M_new, coarse_top_m=min(self.cfg.coarse_top_m, M_new))
        pruned = FastDoubleRouterLM(new_cfg)

        with torch.no_grad():
            pruned.tok_emb.weight.copy_(self.tok_emb.weight)
            pruned.final_norm.weight.copy_(self.final_norm.weight)
            # Slice Coarse Router
            pruned.coarse_router.in_norm.weight.copy_(self.coarse_router.in_norm.weight)
            pruned.coarse_router.linear.weight.copy_(self.coarse_router.linear.weight[idx])
            pruned.coarse_router.logit_scale.copy_(self.coarse_router.logit_scale)
            pruned.coarse_router.expert_bias.copy_(self.coarse_router.expert_bias[idx])
            pruned.coarse_router.ema_load.copy_(self.coarse_router.ema_load[idx])

            for dst_b, src_b in zip(pruned.blocks, self.blocks):
                dst_b.norm1.weight.copy_(src_b.norm1.weight)
                dst_b.norm2.weight.copy_(src_b.norm2.weight)
                dst_b.attn.load_state_dict(src_b.attn.state_dict())
                if not src_b.is_moe:
                    dst_b.ffn.load_state_dict(src_b.ffn.state_dict())
                else:
                    dst_b.ffn.shared.load_state_dict(src_b.ffn.shared.state_dict())
                    dst_b.ffn.fine_router.weight.copy_(src_b.ffn.fine_router.weight[idx])
                    dst_b.ffn.w13.copy_(src_b.ffn.w13[idx])
                    dst_b.ffn.w2.copy_(src_b.ffn.w2[idx])
        return pruned


def verify_causality_and_kv_cache():
    """Verify exact numerical equivalence of KV-cache decode vs full forward for all 3 attention backends."""
    torch.manual_seed(0)
    for attn_type in ["mha", "gqa_swa", "linear_gla"]:
        cfg = FastDRConfig(
            arch="double_router", attn_type=attn_type,
            vocab_size=256, max_seq_len=128, d_model=64, n_heads=4, n_kv_heads=2,
            swa_window=12, global_attn_every=2, n_layers=4, n_dense_layers=1,
            d_ff_dense=128, d_ff_shared=32, d_ff_expert=32, num_experts=8, coarse_top_m=4, fine_top_k=2,
        )
        m = FastDoubleRouterLM(cfg).eval()
        x = torch.randint(0, 256, (1, 32))
        P = 16
        # Full forward
        with torch.no_grad():
            full_logits, _, _, _ = m(x, prefix_lens=torch.tensor([P]), update_bias=False)

            # Prefill [0..P-1] then step-by-step decode [P..31]
            cache = m.init_kv_cache()
            l_pre, _, _, _ = m(x[:, :P], prefix_lens=torch.tensor([P]), update_bias=False, kv_cache=cache)
            dec_logits = [l_pre]
            for t in range(P, 32):
                lt, _, _, _ = m(x[:, t : t + 1], update_bias=False, kv_cache=cache)
                dec_logits.append(lt)
            inc_logits = torch.cat(dec_logits, dim=1)

        diff = (full_logits - inc_logits).abs().max().item()
        print(f"[KV-cache verify] attn={attn_type:10s} | max_abs_diff = {diff:.2e}")
        assert diff < 1e-4, f"KV-cache mismatch for {attn_type}: {diff}"

        # Also verify physical pruning equivalence when restricting to the exact M chosen columns!
        with torch.no_grad():
            _, _, _, info = m(x, prefix_lens=torch.tensor([P]), update_bias=False, return_routing_info=True)
            chosen_m = info["coarse_idx"][0].tolist()
            pruned = m.export_pruned_model(chosen_m).eval()
            p_logits, _, _, _ = pruned(x, prefix_lens=torch.tensor([P]), update_bias=False)
        p_diff = (full_logits - p_logits).abs().max().item()
        print(f"[Prune verify   ] attn={attn_type:10s} | max_abs_diff = {p_diff:.2e} | params: {m.count_params()[0]/1e3:.1f}K -> {pruned.count_params()[0]/1e3:.1f}K")
        assert p_diff < 1e-4, f"Pruning mismatch for {attn_type}: {p_diff}"


if __name__ == "__main__":
    verify_causality_and_kv_cache()
    print("ALL KV-CACHE & PHYSICAL PRUNING CHECKS PASSED!")
