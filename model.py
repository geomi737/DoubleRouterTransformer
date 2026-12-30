#!/usr/bin/env python3
"""
Iso-FLOP Transformer architectures for comparing:
  1. Dense baseline
  2. Classic Token-level MoE (2 Dense + 6 MoE, per-layer top-K from all E experts + shared)
  3. DoubleRouter MoE (Variant 1: 2 Dense -> single model-wide Coarse Router using
     mean+max+last pooling over prompt -> locks M vertical expert columns -> 6 MoE layers
     with shared + per-layer Fine Router top-K strictly within those M columns).
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    arch: str = "double_router"  # "dense" | "token_moe" | "double_router"
    vocab_size: int = 8192
    max_seq_len: int = 256
    d_model: int = 320
    n_heads: int = 5
    n_layers: int = 8
    n_dense_layers: int = 2  # First N layers are Dense before MoE / Coarse Router
    # FFN dimensions (matched active FLOPs: 896 == 448 shared + 2 * 224 routed)
    d_ff_dense: int = 896
    d_ff_shared: int = 448
    d_ff_expert: int = 224
    # MoE parameters
    num_experts: int = 16       # E total expert columns
    coarse_top_m: int = 4       # M loaded columns per request (DoubleRouter)
    fine_top_k: int = 2         # K active experts per token
    bias_update_speed: float = 0.001  # Gentle Aux-loss-free load balancing gamma (from EMA load)
    z_loss_weight: float = 1e-4
    coarse_aux_weight: float = 0.02   # Gentle batch-level diversity loss preventing collapse without flattening domains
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


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, Dh]
    T = x.size(2)
    c = cos[:T].unsqueeze(0).unsqueeze(0)  # [1, 1, T, Dh/2]
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w13 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class CoarseRouter(nn.Module):
    """
    Model-wide Level-1 Coarse Router (Variant 1).
    Takes mean + max + last over prompt tokens [0..P-1] after the dense prefix layers
    and selects top-M vertical expert columns for the entire request.
    Uses a cosine-normalized Sigmoid router (DeepSeek-V3 style multi-label scoring,
    so M=4 columns can activate together without winner-take-all softmax collapse)
    plus a gentle batch load-balancing loss and Aux-Loss-Free bias.
    """

    def __init__(self, cfg: ModelConfig):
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
        """
        h: [B, T, D]
        prefix_lens: [B] integer prompt lengths (1 <= P <= T)
        allowed_mask: optional [E] bool mask for surgical pruning evaluation (True = kept)
        """
        B, T, D = h.shape
        device = h.device
        pos = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        mask = pos < prefix_lens.unsqueeze(1)  # [B, T]

        # Strictly causal prompt pooling: mean + max + last over [0..P-1]
        mask_f = mask.unsqueeze(-1).to(h.dtype)
        h_mean = (h * mask_f).sum(dim=1) / prefix_lens.unsqueeze(1).to(h.dtype).clamp(min=1.0)
        h_for_max = h.masked_fill(~mask.unsqueeze(-1), -1e4)
        h_max = h_for_max.max(dim=1).values
        last_idx = (prefix_lens - 1).clamp(min=0, max=T - 1)
        h_last = h[torch.arange(B, device=device), last_idx]

        pooled = self.in_norm(torch.cat([h_mean, h_max, h_last], dim=-1))

        # Cosine-similarity router: bounds logits in [-scale, +scale], crisp prompt differentiation
        pooled_n = F.normalize(pooled.float(), dim=-1)
        w_n = F.normalize(self.linear.weight.float(), dim=-1)
        scale = self.logit_scale.float().clamp(2.0, 12.0)
        logits = F.linear(pooled_n, w_n) * scale  # [B, E]

        if allowed_mask is not None:
            logits = logits.masked_fill(~allowed_mask.unsqueeze(0), -1e9)

        # Independent sigmoid probabilities in (0, 1) — multi-label selection of M columns
        probs = torch.sigmoid(logits)

        m = active_top_m if active_top_m is not None else self.top_m
        if allowed_mask is not None:
            m = min(m, int(allowed_mask.sum().item()))

        sel_scores = probs.detach() + self.expert_bias.unsqueeze(0)
        if allowed_mask is not None:
            sel_scores = sel_scores.masked_fill(~allowed_mask.unsqueeze(0), -1e9)

        top_m_idx = torch.topk(sel_scores, k=m, dim=-1).indices  # [B, M]
        coarse_w = torch.gather(probs, dim=-1, index=top_m_idx)  # [B, M]

        # V3 FIX: Normalize coarse_w across the M selected columns so mean is ALWAYS strictly 1.0!
        # Prevents the model from silencing routed columns (sigmoid -> 0) and hiding in shared expert,
        # while preserving clean relative gradients between chosen columns.
        coarse_scale = (coarse_w / coarse_w.mean(dim=-1, keepdim=True).clamp(min=1e-6)).to(h.dtype)

        # Gentle batch diversity loss + smooth EMA-based bias update (never drowns out semantic signal)
        aux_loss = logits.new_zeros(())
        if self.training and allowed_mask is None:
            norm_p = F.softmax(logits, dim=-1)  # [B, E]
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
    """
    Shared SwiGLU expert + E routed SwiGLU experts stored as batched 3D tensors
    for fast execution on RTX 4060.
    Supports both:
      - Classic Token-MoE (coarse_idx=None): top-K from all E experts
      - DoubleRouter MoE (coarse_idx=[B, M], coarse_scale=[B, M]): top-K strictly within M
    """

    def __init__(self, cfg: ModelConfig, is_double_router: bool):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.fine_top_k
        self.d_model = cfg.d_model
        self.d_ff_expert = cfg.d_ff_expert
        self.is_double_router = is_double_router
        self.bias_update_speed = cfg.bias_update_speed

        self.shared = SwiGLU(cfg.d_model, cfg.d_ff_shared)
        self.fine_router = nn.Linear(cfg.d_model, cfg.num_experts, bias=False)

        # Batched expert weights: [E, D, 2*d_ff] and [E, d_ff, D]
        self.w13 = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_model, 2 * cfg.d_ff_expert))
        self.w2 = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_ff_expert, cfg.d_model))
        nn.init.normal_(self.w13, std=0.02)
        nn.init.normal_(self.w2, std=0.02 / (2 * cfg.n_layers) ** 0.5)

        if not is_double_router:
            self.register_buffer("expert_bias", torch.zeros(cfg.num_experts))
        else:
            self.expert_bias = None

    def _run_experts_grouped(
        self,
        x_flat: torch.Tensor,         # [N, D]
        exp_ids_flat: torch.Tensor,   # [N * K]
        weights_flat: torch.Tensor,   # [N * K]
        tok_ids_flat: torch.Tensor,   # [N * K]
    ) -> torch.Tensor:
        """
        Dispatch tokens to their assigned experts cleanly and fast.
        Uses fused F.grouped_mm in BF16/FP16 (zero CPU sync, single kernel!)
        and falls back to exact loop in FP32 (e.g. strict causality tests).
        """
        N, D = x_flat.shape
        out = torch.zeros_like(x_flat)

        order = torch.argsort(exp_ids_flat, stable=False)
        sorted_exp = exp_ids_flat[order]
        sorted_tok = tok_ids_flat[order]
        sorted_w = weights_flat[order].to(x_flat.dtype)
        sorted_x = x_flat[sorted_tok].contiguous()  # [N*K, D]

        use_bf16 = torch.is_autocast_enabled("cuda") and hasattr(F, "grouped_mm")
        if use_bf16:
            dt = torch.get_autocast_dtype("cuda")
            sorted_x_c = sorted_x.to(dt)
            offs = torch.bincount(sorted_exp, minlength=self.num_experts).cumsum(0, dtype=torch.int32)
            h = F.grouped_mm(sorted_x_c, self.w13.to(dt), offs=offs)
            gate, up = h.chunk(2, dim=-1)
            act = (F.silu(gate) * up).contiguous()
            ye = F.grouped_mm(act, self.w2.to(dt), offs=offs)
            sorted_out = (ye * sorted_w.to(dt).unsqueeze(-1)).to(x_flat.dtype)
        else:
            counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()
            sorted_out = torch.empty_like(sorted_x)
            start = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                end = start + cnt
                xe = sorted_x[start:end]
                h = xe @ self.w13[e]
                gate, up = h.chunk(2, dim=-1)
                ye = (F.silu(gate) * up) @ self.w2[e]
                sorted_out[start:end] = ye * sorted_w[start:end].unsqueeze(-1)
                start = end

        out.index_add_(0, sorted_tok, sorted_out)
        return out

    def forward(
        self,
        x: torch.Tensor,
        coarse_idx: Optional[torch.Tensor] = None,    # [B, M]
        coarse_scale: Optional[torch.Tensor] = None,  # [B, M]
        update_bias: bool = True,
    ):
        B, T, D = x.shape
        shared_out = self.shared(x)
        fine_logits = self.fine_router(x)  # [B, T, E]
        aux_loss = x.new_zeros(())

        if self.is_double_router:
            assert coarse_idx is not None and coarse_scale is not None
            M = coarse_idx.size(-1)
            K = min(self.top_k, M)

            # Gather fine logits strictly for the M loaded columns
            idx_exp = coarse_idx.unsqueeze(1).expand(B, T, M)  # [B, T, M]
            fine_logits_m = torch.gather(fine_logits, dim=-1, index=idx_exp)  # [B, T, M]

            topk_vals, topk_local = torch.topk(fine_logits_m, k=K, dim=-1)  # [B, T, K]
            fine_w = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)  # [B, T, K]

            # Map local [0..M-1] indices back to global [0..E-1] expert column IDs
            chosen_exp = torch.gather(idx_exp, dim=-1, index=topk_local)  # [B, T, K]

            # Multiply by coarse_scale so gradients flow from EVERY MoE layer back to CoarseRouter
            scale_exp = coarse_scale.unsqueeze(1).expand(B, T, M)
            chosen_c_scale = torch.gather(scale_exp, dim=-1, index=topk_local)  # [B, T, K]
            comb_w = fine_w * chosen_c_scale

            # Very gentle within-M balance so fine router uses all M loaded columns
            if self.training and M > K:
                fine_probs_m = F.softmax(fine_logits_m.float(), dim=-1)
                mean_p = fine_probs_m.mean(dim=(0, 1))  # [M]
                aux_loss = (mean_p * mean_p).sum() * M
        else:
            K = self.top_k
            fine_probs = F.softmax(fine_logits.float(), dim=-1)
            sel_scores = fine_probs.detach() + self.expert_bias.unsqueeze(0).unsqueeze(0)
            chosen_exp = torch.topk(sel_scores, k=K, dim=-1).indices  # [B, T, K]
            topk_vals = torch.gather(fine_logits, dim=-1, index=chosen_exp)
            comb_w = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)

            if self.training and update_bias:
                with torch.no_grad():
                    counts = torch.bincount(chosen_exp.reshape(-1), minlength=self.num_experts).float()
                    load = counts / (B * T * K)
                    target = 1.0 / self.num_experts
                    self.expert_bias.add_(torch.sign(target - load) * self.bias_update_speed)
                    self.expert_bias.sub_(self.expert_bias.mean())

        N = B * T
        x_flat = x.reshape(N, D)
        exp_ids_flat = chosen_exp.reshape(N * K)
        weights_flat = comb_w.reshape(N * K)
        tok_ids_flat = torch.arange(N, device=x.device).repeat_interleave(K)

        routed_out = self._run_experts_grouped(x_flat, exp_ids_flat, weights_flat, tok_ids_flat)
        return shared_out + routed_out.view(B, T, D), aux_loss, chosen_exp


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, is_moe: bool, is_double_router: bool):
        super().__init__()
        self.is_moe = is_moe
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        if is_moe:
            self.ffn = MoELayerFFN(cfg, is_double_router=is_double_router)
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.d_ff_dense)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        coarse_idx: Optional[torch.Tensor] = None,
        coarse_scale: Optional[torch.Tensor] = None,
        update_bias: bool = True,
    ):
        x = x + self.attn(self.norm1(x), cos, sin)
        if self.is_moe:
            ffn_out, aux_loss, chosen_exp = self.ffn(
                self.norm2(x), coarse_idx=coarse_idx, coarse_scale=coarse_scale, update_bias=update_bias
            )
            return x + ffn_out, aux_loss, chosen_exp
        else:
            return x + self.ffn(self.norm2(x)), x.new_zeros(()), None


class DoubleRouterLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        self.blocks = nn.ModuleList()
        for i in range(cfg.n_layers):
            is_moe = (cfg.arch != "dense") and (i >= cfg.n_dense_layers)
            self.blocks.append(
                TransformerBlock(cfg, is_moe=is_moe, is_double_router=(cfg.arch == "double_router"))
            )

        self.coarse_router = CoarseRouter(cfg) if cfg.arch == "double_router" else None
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Tie weights
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        if self.cfg.arch == "dense":
            active = total
        else:
            n_moe = self.cfg.n_layers - self.cfg.n_dense_layers
            per_exp = 3 * self.cfg.d_model * self.cfg.d_ff_expert
            inactive = n_moe * (self.cfg.num_experts - self.cfg.fine_top_k) * per_exp
            active = total - inactive
        return total, active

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

        coarse_idx = None
        coarse_scale = None
        coarse_probs = None
        coarse_aux = x.new_zeros(())
        fine_aux_total = x.new_zeros(())
        fine_choices = [] if return_routing_info else None

        for i, block in enumerate(self.blocks):
            if self.cfg.arch == "double_router" and i == self.cfg.n_dense_layers:
                if prefix_lens is None:
                    prefix_lens = torch.full((B,), min(64, T), device=device, dtype=torch.long)
                coarse_idx, coarse_scale, coarse_probs, coarse_aux = self.coarse_router(
                    x,
                    prefix_lens=prefix_lens,
                    active_top_m=active_top_m,
                    allowed_mask=allowed_columns,
                    update_bias=update_bias,
                )
            x, aux_l, chosen_e = block(
                x,
                self.rope_cos,
                self.rope_sin,
                coarse_idx=coarse_idx,
                coarse_scale=coarse_scale,
                update_bias=update_bias,
            )
            fine_aux_total = fine_aux_total + aux_l
            if return_routing_info and chosen_e is not None:
                fine_choices.append(chosen_e)

        logits = self.lm_head(self.final_norm(x))

        ce_loss = None
        total_loss = None
        if targets is not None:
            # Compute loss STRICTLY on continuation/answer tokens [P..T-1]
            # for ALL 3 architectures so evaluation is 100% causal & apples-to-apples
            if prefix_lens is not None:
                pos = torch.arange(T, device=device).unsqueeze(0)
                ans_mask = pos >= prefix_lens.unsqueeze(1)  # [B, T]
                masked_targets = targets.masked_fill(~ans_mask, -100)
            else:
                masked_targets = targets

            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), masked_targets.reshape(-1), ignore_index=-100)
            total_loss = ce_loss + self.cfg.coarse_aux_weight * coarse_aux + self.cfg.fine_aux_weight * fine_aux_total

        info = None
        if return_routing_info:
            info = {
                "coarse_idx": coarse_idx,
                "coarse_probs": coarse_probs,
                "fine_choices": fine_choices,
            }
        return logits, ce_loss, total_loss, info
