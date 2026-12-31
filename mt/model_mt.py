"""
DoubleRouter-MT: Asymmetric Encoder-Decoder (Deep Encoder + Shallow Decoder)
with GQA, RoPE, and Two-Level Vertical-Column MoE for On-Device CPU Translation.

Key Design:
  - Encoder Layers 0..n_dense_enc-1 : Resident Dense SwiGLU + Bidirectional GQA
  - Coarse Column Router (runs ONCE after Enc Layer n_dense_enc-1):
      Reads concat(masked_mean, masked_max, h_src_lang, h_tgt_lang) and selects
      Top-M vertical expert columns out of E for BOTH remaining Encoder layers
      and ALL Decoder layers.
  - Encoder Layers n_dense_enc..n_enc-1 + Decoder Layers 0..n_dec-1:
      DoubleRouter MoE FFN (compact resident Shared Expert + Fine Top-K strictly
      inside the locked M vertical columns).
  - Supports physical column pruning (`export_pruned_columns`) that strips unused
    columns from memory & disk (-75% routed weights) for iPhone/CPU deployment.
  - Also supports `arch="dense"` with identical GQA/RoPE/KV-cache for strict
    iso-FLOP, iso-RAM, and single-pair oracle baselines.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MTConfig:
    arch: str = "double_router"  # "double_router" or "dense"
    vocab_size: int = 32768
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int = 2
    d_model: int = 512
    n_enc_layers: int = 6
    n_dec_layers: int = 3
    n_dense_enc_layers: int = 2
    n_heads: int = 8
    n_kv_heads: int = 2
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    dropout: float = 0.0

    # FFN widths (SwiGLU)
    d_ff_dense_prefix: int = 1536  # Dense Enc layers 0..1
    d_ff_dense_body: int = 1152    # Used when arch == "dense" (iso-FLOP = 3*384; iso-RAM = 1920)
    d_ff_shared: int = 384         # Resident shared expert in DoubleRouter layers
    d_ff_expert: int = 384         # Each vertical routed expert

    # DoubleRouter parameters
    n_experts: int = 16            # E vertical columns
    top_m: int = 4                 # M loaded vertical columns (-75% working set)
    top_k: int = 2                 # K active experts per token inside M
    coarse_bias_lr: float = 0.015
    coarse_div_coef: float = 0.02
    fine_aux_coef: float = 0.01

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "MTConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def get_mt_preset(name: str, vocab_size: int = 32768) -> MTConfig:
    """Standard research presets with exact iso-FLOP and iso-RAM matching."""
    if name == "double_router_100m":
        return MTConfig(
            arch="double_router",
            vocab_size=vocab_size,
            d_model=512,
            n_enc_layers=6,
            n_dec_layers=3,
            n_dense_enc_layers=2,
            n_heads=8,
            n_kv_heads=2,
            d_ff_dense_prefix=1536,
            d_ff_shared=384,
            d_ff_expert=384,
            n_experts=16,
            top_m=4,
            top_k=2,
        )
    if name == "dense_small_42m":
        # Strictly iso-active-FLOP with double_router_100m (shared + K=2 = 3*384 = 1152)
        return MTConfig(
            arch="dense",
            vocab_size=vocab_size,
            d_model=512,
            n_enc_layers=6,
            n_dec_layers=3,
            n_dense_enc_layers=2,
            n_heads=8,
            n_kv_heads=2,
            d_ff_dense_prefix=1536,
            d_ff_dense_body=1152,
        )
    if name in ("dense_isoram_50m", "dense_oracle_50m"):
        # Strictly iso-RAM with physically pruned double_router_100m (shared + M=4 = 5*384 = 1920)
        return MTConfig(
            arch="dense",
            vocab_size=vocab_size,
            d_model=512,
            n_enc_layers=6,
            n_dec_layers=3,
            n_dense_enc_layers=2,
            n_heads=8,
            n_kv_heads=2,
            d_ff_dense_prefix=1536,
            d_ff_dense_body=1920,
        )
    if name == "tiny_smoke":
        return MTConfig(
            arch="double_router",
            vocab_size=vocab_size,
            d_model=128,
            n_enc_layers=4,
            n_dec_layers=2,
            n_dense_enc_layers=1,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=64,
            d_ff_dense_prefix=256,
            d_ff_shared=96,
            d_ff_expert=96,
            n_experts=8,
            top_m=2,
            top_k=1,
        )
    raise ValueError(f"Unknown MT preset: {name}")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 512, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        if offset + seq_len > self.cos_cached.size(0):
            # Dynamically extend cache if needed
            new_len = max(offset + seq_len, self.cos_cached.size(0) * 2)
            head_dim = self.cos_cached.size(-1)
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=self.cos_cached.device).float() / head_dim))
            t = torch.arange(new_len, device=self.cos_cached.device).float()
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            self.cos_cached = emb.cos()
            self.sin_cached = emb.sin()
        return (
            self.cos_cached[offset : offset + seq_len],
            self.sin_cached[offset : offset + seq_len],
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, T, D]; cos, sin: [T, D]
    c = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


class GQAAttention(nn.Module):
    """Grouped-Query Attention supporting bidirectional self, causal self, and cross-attention + KV cache."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, is_cross: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_repeat = n_heads // n_kv_heads
        self.is_cross = is_cross

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.kv_repeat == 1:
            return x
        B, Hkv, T, D = x.shape
        return x.unsqueeze(2).expand(B, Hkv, self.kv_repeat, T, D).reshape(B, self.n_heads, T, D)

    def forward(
        self,
        x: torch.Tensor,
        kv_source: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.is_cross:
            if past_kv is not None:
                k, v = past_kv
            else:
                assert kv_source is not None
                S = kv_source.size(1)
                k = self.k_proj(kv_source).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
                v = self.v_proj(kv_source).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
            new_kv = (k, v) if use_cache else None
        else:
            k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if rope is not None:
                cos, sin = rope
                q, k = apply_rope(q, k, cos, sin)
            if past_kv is not None:
                pk, pv = past_kv
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            new_kv = (k, v) if use_cache else None

        k_exp = self._expand_kv(k)
        v_exp = self._expand_kv(v)

        # PyTorch SDPA requires is_causal=False when explicit attn_mask is provided
        use_causal_flag = is_causal and (attn_mask is None) and (past_kv is None or T > 1)
        out = F.scaled_dot_product_attention(
            q, k_exp, v_exp, attn_mask=attn_mask, is_causal=use_causal_flag
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.o_proj(out), new_kv


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class CoarseDirectionRouter(nn.Module):
    """
    Level-1 Coarse Column Router (v4 recipe):
      - Reads concat(masked_mean(h), masked_max(h), h[:, 0], h[:, 1])
        where pos 0 = <src_lang>, pos 1 = <tgt_lang>.
      - Cosine-Sigmoid scoring + mean-1.0 locked coarse_scale (prevents silencing).
      - EMA bias balancing + gentle batch diversity loss (prevents collapse).
    """

    def __init__(self, cfg: MTConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_m = cfg.top_m
        self.bias_lr = cfg.coarse_bias_lr
        self.div_coef = cfg.coarse_div_coef

        in_dim = cfg.d_model * 4
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model, bias=False),
        )
        self.centroids = nn.Parameter(torch.randn(cfg.n_experts, cfg.d_model) * 0.05)
        self.logit_scale = nn.Parameter(torch.tensor(4.0))
        self.register_buffer("expert_bias", torch.zeros(cfg.n_experts))

    def forward(
        self,
        h_enc: torch.Tensor,
        src_pad_mask: Optional[torch.Tensor] = None,
        top_m_override: Optional[int] = None,
        forced_cols: Optional[torch.Tensor] = None,
        banned_cols: Optional[torch.Tensor] = None,
        update_bias: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            h_enc: [B, S, D] output of Encoder prefix layer.
            src_pad_mask: [B, S] bool, True where token is VALID (non-pad).
            forced_cols: optional [M'] 1D LongTensor locking routing strictly to a subset.
            banned_cols: optional [K'] 1D LongTensor disabling specific columns (anti-pruning).
        Returns:
            col_idx: [B, M] chosen column indices
            col_scale: [B, M] mean-1.0 locked straight-through coarse weights
            div_loss: scalar batch diversity loss
            probs_full: [B, E] sigmoid probabilities (for logging/heatmaps)
        """
        B, S, D = h_enc.shape
        device = h_enc.device
        M = min(top_m_override or self.top_m, self.n_experts)

        # Compute pooled features in FP32 for numerical stability
        with torch.amp.autocast(device_type=device.type, enabled=False):
            hf = h_enc.float()
            if src_pad_mask is not None:
                m_f = src_pad_mask.float().unsqueeze(-1)  # [B, S, 1]
                h_mean = (hf * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
                h_max = hf.masked_fill(~src_pad_mask.unsqueeze(-1), -1e9).max(dim=1).values
            else:
                h_mean = hf.mean(dim=1)
                h_max = hf.max(dim=1).values

            h_src = hf[:, 0, :]
            h_tgt = hf[:, 1, :] if S > 1 else hf[:, 0, :]
            feat = torch.cat([h_mean, h_max, h_src, h_tgt], dim=-1)  # [B, 4D]

            q = F.normalize(self.proj(feat), dim=-1)
            c = F.normalize(self.centroids.float(), dim=-1)
            scale = self.logit_scale.float().clamp(1.0, 12.0)
            logits = scale * (q @ c.T)  # [B, E]
            probs = torch.sigmoid(logits)

            sel_scores = probs + self.expert_bias.float().unsqueeze(0)

            if forced_cols is not None:
                forced_cols = forced_cols.to(device=device, dtype=torch.long)
                M = min(M, forced_cols.numel())
                mask = torch.full_like(sel_scores, -1e9)
                mask[:, forced_cols] = 0.0
                sel_scores = sel_scores + mask
            elif banned_cols is not None:
                banned_cols = banned_cols.to(device=device, dtype=torch.long)
                sel_scores = sel_scores.clone()
                sel_scores[:, banned_cols] = -1e9

            _, col_idx = torch.topk(sel_scores, k=M, dim=-1)  # [B, M]
            chosen_p = probs.gather(-1, col_idx)  # [B, M]

            # Mean-1.0 locked coarse_scale (v4: prevents expert silencing)
            col_scale = chosen_p / chosen_p.mean(dim=-1, keepdim=True).clamp(min=1e-4)

            # Gentle batch diversity loss (encourages all E columns to stay alive across batch)
            if self.training and B > 1 and forced_cols is None:
                mean_p = probs.mean(dim=0)  # [E]
                target_p = float(M) / float(self.n_experts)
                div_loss = self.div_coef * ((mean_p - target_p) ** 2).mean() * self.n_experts
            else:
                div_loss = torch.zeros((), device=device)

            # EMA bias balancing (auxiliary-loss-free load balancing)
            if self.training and update_bias and forced_cols is None and banned_cols is None:
                with torch.no_grad():
                    counts = torch.zeros(self.n_experts, device=device)
                    ones = torch.ones_like(col_idx, dtype=torch.float32)
                    counts.scatter_add_(0, col_idx.reshape(-1), ones.reshape(-1))
                    load = counts / float(B * M)
                    target_load = 1.0 / float(self.n_experts)
                    err = target_load - load
                    self.expert_bias.add_(self.bias_lr * err.sign())
                    self.expert_bias.sub_(self.expert_bias.mean())
                    self.expert_bias.clamp_(-0.35, 0.35)

        return col_idx, col_scale.to(h_enc.dtype), div_loss, probs.detach()


class VerticalColumnMoEFFN(nn.Module):
    """
    Level-2 MoE FFN operating strictly inside the M locked vertical columns:
      y = SharedExpert(x) + sum_{k in TopK(M)} g_k * col_scale_k * Expert_{c_k}(x)
    """

    def __init__(self, d_model: int, d_ff_shared: int, d_ff_expert: int, n_experts: int, top_k: int):
        super().__init__()
        self.d_model = d_model
        self.d_ff_shared = d_ff_shared
        self.d_ff_expert = d_ff_expert
        self.n_experts = n_experts
        self.top_k = top_k

        self.shared = SwiGLU(d_model, d_ff_shared)
        self.fine_router = nn.Linear(d_model, n_experts, bias=False)
        # Store each vertical expert as a native SwiGLU (nn.Linear) module so:
        #   - Zero tensor-copy gather on B=1 CPU decode
        #   - Full PyTorch INT8 dynamic quantization & CoreML/ONNX compatibility
        self.experts = nn.ModuleList([SwiGLU(d_model, d_ff_expert) for _ in range(n_experts)])

    def forward(
        self,
        x: torch.Tensor,
        col_idx: torch.Tensor,
        col_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, T, D]
        col_idx: [B, M]
        col_scale: [B, M]
        """
        B, T, D = x.shape
        M = col_idx.size(1)
        K = min(self.top_k, M)

        shared_out = self.shared(x)

        # Compute fine logits strictly over the M loaded columns
        fine_logits_all = self.fine_router(x)  # [B, T, E]
        col_idx_exp = col_idx.unsqueeze(1).expand(B, T, M)  # [B, T, M]
        fine_logits_m = fine_logits_all.gather(-1, col_idx_exp)  # [B, T, M]

        # Fast path for single-token autoregressive CPU/GPU decode (B=1, T=1): zero weight copy!
        if not self.training and B == 1 and T == 1:
            logits_1 = fine_logits_m[0, 0]  # [M]
            top_v, top_pos = torch.topk(logits_1, k=K, dim=-1)  # [K]
            gates = F.softmax(top_v.float(), dim=-1).to(x.dtype)  # [K]
            scales = col_scale[0].gather(0, top_pos)  # [K]
            eff_w = (gates * scales).tolist()
            e_ids = col_idx[0].gather(0, top_pos).tolist()

            routed = self.experts[e_ids[0]](x) * eff_w[0]
            for k_i in range(1, K):
                routed = routed + self.experts[e_ids[k_i]](x) * eff_w[k_i]
            return shared_out + routed, torch.zeros((), device=x.device)

        # Batched GPU/CPU path
        probs_m = F.softmax(fine_logits_m.float(), dim=-1)  # [B, T, M]
        top_v, top_pos = torch.topk(fine_logits_m, k=K, dim=-1)  # [B, T, K]
        top_g = F.softmax(top_v.float(), dim=-1).to(x.dtype)  # [B, T, K]

        # Multiply fine gate by mean-1.0 coarse_scale (carries gradient to CoarseRouter!)
        col_scale_exp = col_scale.unsqueeze(1).expand(B, T, M)
        chosen_scale = col_scale_exp.gather(-1, top_pos)  # [B, T, K]
        eff_gates = top_g * chosen_scale  # [B, T, K]
        chosen_experts = col_idx_exp.gather(-1, top_pos)  # [B, T, K]

        # Gentle fine load-balance aux loss inside the M loaded columns
        if self.training:
            # Fraction of tokens routed to each local slot 0..M-1
            one_hot = F.one_hot(top_pos, num_classes=M).float().mean(dim=2)  # [B, T, M]
            f_i = one_hot.mean(dim=(0, 1))
            p_i = probs_m.mean(dim=(0, 1))
            aux_loss = float(M) * (f_i * p_i).sum()
        else:
            aux_loss = torch.zeros((), device=x.device)

        # Dispatch tokens to active experts
        x_flat = x.reshape(-1, D)  # [N, D]
        e_flat = chosen_experts.reshape(-1, K)  # [N, K]
        w_flat = eff_gates.reshape(-1, K)  # [N, K]
        routed_flat = torch.zeros_like(x_flat)

        # Only loop over experts actually selected in this batch
        active_experts = torch.unique(e_flat).tolist()
        for e in active_experts:
            tok_idx, k_idx = torch.where(e_flat == e)
            if tok_idx.numel() == 0:
                continue
            y_e = self.experts[int(e)](x_flat[tok_idx])
            w_e = w_flat[tok_idx, k_idx].unsqueeze(-1)
            routed_flat.index_add_(0, tok_idx, (y_e * w_e).to(routed_flat.dtype))

        return shared_out + routed_flat.view(B, T, D), aux_loss

    def slice_columns(self, keep_cols: List[int]) -> "VerticalColumnMoEFFN":
        """Physically slice this MoE layer down to ONLY `keep_cols` (frees RAM & disk)."""
        dev = self.fine_router.weight.device
        dt = self.fine_router.weight.dtype
        idx = torch.tensor(keep_cols, dtype=torch.long, device=dev)
        new_e = len(keep_cols)
        sliced = VerticalColumnMoEFFN(
            self.d_model,
            self.d_ff_shared,
            self.d_ff_expert,
            n_experts=new_e,
            top_k=min(self.top_k, new_e),
        ).to(device=dev, dtype=dt)
        with torch.no_grad():
            sliced.shared.load_state_dict(self.shared.state_dict())
            sliced.fine_router.weight.copy_(self.fine_router.weight[idx])
            for dst_i, src_c in enumerate(keep_cols):
                sliced.experts[dst_i].load_state_dict(self.experts[int(src_c)].state_dict())
        return sliced


class EncoderBlock(nn.Module):
    def __init__(self, cfg: MTConfig, is_moe: bool):
        super().__init__()
        self.is_moe = is_moe
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = GQAAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, is_cross=False)
        self.norm2 = RMSNorm(cfg.d_model)
        if is_moe:
            self.ffn = VerticalColumnMoEFFN(
                cfg.d_model, cfg.d_ff_shared, cfg.d_ff_expert, cfg.n_experts, cfg.top_k
            )
        else:
            d_ff = cfg.d_ff_dense_prefix if cfg.arch == "double_router" else cfg.d_ff_dense_body
            self.ffn = SwiGLU(cfg.d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        rope: Tuple[torch.Tensor, torch.Tensor],
        col_idx: Optional[torch.Tensor] = None,
        col_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.self_attn(self.norm1(x), attn_mask=attn_mask, is_causal=False, rope=rope)
        x = x + h
        if self.is_moe:
            assert col_idx is not None and col_scale is not None
            f_out, aux = self.ffn(self.norm2(x), col_idx, col_scale)
            return x + f_out, aux
        return x + self.ffn(self.norm2(x)), torch.zeros((), device=x.device)


class DecoderBlock(nn.Module):
    def __init__(self, cfg: MTConfig, is_moe: bool):
        super().__init__()
        self.is_moe = is_moe
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = GQAAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, is_cross=False)
        self.norm2 = RMSNorm(cfg.d_model)
        self.cross_attn = GQAAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, is_cross=True)
        self.norm3 = RMSNorm(cfg.d_model)
        if is_moe:
            self.ffn = VerticalColumnMoEFFN(
                cfg.d_model, cfg.d_ff_shared, cfg.d_ff_expert, cfg.n_experts, cfg.top_k
            )
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.d_ff_dense_body)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: Optional[torch.Tensor],
        self_mask: Optional[torch.Tensor],
        cross_mask: Optional[torch.Tensor],
        rope: Tuple[torch.Tensor, torch.Tensor],
        col_idx: Optional[torch.Tensor] = None,
        col_scale: Optional[torch.Tensor] = None,
        past_self_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[Tuple[torch.Tensor, torch.Tensor]],
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        h_self, new_self_kv = self.self_attn(
            self.norm1(x),
            attn_mask=self_mask,
            is_causal=True,
            rope=rope,
            past_kv=past_self_kv,
            use_cache=use_cache,
        )
        x = x + h_self

        h_cross, new_cross_kv = self.cross_attn(
            self.norm2(x),
            kv_source=enc_out,
            attn_mask=cross_mask,
            is_causal=False,
            past_kv=past_cross_kv,
            use_cache=use_cache,
        )
        x = x + h_cross

        if self.is_moe:
            assert col_idx is not None and col_scale is not None
            f_out, aux = self.ffn(self.norm3(x), col_idx, col_scale)
            x = x + f_out
        else:
            x = x + self.ffn(self.norm3(x))
            aux = torch.zeros((), device=x.device)

        return x, aux, new_self_kv, new_cross_kv


class DoubleRouterMT(nn.Module):
    """
    Unified Asymmetric Encoder-Decoder supporting both:
      - `arch="double_router"`: Two-level vertical-column MoE with physical pruning
      - `arch="dense"`: Exact iso-FLOP / iso-RAM / single-pair oracle Dense baseline
    """

    def __init__(self, cfg: MTConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
        self.embed_scale = math.sqrt(cfg.d_model)
        self.rope = RotaryEmbedding(cfg.d_model // cfg.n_heads, max_seq_len=max(512, cfg.max_seq_len * 2), theta=cfg.rope_theta)

        is_dr = cfg.arch == "double_router"
        self.enc_layers = nn.ModuleList(
            [
                EncoderBlock(
                    cfg if (i >= cfg.n_dense_enc_layers or is_dr) else _with_prefix_width(cfg),
                    is_moe=(is_dr and i >= cfg.n_dense_enc_layers),
                )
                for i in range(cfg.n_enc_layers)
            ]
        )
        self.enc_norm = RMSNorm(cfg.d_model)

        self.coarse_router = CoarseDirectionRouter(cfg) if is_dr else None

        self.dec_layers = nn.ModuleList(
            [DecoderBlock(cfg, is_moe=is_dr) for _ in range(cfg.n_dec_layers)]
        )
        self.dec_norm = RMSNorm(cfg.d_model)

        # Tied output projection (no extra parameters)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        self._init_weights()

    def _init_weights(self):
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()

    def _make_enc_mask(self, src_pad_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if src_pad_mask is None:
            return None
        # [B, 1, 1, S] bool mask where True = attend
        return src_pad_mask.unsqueeze(1).unsqueeze(2)

    def encode(
        self,
        src_ids: torch.Tensor,
        src_pad_mask: Optional[torch.Tensor] = None,
        top_m_override: Optional[int] = None,
        forced_cols: Optional[torch.Tensor] = None,
        banned_cols: Optional[torch.Tensor] = None,
        update_bias: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns:
            enc_out: [B, S, D]
            col_idx: [B, M] or None
            col_scale: [B, M] or None
            aux_loss: scalar
            coarse_probs: [B, E] or None
        """
        B, S = src_ids.shape
        x = self.embed_tokens(src_ids) * self.embed_scale
        rope = self.rope(S, offset=0)
        enc_mask = self._make_enc_mask(src_pad_mask)

        col_idx = None
        col_scale = None
        coarse_probs = None
        aux_total = torch.zeros((), device=src_ids.device)
        n_moe = 0

        for i, layer in enumerate(self.enc_layers):
            if self.coarse_router is not None and i == self.cfg.n_dense_enc_layers:
                col_idx, col_scale, div_loss, coarse_probs = self.coarse_router(
                    x,
                    src_pad_mask=src_pad_mask,
                    top_m_override=top_m_override,
                    forced_cols=forced_cols,
                    banned_cols=banned_cols,
                    update_bias=update_bias,
                )
                aux_total = aux_total + div_loss
            x, aux = layer(x, attn_mask=enc_mask, rope=rope, col_idx=col_idx, col_scale=col_scale)
            if layer.is_moe:
                aux_total = aux_total + self.cfg.fine_aux_coef * aux
                n_moe += 1

        return self.enc_norm(x), col_idx, col_scale, aux_total, coarse_probs

    def decode(
        self,
        dec_ids: torch.Tensor,
        enc_out: Optional[torch.Tensor],
        src_pad_mask: Optional[torch.Tensor] = None,
        col_idx: Optional[torch.Tensor] = None,
        col_scale: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = False,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List]]:
        B, T = dec_ids.shape
        x = self.embed_tokens(dec_ids) * self.embed_scale
        rope = self.rope(T, offset=pos_offset)
        cross_mask = self._make_enc_mask(src_pad_mask)

        # Explicit causal mask only when T > 1 and past_kvs is None (SDPA handles it via is_causal=True)
        self_mask = None
        new_kvs = [] if use_cache else None
        aux_total = torch.zeros((), device=dec_ids.device)

        for i, layer in enumerate(self.dec_layers):
            p_self = past_kvs[i][0] if past_kvs is not None else None
            p_cross = past_kvs[i][1] if past_kvs is not None else None
            x, aux, n_self, n_cross = layer(
                x,
                enc_out=enc_out,
                self_mask=self_mask,
                cross_mask=cross_mask,
                rope=rope,
                col_idx=col_idx,
                col_scale=col_scale,
                past_self_kv=p_self,
                past_cross_kv=p_cross,
                use_cache=use_cache,
            )
            if layer.is_moe:
                aux_total = aux_total + self.cfg.fine_aux_coef * aux
            if use_cache:
                new_kvs.append((n_self, n_cross))

        x = self.dec_norm(x)
        logits = self.lm_head(x)
        return logits, aux_total, new_kvs

    def forward(
        self,
        src_ids: torch.Tensor,
        dec_input_ids: torch.Tensor,
        src_pad_mask: Optional[torch.Tensor] = None,
        top_m_override: Optional[int] = None,
        forced_cols: Optional[torch.Tensor] = None,
        banned_cols: Optional[torch.Tensor] = None,
        update_bias: bool = True,
    ) -> Dict[str, Optional[torch.Tensor]]:
        if src_pad_mask is None:
            src_pad_mask = src_ids != self.cfg.pad_token_id
        enc_out, col_idx, col_scale, aux_enc, coarse_probs = self.encode(
            src_ids,
            src_pad_mask=src_pad_mask,
            top_m_override=top_m_override,
            forced_cols=forced_cols,
            banned_cols=banned_cols,
            update_bias=update_bias,
        )
        logits, aux_dec, _ = self.decode(
            dec_input_ids,
            enc_out=enc_out,
            src_pad_mask=src_pad_mask,
            col_idx=col_idx,
            col_scale=col_scale,
            use_cache=False,
        )
        return {
            "logits": logits,
            "aux_loss": aux_enc + aux_dec,
            "col_idx": col_idx,
            "coarse_probs": coarse_probs,
        }

    @torch.no_grad()
    def generate_greedy(
        self,
        src_ids: torch.Tensor,
        tgt_lang_ids: torch.Tensor,
        max_new_tokens: int = 96,
        src_pad_mask: Optional[torch.Tensor] = None,
        forced_cols: Optional[torch.Tensor] = None,
        banned_cols: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Fast KV-cached greedy decoding (batch-capable, zero recomputation of Cross-KV)."""
        self.eval()
        B = src_ids.size(0)
        device = src_ids.device
        if src_pad_mask is None:
            src_pad_mask = src_ids != self.cfg.pad_token_id

        enc_out, col_idx, col_scale, _, _ = self.encode(
            src_ids,
            src_pad_mask=src_pad_mask,
            forced_cols=forced_cols,
            banned_cols=banned_cols,
            update_bias=False,
        )

        # Decoder prefix: [</s>, tgt_lang_id] (matches NLLB decoder convention)
        eos_id = self.cfg.eos_token_id
        dec_prefix = torch.stack(
            [torch.full((B,), eos_id, dtype=torch.long, device=device), tgt_lang_ids.to(device)],
            dim=1,
        )  # [B, 2]

        logits, _, past_kvs = self.decode(
            dec_prefix,
            enc_out=enc_out,
            src_pad_mask=src_pad_mask,
            col_idx=col_idx,
            col_scale=col_scale,
            past_kvs=None,
            use_cache=True,
            pos_offset=0,
        )
        next_tok = logits[:, -1, :].argmax(dim=-1)  # [B]
        generated = [next_tok]
        finished = next_tok == eos_id

        for step in range(max_new_tokens - 1):
            if finished.all():
                break
            cur_in = next_tok.unsqueeze(1)  # [B, 1]
            logits, _, past_kvs = self.decode(
                cur_in,
                enc_out=None,  # Cross-KV already cached!
                src_pad_mask=src_pad_mask,
                col_idx=col_idx,
                col_scale=col_scale,
                past_kvs=past_kvs,
                use_cache=True,
                pos_offset=2 + step,
            )
            next_tok = logits[:, -1, :].argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.cfg.pad_token_id), next_tok)
            generated.append(next_tok)
            finished = finished | (next_tok == eos_id)

        out_ids = torch.stack(generated, dim=1)  # [B, <=max_new_tokens]
        return out_ids, col_idx

    def export_pruned_columns(self, keep_cols: List[int]) -> "DoubleRouterMT":
        """
        Physically prune this DoubleRouterMT down to ONLY `keep_cols` vertical columns.
        Returns a standalone smaller DoubleRouterMT (e.g. 100M -> 50.6M, -75% routed weights)
        that runs with identical math on the kept language pair and half the RAM!
        """
        assert self.cfg.arch == "double_router", "Only DoubleRouterMT supports column pruning"
        keep_cols = [int(c) for c in keep_cols]
        new_cfg = copy.deepcopy(self.cfg)
        new_cfg.n_experts = len(keep_cols)
        new_cfg.top_m = min(self.cfg.top_m, len(keep_cols))
        new_cfg.top_k = min(self.cfg.top_k, len(keep_cols))

        pruned = DoubleRouterMT(new_cfg).to(
            device=self.embed_tokens.weight.device, dtype=self.embed_tokens.weight.dtype
        )
        idx = torch.tensor(keep_cols, dtype=torch.long, device=self.embed_tokens.weight.device)

        with torch.no_grad():
            pruned.embed_tokens.weight.copy_(self.embed_tokens.weight)
            pruned.enc_norm.load_state_dict(self.enc_norm.state_dict())
            pruned.dec_norm.load_state_dict(self.dec_norm.state_dict())

            # Slice CoarseDirectionRouter centroids & bias to keep_cols
            assert pruned.coarse_router is not None and self.coarse_router is not None
            pruned.coarse_router.proj.load_state_dict(self.coarse_router.proj.state_dict())
            pruned.coarse_router.centroids.copy_(self.coarse_router.centroids[idx])
            pruned.coarse_router.logit_scale.copy_(self.coarse_router.logit_scale)
            pruned.coarse_router.expert_bias.copy_(self.coarse_router.expert_bias[idx])

            for src_l, dst_l in zip(self.enc_layers, pruned.enc_layers):
                dst_l.norm1.load_state_dict(src_l.norm1.state_dict())
                dst_l.self_attn.load_state_dict(src_l.self_attn.state_dict())
                dst_l.norm2.load_state_dict(src_l.norm2.state_dict())
                if src_l.is_moe:
                    dst_l.ffn = src_l.ffn.slice_columns(keep_cols)
                else:
                    dst_l.ffn.load_state_dict(src_l.ffn.state_dict())

            for src_l, dst_l in zip(self.dec_layers, pruned.dec_layers):
                dst_l.norm1.load_state_dict(src_l.norm1.state_dict())
                dst_l.self_attn.load_state_dict(src_l.self_attn.state_dict())
                dst_l.norm2.load_state_dict(src_l.norm2.state_dict())
                dst_l.cross_attn.load_state_dict(src_l.cross_attn.state_dict())
                dst_l.norm3.load_state_dict(src_l.norm3.state_dict())
                dst_l.ffn = src_l.ffn.slice_columns(keep_cols)

        return pruned

    def param_summary(self) -> Dict[str, float]:
        """Return exact total, core, working-set (M cols), and active-per-token (K cols) param counts in millions."""
        total = sum(p.numel() for p in self.parameters())
        if self.cfg.arch != "double_router":
            return {
                "total_M": total / 1e6,
                "working_set_M": total / 1e6,
                "active_M": total / 1e6,
                "per_column_M": 0.0,
            }
        # Count routed expert weights across all MoE layers
        routed_params = 0
        for m in self.modules():
            if isinstance(m, VerticalColumnMoEFFN):
                routed_params += sum(p.numel() for p in m.experts.parameters())
        core_params = total - routed_params
        per_col = routed_params / float(self.cfg.n_experts)
        working_set = core_params + per_col * min(self.cfg.top_m, self.cfg.n_experts)
        active = core_params + per_col * min(self.cfg.top_k, self.cfg.n_experts)
        return {
            "total_M": total / 1e6,
            "core_M": core_params / 1e6,
            "per_column_M": per_col / 1e6,
            "working_set_M": working_set / 1e6,
            "active_M": active / 1e6,
        }


def _with_prefix_width(cfg: MTConfig) -> MTConfig:
    c = copy.deepcopy(cfg)
    c.d_ff_dense_body = cfg.d_ff_dense_prefix
    return c
