#!/usr/bin/env python3
"""
DoubleRouterTransformer — Standalone One-File Inference Engine (infer.py).

Zero imports from the training codebase. Loads any DoubleRouterScaleLM checkpoint (.pt),
auto-calibrates the semantic domain label of every vertical expert column in ~0.2s,
runs fast KV-cached Phase-1 (prompt routing) + Phase-2 (locked-column token decode),
and displays the selected vertical experts (e.g. "C07 - MEDICAL") in a live top-right HUD.

Usage:
  python3 infer.py checkpoints/economy_s_double_router_step14500.pt
  python3 infer.py checkpoints/economy_s_double_router_step14500.pt -p "def binary_search(arr, x):"
  python3 infer.py checkpoints/economy_s_double_router_step14500.pt --demo
  python3 infer.py checkpoints/economy_s_double_router_step14500.pt --prune RU --cpu
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Optional
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tokenizers import Tokenizer
except ImportError:
    print("Error: `tokenizers` package is required. Install with: pip install tokenizers", file=sys.stderr)
    sys.exit(1)


# =============================================================================
# 1. Self-Contained Model Architecture (Exact Weight Compatibility + KV-Cache)
# =============================================================================

@dataclass
class ScaleConfig:
    arch: str = "double_router"
    vocab_size: int = 32768
    max_seq_len: int = 1024
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 14
    n_dense_layers: int = 2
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

    @classmethod
    def from_dict(cls, d: dict) -> "ScaleConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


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


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
    T = x.size(2)
    c = cos[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ScaleConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[dict] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin, start_pos=start_pos)
        k = apply_rope(k.transpose(1, 2), cos, sin, start_pos=start_pos)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"] = k
            kv_cache["v"] = v

        is_causal = (T > 1) and (start_pos == 0)
        if T > 1 and start_pos > 0:
            total_k = k.size(2)
            q_pos = torch.arange(start_pos, start_pos + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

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
    """Phase-1 Model-Wide Cosine-Sigmoid Coarse Router (mean+max+last pooling)."""

    def __init__(self, cfg: ScaleConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_m = cfg.coarse_top_m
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
    ):
        B, T, _ = h.shape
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
        return top_m_idx, coarse_scale, probs, coarse_w


class MoELayerFFN(nn.Module):
    def __init__(self, cfg: ScaleConfig, is_double_router: bool):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.fine_top_k
        self.is_double_router = is_double_router
        self.shared = SwiGLU(cfg.d_model, cfg.d_ff_shared)
        self.fine_router = nn.Linear(cfg.d_model, cfg.num_experts, bias=False)
        self.w13 = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_model, 2 * cfg.d_ff_expert))
        self.w2 = nn.Parameter(torch.empty(cfg.num_experts, cfg.d_ff_expert, cfg.d_model))
        if not is_double_router:
            self.register_buffer("expert_bias", torch.zeros(cfg.num_experts))
        else:
            self.expert_bias = None

    def forward(self, x: torch.Tensor, coarse_idx: Optional[torch.Tensor] = None, coarse_scale: Optional[torch.Tensor] = None):
        B, T, D = x.shape
        shared_out = self.shared(x)
        fine_logits = self.fine_router(x)

        if self.is_double_router:
            M = coarse_idx.size(-1)
            K = min(self.top_k, M)
            idx_exp = coarse_idx.unsqueeze(1).expand(B, T, M)
            fine_logits_m = torch.gather(fine_logits, dim=-1, index=idx_exp)
            topk_vals, topk_local = torch.topk(fine_logits_m, k=K, dim=-1)
            fine_w = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)
            chosen_exp = torch.gather(idx_exp, dim=-1, index=topk_local)
            scale_exp = coarse_scale.unsqueeze(1).expand(B, T, M)
            comb_w = fine_w * torch.gather(scale_exp, dim=-1, index=topk_local)
        else:
            K = self.top_k
            fine_probs = F.softmax(fine_logits.float(), dim=-1)
            sel_scores = fine_probs + self.expert_bias.unsqueeze(0).unsqueeze(0)
            chosen_exp = torch.topk(sel_scores, k=K, dim=-1).indices
            topk_vals = torch.gather(fine_logits, dim=-1, index=chosen_exp)
            comb_w = F.softmax(topk_vals.float(), dim=-1).to(x.dtype)

        # Ultra-fast single-token decode path (B=1, T=1): zero sorting / zero bincount overhead!
        if B == 1 and T == 1:
            x1 = x.view(D)
            exp_ids = chosen_exp.view(K)
            w_k = comb_w.view(K)
            w13_k = self.w13.index_select(0, exp_ids).to(x.dtype)  # [K, D, 2*d_ff]
            w2_k = self.w2.index_select(0, exp_ids).to(x.dtype)    # [K, d_ff, D]
            h = torch.einsum("d,kdf->kf", x1, w13_k)
            gate, up = h.chunk(2, dim=-1)
            ye = torch.einsum("kf,kfd->kd", F.silu(gate) * up, w2_k)
            routed_out = (ye * w_k.unsqueeze(-1)).sum(dim=0).view(1, 1, D)
            return shared_out + routed_out

        # Prefill / batched path
        N = B * T
        x_flat = x.reshape(N, D)
        exp_flat = chosen_exp.reshape(N * K)
        w_flat = comb_w.reshape(N * K).to(x.dtype)
        tok_flat = torch.arange(N, device=x.device).repeat_interleave(K)

        out = torch.zeros_like(x_flat)
        order = torch.argsort(exp_flat, stable=False)
        s_exp = exp_flat[order]
        s_tok = tok_flat[order]
        s_w = w_flat[order]
        s_x = x_flat[s_tok]
        counts = torch.bincount(s_exp, minlength=self.num_experts).tolist()
        s_out = torch.empty_like(s_x)
        start = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = start + cnt
            h = s_x[start:end] @ self.w13[e].to(x.dtype)
            gate, up = h.chunk(2, dim=-1)
            ye = (F.silu(gate) * up) @ self.w2[e].to(x.dtype)
            s_out[start:end] = ye * s_w[start:end].unsqueeze(-1)
            start = end
        out.index_add_(0, s_tok, s_out)
        return shared_out + out.view(B, T, D)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ScaleConfig, is_moe: bool, is_double_router: bool):
        super().__init__()
        self.is_moe = is_moe
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = MoELayerFFN(cfg, is_double_router=is_double_router) if is_moe else SwiGLU(cfg.d_model, cfg.d_ff_dense)

    def forward(self, x, cos, sin, kv_cache=None, start_pos=0, coarse_idx=None, coarse_scale=None):
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache, start_pos=start_pos)
        if self.is_moe:
            return x + self.ffn(self.norm2(x), coarse_idx=coarse_idx, coarse_scale=coarse_scale)
        return x + self.ffn(self.norm2(x))


class DoubleRouterInferenceLM(nn.Module):
    def __init__(self, cfg: ScaleConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                cfg,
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

    def param_stats(self, loaded_m: Optional[int] = None) -> tuple[int, int, int]:
        total = sum(p.numel() for p in self.parameters())
        if self.cfg.arch == "dense":
            return total, total, total
        n_moe = self.cfg.n_layers - self.cfg.n_dense_layers
        per_col = n_moe * 3 * self.cfg.d_model * self.cfg.d_ff_expert
        m = loaded_m if loaded_m is not None else self.cfg.coarse_top_m
        resident = total - (self.cfg.num_experts - m) * per_col
        active = total - (self.cfg.num_experts - min(self.cfg.fine_top_k, m)) * per_col
        return total, resident, active

    @torch.no_grad()
    def route_only(self, input_ids: torch.Tensor, prefix_lens: torch.Tensor, allowed_columns: Optional[torch.Tensor] = None):
        """Runs only the Dense prefix layers + CoarseRouter (for ultra-fast domain calibration)."""
        x = self.tok_emb(input_ids)
        for i in range(self.cfg.n_dense_layers):
            x = self.blocks[i](x, self.rope_cos, self.rope_sin, kv_cache=None, start_pos=0)
        return self.coarse_router(x, prefix_lens=prefix_lens, allowed_mask=allowed_columns)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, allowed_columns: Optional[torch.Tensor] = None):
        """Phase 1: Prefill full prompt, lock Top-M vertical columns once, populate KV-cache."""
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        kv_caches = [{} for _ in range(self.cfg.n_layers)]
        coarse_idx = coarse_scale = coarse_probs = coarse_w = None

        for i, block in enumerate(self.blocks):
            if self.cfg.arch == "double_router" and i == self.cfg.n_dense_layers:
                p_lens = torch.full((B,), T, device=input_ids.device, dtype=torch.long)
                coarse_idx, coarse_scale, coarse_probs, coarse_w = self.coarse_router(
                    x, prefix_lens=p_lens, allowed_mask=allowed_columns
                )
            x = block(
                x, self.rope_cos, self.rope_sin,
                kv_cache=kv_caches[i], start_pos=0,
                coarse_idx=coarse_idx, coarse_scale=coarse_scale,
            )

        logits = self.lm_head(self.final_norm(x[:, -1:, :]))[:, 0, :]
        state = {
            "kv_caches": kv_caches,
            "pos": T,
            "coarse_idx": coarse_idx,
            "coarse_scale": coarse_scale,
            "coarse_probs": coarse_probs,
            "coarse_w": coarse_w,
        }
        return logits, state

    @torch.no_grad()
    def decode_step(self, next_token: torch.Tensor, state: dict):
        """Phase 2: O(1)-expert-working-set token decode using locked vertical columns + KV-cache."""
        pos = state["pos"]
        if pos >= self.cfg.max_seq_len:
            return None
        x = self.tok_emb(next_token)
        for i, block in enumerate(self.blocks):
            x = block(
                x, self.rope_cos, self.rope_sin,
                kv_cache=state["kv_caches"][i], start_pos=pos,
                coarse_idx=state["coarse_idx"], coarse_scale=state["coarse_scale"],
            )
        state["pos"] = pos + 1
        return self.lm_head(self.final_norm(x))[:, 0, :]


# =============================================================================
# 2. Automatic Column-to-Domain Calibration (Zero External Files Needed!)
# =============================================================================

CALIBRATION_PROBES: dict[str, list[str]] = {
    "EN_EDU": [
        "In astrophysics, a neutron star is formed when a massive star collapses at the end of its life cycle.",
        "Photosynthesis is the biological process by which green plants convert sunlight, water, and carbon dioxide into glucose.",
        "The Industrial Revolution began in Great Britain during the late eighteenth century and transformed agrarian economies.",
        "In economics, supply and demand describe the relationship between the quantity of a commodity that producers wish to sell.",
        "Tectonic plates move slowly over the Earth's asthenosphere, causing earthquakes, volcanic activity, and mountain building.",
        "Classical music of the Baroque era is characterized by ornate counterpoint, basso continuo, and expressive terraced dynamics.",
    ],
    "RU": [
        "История развития вычислительной техники в двадцатом веке началась с создания первых электронных машин.",
        "Санкт-Петербург был основан царём Петром Первым в мае 1703 года в устье реки Невы на берегу Финского залива.",
        "Русская литература девятнадцатого века подарила миру произведения Пушкина, Лермонтова, Гоголя, Толстого и Достоевского.",
        "Атмосфера Земли состоит преимущественно из азота и кислорода, а также небольшого количества аргона и углекислого газа.",
        "Байкал является самым глубоким озером на планете и крупнейшим природным резервуаром пресной воды на континенте.",
        "В физике закон сохранения энергии утверждает, что полная энергия замкнутой системы остаётся постоянной во времени.",
    ],
    "CODE": [
        "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n",
        "import os\nimport json\nfrom pathlib import Path\n\ndef load_config(path: Path) -> dict:\n    with open(path, 'r') as f:\n        return json.load(f)\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.data = {}\n    def get(self, key: int) -> int:\n",
        "async def fetch_records(session, url: str, timeout: float = 5.0):\n    async with session.get(url, timeout=timeout) as resp:\n        return await resp.json()\n",
        "for i in range(len(matrix)):\n    for j in range(len(matrix[0])):\n        if matrix[i][j] == 0:\n            visited.add((i, j))\n",
        "def quicksort(nums):\n    if len(nums) <= 1:\n        return nums\n    pivot = nums[len(nums) // 2]\n    return quicksort([x for x in nums if x < pivot])\n",
    ],
    "MATH": [
        "Theorem: For any prime number p > 2, prove that p^2 - 1 is divisible by 8. Proof: Since p is odd, write p = 2k + 1.",
        "Let f(x) = x^3 - 3x + 2. Compute the derivative f'(x) = 3x^2 - 3 and find all critical points where f'(x) = 0.",
        "Evaluate the definite integral \\int_0^\\pi \\sin(x) dx = [-\\cos(x)]_0^\\pi = 2 using the Fundamental Theorem of Calculus.",
        "Suppose A is an n x n symmetric real matrix. By the Spectral Theorem, all eigenvalues of A are real and eigenvectors are orthogonal.",
        "Find the number of integer solutions to the equation x + y + z = 12 with x, y, z >= 0 using stars and bars: C(14, 2) = 91.",
        "Consider a geometric series with first term a = 3 and common ratio r = 1/2. The infinite sum converges to S = a / (1 - r) = 6.",
    ],
    "MEDICAL": [
        "Patients presenting with acute myocardial infarction were treated with dual antiplatelet therapy, beta-blockers, and ACE inhibitors.",
        "A randomized double-blind clinical trial evaluated the efficacy and safety of intravenous dexamethasone in hospitalized patients with severe pneumonia.",
        "Histopathological examination of the biopsy specimen revealed infiltrating ductal carcinoma with positive estrogen receptor expression.",
        "Chronic kidney disease is associated with elevated serum creatinine, reduced glomerular filtration rate, anemia, and secondary hyperparathyroidism.",
        "Magnetic resonance imaging of the brain demonstrated an acute ischemic lesion in the left middle cerebral artery territory without hemorrhage.",
        "In this retrospective cohort study of 412 patients undergoing laparoscopic cholecystectomy, postoperative complication rates were significantly lower.",
    ],
    "LEGAL": [
        "The Court held that the appellant's constitutional rights under the Fourteenth Amendment Due Process Clause were violated by the trial court's ruling.",
        "Plaintiff filed a civil action alleging breach of fiduciary duty, tortious interference with contract, and unjust enrichment under state law.",
        "We affirm the judgment of the District Court denying the defendant's motion to suppress evidence obtained pursuant to a valid search warrant.",
        "Under Section 1983, a municipality cannot be held liable solely on the basis of respondeat superior; plaintiffs must establish an official policy.",
        "The Supreme Court granted certiorari to resolve a circuit split regarding statutory interpretation of the arbitration clause in employment contracts.",
        "ORDERED AND ADJUDGED that Defendant's motion for summary judgment is GRANTED and the complaint is DISMISSED with prejudice.",
    ],
}

DOMAIN_ORDER = ["EN_EDU", "RU", "CODE", "MATH", "MEDICAL", "LEGAL"]

DOMAIN_ANSI = {
    "EN_EDU":  "\033[92m",        # Bright Green
    "RU":      "\033[96m",        # Bright Cyan
    "CODE":    "\033[93m",        # Bright Yellow
    "MATH":    "\033[95m",        # Bright Magenta
    "MEDICAL": "\033[91m",        # Bright Red
    "LEGAL":   "\033[38;5;208m",  # Orange
    "MIXED":   "\033[37m",        # Light Gray
}
ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def sanitize_display_text(text: str) -> str:
    """Replaces tabs with 4 spaces and strips control/escape chars so model output can never break the TUI."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    return CTRL_RE.sub("", text)


@dataclass
class ColumnProfile:
    col_id: int
    primary_domain: str
    display_label: str
    confidence: float
    domain_scores: dict[str, float]


@torch.no_grad()
def calibrate_expert_domains(
    model: DoubleRouterInferenceLM,
    tokenizer: Tokenizer,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    chat_format: Optional[dict] = None,
) -> tuple[dict[int, ColumnProfile], dict[str, list[int]]]:
    """
    Runs 36 built-in domain probes through the Dense prefix + CoarseRouter (~0.1-0.2s)
    to label every vertical column with its true learned domain specialization.
    """
    E = model.cfg.num_experts
    if model.coarse_router is None:
        return {}, {}

    dom_freq = {dom: torch.zeros(E, dtype=torch.float32) for dom in DOMAIN_ORDER}
    dom_core = {dom: torch.zeros(E, dtype=torch.float32) for dom in DOMAIN_ORDER}
    dom_prob = {dom: torch.zeros(E, dtype=torch.float32) for dom in DOMAIN_ORDER}
    core_k = min(4, model.cfg.coarse_top_m)

    for dom in DOMAIN_ORDER:
        texts = CALIBRATION_PROBES[dom]
        if chat_format:
            pref = chat_format.get("prefix", "User:\n")
            mid = chat_format.get("mid", "\n\nAssistant:\n")
            texts = [f"{pref}{t}{mid}" for t in texts]
        encoded = [tokenizer.encode(t).ids[: model.cfg.max_seq_len] for t in texts]
        max_len = max(len(ids) for ids in encoded)
        batch = torch.zeros((len(encoded), max_len), dtype=torch.long, device=device)
        lens = torch.tensor([len(ids) for ids in encoded], dtype=torch.long, device=device)
        for idx, ids in enumerate(encoded):
            batch[idx, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        use_amp = (device.type == "cuda" and amp_dtype is not None)
        with torch.amp.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=use_amp):
            top_m_idx, _, probs, _ = model.route_only(batch, lens)

        top_m_cpu = top_m_idx.cpu()
        probs_cpu = probs.float().cpu()
        for row in range(len(encoded)):
            cols_row = top_m_cpu[row].tolist()
            for rank, c in enumerate(cols_row):
                dom_freq[dom][c] += 1.0 / len(encoded)
                # Rank-weighted score emphasizes primary domain columns over fallback fill-ins
                w_rank = 1.0 if rank < core_k else 0.35
                dom_core[dom][c] += w_rank / len(encoded)
        dom_prob[dom] = probs_cpu.mean(dim=0)

    # Combine selection frequency (primary) + mean sigmoid prob (tie-breaker for quieter columns)
    profiles: dict[int, ColumnProfile] = {}
    domain_top_cols: dict[str, list[int]] = {}

    for dom in DOMAIN_ORDER:
        score = dom_freq[dom] + 0.15 * dom_prob[dom]
        order = torch.argsort(score, descending=True).tolist()
        domain_top_cols[dom] = order[: model.cfg.coarse_top_m]

    for c in range(E):
        freqs = {dom: float(dom_freq[dom][c].item()) for dom in DOMAIN_ORDER}
        cores = {dom: float(dom_core[dom][c].item()) for dom in DOMAIN_ORDER}
        probs = {dom: float(dom_prob[dom][c].item()) for dom in DOMAIN_ORDER}
        tot_c = sum(cores.values())
        if tot_c > 0.05:
            ranked = sorted(DOMAIN_ORDER, key=lambda d: (cores[d], freqs[d], probs[d]), reverse=True)
            best_d, second_d = ranked[0], ranked[1]
            conf = cores[best_d] / tot_c
            # Only tag as cross-domain bridge when two domains genuinely share a primary slot
            if conf < 0.45 and freqs[second_d] >= 0.65 and cores[second_d] >= 0.70 * cores[best_d]:
                short = {"EN_EDU": "EN", "RU": "RU", "CODE": "CODE", "MATH": "MATH", "MEDICAL": "MED", "LEGAL": "LEG"}
                label = f"{short[best_d]}+{short[second_d]}"
                prim = best_d
            else:
                label = best_d
                prim = best_d
        else:
            ranked = sorted(DOMAIN_ORDER, key=lambda d: probs[d], reverse=True)
            best_d = ranked[0]
            conf = probs[best_d] / max(sum(probs.values()), 1e-6)
            label = f"{best_d}?"
            prim = best_d
        profiles[c] = ColumnProfile(
            col_id=c,
            primary_domain=prim,
            display_label=label,
            confidence=conf,
            domain_scores=freqs,
        )

    return profiles, domain_top_cols


# =============================================================================
# 3. Sampling Utilities
# =============================================================================

def sample_next_token(
    logits: torch.Tensor,
    generated_ids: list[int],
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
) -> int:
    logits = logits.float().clone()

    if repetition_penalty != 1.0 and generated_ids:
        seen = set(generated_ids[-128:])
        for tid in seen:
            if logits[tid] > 0:
                logits[tid] /= repetition_penalty
            else:
                logits[tid] *= repetition_penalty

    if temperature <= 1e-4 or top_k == 1:
        return int(torch.argmax(logits).item())

    logits = logits / temperature

    if top_k > 0 and top_k < logits.numel():
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = -float("inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[0] = False
        sorted_logits[remove] = -float("inf")
        logits = torch.full_like(logits, -float("inf"))
        logits.scatter_(0, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


# =============================================================================
# 4. Top-Right Expert HUD & Side-by-Side Streaming Renderer
# =============================================================================

def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def char_width(ch: str) -> int:
    if ch == "\n":
        return 0
    cat = unicodedata.category(ch)
    if cat in ("Mn", "Me", "Cf") or unicodedata.combining(ch):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def vis_len(s: str) -> int:
    return sum(char_width(ch) for ch in strip_ansi(s))


def pad_ansi(s: str, width: int) -> str:
    diff = width - vis_len(s)
    return s + (" " * max(0, diff))


def wrap_text_lines(text: str, width: int) -> list[str]:
    """Word-wraps multi-line text by terminal display width (handles CJK wide chars, emoji, combining marks)."""
    if width < 10:
        width = 10
    out: list[str] = []
    raw_lines = sanitize_display_text(text).split("\n")
    for raw in raw_lines:
        if raw == "":
            out.append("")
            continue
        cur_chars: list[str] = []
        cur_w = 0
        last_space_idx = -1
        for ch in raw:
            cw = char_width(ch)
            if cur_w + cw > width and cur_chars:
                if last_space_idx > 0:
                    out.append("".join(cur_chars[:last_space_idx]))
                    rem = cur_chars[last_space_idx + 1 :]
                    cur_chars = rem
                    cur_w = sum(char_width(c) for c in cur_chars)
                    last_space_idx = -1
                    for idx_r, cr in enumerate(cur_chars):
                        if cr == " ":
                            last_space_idx = idx_r
                else:
                    out.append("".join(cur_chars))
                    cur_chars = []
                    cur_w = 0
                    last_space_idx = -1
            if ch == " ":
                last_space_idx = len(cur_chars)
            cur_chars.append(ch)
            cur_w += cw
        out.append("".join(cur_chars))
    return out or [""]


def build_expert_hud(
    chosen_cols: list[int],
    coarse_probs: list[float],
    profiles: dict[int, ColumnProfile],
    total_experts: int,
    use_color: bool = True,
    filter_title: Optional[str] = None,
    switch_status: Optional[str] = None,
) -> tuple[list[str], int]:
    """Builds the top-right box showing selected vertical experts like 'C07 - MEDICAL'."""
    def clr(dom: str, text: str, bold: bool = False) -> str:
        if not use_color:
            return text
        prefix = (ANSI_BOLD if bold else "") + DOMAIN_ANSI.get(dom, "\033[37m")
        return f"{prefix}{text}{ANSI_RESET}"

    def dim(text: str) -> str:
        return f"{ANSI_DIM}{text}{ANSI_RESET}" if use_color else text

    inner_w = 31
    title = f" {filter_title} " if filter_title else f" Experts (Top-{len(chosen_cols)}/{total_experts}) "

    top_bar = f"┌─{title}" + "─" * max(1, inner_w - len(title) + 1) + "┐"
    bot_bar = "└" + "─" * (inner_w + 2) + "┘"
    sep_bar = "├" + "─" * (inner_w + 2) + "┤"

    lines = [top_bar]
    dom_counts: dict[str, int] = {}
    max_p = max(coarse_probs) if coarse_probs else 1.0
    mean_p = (sum(coarse_probs) / len(coarse_probs)) if coarse_probs else 1.0
    max_rows = 16
    for idx_r, (col, prob) in enumerate(zip(chosen_cols, coarse_probs)):
        prof = profiles.get(col)
        dom_key = prof.primary_domain if prof else "MIXED"
        label = prof.display_label if prof else "UNKNOWN"
        dom_counts[dom_key] = dom_counts.get(dom_key, 0) + 1

        if idx_r < max_rows:
            # Relative importance bar among selected Top-M + coarse_scale multiplier
            rel = prob / max(max_p, 1e-6)
            n_bars = max(1, min(5, int(round(rel * 5))))
            bar = "█" * n_bars + "░" * (5 - n_bars)
            scale_val = prob / max(mean_p, 1e-6)
            metric = f"{scale_val:4.2f}x"
            left_part = f"C{col:02d} - {label:<9s}"
            row_vis = f"{clr(dom_key, left_part, bold=True)} {clr(dom_key, bar)} {dim(metric)}"
            lines.append("│ " + pad_ansi(row_vis, inner_w) + " │")
    if len(chosen_cols) > max_rows:
        more_txt = dim(f"... +{len(chosen_cols) - max_rows} more columns")
        lines.append("│ " + pad_ansi(more_txt, inner_w) + " │")

    # Domain vote summary footer inside HUD
    lines.append(sep_bar)
    ranked_votes = sorted(dom_counts.items(), key=lambda kv: -kv[1])
    chips = []
    used = 0
    for dom_k, cnt in ranked_votes:
        short = {"EN_EDU": "EN", "RU": "RU", "CODE": "CODE", "MATH": "MATH", "MEDICAL": "MED", "LEGAL": "LEG"}.get(dom_k, dom_k)
        chip_plain = f"{short}:{cnt}"
        if used + len(chip_plain) + (2 if chips else 0) > inner_w:
            break
        chips.append(clr(dom_k, chip_plain, bold=True))
        used += len(chip_plain) + (2 if len(chips) > 1 else 0)
    summary = "  ".join(chips)
    lines.append("│ " + pad_ansi(summary, inner_w) + " │")
    if switch_status:
        lines.append("│ " + pad_ansi(switch_status, inner_w) + " │")
    lines.append(bot_bar)
    return lines, inner_w + 4


def render_split_frame(
    prompt: str,
    generated: str,
    hud_lines: list[str],
    hud_width: int,
    term_width: int,
    use_color: bool = True,
    cursor_char: str = "",
) -> list[str]:
    """
    Renders a clean two-column layout:
      Left  -> Prompt (dim) + Generated output (bold/normal)
      Right -> Top-right Expert HUD ("C07 - MEDICAL ...") anchored at the very top!
    Falls back gracefully to stacked top-right HUD on narrow terminals (< 84 cols).
    """
    def dim(s: str) -> str:
        return f"{ANSI_DIM}{s}{ANSI_RESET}" if use_color else s

    def accent(s: str) -> str:
        if not use_color:
            return s
        # Highlight inline [FIRED ...] markers in bright yellow while keeping rest bright white
        hl = re.sub(
            r"(\[FIRED[^\]]*\])",
            lambda m: f"{ANSI_RESET}{ANSI_BOLD}\033[93m{m.group(1)}{ANSI_RESET}{ANSI_BOLD}\033[97m",
            s,
        )
        return f"{ANSI_BOLD}\033[97m{hl}{ANSI_RESET}"

    gap = 2
    if term_width < hud_width + 44:
        # Narrow terminal fallback: right-aligned HUD on top, then generation below
        pad_left = " " * max(0, term_width - hud_width)
        frame = [pad_left + ln for ln in hud_lines]
        frame.append(dim("Prompt: ") + prompt)
        frame.append(accent(generated) + cursor_char)
        return frame

    left_box_w = min(term_width - hud_width - gap - 1, 110)
    left_inner_w = left_box_w - 4

    # Build left text lines with prompt dimmed and completion bright
    clean_prompt = sanitize_display_text(prompt)
    clean_gen = sanitize_display_text(generated)
    full_text = clean_prompt + clean_gen + cursor_char
    prompt_len = len(clean_prompt)
    wrapped = wrap_text_lines(full_text, left_inner_w)

    # Colorize prompt prefix vs generated suffix across wrapped lines
    styled_left: list[str] = []
    consumed = 0
    for ln in wrapped:
        # Advance consumed roughly matching characters in full_text
        ln_len = len(ln)
        if consumed + ln_len <= prompt_len:
            styled_left.append(dim(ln))
        elif consumed >= prompt_len:
            styled_left.append(accent(ln) if use_color else ln)
        else:
            cut = prompt_len - consumed
            styled_left.append(dim(ln[:cut]) + (accent(ln[cut:]) if use_color else ln[cut:]))
        consumed += ln_len + 1  # account for space/newline separator

    # Ensure left box is at least as tall as HUD so borders align neatly
    min_inner_rows = max(len(styled_left), len(hud_lines) - 2)
    while len(styled_left) < min_inner_rows:
        styled_left.append("")

    l_title = " Output "
    l_top = f"┌─{l_title}" + "─" * max(1, left_inner_w - len(l_title) + 1) + "┐"
    l_bot = "└" + "─" * (left_inner_w + 2) + "┘"
    left_box = [l_top] + ["│ " + pad_ansi(s, left_inner_w) + " │" for s in styled_left] + [l_bot]

    total_rows = max(len(left_box), len(hud_lines))
    empty_hud = " " * hud_width
    empty_left = " " * left_box_w

    frame: list[str] = []
    for r in range(total_rows):
        l_str = left_box[r] if r < len(left_box) else empty_left
        r_str = hud_lines[r] if r < len(hud_lines) else empty_hud
        frame.append(f"{l_str}{' ' * gap}{r_str}")
    return frame


# =============================================================================
# 5. Checkpoint & Tokenizer Discovery + Interactive Engine
# =============================================================================

def find_tokenizer_path(ckpt_path: Path, explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"Tokenizer not found at: {p}")

    candidates = [
        ckpt_path.parent / "tokenizer_32768.json",
        ckpt_path.parent.parent / "data_colab" / "tokenizer_32768.json",
        Path.cwd() / "data_colab" / "tokenizer_32768.json",
        Path(__file__).resolve().parent / "data_colab" / "tokenizer_32768.json",
        ckpt_path.parent / "tokenizer.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Could not auto-locate `tokenizer_32768.json`. Pass it explicitly with `--tokenizer /path/to/tokenizer_32768.json`."
    )


class _HFTokenizerShim:
    """Thin adapter so HuggingFace AutoTokenizer matches tokenizers.Tokenizer API used in infer.py."""

    def __init__(self, hf_tok):
        self.tok = hf_tok

    def encode(self, text: str):
        class _Enc:
            def __init__(self, ids):
                self.ids = ids
        return _Enc(self.tok.encode(text, add_special_tokens=False))

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def token_to_id(self, tok_str: str) -> Optional[int]:
        if tok_str == "<|endoftext|>" and self.tok.eos_token_id is not None:
            return int(self.tok.eos_token_id)
        tid = self.tok.convert_tokens_to_ids(tok_str)
        return int(tid) if isinstance(tid, int) and tid >= 0 else self.tok.eos_token_id


class _GraniteCoarseRouter(nn.Module):
    """Exact inference copy of CoarseColumnRouter / PinnedCoarseColumnRouter from retrofit_granite_distill/v2."""

    def __init__(self, d_model: int = 1024, num_experts: int = 32, hidden: int = 512, pinned_cols: Optional[list[int]] = None):
        super().__init__()
        self.num_experts = num_experts
        pinned_cols = list(pinned_cols or [])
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
        B, T, _ = h.shape
        pos = torch.arange(T, device=h.device).unsqueeze(0)
        mask = pos < prefix_lens.unsqueeze(1)
        mask_f = mask.unsqueeze(-1).to(h.dtype)
        mean_h = (h * mask_f).sum(dim=1) / prefix_lens.clamp(min=1).unsqueeze(1).to(h.dtype)
        max_h = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        last_idx = (prefix_lens - 1).clamp(min=0, max=T - 1)
        last_h = h[torch.arange(B, device=h.device), last_idx]
        return torch.cat([mean_h, max_h, last_h], dim=-1)

    @torch.no_grad()
    def route(self, h: torch.Tensor, prefix_lens: torch.Tensor, top_m: int, allowed_columns: Optional[torch.Tensor] = None):
        B = h.size(0)
        pooled = self.pool_prefix(h, prefix_lens).float()
        q = F.normalize(self.proj(pooled), dim=-1)
        c = F.normalize(self.centroids.float(), dim=-1)
        scale = self.logit_scale.float().exp().clamp(1.0, 20.0)
        raw_logits = (q @ c.T) * scale
        raw_probs = torch.sigmoid(raw_logits)
        sel_logits = raw_logits + self.expert_bias.float().unsqueeze(0)

        if self.n_pinned > 0 and allowed_columns is None:
            # v2 Pinned Super-Columns mode: keep pinned_idx always at 1.0x, route remaining (top_m - n_pinned)
            k_dyn = max(0, min(top_m - self.n_pinned, self.n_routable))
            sel_r = sel_logits.masked_fill(self.pinned_mask.unsqueeze(0), -1e9)
            pin_exp = self.pinned_idx.unsqueeze(0).expand(B, -1)
            if k_dyn > 0:
                _, dyn_cols = sel_r.topk(k_dyn, dim=-1)
                dyn_p = raw_probs.gather(1, dyn_cols)
                norm_p = dyn_p / dyn_p.mean(dim=-1, keepdim=True).clamp(min=1e-4)
                alpha = self.scale_strength.float().clamp(0.05, 1.0)
                dyn_scales = 1.0 + alpha * (norm_p - 1.0)
                top_cols = torch.cat([pin_exp, dyn_cols], dim=-1)
                coarse_scales = torch.cat([torch.ones_like(pin_exp, dtype=torch.float32), dyn_scales], dim=-1)
            else:
                top_cols = pin_exp[:, :top_m]
                coarse_scales = torch.ones_like(top_cols, dtype=torch.float32)
            return top_cols, coarse_scales, raw_probs, raw_logits

        if allowed_columns is not None:
            sel_logits = sel_logits.masked_fill(~allowed_columns.unsqueeze(0), -1e9)
            eff_m = min(top_m, int(allowed_columns.sum().item()))
        else:
            eff_m = top_m
        _, top_cols = sel_logits.topk(eff_m, dim=-1)
        sel_p = raw_probs.gather(1, top_cols)
        norm_p = sel_p / sel_p.mean(dim=-1, keepdim=True).clamp(min=1e-4)
        alpha = self.scale_strength.float().clamp(0.05, 1.0)
        coarse_scales = 1.0 + alpha * (norm_p - 1.0)
        return top_cols, coarse_scales, raw_probs, raw_logits


class _GraniteSwitchGateHead(nn.Module):
    """Exact inference copy of GraniteSwitchGateHead from retrofit_granite_v2.py."""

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

    @torch.no_grad()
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


class GraniteDoubleRouterInferenceAdapter(nn.Module):
    """Wraps a HuggingFace Granite-3.1-1B-A400M + merged DoubleRouter v1/v2 delta to run inside infer.py."""

    def __init__(self, hf_model, delta_ckpt: dict, device: torch.device, model_dtype: torch.dtype):
        super().__init__()
        self.hf_model = hf_model
        self.device = device
        self.model_dtype = model_dtype
        mc = hf_model.config
        self.top_m = int(delta_ckpt["top_m"])
        self.pinned_cols = list(delta_ckpt.get("pinned_cols", []))
        self.is_v3 = bool(delta_ckpt.get("granite_retrofit_v3", False))
        self.res_start = int(delta_ckpt.get("resident_start", 3 if self.is_v3 else 2))
        self.res_end = int(delta_ckpt.get("resident_end", 23 if self.is_v3 else mc.num_hidden_layers))
        self.n_routed_layers = self.res_end - self.res_start
        self.cfg = ScaleConfig(
            vocab_size=mc.vocab_size,
            max_seq_len=min(getattr(mc, "max_position_embeddings", 4096), 4096),
            d_model=mc.hidden_size,
            n_heads=mc.num_attention_heads,
            n_layers=mc.num_hidden_layers,
            n_dense_layers=self.res_start,
            d_ff_dense=mc.intermediate_size,
            d_ff_shared=0,
            d_ff_expert=mc.intermediate_size,
            num_experts=mc.num_local_experts,
            coarse_top_m=self.top_m,
            fine_top_k=mc.num_experts_per_tok,
        )

        # Apply Hungarian permutations (and LoRA only for v1/v2; v3 experts stay 100% FROZEN!)
        self._v3_router_meta = []
        if self.is_v3:
            with torch.no_grad():
                for i, layer in enumerate(hf_model.model.layers[self.res_start : self.res_end]):
                    p = torch.tensor(delta_ckpt["perms"][i], dtype=torch.long)
                    moe = layer.block_sparse_moe
                    moe.experts.gate_up_proj.data.copy_(moe.experts.gate_up_proj.data[p])
                    moe.experts.down_proj.data.copy_(moe.experts.down_proj.data[p])
                    orig_w = moe.router.weight.data[p].float().clone()
                    ld = delta_ckpt["layers_l3_22"][i]
                    delta_w = orig_w + ld["router_delta"].float()
                    tau = float(torch.exp(ld["log_temp"].float()).clamp(0.5, 2.0).item())
                    gain = float(ld["out_gain"].float().clamp(0.7, 1.4).item())
                    moe.router.weight.data.copy_(orig_w.to(moe.router.weight.dtype))
                    self._v3_router_meta.append((orig_w.to(device), delta_w.to(device), tau, gain))
        else:
            lora_rank = float(delta_ckpt["lora_rank"])
            lora_alpha = float(delta_ckpt.get("lora_alpha", 2.0 * lora_rank))
            lora_scale = lora_alpha / lora_rank
            attn_loras = delta_ckpt.get("attn_o_loras_l2_23") or []
            attn_scale = 2.0  # alpha = 2 * rank in retrofit_granite_v2.py
            with torch.no_grad():
                for i, layer in enumerate(hf_model.model.layers[2:]):
                    p = torch.tensor(delta_ckpt["perms"][i], dtype=torch.long)
                    moe = layer.block_sparse_moe
                    moe.experts.gate_up_proj.data.copy_(moe.experts.gate_up_proj.data[p])
                    moe.experts.down_proj.data.copy_(moe.experts.down_proj.data[p])
                    ld = delta_ckpt["layers_l2_23"][i]
                    moe.router.weight.data.copy_(ld["router_weight"].to(moe.router.weight.dtype))
                    # Merge per-expert LoRA: W += (B @ A) * scale
                    gu_delta = torch.bmm(ld["gu_B"].float(), ld["gu_A"].float()) * lora_scale
                    dn_delta = torch.bmm(ld["dn_B"].float(), ld["dn_A"].float()) * lora_scale
                    moe.experts.gate_up_proj.data.add_(gu_delta.to(moe.experts.gate_up_proj.dtype))
                    moe.experts.down_proj.data.add_(dn_delta.to(moe.experts.down_proj.dtype))
                    if i < len(attn_loras):
                        al = attn_loras[i]
                        o_delta = (al["B"].float() @ al["A"].float()) * attn_scale
                        layer.self_attn.o_proj.weight.data.add_(o_delta.to(layer.self_attn.o_proj.weight.dtype))

        self.hf_model = self.hf_model.to(device=device, dtype=model_dtype)
        self.hf_model.eval()

        self.coarse_router = _GraniteCoarseRouter(
            mc.hidden_size, mc.num_local_experts, hidden=512, pinned_cols=self.pinned_cols
        )
        cr_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in delta_ckpt["coarse_router"].items()}
        self.coarse_router.load_state_dict(cr_sd, strict=False)
        self.coarse_router = self.coarse_router.to(device=device).eval()

        # Optional Loss-Aware SwitchGateHead (present in Granite v2 checkpoints!)
        self.switch_head: Optional[_GraniteSwitchGateHead] = None
        self.switch_enabled = False
        self.switch_threshold = 0.50
        self.switch_window = 16
        self.switch_check_every = 8
        self.switch_cooldown = 16
        if "switch_head" in delta_ckpt and delta_ckpt["switch_head"] is not None:
            sh_sd = delta_ckpt["switch_head"]
            in_dim = int(sh_sd["mlp.0.weight"].shape[1])
            k_dyn = max(1, (in_dim - 38) // 2)
            self.switch_head = _GraniteSwitchGateHead(mc.hidden_size, k_dyn)
            self.switch_head.load_state_dict({k: v.float() for k, v in sh_sd.items()})
            self.switch_head = self.switch_head.to(device=device).eval()
            self.switch_enabled = True

        self._ctx = {
            "mode": "idle", "allowed": None, "col_mask": None, "col_scale": None,
            "coarse_idx": None, "coarse_w": None,
            "l1_ring": [], "gen_step": 0, "last_swap_step": -999,
            "swaps": 0, "last_swap_delta": 0, "last_gate_p": 0.0, "just_swapped": False,
        }
        self._install_hooks()

    def _install_hooks(self):
        # Hook Layer 1 to trigger CoarseRouter during prefill AND live SwitchGate during decode!
        def l1_hook(_mod, _inp, out):
            mode = self._ctx["mode"]
            if mode == "idle":
                return
            h = out[0] if isinstance(out, tuple) else out
            B, T, _ = h.shape
            E = self.cfg.num_experts

            if mode == "prefill":
                lens = torch.full((B,), T, dtype=torch.long, device=h.device)
                top_cols, coarse_scales, _, _ = self.coarse_router.route(
                    h, lens, top_m=self.top_m, allowed_columns=self._ctx["allowed"]
                )
                col_mask = torch.zeros((B, E), dtype=torch.bool, device=h.device).scatter_(1, top_cols, True)
                col_scale = None if self.is_v3 else torch.zeros((B, E), dtype=torch.float32, device=h.device).scatter_(1, top_cols, coarse_scales.float())
                self._ctx["col_mask"] = col_mask
                self._ctx["col_scale"] = col_scale
                self._ctx["coarse_idx"] = top_cols
                self._ctx["coarse_w"] = coarse_scales
                # Seed Layer-1 sliding window ring buffer with last W prompt tokens
                tail = h[0, -self.switch_window :, :].detach()
                self._ctx["l1_ring"] = [tail[i] for i in range(tail.size(0))]
                self._ctx["gen_step"] = 0
                self._ctx["last_swap_step"] = -999
                self._ctx["swaps"] = 0
                self._ctx["last_swap_delta"] = 0
                self._ctx["last_gate_p"] = 0.0
                self._ctx["just_swapped"] = False
            elif mode == "decode" and self.switch_head is not None and self.switch_enabled and self._ctx["allowed"] is None:
                # Append newest Layer-1 hidden vector to ring buffer (zero extra layers!)
                self._ctx["l1_ring"].append(h[0, -1, :].detach())
                if len(self._ctx["l1_ring"]) > self.switch_window:
                    self._ctx["l1_ring"].pop(0)
                self._ctx["gen_step"] += 1
                self._ctx["just_swapped"] = False
                g_step = self._ctx["gen_step"]
                if (g_step % self.switch_check_every == 0) and (len(self._ctx["l1_ring"]) >= 4):
                    h_win = torch.stack(self._ctx["l1_ring"], dim=0).unsqueeze(0)  # [1, W, D]
                    lens_w = torch.tensor([h_win.size(1)], dtype=torch.long, device=h.device)
                    cand_cols, cand_scales, raw_probs, _ = self.coarse_router.route(h_win, lens_w, top_m=self.top_m)
                    pooled = _GraniteCoarseRouter.pool_prefix(h_win, lens_w)
                    g_prob = float(torch.sigmoid(
                        self.switch_head(pooled, raw_probs, self._ctx["col_mask"], self.coarse_router.pinned_mask)
                    ).item())
                    self._ctx["last_gate_p"] = g_prob
                    if g_prob >= self.switch_threshold and (g_step - self._ctx["last_swap_step"] >= self.switch_cooldown):
                        old_set = set(self._ctx["coarse_idx"][0].tolist())
                        new_set = set(cand_cols[0].tolist())
                        n_new = len(new_set - old_set)
                        if n_new > 0:
                            col_mask = torch.zeros((1, E), dtype=torch.bool, device=h.device).scatter_(1, cand_cols, True)
                            col_scale = None if self.is_v3 else torch.zeros((1, E), dtype=torch.float32, device=h.device).scatter_(1, cand_cols, cand_scales.float())
                            self._ctx["col_mask"] = col_mask
                            self._ctx["col_scale"] = col_scale
                            self._ctx["coarse_idx"] = cand_cols
                            self._ctx["coarse_w"] = cand_scales
                            self._ctx["swaps"] += 1
                            self._ctx["last_swap_delta"] = n_new
                            self._ctx["last_swap_step"] = g_step
                            self._ctx["just_swapped"] = True

        self.hf_model.model.layers[self.res_start - 1].register_forward_hook(l1_hook)

        # Wrap routed Fine Routers to restrict & scale inside locked M columns
        for slot, layer in enumerate(self.hf_model.model.layers[self.res_start : self.res_end]):
            r = layer.block_sparse_moe.router
            if self.is_v3:
                orig_w, delta_w, tau, gain = self._v3_router_meta[slot]
                def make_v3_fwd(r_mod, ow, dw, t_val, g_val):
                    def custom_fwd(hidden_states):
                        cm = self._ctx["col_mask"]
                        if cm is None or (self.top_m >= r_mod.num_experts and self._ctx["allowed"] is None):
                            logits = F.linear(hidden_states.float(), ow)
                            top_k_logits, top_k_index = logits.topk(r_mod.top_k, dim=-1)
                            top_k_weights = torch.softmax(top_k_logits, dim=-1)
                            return logits, top_k_weights.type_as(hidden_states), top_k_index
                        logits = F.linear(hidden_states.float(), dw)
                        B = cm.size(0)
                        T = hidden_states.size(0) // B
                        m = cm.unsqueeze(1).expand(B, T, r_mod.num_experts).reshape(B * T, r_mod.num_experts)
                        logits = logits.masked_fill(~m, -1e9)
                        top_k_logits, top_k_index = logits.topk(r_mod.top_k, dim=-1)
                        top_k_weights = torch.softmax(top_k_logits / t_val, dim=-1) * g_val
                        return logits, top_k_weights.type_as(hidden_states), top_k_index
                    return custom_fwd
                r.forward = make_v3_fwd(r, orig_w, delta_w, tau, gain)
            else:
                def make_fwd(r_mod):
                    def custom_fwd(hidden_states):
                        logits = F.linear(hidden_states, r_mod.weight).float()
                        cm = self._ctx["col_mask"]
                        cs = self._ctx["col_scale"]
                        if cm is not None:
                            B = cm.size(0)
                            T = hidden_states.size(0) // B
                            m = cm.unsqueeze(1).expand(B, T, r_mod.num_experts).reshape(B * T, r_mod.num_experts)
                            logits = logits.masked_fill(~m, -1e9)
                        top_k_logits, top_k_index = logits.topk(r_mod.top_k, dim=-1)
                        top_k_weights = torch.softmax(top_k_logits, dim=-1)
                        if cs is not None:
                            B = cs.size(0)
                            T = hidden_states.size(0) // B
                            sc = cs.unsqueeze(1).expand(B, T, r_mod.num_experts).reshape(B * T, r_mod.num_experts)
                            top_k_weights = top_k_weights * sc.gather(1, top_k_index)
                        return logits, top_k_weights.type_as(hidden_states), top_k_index
                    return custom_fwd
                r.forward = make_fwd(r)

    @torch.no_grad()
    def route_only(self, idx: torch.Tensor, prefix_lens: torch.Tensor):
        # Fast prefix pass through Embeddings + resident prefix layers ONLY (~0.2s for all 36 probes!)
        m = self.hf_model.model
        h = m.embed_tokens(idx) * getattr(m, "embedding_multiplier", 1.0)
        pos_ids = torch.arange(idx.size(1), device=idx.device).unsqueeze(0)
        pos_emb = m.rotary_emb(h, pos_ids)
        # Causal mask for prefill
        T = idx.size(1)
        causal = torch.triu(torch.full((T, T), float("-inf"), device=h.device, dtype=h.dtype), diagonal=1).unsqueeze(0).unsqueeze(0)
        self._ctx["mode"] = "idle"
        for l_idx in range(self.res_start):
            out = m.layers[l_idx](h, attention_mask=causal, position_embeddings=pos_emb)
            h = out[0] if isinstance(out, tuple) else out
        return self.coarse_router.route(h, prefix_lens, top_m=self.top_m)

    @torch.no_grad()
    def prefill(self, idx: torch.Tensor, allowed_columns: Optional[torch.Tensor] = None):
        self._ctx["mode"] = "prefill"
        self._ctx["allowed"] = allowed_columns
        out = self.hf_model(input_ids=idx, use_cache=True)
        self._ctx["mode"] = "decode"
        state = {
            "kv": out.past_key_values,
            "pos": idx.size(1),
            "coarse_idx": self._ctx["coarse_idx"],
            "coarse_w": self._ctx["coarse_w"],
        }
        return out.logits[:, -1, :], state

    @torch.no_grad()
    def decode_step(self, next_tok: torch.Tensor, state: dict):
        if state["pos"] >= self.cfg.max_seq_len:
            return None
        self._ctx["mode"] = "decode"
        out = self.hf_model(input_ids=next_tok, past_key_values=state["kv"], use_cache=True)
        state["kv"] = out.past_key_values
        state["pos"] += 1
        state["coarse_idx"] = self._ctx["coarse_idx"]
        state["coarse_w"] = self._ctx["coarse_w"]
        state["swaps"] = self._ctx["swaps"]
        state["last_swap_delta"] = self._ctx["last_swap_delta"]
        state["last_gate_p"] = self._ctx["last_gate_p"]
        state["just_swapped"] = self._ctx["just_swapped"]
        return out.logits[:, -1, :]

    def param_stats(self, loaded_m: Optional[int] = None) -> tuple[int, int, int]:
        total = sum(p.numel() for p in self.hf_model.parameters()) + sum(p.numel() for p in self.coarse_router.parameters())
        m_load = loaded_m if loaded_m is not None else self.top_m
        # Expert params in Layers 2..23 (22 layers * 32 experts * (2*512*1024 + 1024*512))
        per_col = self.n_routed_layers * (2 * self.cfg.d_ff_expert * self.cfg.d_model + self.cfg.d_model * self.cfg.d_ff_expert)
        all_routed_exp = per_col * self.cfg.num_experts
        core = total - all_routed_exp
        working = core + per_col * m_load
        # Active per token: embed/attn + K/E of all 24 MoE layers (~400M)
        all_24_exp = 24 * self.cfg.num_experts * (3 * self.cfg.d_ff_expert * self.cfg.d_model)
        active = (total - all_24_exp) + int(all_24_exp * (self.cfg.fine_top_k / self.cfg.num_experts))
        return total, working, active


class _MoonlightTokenizerShim:
    """Direct tiktoken shim matching DirectMoonlightTokenizer with chat special-token support."""

    PAT_STR = "|".join([
        r"""[\p{Han}]+""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ])

    def __init__(self, snap_dir: Path):
        import json
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        with open(snap_dir / "tokenizer_config.json", "r", encoding="utf-8") as f:
            tcfg = json.load(f)
        added = {int(k): v["content"] for k, v in tcfg["added_tokens_decoder"].items()}
        ranks = load_tiktoken_bpe(str(snap_dir / "tiktoken.model"))
        self.n_base = len(ranks)
        special = {added.get(i, f"<|reserved_token_{i}|>"): i for i in range(self.n_base, self.n_base + 258)}
        self.enc = tiktoken.Encoding(
            name="moonlight",
            pat_str=self.PAT_STR,
            mergeable_ranks=ranks,
            special_tokens=special,
        )
        self.stop_token_ids = {163585, 163586}

    class _Encoded:
        def __init__(self, ids: list[int]):
            self.ids = ids

    def encode(self, text: str):
        return self._Encoded(self.enc.encode(text, allowed_special="all"))

    def decode(self, ids: list[int]) -> str:
        clean = [int(i) for i in ids if 0 <= int(i) < self.n_base]
        return self.enc.decode(clean, errors="replace")

    def token_to_id(self, tok: str) -> Optional[int]:
        if tok in ("<|endoftext|>", "<|im_end|>"):
            return 163586
        if tok == "[EOS]":
            return 163585
        if tok == "[BOS]":
            return 163584
        return None


class _MoonlightCoarseRouter(nn.Module):
    """Exact inference copy of PinnedCoarseRouterMoonlight from retrofit_moonlight_router.py."""

    def __init__(self, d_model: int = 2048, num_experts: int = 64, n_pinned: int = 4, hidden: int = 512):
        super().__init__()
        self.num_experts = num_experts
        self.n_pinned = n_pinned
        pinned_mask = torch.zeros(num_experts, dtype=torch.bool)
        if n_pinned > 0:
            pinned_mask[:n_pinned] = True
        self.register_buffer("pinned_mask", pinned_mask)
        self.register_buffer("pinned_idx", torch.arange(n_pinned, dtype=torch.long))
        self.register_buffer("routable_idx", torch.arange(n_pinned, num_experts, dtype=torch.long))
        self.n_routable = num_experts - n_pinned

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

    @staticmethod
    def pool_prefix(h: torch.Tensor, prefix_lens: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        pos = torch.arange(T, device=h.device).unsqueeze(0)
        mask = pos < prefix_lens.unsqueeze(1)
        mf = mask.unsqueeze(-1).to(h.dtype)
        mean_h = (h * mf).sum(dim=1) / prefix_lens.clamp(min=1).unsqueeze(1).to(h.dtype)
        max_h = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        last_idx = (prefix_lens - 1).clamp(min=0, max=T - 1)
        last_h = h[torch.arange(B, device=h.device), last_idx]
        return torch.cat([mean_h, max_h, last_h], dim=-1)

    @staticmethod
    def pool_window(h_win: torch.Tensor) -> torch.Tensor:
        return torch.cat([h_win.mean(dim=1), h_win.max(dim=1).values, h_win[:, -1, :]], dim=-1)

    @torch.no_grad()
    def forward_from_pooled(self, pooled: torch.Tensor, top_m: int, allowed_columns: Optional[torch.Tensor] = None):
        B = pooled.size(0)
        q = F.normalize(self.proj(pooled.float()), dim=-1)
        c = F.normalize(self.centroids.float(), dim=-1)
        scale = self.logit_scale.float().exp().clamp(1.0, 20.0)
        raw_logits = (q @ c.T) * scale
        raw_probs = torch.sigmoid(raw_logits)

        if allowed_columns is not None:
            am = allowed_columns.to(device=pooled.device, dtype=torch.bool)
            if am.dim() == 1:
                am = am.unsqueeze(0).expand(B, -1)
            k_sel = min(int(am[0].sum().item()), self.num_experts)
            sel = raw_logits.masked_fill(~am, -1e9)
            top_cols = sel.topk(k_sel, dim=-1).indices if k_sel > 0 else torch.empty((B, 0), dtype=torch.long, device=pooled.device)
            col_mask = torch.zeros((B, self.num_experts), dtype=torch.bool, device=pooled.device).scatter_(1, top_cols, True)
            return top_cols, col_mask, raw_logits, raw_probs

        k_dyn = max(0, min(top_m - self.n_pinned, self.n_routable))
        sel_r = raw_logits.masked_fill(self.pinned_mask.unsqueeze(0), -1e9) if self.n_pinned > 0 else raw_logits
        dyn_cols = sel_r.topk(k_dyn, dim=-1).indices if k_dyn > 0 else torch.empty((B, 0), dtype=torch.long, device=pooled.device)
        if self.n_pinned > 0:
            pin_exp = self.pinned_idx.unsqueeze(0).expand(B, -1)
            top_cols = torch.cat([pin_exp, dyn_cols], dim=-1)
        else:
            top_cols = dyn_cols
        col_mask = torch.zeros((B, self.num_experts), dtype=torch.bool, device=pooled.device).scatter_(1, top_cols, True)
        return top_cols, col_mask, raw_logits, raw_probs

    @torch.no_grad()
    def route(self, h_l1: torch.Tensor, prefix_lens: torch.Tensor, top_m: int, allowed_columns: Optional[torch.Tensor] = None):
        pooled = self.pool_prefix(h_l1, prefix_lens)
        top_cols, col_mask, _, raw_probs = self.forward_from_pooled(pooled, top_m=top_m, allowed_columns=allowed_columns)
        top_probs = raw_probs.gather(1, top_cols) if top_cols.size(1) > 0 else raw_probs[:, :0]
        return top_cols, top_probs, col_mask, raw_probs


class _MoonlightSwitchGateHead(nn.Module):
    """Exact inference copy of MoonlightSwitchGateHead from retrofit_moonlight_router.py."""

    def __init__(self, d_model: int = 2048, k_dyn: int = 28):
        super().__init__()
        self.k_dyn = k_dyn
        self.ctx_proj = nn.Linear(3 * d_model, 32)
        in_dim = 32 + 2 * k_dyn + 6
        self.mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    @torch.no_grad()
    def forward(self, pooled: torch.Tensor, cur_probs: torch.Tensor, loaded_mask: torch.Tensor, pinned_mask: torch.Tensor):
        routable = ~pinned_mask.unsqueeze(0)
        in_m = loaded_mask & routable
        out_m = (~loaded_mask) & routable
        K = self.k_dyn
        top_in = torch.topk(cur_probs.masked_fill(~in_m, -1.0), k=min(K, cur_probs.size(-1)), dim=-1).values.clamp(min=0.0)
        top_out = torch.topk(cur_probs.masked_fill(~out_m, -1.0), k=min(K, cur_probs.size(-1)), dim=-1).values.clamp(min=0.0)
        want_top = torch.topk(cur_probs.masked_fill(~routable, -1e9), k=min(K, cur_probs.size(-1)), dim=-1).indices
        oop_frac = 1.0 - torch.gather(loaded_mask.float(), dim=-1, index=want_top).mean(dim=-1, keepdim=True)
        mean_in = top_in.mean(dim=-1, keepdim=True)
        max_in = top_in[:, :1]
        mean_out = top_out.mean(dim=-1, keepdim=True)
        max_out = top_out[:, :1]
        feats = torch.cat([
            F.silu(self.ctx_proj(pooled.float())),
            top_in, top_out, oop_frac, mean_in, max_in, mean_out,
            mean_out - mean_in, max_out - max_in,
        ], dim=-1)
        return self.mlp(feats).squeeze(-1)


# =============================================================================
# 6. Fused Triton W4A16 GEMV Kernels for MLX Group-64 INT4 (Zero Temp VRAM)
# =============================================================================

try:
    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _triton_q4_gemv_kernel(
        X_ptr, W_ptr, S_ptr, B_ptr, Y_ptr,
        N, K_GROUPS,
        stride_wn, stride_sn,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_n64 = offs_n.to(tl.int64)
        offs_j = tl.arange(0, 8)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for g in range(K_GROUPS):
            w_ptrs = W_ptr + offs_n64[:, None] * stride_wn + (g * 8 + offs_j[None, :])
            w_pack = tl.load(w_ptrs, mask=mask_n[:, None], other=0)
            x_base = g * 64 + offs_j * 8
            dot_q = tl.zeros((BLOCK_N, 8), dtype=tl.float32)
            sum_x = tl.zeros((8,), dtype=tl.float32)
            for n in tl.static_range(8):
                x_n = tl.load(X_ptr + x_base + n).to(tl.float32)
                q_n = ((w_pack >> (n * 4)) & 0xF).to(tl.float32)
                dot_q += q_n * x_n[None, :]
                sum_x += x_n
            s_ptr = S_ptr + offs_n64 * stride_sn + g
            b_ptr = B_ptr + offs_n64 * stride_sn + g
            s = tl.load(s_ptr, mask=mask_n, other=0.0).to(tl.float32)
            b = tl.load(b_ptr, mask=mask_n, other=0.0).to(tl.float32)
            acc += s * tl.sum(dot_q, axis=1) + b * tl.sum(sum_x, axis=0)

        tl.store(Y_ptr + offs_n, acc, mask=mask_n)

    @triton.jit
    def _triton_q4_moe_gate_up_silu_kernel(
        X_ptr,
        WG_ptr, SG_ptr, BG_ptr,
        WU_ptr, SU_ptr, BU_ptr,
        SLOT_ptr, OUT_ptr,
        N, K_GROUPS,
        stride_we, stride_wn, stride_se, stride_sn,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_e = tl.program_id(1)
        e_slot = tl.load(SLOT_ptr + pid_e).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_n64 = offs_n.to(tl.int64)
        offs_j = tl.arange(0, 8)
        w_base = e_slot * stride_we + offs_n64[:, None] * stride_wn
        s_base = e_slot * stride_se + offs_n64 * stride_sn

        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for g in range(K_GROUPS):
            col_j = g * 8 + offs_j[None, :]
            wg_pack = tl.load(WG_ptr + w_base + col_j, mask=mask_n[:, None], other=0)
            wu_pack = tl.load(WU_ptr + w_base + col_j, mask=mask_n[:, None], other=0)
            x_base = g * 64 + offs_j * 8
            dot_g = tl.zeros((BLOCK_N, 8), dtype=tl.float32)
            dot_u = tl.zeros((BLOCK_N, 8), dtype=tl.float32)
            sum_x = tl.zeros((8,), dtype=tl.float32)
            for n in tl.static_range(8):
                x_n = tl.load(X_ptr + x_base + n).to(tl.float32)
                qg = ((wg_pack >> (n * 4)) & 0xF).to(tl.float32)
                qu = ((wu_pack >> (n * 4)) & 0xF).to(tl.float32)
                dot_g += qg * x_n[None, :]
                dot_u += qu * x_n[None, :]
                sum_x += x_n
            sx = tl.sum(sum_x, axis=0)
            sg = tl.load(SG_ptr + s_base + g, mask=mask_n, other=0.0).to(tl.float32)
            bg = tl.load(BG_ptr + s_base + g, mask=mask_n, other=0.0).to(tl.float32)
            su = tl.load(SU_ptr + s_base + g, mask=mask_n, other=0.0).to(tl.float32)
            bu = tl.load(BU_ptr + s_base + g, mask=mask_n, other=0.0).to(tl.float32)
            acc_g += sg * tl.sum(dot_g, axis=1) + bg * sx
            acc_u += su * tl.sum(dot_u, axis=1) + bu * sx

        out_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(OUT_ptr + pid_e.to(tl.int64) * N + offs_n, out_val, mask=mask_n)

    @triton.jit
    def _triton_q4_moe_down_kernel(
        X_ptr, W_ptr, S_ptr, B_ptr,
        SLOT_ptr, OUT_ptr,
        N, K_GROUPS,
        stride_xe, stride_we, stride_wn, stride_se, stride_sn,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_e = tl.program_id(1)
        e_slot = tl.load(SLOT_ptr + pid_e).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_n64 = offs_n.to(tl.int64)
        offs_j = tl.arange(0, 8)
        x_row = X_ptr + pid_e.to(tl.int64) * stride_xe
        w_base = e_slot * stride_we + offs_n64[:, None] * stride_wn
        s_base = e_slot * stride_se + offs_n64 * stride_sn

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(K_GROUPS):
            w_pack = tl.load(W_ptr + w_base + (g * 8 + offs_j[None, :]), mask=mask_n[:, None], other=0)
            x_base = g * 64 + offs_j * 8
            dot_q = tl.zeros((BLOCK_N, 8), dtype=tl.float32)
            sum_x = tl.zeros((8,), dtype=tl.float32)
            for n in tl.static_range(8):
                x_n = tl.load(x_row + x_base + n).to(tl.float32)
                q_n = ((w_pack >> (n * 4)) & 0xF).to(tl.float32)
                dot_q += q_n * x_n[None, :]
                sum_x += x_n
            s = tl.load(S_ptr + s_base + g, mask=mask_n, other=0.0).to(tl.float32)
            b = tl.load(B_ptr + s_base + g, mask=mask_n, other=0.0).to(tl.float32)
            acc += s * tl.sum(dot_q, axis=1) + b * tl.sum(sum_x, axis=0)

        tl.store(OUT_ptr + pid_e.to(tl.int64) * N + offs_n, acc, mask=mask_n)


def triton_q4_gemv(x_1d: torch.Tensor, w_i32: torch.Tensor, s_f16: torch.Tensor, b_f16: torch.Tensor, out_dtype=None) -> torch.Tensor:
    N = w_i32.shape[0]
    K_GROUPS = s_f16.shape[1]
    out = torch.empty((N,), dtype=(x_1d.dtype if out_dtype is None else out_dtype), device=x_1d.device)
    BLOCK_N = 32 if N > 4096 else 16
    grid = (triton.cdiv(N, BLOCK_N),)
    _triton_q4_gemv_kernel[grid](
        x_1d.contiguous(), w_i32, s_f16, b_f16, out,
        N, K_GROUPS, w_i32.stride(0), s_f16.stride(0),
        BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out


def triton_q4_moe_gate_up_silu(
    x_1d: torch.Tensor,
    wg_3d: torch.Tensor, sg_3d: torch.Tensor, bg_3d: torch.Tensor,
    wu_3d: torch.Tensor, su_3d: torch.Tensor, bu_3d: torch.Tensor,
    slot_ids_i32: torch.Tensor,
    out_dtype=None,
) -> torch.Tensor:
    K_ACT = slot_ids_i32.shape[0]
    N = wg_3d.shape[1]
    K_GROUPS = sg_3d.shape[2]
    out = torch.empty((K_ACT, N), dtype=(x_1d.dtype if out_dtype is None else out_dtype), device=x_1d.device)
    BLOCK_N = 16
    grid = (triton.cdiv(N, BLOCK_N), K_ACT)
    _triton_q4_moe_gate_up_silu_kernel[grid](
        x_1d.contiguous(),
        wg_3d, sg_3d, bg_3d,
        wu_3d, su_3d, bu_3d,
        slot_ids_i32, out,
        N, K_GROUPS,
        wg_3d.stride(0), wg_3d.stride(1), sg_3d.stride(0), sg_3d.stride(1),
        BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out


def triton_q4_moe_down(
    x_2d: torch.Tensor,
    wd_3d: torch.Tensor, sd_3d: torch.Tensor, bd_3d: torch.Tensor,
    slot_ids_i32: torch.Tensor,
    out_dtype=None,
) -> torch.Tensor:
    K_ACT = slot_ids_i32.shape[0]
    N = wd_3d.shape[1]
    K_GROUPS = sd_3d.shape[2]
    out = torch.empty((K_ACT, N), dtype=(x_2d.dtype if out_dtype is None else out_dtype), device=x_2d.device)
    BLOCK_N = 16
    grid = (triton.cdiv(N, BLOCK_N), K_ACT)
    _triton_q4_moe_down_kernel[grid](
        x_2d.contiguous(), wd_3d, sd_3d, bd_3d,
        slot_ids_i32, out,
        N, K_GROUPS,
        x_2d.stride(0), wd_3d.stride(0), wd_3d.stride(1), sd_3d.stride(0), sd_3d.stride(1),
        BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out


class _OneShotL1PerLayerRouter(nn.Module):
    """Inference copy of OneShotL1PerLayerRouter from retrofit_moonlight_perlayer.py."""

    def __init__(self, d_model: int = 2048, n_layers: int = 24, num_experts: int = 64, hidden: int = 512):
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

    @torch.no_grad()
    def forward(self, pooled_l1: torch.Tensor) -> torch.Tensor:
        return self.net(pooled_l1.float()).view(-1, self.n_layers, self.num_experts)


class _LayerLocalHybridHead(nn.Module):
    """Inference copy of LayerLocalHybridHead from retrofit_moonlight_perlayer.py."""

    def __init__(self, d_model: int = 2048, bottleneck: int = 128, num_experts: int = 64):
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

    @torch.no_grad()
    def forward(self, pooled_hn2: torch.Tensor, pref_hist: torch.Tensor) -> torch.Tensor:
        x = pooled_hn2.float()
        xm, xx, xl = torch.split(x, self.d_model, dim=-1)
        z = torch.cat([self.down(xm), self.down(xx), self.down(xl)], dim=-1)
        p_norm = pref_hist.float()
        p_norm = p_norm / p_norm.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return self.head(z) + self.alpha_log * torch.log(p_norm + 1e-4) + self.beta_lin * p_norm + self.prior_bias


class _PerLayerSwitchGateHead(nn.Module):
    """Inference copy of PerLayerSwitchGateHead from train_moonlight_v3_switchgate.py."""

    def __init__(self, d_model: int = 2048, n_layers: int = 24, k_dyn: int = 28):
        super().__init__()
        self.n_layers = n_layers
        self.k_dyn = k_dyn
        self.ctx_proj = nn.Linear(3 * d_model, 32)
        in_dim = 32 + 2 * n_layers + 6
        self.mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    @torch.no_grad()
    def forward(
        self,
        pooled_l1: torch.Tensor,
        cur_probs_24: torch.Tensor,
        loaded_masks_24: torch.Tensor,
        pinned_mask_24: torch.Tensor,
    ) -> torch.Tensor:
        routable = ~pinned_mask_24.unsqueeze(0)
        in_m = loaded_masks_24 & routable
        out_m = (~loaded_masks_24) & routable
        K = self.k_dyn
        top_in = torch.topk(cur_probs_24.masked_fill(~in_m, -1.0), k=K, dim=-1).values.clamp(min=0.0)
        top_out = torch.topk(cur_probs_24.masked_fill(~out_m, -1.0), k=K, dim=-1).values.clamp(min=0.0)
        want_top = torch.topk(cur_probs_24.masked_fill(~routable, -1e9), k=K, dim=-1).indices
        oop_l = 1.0 - torch.gather(loaded_masks_24.float(), dim=-1, index=want_top).mean(dim=-1)
        gap_l = top_out.mean(dim=-1) - top_in.mean(dim=-1)
        ctx = F.silu(self.ctx_proj(pooled_l1.float()))
        feats = torch.cat([
            ctx, oop_l, gap_l,
            oop_l.mean(dim=-1, keepdim=True),
            oop_l.max(dim=-1, keepdim=True).values,
            top_in.mean(dim=(-2, -1)).unsqueeze(-1),
            top_out.mean(dim=(-2, -1)).unsqueeze(-1),
            gap_l.mean(dim=-1, keepdim=True),
            (top_out[..., 0] - top_in[..., 0]).mean(dim=-1, keepdim=True),
        ], dim=-1)
        return self.mlp(feats).squeeze(-1)


class Moonlight16BDoubleRouterInferenceAdapter(nn.Module):
    """
    Packed MLX-Q4 Moonlight-16B-A3B-Instruct + Pure Router-Only DoubleRouter delta.
    Uses fused Triton W4A16 GEMV kernels (zero temp VRAM) and a fixed contiguous GPU
    column pool with real RAM -> VRAM vertical-column swapping.
    """

    D_MODEL = 2048
    N_HEADS = 16
    KV_LORA_RANK = 512
    QK_NOPE_DIM = 128
    QK_ROPE_DIM = 64
    Q_HEAD_DIM = 192
    V_HEAD_DIM = 128
    N_LAYERS = 27
    E_ROUTED = 64
    K_ACTIVE = 6
    ROUTED_SCALE = 2.446
    RMS_EPS = 1e-5
    ROPE_THETA = 50000.0
    VOCAB_SIZE = 163842

    def __init__(self, delta_ckpt: dict, device: torch.device, model_dtype: torch.dtype):
        super().__init__()
        import gc
        import json
        from safetensors import safe_open

        self.device = device
        self.model_dtype = model_dtype
        self.top_m = int(delta_ckpt.get("top_m", 32))
        self.n_pinned = int(delta_ckpt.get("n_pinned", 4))
        self.pinned_cols = list(range(self.n_pinned))
        self.res_start = int(delta_ckpt.get("resident_start", 2))
        self.res_end = int(delta_ckpt.get("resident_end", 26))
        self.n_routed_layers = self.res_end - self.res_start
        self.is_v3 = True
        self.is_perlayer = bool(delta_ckpt.get("moonlight_perlayer_v2", False) or delta_ckpt.get("moonlight_perlayer_v3", False))
        self.has_shared_lora = bool(delta_ckpt.get("moonlight_perlayer_v3", False) and delta_ckpt.get("shared_lora_l2_25") is not None)
        self.lora_scale_base = float(delta_ckpt.get("lora_alpha", 32.0)) / float(delta_ckpt.get("lora_rank", 16.0)) if self.has_shared_lora else 0.0
        self.winner_router = delta_ckpt.get("winner_router", "global") if self.is_perlayer else "global"
        self.use_triton = bool(_HAS_TRITON and device.type == "cuda")

        self.cfg = ScaleConfig(
            vocab_size=self.VOCAB_SIZE,
            max_seq_len=4096,
            d_model=self.D_MODEL,
            n_heads=self.N_HEADS,
            n_layers=self.N_LAYERS,
            n_dense_layers=self.res_start,
            d_ff_dense=11264,
            d_ff_shared=2816,
            d_ff_expert=1408,
            num_experts=self.E_ROUTED,
            coarse_top_m=self.top_m,
            fine_top_k=self.K_ACTIVE,
        )

        # Locate cached HF snapshot
        base_id = delta_ckpt.get("base_model_id", "mlx-community/Moonlight-16B-A3B-Instruct-4-bit")
        snap_dir = None
        try:
            from huggingface_hub import snapshot_download
            snap_dir = Path(snapshot_download(base_id, local_files_only=True))
        except Exception:
            cand_root = Path.home() / ".cache/huggingface/hub" / f"models--{base_id.replace('/', '--')}" / "snapshots"
            if cand_root.exists():
                snaps = sorted([p for p in cand_root.iterdir() if p.is_dir()])
                if snaps:
                    snap_dir = snaps[-1]
        if snap_dir is None or not snap_dir.exists():
            raise FileNotFoundError(f"Could not locate local snapshot for {base_id}")
        self.snap_dir = snap_dir

        self._shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=device)

        # Precompute DeepSeek-V3 RoPE tables on GPU
        inv_freq = 1.0 / (
            self.ROPE_THETA ** (torch.arange(0, self.QK_ROPE_DIM, 2, dtype=torch.float32, device=device) / self.QK_ROPE_DIM)
        )
        t = torch.arange(self.cfg.max_seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.rope_cos = emb.cos()
        self.rope_sin = emb.sin()

        # Open safetensors shards
        with open(snap_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        handles = {
            fn: safe_open(str(snap_dir / fn), framework="pt", device="cpu")
            for fn in sorted(set(weight_map.values()))
        }

        def get_t(key: str) -> torch.Tensor:
            return handles[weight_map[key]].get_tensor(key)

        def get_q4_gpu(prefix: str):
            return (
                get_t(f"{prefix}.weight").view(torch.int32).to(device).contiguous(),
                get_t(f"{prefix}.scales").to(device).contiguous(),
                get_t(f"{prefix}.biases").to(device).contiguous(),
            )

        # Embeddings stay packed Q4 on CPU (0 MB VRAM)
        self.emb_w = get_t("model.embed_tokens.weight").contiguous()
        self.emb_s = get_t("model.embed_tokens.scales").contiguous()
        self.emb_b = get_t("model.embed_tokens.biases").contiguous()

        # Output norm & LM Head packed Q4 on GPU (~190 MB VRAM)
        self.final_norm = get_t("model.norm.weight").to(device=device, dtype=torch.float32)
        self.lm_head = get_q4_gpu("lm_head")
        self.VOCAB_SIZE = int(self.lm_head[0].shape[0])
        self.cfg.vocab_size = self.VOCAB_SIZE

        # Load layers: Resident core on GPU, L2..L25 expert columns in Host RAM
        perms = delta_ckpt.get("perms")
        layer_deltas = delta_ckpt["layers_l2_25"]
        self.pinned_ids_perlayer: Optional[list[list[int]]] = delta_ckpt.get("pinned_ids") if self.is_perlayer else None
        self.m_alloc_avg32: Optional[list[int]] = delta_ckpt.get("m_alloc_avg32") if self.is_perlayer else None
        self.use_nonuniform_default = bool(delta_ckpt.get("use_nonuniform_default", False)) if self.is_perlayer else False
        self.layers = []
        self.ram_cols: list[list[Optional[tuple]]] = [[None] * self.n_routed_layers for _ in range(self.E_ROUTED)]

        for li in range(self.N_LAYERS):
            p = f"model.layers.{li}"
            ld = {
                "in_ln": get_t(f"{p}.input_layernorm.weight").to(device=device, dtype=torch.float32),
                "post_ln": get_t(f"{p}.post_attention_layernorm.weight").to(device=device, dtype=torch.float32),
                "kv_a_ln": get_t(f"{p}.self_attn.kv_a_layernorm.weight").to(device=device, dtype=torch.float32),
                "q_proj": get_q4_gpu(f"{p}.self_attn.q_proj"),
                "kv_a_proj": get_q4_gpu(f"{p}.self_attn.kv_a_proj_with_mqa"),
                "kv_b_proj": get_q4_gpu(f"{p}.self_attn.kv_b_proj"),
                "o_proj": get_q4_gpu(f"{p}.self_attn.o_proj"),
            }
            if li == 0:
                ld["mlp_gate"] = get_q4_gpu(f"{p}.mlp.gate_proj")
                ld["mlp_up"] = get_q4_gpu(f"{p}.mlp.up_proj")
                ld["mlp_down"] = get_q4_gpu(f"{p}.mlp.down_proj")
            else:
                gw_f = get_t(f"{p}.mlp.gate.weight").to(dtype=torch.float32)
                gb_f = get_t(f"{p}.mlp.gate.e_score_correction_bias").to(dtype=torch.float32)
                ld["sh_gate"] = get_q4_gpu(f"{p}.mlp.shared_experts.gate_proj")
                ld["sh_up"] = get_q4_gpu(f"{p}.mlp.shared_experts.up_proj")
                ld["sh_down"] = get_q4_gpu(f"{p}.mlp.shared_experts.down_proj")

                if self.res_start <= li < self.res_end:
                    slot = li - self.res_start
                    if perms is not None:
                        perm = torch.tensor(perms[slot], dtype=torch.long)
                        orig_gw = gw_f[perm]
                        gb_p = gb_f[perm]
                    else:
                        perm = None
                        orig_gw = gw_f
                        gb_p = gb_f
                    dl = layer_deltas[slot]
                    trained_gw = orig_gw + dl["router_delta"].float()
                    ld["orig_gate_w"] = orig_gw.to(device)
                    ld["gate_w"] = trained_gw.to(device)
                    ld["gate_bias"] = gb_p.to(device)
                    ld["tau"] = float(math.exp(float(dl["log_temp"])))
                    ld["gain"] = float(dl["out_gain"])
                    ld["slot"] = slot

                    # Store all 64 packed Q4 experts in Host RAM (column-major, int32 view for Triton)
                    def _load_sw(key_suffix: str, as_i32: bool):
                        t = get_t(f"{p}.mlp.switch_mlp.{key_suffix}")
                        if perm is not None:
                            t = t[perm]
                        if as_i32:
                            t = t.view(torch.int32)
                        return t.contiguous()

                    eg_w = _load_sw("gate_proj.weight", True)
                    eg_s = _load_sw("gate_proj.scales", False)
                    eg_b = _load_sw("gate_proj.biases", False)
                    eu_w = _load_sw("up_proj.weight", True)
                    eu_s = _load_sw("up_proj.scales", False)
                    eu_b = _load_sw("up_proj.biases", False)
                    ed_w = _load_sw("down_proj.weight", True)
                    ed_s = _load_sw("down_proj.scales", False)
                    ed_b = _load_sw("down_proj.biases", False)
                    for c in range(self.E_ROUTED):
                        self.ram_cols[c][slot] = (
                            eg_w[c].clone(), eg_s[c].clone(), eg_b[c].clone(),
                            eu_w[c].clone(), eu_s[c].clone(), eu_b[c].clone(),
                            ed_w[c].clone(), ed_s[c].clone(), ed_b[c].clone(),
                        )
                    del eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, ed_w, ed_s, ed_b
                else:
                    # Resident full-64 MoE layers (L1 and L26) kept packed Q4 on GPU
                    ld["gate_w"] = gw_f.to(device)
                    ld["gate_bias"] = gb_f.to(device)
                    ld["tau"] = 1.0
                    ld["gain"] = 1.0
                    ld["slot"] = None
                    ld["eg"] = get_q4_gpu(f"{p}.mlp.switch_mlp.gate_proj")
                    ld["eu"] = get_q4_gpu(f"{p}.mlp.switch_mlp.up_proj")
                    ld["ed"] = get_q4_gpu(f"{p}.mlp.switch_mlp.down_proj")
            self.layers.append(ld)

        handles.clear()
        del handles
        gc.collect()

        # CoarseRouter & SwitchGateHead on GPU
        self.oneshot_router: Optional[_OneShotL1PerLayerRouter] = None
        self.hybrid_routers: Optional[list[_LayerLocalHybridHead]] = None
        self.coarse_router = None
        self.switch_head: Optional[_MoonlightSwitchGateHead] = None
        self.switch_enabled = False
        self.switch_threshold = 0.50

        self.shared_lora: list[Optional[dict[str, torch.Tensor]]] = [None] * self.n_routed_layers
        if self.has_shared_lora:
            for s_idx, lp_sd in enumerate(delta_ckpt["shared_lora_l2_25"]):
                if lp_sd is not None:
                    self.shared_lora[s_idx] = {k: v.to(device=device, dtype=model_dtype).contiguous() for k, v in lp_sd.items()}

        if self.is_perlayer:
            self.oneshot_router = _OneShotL1PerLayerRouter(self.D_MODEL, self.n_routed_layers, self.E_ROUTED, hidden=512).to(device)
            self.oneshot_router.load_state_dict(
                {k: (v.float() if v.is_floating_point() else v) for k, v in delta_ckpt["oneshot_router"].items()},
                strict=True,
            )
            self.oneshot_router.eval()
            if self.winner_router == "hybrid" and delta_ckpt.get("hybrid_routers") is not None:
                self.hybrid_routers = []
                for sd in delta_ckpt["hybrid_routers"]:
                    hr = _LayerLocalHybridHead(self.D_MODEL, bottleneck=128, num_experts=self.E_ROUTED).to(device)
                    hr.load_state_dict(
                        {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()},
                        strict=True,
                    )
                    hr.eval()
                    self.hybrid_routers.append(hr)
            self.coarse_router = self.oneshot_router
            self.pinned_mask_24: Optional[torch.Tensor] = None
            if delta_ckpt.get("switch_head_type") == "perlayer_v3" and delta_ckpt.get("switch_head") is not None:
                self.switch_head = _PerLayerSwitchGateHead(self.D_MODEL, self.n_routed_layers, k_dyn=32 - self.n_pinned).to(device)
                self.switch_head.load_state_dict(delta_ckpt["switch_head"], strict=True)
                self.switch_head.eval()
                self.switch_enabled = True
                pm24 = torch.zeros((self.n_routed_layers, self.E_ROUTED), dtype=torch.bool, device=device)
                if self.pinned_ids_perlayer:
                    for s_i, pins in enumerate(self.pinned_ids_perlayer):
                        pm24[s_i, pins] = True
                self.pinned_mask_24 = pm24
        else:
            self.coarse_router = _MoonlightCoarseRouter(self.D_MODEL, self.E_ROUTED, n_pinned=self.n_pinned).to(device)
            self.coarse_router.load_state_dict(
                {k: (v.float() if v.is_floating_point() else v) for k, v in delta_ckpt["coarse_router"].items()},
                strict=True,
            )
            self.coarse_router.eval()
            if "switch_head" in delta_ckpt and delta_ckpt["switch_head"] is not None:
                k_dyn = 32 - self.n_pinned
                self.switch_head = _MoonlightSwitchGateHead(self.D_MODEL, k_dyn=k_dyn).to(device)
                self.switch_head.load_state_dict(delta_ckpt["switch_head"], strict=True)
                self.switch_head.eval()
                self.switch_enabled = True

        # Fixed Contiguous GPU Column Pool (zero fragmentation, zero torch.stack on decode!)
        if device.type == "cuda":
            total_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            self.max_vram_cols = 36 if total_vram_gb <= 10.5 else 64
        else:
            self.max_vram_cols = 64

        ref_t = self.ram_cols[0][0]
        self.gpu_pool: list[tuple[torch.Tensor, ...]] = []
        for _ in range(self.n_routed_layers):
            self.gpu_pool.append(tuple(
                torch.empty((self.max_vram_cols, *t.shape), dtype=t.dtype, device=device)
                for t in ref_t
            ))
        # Reusable 6-expert scratch buffer for overflow (/m 48, /m 64 on 8 GB GPU)
        self._scratch_6 = tuple(
            torch.empty((self.K_ACTIVE, *t.shape), dtype=t.dtype, device=device)
            for t in ref_t
        )
        self._arange_6 = torch.arange(self.K_ACTIVE, dtype=torch.int32, device=device)

        self.col_to_slot: dict[int, int] = {}
        self.slot_to_col: list[Optional[int]] = [None] * self.max_vram_cols
        self.col_to_slot_gpu = torch.full((self.E_ROUTED,), -1, dtype=torch.int32, device=device)

        # Per-layer pool slot maps for moonlight_perlayer_v2
        self.layer_e_to_slot: list[dict[int, int]] = [{} for _ in range(self.n_routed_layers)]
        self.layer_slot_to_e: list[list[Optional[int]]] = [[None] * self.max_vram_cols for _ in range(self.n_routed_layers)]
        self.layer_e_to_slot_gpu = torch.full((self.n_routed_layers, self.E_ROUTED), -1, dtype=torch.int32, device=device)
        self._last_swap_ms = 0.0
        # Pre-warm pinned columns/experts onto GPU pool
        if self.is_perlayer and self.pinned_ids_perlayer:
            for l_slot in range(self.n_routed_layers):
                self._ensure_layer_experts_on_gpu(l_slot, self.pinned_ids_perlayer[l_slot])
        elif self.pinned_cols:
            self._ensure_cols_on_gpu(self.pinned_cols)

    def _ensure_layer_experts_on_gpu(self, l_slot: int, e_ids: list[int]) -> float:
        want = [int(e) for e in e_ids]
        want_set = set(want)
        m_map = self.layer_e_to_slot[l_slot]
        s_list = self.layer_slot_to_e[l_slot]
        pins = set(self.pinned_ids_perlayer[l_slot]) if self.pinned_ids_perlayer else set()
        to_load = [e for e in want if e not in m_map]
        if not to_load:
            return 0.0
        free_slots = [s for s, e in enumerate(s_list) if e is None]
        if len(free_slots) < len(to_load):
            need_evict = len(to_load) - len(free_slots)
            drop_cand = [e for e in m_map.keys() if e not in want_set]
            drop_cand.sort(key=lambda e: (e in pins, e))
            for e in drop_cand[:need_evict]:
                ps = m_map.pop(e)
                s_list[ps] = None
                free_slots.append(ps)
        actual_load = to_load[: len(free_slots)]
        if not actual_load:
            return 0.0
        t0 = time.perf_counter()
        dst_tup = self.gpu_pool[l_slot]
        for e, ps in zip(actual_load, free_slots):
            src_tup = self.ram_cols[e][l_slot]
            for j in range(9):
                dst_tup[j][ps].copy_(src_tup[j], non_blocking=True)
            m_map[e] = ps
            s_list[ps] = e
        lut = [-1] * self.E_ROUTED
        for e, ps in m_map.items():
            lut[e] = ps
        self.layer_e_to_slot_gpu[l_slot].copy_(torch.tensor(lut, dtype=torch.int32, device=self.device))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    @property
    def gpu_cols(self) -> dict[int, int]:
        return self.col_to_slot

    def _dequant_q4(self, w_u32: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, out_dtype=None) -> torch.Tensor:
        dt = self.model_dtype if out_dtype is None else out_dtype
        wi = w_u32.view(torch.int32)
        nib = (wi.unsqueeze(-1) >> self._shifts) & 0xF
        orig_lead = wi.shape[:-1]
        in_dim = wi.shape[-1] * 8
        nib = nib.reshape(*orig_lead, in_dim // 64, 64).to(scales.dtype)
        out = nib * scales.unsqueeze(-1) + biases.unsqueeze(-1)
        return out.reshape(*orig_lead, in_dim).to(dt)

    def _q4_linear(self, x: torch.Tensor, q4: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if self.use_triton and x.numel() == x.shape[-1]:
            y = triton_q4_gemv(x.reshape(-1), q4[0], q4[1], q4[2], out_dtype=x.dtype)
            return y.view(*x.shape[:-1], -1)
        w = self._dequant_q4(q4[0], q4[1], q4[2], out_dtype=x.dtype)
        return F.linear(x, w)

    def _rms_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.RMS_EPS)
        return (xf * weight).to(x.dtype)

    def _apply_rope(self, q_pe: torch.Tensor, k_pe: torch.Tensor, pos: int):
        b, hq, s, d = q_pe.shape
        c = self.rope_cos[pos : pos + s].unsqueeze(0).unsqueeze(0)
        sn = self.rope_sin[pos : pos + s].unsqueeze(0).unsqueeze(0)
        q_r = q_pe.float().view(b, hq, s, d // 2, 2).transpose(4, 3).reshape(b, hq, s, d)
        k_r = k_pe.float().view(b, k_pe.shape[1], s, d // 2, 2).transpose(4, 3).reshape(b, k_pe.shape[1], s, d)
        q_rot = torch.cat((-q_r[..., d // 2 :], q_r[..., : d // 2]), dim=-1)
        k_rot = torch.cat((-k_r[..., d // 2 :], k_r[..., : d // 2]), dim=-1)
        return ((q_r * c) + (q_rot * sn)).to(q_pe.dtype), ((k_r * c) + (k_rot * sn)).to(k_pe.dtype)

    def _ensure_cols_on_gpu(self, col_ids: list[int]) -> float:
        want = [int(c) for c in col_ids]
        want_set = set(want)
        to_load = [c for c in want if c not in self.col_to_slot]
        if not to_load:
            return 0.0

        free_slots = [s for s, c in enumerate(self.slot_to_col) if c is None]
        if len(free_slots) < len(to_load):
            need_evict = len(to_load) - len(free_slots)
            drop_candidates = [c for c in self.col_to_slot.keys() if c not in want_set]
            # Never evict pinned columns unless necessary
            drop_candidates.sort(key=lambda c: (c in self.pinned_cols, c))
            for c in drop_candidates[:need_evict]:
                s = self.col_to_slot.pop(c)
                self.slot_to_col[s] = None
                free_slots.append(s)

        actual_load = to_load[: len(free_slots)]
        if not actual_load:
            return 0.0

        t0 = time.perf_counter()
        for c, ps in zip(actual_load, free_slots):
            ram_slots = self.ram_cols[c]
            for l_slot in range(self.n_routed_layers):
                src_tup = ram_slots[l_slot]
                dst_tup = self.gpu_pool[l_slot]
                for j in range(9):
                    dst_tup[j][ps].copy_(src_tup[j], non_blocking=True)
            self.col_to_slot[c] = ps
            self.slot_to_col[ps] = c

        # Update tiny 64-element GPU lookup map once per swap
        lut = [-1] * self.E_ROUTED
        for c, ps in self.col_to_slot.items():
            lut[c] = ps
        self.col_to_slot_gpu.copy_(torch.tensor(lut, dtype=torch.int32, device=self.device))

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def _embed(self, idx: torch.Tensor) -> torch.Tensor:
        flat = idx.reshape(-1).cpu()
        emb = self._dequant_q4(
            self.emb_w[flat].to(self.device),
            self.emb_s[flat].to(self.device),
            self.emb_b[flat].to(self.device),
            out_dtype=self.model_dtype,
        )
        return emb.view(*idx.shape, self.D_MODEL)

    def _lm_head_last(self, h_last: torch.Tensor) -> torch.Tensor:
        hn = self._rms_norm(h_last, self.final_norm)
        lw, ls, lb = self.lm_head
        if self.use_triton and hn.shape[0] == 1:
            return triton_q4_gemv(hn[0], lw, ls, lb, out_dtype=torch.float32).unsqueeze(0)
        B = hn.shape[0]
        out = torch.empty((B, self.VOCAB_SIZE), dtype=torch.float32, device=self.device)
        chunk = 16384
        for v0 in range(0, self.VOCAB_SIZE, chunk):
            v1 = min(v0 + chunk, self.VOCAB_SIZE)
            wc = self._dequant_q4(lw[v0:v1], ls[v0:v1], lb[v0:v1], out_dtype=hn.dtype)
            out[:, v0:v1] = F.linear(hn, wc).float()
        return out

    def _gather_expert_q4_tuple(self, ld: dict, e_ids: list[int]):
        slot = ld["slot"]
        if slot is None:
            it = torch.tensor(e_ids, dtype=torch.long, device=self.device)
            return (
                ld["eg"][0][it], ld["eg"][1][it], ld["eg"][2][it],
                ld["eu"][0][it], ld["eu"][1][it], ld["eu"][2][it],
                ld["ed"][0][it], ld["ed"][1][it], ld["ed"][2][it],
            )
        pool_tup = self.gpu_pool[slot]
        m_map = self.layer_e_to_slot[slot] if self.is_perlayer else self.col_to_slot
        sc = self._scratch_6
        for k_i, e in enumerate(e_ids):
            ps = m_map.get(e)
            if ps is not None:
                for j in range(9):
                    sc[j][k_i].copy_(pool_tup[j][ps], non_blocking=True)
            else:
                ram_tup = self.ram_cols[e][slot]
                for j in range(9):
                    sc[j][k_i].copy_(ram_tup[j], non_blocking=True)
        return tuple(sc[j][: len(e_ids)] for j in range(9))

    def _run_moe_ffn(
        self,
        x: torch.Tensor,
        ld: dict,
        allowed_mask: Optional[torch.Tensor],
        bypass_teacher: bool,
        has_overflow: bool = False,
    ):
        # x: [BT, D]
        N_tok, D = x.shape
        slot = ld["slot"]
        use_teacher = (slot is None) or bypass_teacher
        lp = (None if (use_teacher or not self.has_shared_lora) else self.shared_lora[slot])
        l_scale = 0.0 if (lp is None) else max(0.0, (self.E_ROUTED - float(self.top_m)) / 32.0) * self.lora_scale_base

        sh_g = self._q4_linear(x, ld["sh_gate"])
        sh_u = self._q4_linear(x, ld["sh_up"])
        if lp is not None and l_scale > 0.0:
            sh_g = sh_g + l_scale * F.linear(F.linear(x, lp["Ag"]), lp["Bg"])
            sh_u = sh_u + l_scale * F.linear(F.linear(x, lp["Au"]), lp["Bu"])
        sh = F.silu(sh_g) * sh_u
        y_shared = self._q4_linear(sh, ld["sh_down"])
        if lp is not None and l_scale > 0.0:
            y_shared = y_shared + l_scale * F.linear(F.linear(sh, lp["Ad"]), lp["Bd"])

        gw = ld["orig_gate_w"] if (slot is not None and use_teacher) else ld["gate_w"]
        tau = 1.0 if use_teacher else ld["tau"]
        gain = 1.0 if use_teacher else ld["gain"]

        scores = (F.linear(x.float(), gw) / tau).sigmoid()
        scores_choice = scores + ld["gate_bias"].unsqueeze(0)
        if allowed_mask is not None and slot is not None:
            m = allowed_mask.unsqueeze(0) if allowed_mask.dim() == 1 else allowed_mask
            if m.size(0) == 1:
                scores_choice = scores_choice.masked_fill(~m.expand(N_tok, -1), -1e9)
            else:
                scores_choice = scores_choice.masked_fill(~m.repeat_interleave(N_tok // m.size(0), dim=0), -1e9)

        _, topk_idx = torch.topk(scores_choice, k=self.K_ACTIVE, dim=-1, sorted=False)
        topk_w = scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * self.ROUTED_SCALE * gain
        topk_w = topk_w.to(x.dtype)

        if N_tok == 1 and self.use_triton:
            if slot is None:
                slot_ids = topk_idx[0].to(torch.int32)
                gw_3d, gs_3d, gb_3d = ld["eg"]
                uw_3d, us_3d, ub_3d = ld["eu"]
                dw_3d, ds_3d, db_3d = ld["ed"]
            elif not has_overflow:
                lut_row = self.layer_e_to_slot_gpu[slot] if self.is_perlayer else self.col_to_slot_gpu
                slot_ids = lut_row[topk_idx[0]]
                gw_3d, gs_3d, gb_3d, uw_3d, us_3d, ub_3d, dw_3d, ds_3d, db_3d = self.gpu_pool[slot]
            else:
                e_ids = topk_idx[0].tolist()
                gw_3d, gs_3d, gb_3d, uw_3d, us_3d, ub_3d, dw_3d, ds_3d, db_3d = self._gather_expert_q4_tuple(ld, e_ids)
                slot_ids = self._arange_6
            h_e = triton_q4_moe_gate_up_silu(
                x[0], gw_3d, gs_3d, gb_3d, uw_3d, us_3d, ub_3d, slot_ids, out_dtype=x.dtype
            )
            d_out = triton_q4_moe_down(h_e, dw_3d, ds_3d, db_3d, slot_ids, out_dtype=x.dtype)
            y_routed = (topk_w[0].unsqueeze(-1) * d_out).sum(dim=0, keepdim=True)
        elif N_tok == 1:
            e_ids = topk_idx[0].tolist()
            gw_q, gs_q, gb_q, uw_q, us_q, ub_q, dw_q, ds_q, db_q = self._gather_expert_q4_tuple(ld, e_ids)
            wg = self._dequant_q4(gw_q, gs_q, gb_q, out_dtype=x.dtype)
            wu = self._dequant_q4(uw_q, us_q, ub_q, out_dtype=x.dtype)
            wd = self._dequant_q4(dw_q, ds_q, db_q, out_dtype=x.dtype)
            x_e = x[0]
            g_out = F.silu(torch.einsum("eod,d->eo", wg, x_e))
            u_out = torch.einsum("eod,d->eo", wu, x_e)
            h_e = g_out * u_out
            d_out = torch.einsum("edo,eo->ed", wd, h_e)
            y_routed = (topk_w[0].unsqueeze(-1) * d_out).sum(dim=0, keepdim=True)
        else:
            y_routed = torch.zeros_like(x)
            active_e = torch.unique(topk_idx).tolist()
            for b0 in range(0, len(active_e), self.K_ACTIVE):
                chunk_e = active_e[b0 : b0 + self.K_ACTIVE]
                gw_q, gs_q, gb_q, uw_q, us_q, ub_q, dw_q, ds_q, db_q = self._gather_expert_q4_tuple(ld, chunk_e)
                wg = self._dequant_q4(gw_q, gs_q, gb_q, out_dtype=x.dtype)
                wu = self._dequant_q4(uw_q, us_q, ub_q, out_dtype=x.dtype)
                wd = self._dequant_q4(dw_q, ds_q, db_q, out_dtype=x.dtype)
                for j, e in enumerate(chunk_e):
                    t_idx, k_pos = torch.where(topk_idx == e)
                    if t_idx.numel() == 0:
                        continue
                    xt = x[t_idx]
                    ht = F.silu(F.linear(xt, wg[j])) * F.linear(xt, wu[j])
                    yt = F.linear(ht, wd[j]) * topk_w[t_idx, k_pos].unsqueeze(-1)
                    y_routed.index_add_(0, t_idx, yt)

        return y_routed + y_shared

    def _run_layer(self, h: torch.Tensor, li: int, pos: int, kv_cache: list, allowed_mask: Optional[torch.Tensor], bypass_teacher: bool, has_overflow: bool = False):
        ld = self.layers[li]
        B, T, D = h.shape
        hn = self._rms_norm(h, ld["in_ln"])
        q = self._q4_linear(hn, ld["q_proj"]).view(B, T, self.N_HEADS, self.Q_HEAD_DIM).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.QK_NOPE_DIM, self.QK_ROPE_DIM], dim=-1)

        ckv = self._q4_linear(hn, ld["kv_a_proj"])
        compressed_kv, k_pe = torch.split(ckv, [self.KV_LORA_RANK, self.QK_ROPE_DIM], dim=-1)
        k_pe = k_pe.view(B, T, 1, self.QK_ROPE_DIM).transpose(1, 2)
        kv_norm = self._rms_norm(compressed_kv, ld["kv_a_ln"])
        kv = self._q4_linear(kv_norm, ld["kv_b_proj"]).view(B, T, self.N_HEADS, self.QK_NOPE_DIM + self.V_HEAD_DIM).transpose(1, 2)
        k_nope, v_states = torch.split(kv, [self.QK_NOPE_DIM, self.V_HEAD_DIM], dim=-1)

        q_pe, k_pe = self._apply_rope(q_pe, k_pe, pos)
        k_new = torch.cat([k_nope, k_pe.expand(B, self.N_HEADS, T, self.QK_ROPE_DIM)], dim=-1)
        q_full = torch.cat([q_nope, q_pe], dim=-1)

        if kv_cache[li] is None:
            k_all, v_all = k_new, v_states
        else:
            k_prev, v_prev = kv_cache[li]
            k_all = torch.cat([k_prev, k_new], dim=2)
            v_all = torch.cat([v_prev, v_states], dim=2)
        kv_cache[li] = (k_all, v_all)

        attn_out = F.scaled_dot_product_attention(
            q_full, k_all, v_all, is_causal=(T > 1), scale=(self.Q_HEAD_DIM ** -0.5)
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.N_HEADS * self.V_HEAD_DIM)
        h_attn = h + self._q4_linear(attn_out, ld["o_proj"])
        hn2 = self._rms_norm(h_attn, ld["post_ln"])

        if li == 0:
            g = F.silu(self._q4_linear(hn2, ld["mlp_gate"])) * self._q4_linear(hn2, ld["mlp_up"])
            return h_attn + self._q4_linear(g, ld["mlp_down"])

        y = self._run_moe_ffn(hn2.reshape(-1, D), ld, allowed_mask, bypass_teacher, has_overflow=has_overflow)
        return h_attn + y.view(B, T, D)

    @torch.no_grad()
    def route_only(self, idx: torch.Tensor, prefix_lens: torch.Tensor):
        h = self._embed(idx)
        kv_tmp = [None] * self.res_start
        for li in range(self.res_start):
            h = self._run_layer(h, li, 0, kv_tmp, allowed_mask=None, bypass_teacher=True)
        if self.is_perlayer:
            B, T, _ = h.shape
            pos = torch.arange(T, device=h.device).unsqueeze(0)
            mask = pos < prefix_lens.unsqueeze(1)
            mf = mask.unsqueeze(-1).to(h.dtype)
            mean_h = (h * mf).sum(dim=1) / prefix_lens.clamp(min=1).unsqueeze(1).to(h.dtype)
            max_h = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
            last_h = h[torch.arange(B, device=h.device), (prefix_lens - 1).clamp(min=0, max=T - 1)]
            pooled = torch.cat([mean_h, max_h, last_h], dim=-1)
            sc_nl = self.oneshot_router(pooled)  # [B, 24, 64]
            probs = torch.sigmoid(sc_nl).mean(dim=1)  # [B, 64]
            top_cols = probs.topk(min(self.top_m, self.E_ROUTED), dim=-1).indices
            top_probs = probs.gather(1, top_cols)
            col_mask = torch.zeros((B, self.E_ROUTED), dtype=torch.bool, device=h.device).scatter_(1, top_cols, True)
            return top_cols, top_probs, col_mask, probs
        return self.coarse_router.route(h, prefix_lens, top_m=self.top_m)

    @torch.no_grad()
    def _prefill_perlayer(self, idx: torch.Tensor, allowed_columns: Optional[torch.Tensor] = None):
        h = self._embed(idx)
        kv_cache = [None] * self.N_LAYERS
        for li in range(self.res_start):
            h = self._run_layer(h, li, 0, kv_cache, allowed_mask=None, bypass_teacher=True)

        l1_h = h
        B, T, D = l1_h.shape
        bypass_teacher = (allowed_columns is None) and (self.top_m >= self.E_ROUTED)
        pooled_l1 = torch.cat([l1_h.mean(dim=1), l1_h.max(dim=1).values, l1_h[:, -1, :]], dim=-1)
        sc_os = self.oneshot_router(pooled_l1)  # [B, 24, 64]
        hud_probs = torch.sigmoid(sc_os).mean(dim=1)
        if allowed_columns is not None:
            am = allowed_columns.to(device=self.device, dtype=torch.bool)
            if am.dim() == 1:
                am = am.unsqueeze(0).expand(B, -1)
            k_hud = min(int(am[0].sum().item()), self.E_ROUTED)
            hud_cols = hud_probs.masked_fill(~am, -1e9).topk(k_hud, dim=-1).indices
        else:
            hud_cols = hud_probs.topk(min(self.top_m, self.E_ROUTED), dim=-1).indices
        hud_w = hud_probs.gather(1, hud_cols)

        swap_ms = 0.0
        layer_masks: list[Optional[torch.Tensor]] = [None] * self.n_routed_layers
        layer_overflow: list[bool] = [False] * self.n_routed_layers
        hn2_win: list[torch.Tensor] = []

        for li in range(self.res_start, self.res_end):
            slot = li - self.res_start
            ld = self.layers[li]
            # MLA Attention + residual + post_ln (same as _run_layer)
            hn = self._rms_norm(h, ld["in_ln"])
            q = self._q4_linear(hn, ld["q_proj"]).view(B, T, self.N_HEADS, self.Q_HEAD_DIM).transpose(1, 2)
            q_nope, q_pe = torch.split(q, [self.QK_NOPE_DIM, self.QK_ROPE_DIM], dim=-1)
            ckv = self._q4_linear(hn, ld["kv_a_proj"])
            compressed_kv, k_pe = torch.split(ckv, [self.KV_LORA_RANK, self.QK_ROPE_DIM], dim=-1)
            k_pe = k_pe.view(B, T, 1, self.QK_ROPE_DIM).transpose(1, 2)
            kv_norm = self._rms_norm(compressed_kv, ld["kv_a_ln"])
            kv = self._q4_linear(kv_norm, ld["kv_b_proj"]).view(B, T, self.N_HEADS, self.QK_NOPE_DIM + self.V_HEAD_DIM).transpose(1, 2)
            k_nope, v_states = torch.split(kv, [self.QK_NOPE_DIM, self.V_HEAD_DIM], dim=-1)
            q_pe, k_pe = self._apply_rope(q_pe, k_pe, 0)
            k_all = torch.cat([k_nope, k_pe.expand(B, self.N_HEADS, T, self.QK_ROPE_DIM)], dim=-1)
            q_full = torch.cat([q_nope, q_pe], dim=-1)
            kv_cache[li] = (k_all, v_states)
            attn_out = F.scaled_dot_product_attention(q_full, k_all, v_states, is_causal=(T > 1), scale=(self.Q_HEAD_DIM ** -0.5))
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.N_HEADS * self.V_HEAD_DIM)
            h_attn = h + self._q4_linear(attn_out, ld["o_proj"])
            hn2 = self._rms_norm(h_attn, ld["post_ln"])
            hn2_win.append(hn2[:, -16:, :].clone())

            if bypass_teacher:
                layer_masks[slot] = None
                layer_overflow[slot] = (self.max_vram_cols < self.E_ROUTED)
            else:
                if self.winner_router == "hybrid" and self.hybrid_routers is not None:
                    pl_hn = torch.cat([hn2.mean(dim=1), hn2.max(dim=1).values, hn2[:, -1, :]], dim=-1)
                    ph = F.linear(hn2.float().reshape(-1, D), ld["orig_gate_w"]).sigmoid().mean(dim=0, keepdim=True)
                    sc_l = self.hybrid_routers[slot](pl_hn, ph)  # [1, 64]
                else:
                    sc_l = sc_os[:, slot, :]

                mk = torch.zeros((B, self.E_ROUTED), dtype=torch.bool, device=self.device)
                if allowed_columns is not None:
                    am = allowed_columns.to(device=self.device, dtype=torch.bool)
                    if am.dim() == 1:
                        am = am.unsqueeze(0).expand(B, -1)
                    mk.copy_(am)
                    chosen = torch.where(am[0])[0].tolist()
                else:
                    m_val = int(self.top_m)
                    pins = self.pinned_ids_perlayer[slot] if (self.pinned_ids_perlayer and m_val >= len(self.pinned_ids_perlayer[slot])) else []
                    sc_cp = sc_l.clone()
                    if pins:
                        mk[:, pins] = True
                        sc_cp[:, pins] = -1e9
                    k_dyn = max(0, m_val - len(pins))
                    if k_dyn > 0:
                        mk.scatter_(1, sc_cp.topk(k_dyn, dim=-1).indices, True)
                    chosen = torch.where(mk[0])[0].tolist()

                swap_ms += self._ensure_layer_experts_on_gpu(slot, chosen)
                layer_masks[slot] = mk
                layer_overflow[slot] = any(int(e) not in self.layer_e_to_slot[slot] for e in chosen)

            y = self._run_moe_ffn(hn2.reshape(-1, D), ld, layer_masks[slot], bypass_teacher, has_overflow=layer_overflow[slot])
            h = h_attn + y.view(B, T, D)

        for li in range(self.res_end, self.N_LAYERS):
            h = self._run_layer(h, li, 0, kv_cache, allowed_mask=None, bypass_teacher=True)

        logits_last = self._lm_head_last(h[:, -1, :])
        vram_gb = (torch.cuda.memory_allocated(self.device) / (1024 ** 3)) if self.device.type == "cuda" else 0.0
        # Build oneshot_router's own top-M mask so SwitchGate measures TRUE topic shift against itself
        os_loaded_24 = torch.zeros((1, self.n_routed_layers, self.E_ROUTED), dtype=torch.bool, device=self.device)
        os_probs_24 = sc_os.sigmoid()
        m_val_os = min(int(self.top_m), self.E_ROUTED)
        for s_i in range(self.n_routed_layers):
            sc_s = os_probs_24[0, s_i].clone()
            pins = self.pinned_ids_perlayer[s_i] if (self.pinned_ids_perlayer and m_val_os >= len(self.pinned_ids_perlayer[s_i])) else []
            if pins:
                os_loaded_24[0, s_i, pins] = True
                sc_s[pins] = -1e9
            k_d = max(0, m_val_os - len(pins))
            if k_d > 0:
                os_loaded_24[0, s_i].scatter_(0, sc_s.topk(k_d).indices, True)
        state = {
            "kv": kv_cache,
            "pos": T,
            "coarse_idx": hud_cols,
            "coarse_w": hud_w,
            "col_mask": None,
            "layer_masks": layer_masks,
            "layer_overflow": layer_overflow,
            "os_loaded_24": os_loaded_24,
            "last_swap_step": -100,
            "allowed_columns": allowed_columns,
            "bypass_teacher": bypass_teacher,
            "has_overflow": any(layer_overflow),
            "l1_win": l1_h[:, -16:, :].clone(),
            "hn2_win": hn2_win,
            "swaps": 0,
            "last_swap_delta": 0,
            "last_gate_p": 0.0,
            "just_swapped": False,
            "swap_ms": swap_ms,
            "vram_gb": vram_gb,
            "cache_cols": len(self.layer_e_to_slot[0]),
            "max_cache_cols": self.max_vram_cols,
            "dec_step": 0,
        }
        return logits_last, state

    @torch.no_grad()
    def prefill(self, idx: torch.Tensor, allowed_columns: Optional[torch.Tensor] = None):
        if self.is_perlayer:
            return self._prefill_perlayer(idx, allowed_columns=allowed_columns)
        h = self._embed(idx)
        kv_cache = [None] * self.N_LAYERS
        for li in range(self.res_start):
            h = self._run_layer(h, li, 0, kv_cache, allowed_mask=None, bypass_teacher=True)

        l1_h = h
        B, T, _ = l1_h.shape
        prefix_lens = torch.full((B,), T, dtype=torch.long, device=self.device)
        top_cols, top_probs, col_mask, _ = self.coarse_router.route(
            l1_h, prefix_lens, top_m=self.top_m, allowed_columns=allowed_columns
        )
        bypass_teacher = (allowed_columns is None) and (self.top_m >= self.E_ROUTED)
        swap_ms = self._ensure_cols_on_gpu(top_cols[0].tolist()) if not bypass_teacher else 0.0
        self._last_swap_ms = swap_ms
        has_overflow = (bypass_teacher and self.max_vram_cols < self.E_ROUTED) or any(
            int(c) not in self.col_to_slot for c in top_cols[0].tolist()
        )

        for li in range(self.res_start, self.res_end):
            h = self._run_layer(
                h, li, 0, kv_cache,
                allowed_mask=(None if bypass_teacher else col_mask),
                bypass_teacher=bypass_teacher,
                has_overflow=has_overflow,
            )
        for li in range(self.res_end, self.N_LAYERS):
            h = self._run_layer(h, li, 0, kv_cache, allowed_mask=None, bypass_teacher=True)

        logits_last = self._lm_head_last(h[:, -1, :])
        vram_gb = (torch.cuda.memory_allocated(self.device) / (1024 ** 3)) if self.device.type == "cuda" else 0.0
        state = {
            "kv": kv_cache,
            "pos": T,
            "coarse_idx": top_cols,
            "coarse_w": top_probs,
            "col_mask": col_mask,
            "allowed_columns": allowed_columns,
            "bypass_teacher": bypass_teacher,
            "has_overflow": has_overflow,
            "l1_win": l1_h[:, -16:, :].clone(),
            "swaps": 0,
            "last_swap_delta": 0,
            "last_gate_p": 0.0,
            "just_swapped": False,
            "swap_ms": swap_ms,
            "vram_gb": vram_gb,
            "cache_cols": len(self.col_to_slot),
            "max_cache_cols": self.max_vram_cols,
            "dec_step": 0,
        }
        return logits_last, state

    @torch.no_grad()
    def decode_step(self, next_tok: torch.Tensor, state: dict):
        pos = state["pos"]
        if pos >= self.cfg.max_seq_len:
            return None
        h = self._embed(next_tok)
        kv_cache = state["kv"]
        for li in range(self.res_start):
            h = self._run_layer(h, li, pos, kv_cache, allowed_mask=None, bypass_teacher=True)

        l1_win = torch.cat([state["l1_win"], h], dim=1)
        if l1_win.size(1) > 16:
            l1_win = l1_win[:, -16:, :]
        state["l1_win"] = l1_win
        state["dec_step"] += 1
        state["just_swapped"] = False

        # Live SwitchGate check every 8 decode tokens (with 24-token cooldown!)
        do_perlayer_switch = False
        cur_probs_24 = None
        if (
            self.switch_head is not None
            and self.switch_enabled
            and state["allowed_columns"] is None
            and not state["bypass_teacher"]
            and state["dec_step"] % 8 == 0
            and (state["dec_step"] - state.get("last_swap_step", -100)) >= 24
            and l1_win.size(1) >= 8
        ):
            if self.is_perlayer:
                pooled_l1 = torch.cat([l1_win.mean(dim=1), l1_win.max(dim=1).values, l1_win[:, -1, :]], dim=-1)
                cur_probs_24 = self.oneshot_router(pooled_l1).sigmoid()
                ref_24 = state.get("os_loaded_24")
                if ref_24 is None:
                    ref_24 = torch.stack([m[0] for m in state["layer_masks"]], dim=0).unsqueeze(0)
                gp = float(torch.sigmoid(self.switch_head(pooled_l1, cur_probs_24, ref_24, self.pinned_mask_24))[0].item())
                state["last_gate_p"] = gp
                do_perlayer_switch = (gp >= self.switch_threshold)
            else:
                pooled = self.coarse_router.pool_window(l1_win)
                new_cols, new_mask, _, new_probs = self.coarse_router.forward_from_pooled(pooled, top_m=self.top_m)
                gp = float(torch.sigmoid(self.switch_head(pooled, new_probs, state["col_mask"], self.coarse_router.pinned_mask))[0].item())
                state["last_gate_p"] = gp
                if gp >= self.switch_threshold:
                    old_set = set(state["coarse_idx"][0].tolist())
                    new_list = new_cols[0].tolist()
                    delta_c = len(set(new_list) - old_set)
                    if delta_c > 0:
                        sw_ms = self._ensure_cols_on_gpu(new_list)
                        state["col_mask"] = new_mask
                        state["coarse_idx"] = new_cols
                        state["coarse_w"] = new_probs.gather(1, new_cols)
                        state["has_overflow"] = any(int(c) not in self.col_to_slot for c in new_list)
                        state["swaps"] += 1
                        state["last_swap_delta"] = delta_c
                        state["swap_ms"] += sw_ms
                        state["just_swapped"] = True

        bypass_teacher = state["bypass_teacher"]
        col_mask = state["col_mask"]
        if self.is_perlayer:
            l_masks = state["layer_masks"]
            l_ovf = state["layer_overflow"]
            hn2_wins = state["hn2_win"]
            total_delta_e = 0
            total_sw_ms = 0.0
            for li in range(self.res_start, self.res_end):
                slot = li - self.res_start
                ld = self.layers[li]
                B, T, D = h.shape
                hn = self._rms_norm(h, ld["in_ln"])
                q = self._q4_linear(hn, ld["q_proj"]).view(B, T, self.N_HEADS, self.Q_HEAD_DIM).transpose(1, 2)
                q_nope, q_pe = torch.split(q, [self.QK_NOPE_DIM, self.QK_ROPE_DIM], dim=-1)
                ckv = self._q4_linear(hn, ld["kv_a_proj"])
                compressed_kv, k_pe = torch.split(ckv, [self.KV_LORA_RANK, self.QK_ROPE_DIM], dim=-1)
                k_pe = k_pe.view(B, T, 1, self.QK_ROPE_DIM).transpose(1, 2)
                kv_norm = self._rms_norm(compressed_kv, ld["kv_a_ln"])
                kv = self._q4_linear(kv_norm, ld["kv_b_proj"]).view(B, T, self.N_HEADS, self.QK_NOPE_DIM + self.V_HEAD_DIM).transpose(1, 2)
                k_nope, v_states = torch.split(kv, [self.QK_NOPE_DIM, self.V_HEAD_DIM], dim=-1)
                q_pe, k_pe = self._apply_rope(q_pe, k_pe, pos)
                k_new = torch.cat([k_nope, k_pe.expand(B, self.N_HEADS, T, self.QK_ROPE_DIM)], dim=-1)
                q_full = torch.cat([q_nope, q_pe], dim=-1)
                k_prev, v_prev = kv_cache[li]
                k_all = torch.cat([k_prev, k_new], dim=2)
                v_all = torch.cat([v_prev, v_states], dim=2)
                kv_cache[li] = (k_all, v_all)
                attn_out = F.scaled_dot_product_attention(q_full, k_all, v_all, is_causal=False, scale=(self.Q_HEAD_DIM ** -0.5))
                attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.N_HEADS * self.V_HEAD_DIM)
                h_attn = h + self._q4_linear(attn_out, ld["o_proj"])
                hn2 = self._rms_norm(h_attn, ld["post_ln"])

                if self.switch_head is not None:
                    w_l = torch.cat([hn2_wins[slot], hn2], dim=1)
                    if w_l.size(1) > 16:
                        w_l = w_l[:, -16:, :]
                    hn2_wins[slot] = w_l
                    if do_perlayer_switch:
                        pl_w = torch.cat([w_l.mean(dim=1), w_l.max(dim=1).values, w_l[:, -1, :]], dim=-1)
                        ph_w = F.linear(w_l.float().reshape(-1, D), ld["orig_gate_w"]).sigmoid().mean(dim=0, keepdim=True)
                        sc_l = self.hybrid_routers[slot](pl_w, ph_w)
                        mk_new = torch.zeros((1, self.E_ROUTED), dtype=torch.bool, device=self.device)
                        m_val = int(self.top_m)
                        pins = self.pinned_ids_perlayer[slot] if (self.pinned_ids_perlayer and m_val >= len(self.pinned_ids_perlayer[slot])) else []
                        if pins:
                            mk_new[:, pins] = True
                            sc_l[:, pins] = -1e9
                        mk_new.scatter_(1, sc_l.topk(max(0, m_val - len(pins)), dim=-1).indices, True)
                        de = int((mk_new & ~l_masks[slot]).sum().item())
                        min_layer_delta = max(5, int(round(0.16 * m_val)))
                        if de >= min_layer_delta:
                            chosen = torch.where(mk_new[0])[0].tolist()
                            total_sw_ms += self._ensure_layer_experts_on_gpu(slot, chosen)
                            l_masks[slot] = mk_new
                            l_ovf[slot] = any(int(e) not in self.layer_e_to_slot[slot] for e in chosen)
                            total_delta_e += de

                y = self._run_moe_ffn(hn2.reshape(-1, D), ld, (None if bypass_teacher else l_masks[slot]), bypass_teacher, has_overflow=l_ovf[slot])
                h = h_attn + y.view(B, T, D)

            if do_perlayer_switch and total_delta_e >= (self.n_routed_layers * 4):
                state["swaps"] += 1
                state["last_swap_step"] = state["dec_step"]
                state["last_swap_delta"] = max(1, round(total_delta_e / self.n_routed_layers))
                state["swap_ms"] += total_sw_ms
                state["just_swapped"] = True
                if cur_probs_24 is not None:
                    new_os_24 = torch.zeros((1, self.n_routed_layers, self.E_ROUTED), dtype=torch.bool, device=self.device)
                    m_val_os = min(int(self.top_m), self.E_ROUTED)
                    for s_i in range(self.n_routed_layers):
                        sc_s = cur_probs_24[0, s_i].clone()
                        pins = self.pinned_ids_perlayer[s_i] if (self.pinned_ids_perlayer and m_val_os >= len(self.pinned_ids_perlayer[s_i])) else []
                        if pins:
                            new_os_24[0, s_i, pins] = True
                            sc_s[pins] = -1e9
                        k_d = max(0, m_val_os - len(pins))
                        if k_d > 0:
                            new_os_24[0, s_i].scatter_(0, sc_s.topk(k_d).indices, True)
                    state["os_loaded_24"] = new_os_24
                    hud_p = cur_probs_24.mean(dim=1)
                    hud_c = hud_p.topk(min(self.top_m, self.E_ROUTED), dim=-1).indices
                    state["coarse_idx"] = hud_c
                    state["coarse_w"] = hud_p.gather(1, hud_c)
        else:
            has_overflow = state.get("has_overflow", False)
            for li in range(self.res_start, self.res_end):
                h = self._run_layer(
                    h, li, pos, kv_cache,
                    allowed_mask=(None if bypass_teacher else col_mask),
                    bypass_teacher=bypass_teacher,
                    has_overflow=has_overflow,
                )
        for li in range(self.res_end, self.N_LAYERS):
            h = self._run_layer(h, li, pos, kv_cache, allowed_mask=None, bypass_teacher=True)

        state["pos"] = pos + 1
        state["vram_gb"] = (torch.cuda.memory_allocated(self.device) / (1024 ** 3)) if self.device.type == "cuda" else 0.0
        state["cache_cols"] = len(self.layer_e_to_slot[0]) if self.is_perlayer else len(self.col_to_slot)
        return self._lm_head_last(h[:, -1, :])

    def param_stats(self, loaded_m: Optional[int] = None) -> tuple[int, int, int]:
        m_load = loaded_m if loaded_m is not None else self.top_m
        per_col = self.n_routed_layers * (3 * self.cfg.d_ff_expert * self.cfg.d_model)
        total = 16_000_000_000
        core = total - per_col * self.E_ROUTED
        working = core + per_col * m_load
        active = 3_000_000_000
        return total, working, active


def load_engine(ckpt_path: Path, tokenizer_path: Optional[str], device_arg: str, dtype_arg: str):
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    if dtype_arg == "auto":
        if device.type == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_dtype = amp_dtype
        else:
            amp_dtype = None
            model_dtype = torch.float32
    else:
        dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        model_dtype = dt_map[dtype_arg]
        amp_dtype = model_dtype if (device.type == "cuda" and model_dtype != torch.float32) else None

    t0 = time.perf_counter()
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    is_moonlight = False
    if isinstance(raw, dict) and (raw.get("moonlight_retrofit_v1") or raw.get("moonlight_perlayer_v2") or raw.get("moonlight_perlayer_v3")):
        model = Moonlight16BDoubleRouterInferenceAdapter(raw, device, model_dtype)
        cfg = model.cfg
        step = raw.get("steps", None)
        is_sft = True
        is_granite = False
        is_moonlight = True
        chat_format = {
            "prefix": "<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|><|im_user|>user<|im_middle|>",
            "mid": "<|im_end|><|im_assistant|>assistant<|im_middle|>",
        }
        tokenizer = _MoonlightTokenizerShim(model.snap_dir)
        tok_path = model.snap_dir
        load_s = time.perf_counter() - t0
    elif isinstance(raw, dict) and (raw.get("granite_retrofit") or raw.get("granite_retrofit_v2") or raw.get("granite_retrofit_v3")):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        base_id = raw["base_model_id"]
        hf_tok = AutoTokenizer.from_pretrained(base_id, local_files_only=True)
        hf_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=model_dtype, local_files_only=True)
        model = GraniteDoubleRouterInferenceAdapter(hf_model, raw, device, model_dtype)
        cfg = model.cfg
        step = raw.get("steps", None)
        is_sft = False
        chat_format = None
        tokenizer = _HFTokenizerShim(hf_tok)
        tok_path = Path(base_id)
        is_granite = True
        load_s = time.perf_counter() - t0
    elif isinstance(raw, dict) and "model" in raw and "cfg" in raw:
        cfg = ScaleConfig.from_dict(raw["cfg"])
        state_dict = raw["model"]
        step = raw.get("step", None)
        is_sft = bool(raw.get("sft", False))
        chat_format = raw.get("chat_format", {"prefix": "User:\n", "mid": "\n\nAssistant:\n"}) if is_sft else None

        cleaned = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in state_dict.items()}
        model = DoubleRouterInferenceLM(cfg)
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if missing:
            print(f"[warn] Missing keys: {missing[:5]}", file=sys.stderr)
        if unexpected:
            print(f"[warn] Unexpected keys: {unexpected[:5]}", file=sys.stderr)

        model = model.to(device=device, dtype=model_dtype)
        model.eval()
        del raw, state_dict, cleaned

        tok_path = find_tokenizer_path(ckpt_path, tokenizer_path)
        tokenizer = Tokenizer.from_file(str(tok_path))
        is_granite = False
        load_s = time.perf_counter() - t0
    else:
        raise ValueError("Unsupported checkpoint format: expected native DoubleRouter or granite_retrofit dict.")

    t_cal = time.perf_counter()
    profiles, domain_top_cols = calibrate_expert_domains(model, tokenizer, device, amp_dtype, chat_format=chat_format)
    if (is_granite or is_moonlight) and getattr(model, "pinned_cols", None):
        for c in model.pinned_cols:
            if c in profiles:
                profiles[c].display_label = "PINNED*"
                profiles[c].primary_domain = "MIXED"
    cal_s = time.perf_counter() - t_cal

    return {
        "model": model,
        "cfg": cfg,
        "step": step,
        "is_sft": is_sft,
        "is_granite": is_granite,
        "is_moonlight": is_moonlight,
        "chat_format": chat_format,
        "tokenizer": tokenizer,
        "tok_path": tok_path,
        "device": device,
        "model_dtype": model_dtype,
        "amp_dtype": amp_dtype,
        "profiles": profiles,
        "domain_top_cols": domain_top_cols,
        "load_s": load_s,
        "cal_s": cal_s,
    }


def run_prompt(
    eng: dict,
    prompt: str,
    max_new_tokens: int = 120,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    prune_domain: Optional[str] = None,
    prune_strict: bool = False,
    drop_domain: Optional[str] = None,
    raw_mode: bool = False,
    stream: bool = True,
    use_color: bool = True,
):
    model: DoubleRouterInferenceLM = eng["model"]
    tokenizer: Tokenizer = eng["tokenizer"]
    device: torch.device = eng["device"]
    profiles: dict[int, ColumnProfile] = eng["profiles"]
    cfg: ScaleConfig = eng["cfg"]
    chat_fmt = eng.get("chat_format") if not raw_mode else None

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    stop_ids = getattr(tokenizer, "stop_token_ids", None)
    if stop_ids is None:
        stop_ids = {eos_id} if eos_id is not None else set()
    if chat_fmt:
        model_input_str = f"{chat_fmt['prefix']}{prompt.strip()}{chat_fmt['mid']}"
        display_prompt = ""  # In chat mode, show the clean assistant reply inside the Output box
    else:
        model_input_str = prompt
        display_prompt = prompt

    prompt_ids = tokenizer.encode(model_input_str).ids
    if not prompt_ids:
        return
    if len(prompt_ids) >= cfg.max_seq_len:
        prompt_ids = prompt_ids[-(cfg.max_seq_len - 1) :]

    allowed_mask = None
    filter_title = None
    mode_tag = f"FULL:{cfg.num_experts} cols"
    if prune_domain is not None and prune_domain in eng["domain_top_cols"]:
        if prune_strict:
            keep = [c for c, p in profiles.items() if p.primary_domain == prune_domain]
        else:
            keep = eng["domain_top_cols"][prune_domain]
        allowed_mask = torch.zeros(cfg.num_experts, dtype=torch.bool, device=device)
        allowed_mask[keep] = True
        filter_title = f"Pruned: {prune_domain} ({len(keep)}/{cfg.num_experts})"
        mode_tag = f"PRUNED:{prune_domain}({'strict' if prune_strict else f'top{len(keep)}'})"
    elif drop_domain is not None:
        keep = [c for c, p in profiles.items() if p.primary_domain != drop_domain]
        allowed_mask = torch.zeros(cfg.num_experts, dtype=torch.bool, device=device)
        allowed_mask[keep] = True
        filter_title = f"Dropped: {drop_domain} ({len(keep)}/{cfg.num_experts})"
        mode_tag = f"DROPPED:{drop_domain}"

    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Phase 1: Prefill + Vertical Expert Selection
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    logits, state = model.prefill(inp, allowed_columns=allowed_mask)
    if device.type == "cuda":
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    if state["coarse_idx"] is not None:
        chosen_cols = state["coarse_idx"][0].cpu().tolist()
        chosen_probs = state["coarse_w"][0].float().cpu().tolist()
    else:
        chosen_cols, chosen_probs = [], []

    def make_switch_status(st: dict) -> Optional[str]:
        if getattr(model, "switch_head", None) is None:
            return None
        if not getattr(model, "switch_enabled", False) or allowed_mask is not None:
            return f"{ANSI_DIM}SwitchGate: OFF{ANSI_RESET}" if use_color else "SwitchGate: OFF"
        gp = float(st.get("last_gate_p", 0.0))
        sw = int(st.get("swaps", 0))
        if sw > 0:
            d_c = int(st.get("last_swap_delta", 0))
            txt = f"SW:FIRED #{sw} (+{d_c}c) g={gp:.2f}"
            return f"{ANSI_BOLD}\033[93m{txt}{ANSI_RESET}" if use_color else txt
        txt = f"SW:ON g={gp:.2f} th={model.switch_threshold:.2f} sw=0"
        return f"{ANSI_DIM}{txt}{ANSI_RESET}" if use_color else txt

    hud_lines, hud_w = build_expert_hud(
        chosen_cols, chosen_probs, profiles,
        total_experts=cfg.num_experts,
        use_color=use_color,
        filter_title=filter_title,
        switch_status=make_switch_status(state),
    )

    is_tty = sys.stdout.isatty() and stream and use_color
    term_w = shutil.get_terminal_size((110, 30)).columns

    gen_ids: list[int] = []
    switch_events: list[tuple[int, str]] = []  # (len(gen_ids) at swap, inline marker)
    prev_lines = 0
    t_dec0 = time.perf_counter()

    def format_gen_with_markers() -> str:
        if not switch_events:
            return tokenizer.decode(gen_ids)
        parts: list[str] = []
        prev = 0
        for pos_i, tag in switch_events:
            if pos_i > prev:
                parts.append(tokenizer.decode(gen_ids[prev:pos_i]))
            parts.append(tag)
            prev = pos_i
        if prev < len(gen_ids):
            parts.append(tokenizer.decode(gen_ids[prev:]))
        return "".join(parts)

    def redraw(gen_text: str, cursor: str = ""):
        nonlocal prev_lines
        frame = render_split_frame(display_prompt, gen_text, hud_lines, hud_w, term_w, use_color=use_color, cursor_char=cursor)
        if prev_lines > 0:
            sys.stdout.write(f"\033[{prev_lines}A")
        # Clear each line cleanly to prevent stale tail artifacts
        buf = "\n".join(f"\033[2K{ln}" for ln in frame) + "\n"
        sys.stdout.write(buf)
        sys.stdout.flush()
        prev_lines = len(frame)

    if is_tty:
        redraw("", cursor="▌")

    # Phase 2: Fast KV-Cached Decode
    max_steps = min(max_new_tokens, cfg.max_seq_len - len(prompt_ids))
    last_draw = time.perf_counter()
    for step_i in range(max_steps):
        next_id = sample_next_token(
            logits[0],
            prompt_ids + gen_ids,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if next_id in stop_ids:
            break
        gen_ids.append(next_id)

        if step_i + 1 < max_steps:
            nxt = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits = model.decode_step(nxt, state)
            if logits is None:
                break
            if getattr(model, "switch_head", None) is not None and getattr(model, "switch_enabled", False):
                if state.get("just_swapped"):
                    sw_n = int(state.get("swaps", 0))
                    gp_v = float(state.get("last_gate_p", 0.0))
                    dc_v = int(state.get("last_swap_delta", 0))
                    switch_events.append((len(gen_ids), f" [FIRED #{sw_n} g={gp_v:.2f} +{dc_v}c] "))
                if state["coarse_idx"] is not None:
                    chosen_cols = state["coarse_idx"][0].cpu().tolist()
                    chosen_probs = state["coarse_w"][0].float().cpu().tolist()
                hud_lines, hud_w = build_expert_hud(
                    chosen_cols, chosen_probs, profiles,
                    total_experts=cfg.num_experts,
                    use_color=use_color,
                    filter_title=filter_title,
                    switch_status=make_switch_status(state),
                )

        if is_tty:
            now = time.perf_counter()
            if state.get("just_swapped") or (now - last_draw) >= 0.035 or step_i == max_steps - 1:
                redraw(format_gen_with_markers(), cursor="▌")
                last_draw = now

    if device.type == "cuda":
        torch.cuda.synchronize()
    dec_s = max(time.perf_counter() - t_dec0, 1e-6)
    tps = len(gen_ids) / dec_s
    final_text = format_gen_with_markers()

    if is_tty:
        redraw(final_text, cursor="")
    else:
        frame = render_split_frame(display_prompt, final_text, hud_lines, hud_w, term_w, use_color=use_color)
        print("\n".join(frame))

    total_p, res_p, act_p = model.param_stats(loaded_m=len(chosen_cols) if chosen_cols else None)
    sw_info = f" | sw={state.get('swaps', 0)}(g={state.get('last_gate_p', 0.0):.2f})" if getattr(model, "switch_head", None) is not None else ""
    vram_info = (
        f" | VRAM {state['vram_gb']:.2f}GB (cache {state['cache_cols']}/{state['max_cache_cols']}, swap {state['swap_ms']:.0f}ms)"
        if "vram_gb" in state else ""
    )
    stats_line = (
        f"⚡ {tps:5.1f} tok/s | prefill {prefill_ms:4.1f}ms | {len(gen_ids)} tok | "
        f"loaded {res_p/1e6:.1f}M ({len(chosen_cols)}/{cfg.num_experts}) | active {act_p/1e6:.1f}M | "
        f"{mode_tag}{sw_info}{vram_info} | T={temperature:g} rep={repetition_penalty:g}"
    )
    print(f"{ANSI_DIM}{stats_line}{ANSI_RESET}\n" if use_color else f"{stats_line}\n")


def print_expert_atlas(eng: dict, use_color: bool = True):
    profiles: dict[int, ColumnProfile] = eng["profiles"]
    by_dom: dict[str, list[ColumnProfile]] = {d: [] for d in DOMAIN_ORDER}
    for p in profiles.values():
        by_dom.setdefault(p.primary_domain, []).append(p)

    print(f"\n=== Calibrated Vertical Expert Atlas ({len(profiles)} Columns) ===")
    for dom in DOMAIN_ORDER:
        cols = sorted(by_dom.get(dom, []), key=lambda x: -x.confidence)
        tag = f"{DOMAIN_ANSI[dom]}{ANSI_BOLD}{dom:<8s}{ANSI_RESET}" if use_color else f"{dom:<8s}"
        items = "  ".join(f"C{p.col_id:02d}({p.display_label}:{p.confidence*100:.0f}%)" for p in cols)
        print(f"  {tag} ({len(cols):2d}): {items}")
    print()


def print_banner(eng: dict, ckpt_path: Path, use_color: bool):
    cfg: ScaleConfig = eng["cfg"]
    total_p, res_p, act_p = eng["model"].param_stats()
    if eng.get("is_moonlight"):
        n_pin = len(getattr(eng["model"], "pinned_cols", []))
        kern = "Triton W4A16" if getattr(eng["model"], "use_triton", False) else "Eager Q4"
        if getattr(eng["model"], "has_shared_lora", False):
            sw_tag = " + SwitchGate" if getattr(eng["model"], "switch_head", None) is not None else ""
            step_str = f"v3 Per-Layer HYBRID + Shared-LoRA r=16{sw_tag}, {kern}, 100% frozen routed, {n_pin} pinned/L"
        elif getattr(eng["model"], "is_perlayer", False):
            w_tag = getattr(eng["model"], "winner_router", "hybrid").upper()
            step_str = f"v2 Per-Layer {w_tag}, {kern}, 100% frozen, {n_pin} pinned/L"
        else:
            step_str = f"Q4 Pure Router-Only, {kern}, 100% frozen, {n_pin} pinned"
        mode_lbl = f"Moonlight-16B-A3B-Instruct Q4 (L{eng['model'].res_start}..{eng['model'].res_end-1} M={cfg.coarse_top_m}/{cfg.num_experts}, RAM->VRAM)"
    elif eng.get("is_granite"):
        n_pin = len(getattr(eng["model"], "pinned_cols", []))
        if getattr(eng["model"], "is_v3", False):
            tag_r = f"v3 Router-Only (frozen experts, {n_pin} pinned) {eng['step']} steps"
            mode_lbl = f"Granite-3.1-1B-A400M DoubleRouter (L{eng['model'].res_start}..{eng['model'].res_end-1} M={cfg.coarse_top_m}/{cfg.num_experts})"
        else:
            tag_r = f"v2 KL+CE ({n_pin} pinned) {eng['step']} steps" if n_pin else f"PURE-KL retrofit {eng['step']} steps"
            mode_lbl = f"Granite-3.1-1B-A400M DoubleRouter (L2..23 M={cfg.coarse_top_m}/{cfg.num_experts})"
        step_str = tag_r if eng["step"] else "retrofit"
    elif eng.get("is_sft"):
        step_str = f"SFT step {eng['step']}"
        mode_lbl = "Chat SFT (auto-wrapped User->Assistant)"
    else:
        step_str = f"step {eng['step']} ({eng['step']*128*1024/1e9:.2f}B tok)" if eng["step"] else "unknown step"
        mode_lbl = "Base Pretrain (raw completion)"
    dev_name = torch.cuda.get_device_name(0) if eng["device"].type == "cuda" else "CPU"
    hdr = f"DoubleRouterTransformer — One-File Inference Engine"
    print(f"\n{ANSI_BOLD}{hdr}{ANSI_RESET}" if use_color else f"\n{hdr}")
    print(f"  Model     : {ckpt_path.name} ({step_str}) | {mode_lbl}")
    print(f"  Device    : {dev_name} ({str(eng['model_dtype']).replace('torch.', '')}) | load {eng['load_s']:.2f}s | calibrate {eng['cal_s']:.2f}s")
    print(f"  Params    : {total_p/1e6:.1f}M total | {res_p/1e6:.1f}M working set (M={cfg.coarse_top_m}/{cfg.num_experts}) | {act_p/1e6:.1f}M active (K={cfg.fine_top_k})")
    print(f"  Commands  : /experts  /m <N>  /switch <on|off|th>  /prune <DOM [strict]|off>  /drop <DOM|off>  /raw  /temp <v>  /rep <v>  /max <n>  /greedy  /quit\n")


DEMO_PROMPTS = [
    "In astrophysics, a neutron star is formed when a massive star",
    "История развития вычислительной техники в двадцатом веке началась с",
    "def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Return index of target\"\"\"\n",
    "Theorem: For any prime number p > 2, let us prove that",
    "Patients presenting with acute myocardial infarction were treated with",
    "The Court held that the applicant's rights under Article 6 of the Convention",
]


def main():
    ap = argparse.ArgumentParser(description="DoubleRouterTransformer One-File Inference Engine")
    ap.add_argument("checkpoint", type=str, help="Path to DoubleRouter .pt checkpoint")
    ap.add_argument("-t", "--tokenizer", type=str, default=None, help="Path to tokenizer_32768.json (auto-detected if omitted)")
    ap.add_argument("-p", "--prompt", type=str, default=None, help="Run a single prompt and exit")
    ap.add_argument("--demo", action="store_true", help="Run 6 cross-domain showcase prompts and exit")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep", type=float, default=1.15, help="Repetition penalty (default: 1.15)")
    ap.add_argument("--prune", type=str, default=None, help="Lock model to Top-8 columns of one domain (EN_EDU|RU|CODE|MATH|MEDICAL|LEGAL)")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--plain", action="store_true", help="Disable ANSI colors")
    ap.add_argument("--raw", action="store_true", help="Use raw completion mode instead of chat template")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    use_color = (not args.plain) and (os.environ.get("NO_COLOR") is None)
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    eng = load_engine(ckpt_path, args.tokenizer, args.device, args.dtype)
    print_banner(eng, ckpt_path, use_color)

    prune_dom = args.prune.upper() if args.prune else None
    if prune_dom and prune_dom not in DOMAIN_ORDER:
        print(f"Warning: unknown domain '{prune_dom}'. Choose from: {', '.join(DOMAIN_ORDER)}", file=sys.stderr)
        prune_dom = None

    if args.demo:
        print_expert_atlas(eng, use_color=use_color)
        for p in DEMO_PROMPTS:
            run_prompt(
                eng, p,
                max_new_tokens=args.max_tokens, temperature=args.temp,
                top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.rep,
                prune_domain=prune_dom, raw_mode=args.raw, stream=not args.no_stream, use_color=use_color,
            )
        return

    if args.prompt is not None:
        run_prompt(
            eng, args.prompt,
            max_new_tokens=args.max_tokens, temperature=args.temp,
            top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.rep,
            prune_domain=prune_dom, raw_mode=args.raw, stream=not args.no_stream, use_color=use_color,
        )
        return

    # Interactive REPL
    temp, top_k, top_p, rep, max_tok = args.temp, args.top_k, args.top_p, args.rep, args.max_tokens
    prune_strict = False
    drop_dom: Optional[str] = None
    raw_mode = args.raw
    while True:
        try:
            if prune_dom:
                tag = f"[PRUNE:{prune_dom}{':strict' if prune_strict else ''}] "
            elif drop_dom:
                tag = f"[DROP:{drop_dom}] "
            else:
                tag = ""
            p_label = "User > " if (eng.get("is_sft") and not raw_mode) else "Prompt > "
            raw = input(f"{ANSI_BOLD}{tag}{p_label}{ANSI_RESET}" if use_color else f"{tag}{p_label}")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        text = raw.strip()
        if not text:
            continue
        if text in ("/quit", "/exit", "/q"):
            break
        if text == "/experts":
            print_expert_atlas(eng, use_color=use_color)
            continue
        if text.startswith("/m "):
            new_m = max(1, min(eng["cfg"].num_experts, int(text.split()[1])))
            eng["cfg"].coarse_top_m = new_m
            if hasattr(eng["model"], "top_m"):
                eng["model"].top_m = new_m
            elif getattr(eng["model"], "coarse_router", None) is not None:
                eng["model"].coarse_router.top_m = new_m
            print(f"  Adaptive M = {new_m}/{eng['cfg'].num_experts} columns\n")
            continue
        if text.startswith("/switch"):
            if getattr(eng["model"], "switch_head", None) is None:
                print("  SwitchGate not available in this checkpoint.\n")
                continue
            parts = text.split()
            if len(parts) < 2:
                print(f"  SwitchGate: {'ON' if eng['model'].switch_enabled else 'OFF'} (threshold={eng['model'].switch_threshold:.2f})\n")
            elif parts[1].lower() in ("off", "0", "false"):
                eng["model"].switch_enabled = False
                print("  SwitchGate: OFF\n")
            elif parts[1].lower() in ("on", "1", "true"):
                eng["model"].switch_enabled = True
                print(f"  SwitchGate: ON (threshold={eng['model'].switch_threshold:.2f})\n")
            else:
                eng["model"].switch_enabled = True
                eng["model"].switch_threshold = float(parts[1])
                print(f"  SwitchGate: ON (threshold={eng['model'].switch_threshold:.2f})\n")
            continue
        if text.startswith("/temp "):
            temp = float(text.split()[1])
            print(f"  temperature = {temp}\n")
            continue
        if text.startswith("/rep "):
            rep = float(text.split()[1])
            print(f"  repetition_penalty = {rep}\n")
            continue
        if text.startswith("/max "):
            max_tok = int(text.split()[1])
            print(f"  max_new_tokens = {max_tok}\n")
            continue
        if text.startswith("/topk "):
            top_k = int(text.split()[1])
            print(f"  top_k = {top_k}\n")
            continue
        if text.startswith("/topp "):
            top_p = float(text.split()[1])
            print(f"  top_p = {top_p}\n")
            continue
        if text == "/greedy":
            temp = 0.0 if temp > 0.0 else 0.7
            print(f"  mode = {'GREEDY (T=0)' if temp == 0.0 else f'SAMPLING (T={temp})'}\n")
            continue
        if text == "/raw":
            raw_mode = not raw_mode
            print(f"  raw_mode = {raw_mode} ({'raw completion' if raw_mode else 'chat format if SFT'})\n")
            continue
        if text.startswith("/prune"):
            parts = text.split()
            if len(parts) < 2 or parts[1].lower() in ("off", "none", "all"):
                prune_dom = None
                prune_strict = False
                print(f"  pruning disabled (all {eng['cfg'].num_experts} vertical columns available)\n")
            else:
                cand = parts[1].upper()
                if cand in DOMAIN_ORDER:
                    prune_dom = cand
                    drop_dom = None
                    prune_strict = (len(parts) >= 3 and parts[2].lower() == "strict")
                    if prune_strict:
                        cols = [c for c, p in eng["profiles"].items() if p.primary_domain == cand]
                        print(f"  strict-pruned to {cand}-only ({len(cols)} cols): {[f'C{c:02d}' for c in cols]}\n")
                    else:
                        cols = eng["domain_top_cols"][cand]
                        print(f"  pruned to {cand} Top-{len(cols)} columns: {[f'C{c:02d}' for c in cols]}\n")
                else:
                    print(f"  unknown domain '{cand}'. Valid: {', '.join(DOMAIN_ORDER)}, off\n")
            continue
        if text.startswith("/drop"):
            parts = text.split()
            if len(parts) < 2 or parts[1].lower() in ("off", "none", "all"):
                drop_dom = None
                print(f"  drop disabled (all {eng['cfg'].num_experts} vertical columns available)\n")
            else:
                cand = parts[1].upper()
                if cand in DOMAIN_ORDER:
                    drop_dom = cand
                    prune_dom = None
                    prune_strict = False
                    dropped = [c for c, p in eng["profiles"].items() if p.primary_domain == cand]
                    print(f"  dropped all {cand} columns ({len(dropped)} removed): {[f'C{c:02d}' for c in dropped]}\n")
                else:
                    print(f"  unknown domain '{cand}'. Valid: {', '.join(DOMAIN_ORDER)}, off\n")
            continue

        # Allow literal \n inside interactive prompt (e.g. for Python functions)
        prompt_str = raw.replace("\\n", "\n")
        run_prompt(
            eng, prompt_str,
            max_new_tokens=max_tok, temperature=temp,
            top_k=top_k, top_p=top_p, repetition_penalty=rep,
            prune_domain=prune_dom, prune_strict=prune_strict, drop_domain=drop_dom,
            raw_mode=raw_mode, stream=not args.no_stream, use_color=use_color,
        )


if __name__ == "__main__":
    main()
