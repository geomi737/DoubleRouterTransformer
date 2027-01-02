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
    for col, prob in zip(chosen_cols, coarse_probs):
        prof = profiles.get(col)
        dom_key = prof.primary_domain if prof else "MIXED"
        label = prof.display_label if prof else "UNKNOWN"
        dom_counts[dom_key] = dom_counts.get(dom_key, 0) + 1

        # Relative importance bar among selected Top-M + coarse_scale multiplier
        rel = prob / max(max_p, 1e-6)
        n_bars = max(1, min(5, int(round(rel * 5))))
        bar = "█" * n_bars + "░" * (5 - n_bars)
        scale_val = prob / max(mean_p, 1e-6)
        metric = f"{scale_val:4.2f}x"
        left_part = f"C{col:02d} - {label:<9s}"
        row_vis = f"{clr(dom_key, left_part, bold=True)} {clr(dom_key, bar)} {dim(metric)}"
        lines.append("│ " + pad_ansi(row_vis, inner_w) + " │")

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

    if isinstance(raw, dict) and (raw.get("granite_retrofit") or raw.get("granite_retrofit_v2") or raw.get("granite_retrofit_v3")):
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
    if is_granite and getattr(model, "pinned_cols", None):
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
        if eos_id is not None and next_id == eos_id:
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
    stats_line = (
        f"⚡ {tps:5.1f} tok/s | prefill {prefill_ms:4.1f}ms | {len(gen_ids)} tok | "
        f"loaded {res_p/1e6:.1f}M ({len(chosen_cols)}/{cfg.num_experts}) | active {act_p/1e6:.1f}M | "
        f"{mode_tag}{sw_info} | T={temperature:g} rep={repetition_penalty:g}"
    )
    print(f"{ANSI_DIM}{stats_line}{ANSI_RESET}\n" if use_color else f"{stats_line}\n")


def print_expert_atlas(eng: dict, use_color: bool = True):
    profiles: dict[int, ColumnProfile] = eng["profiles"]
    by_dom: dict[str, list[ColumnProfile]] = {d: [] for d in DOMAIN_ORDER}
    for p in profiles.values():
        by_dom.setdefault(p.primary_domain, []).append(p)

    print("\n=== Calibrated Vertical Expert Atlas (32 Columns) ===")
    for dom in DOMAIN_ORDER:
        cols = sorted(by_dom.get(dom, []), key=lambda x: -x.confidence)
        tag = f"{DOMAIN_ANSI[dom]}{ANSI_BOLD}{dom:<8s}{ANSI_RESET}" if use_color else f"{dom:<8s}"
        items = "  ".join(f"C{p.col_id:02d}({p.display_label}:{p.confidence*100:.0f}%)" for p in cols)
        print(f"  {tag} ({len(cols):2d}): {items}")
    print()


def print_banner(eng: dict, ckpt_path: Path, use_color: bool):
    cfg: ScaleConfig = eng["cfg"]
    total_p, res_p, act_p = eng["model"].param_stats()
    if eng.get("is_granite"):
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
                prune_domain=prune_dom, stream=not args.no_stream, use_color=use_color,
            )
        return

    if args.prompt is not None:
        run_prompt(
            eng, args.prompt,
            max_new_tokens=args.max_tokens, temperature=args.temp,
            top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.rep,
            prune_domain=prune_dom, stream=not args.no_stream, use_color=use_color,
        )
        return

    # Interactive REPL
    temp, top_k, top_p, rep, max_tok = args.temp, args.top_k, args.top_p, args.rep, args.max_tokens
    prune_strict = False
    drop_dom: Optional[str] = None
    raw_mode = False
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
                print("  pruning disabled (all 32 vertical columns available)\n")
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
                print("  drop disabled (all 32 vertical columns available)\n")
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
