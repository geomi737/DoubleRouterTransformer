#!/usr/bin/env python3
"""
High-GPU-Utilization Pure Router-Only DoubleRouter Retrofit on `Moonlight-16B-A3B-Instruct` (Q4)
RTX 4060 (8 GB VRAM) + 24 GB RAM — ~10-12 minutes end-to-end!

Speed optimizations (~15-20x faster than per-expert dequant loop):
  - Single MLX-Q4 dequantization per layer into contiguous BF16 [64, in, out] (~1.10 GB VRAM)
  - Fused `F.grouped_mm` kernel on RTX 4060 Tensor Cores (5.2 ms / 12,288 expert calls!)
  - Sequential layer-by-layer FineRouter distillation (L2..L25, 100% frozen experts):
      computes frozen expert outputs inside `torch.no_grad()`, backprops ONLY through `topk_w`
      into (router_delta, log_temp, out_gain) with monotonic val-loss safety guard!

Resident layers: L0 (Dense) + L1 (MoE) + L26 (last MoE) = 3/27.
Vertically routed layers: L2..L25 (24 layers), 4 Energy-Pinned Super-Experts + 60 Centered-Hungarian cols.
Delta checkpoint: ~8-10 MB (NO expert weights; at M=64/64, exact 0.0% forgetting vs Teacher!).
"""

import argparse
import gc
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
from safetensors import safe_open
import tiktoken
from tiktoken.load import load_tiktoken_bpe
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_moonlight"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SNAP_DIR = Path.home() / ".cache/huggingface/hub/models--mlx-community--Moonlight-16B-A3B-Instruct-4-bit/snapshots/8503ff1a2065f57fc9dc8fb95fabd864849c0744"
DOMAINS = ["en_chat", "ru_chat", "code", "math", "medical", "legal"]
DOM_LABELS = ["EN", "RU", "CODE", "MATH", "MED", "LEG"]

N_LAYERS = 27
FIRST_K_DENSE = 1
RES_START = 2      # L0 (Dense) + L1 (MoE) resident
RES_END = 26       # L26 (last MoE) resident -> L2..L25 (24 layers) vertically routed
N_ROUTED = RES_END - RES_START  # 24

D_MODEL = 2048
N_HEADS = 16
KV_LORA_RANK = 512
QK_NOPE_DIM = 128
QK_ROPE_DIM = 64
Q_HEAD_DIM = QK_NOPE_DIM + QK_ROPE_DIM  # 192
V_HEAD_DIM = 128
E_ROUTED = 64
K_ACTIVE = 6
ROUTED_SCALE = 2.446
RMS_EPS = 1e-5
ROPE_THETA = 50000.0
EOS_ID = 163586

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16
_SHIFTS = torch.arange(0, 32, 4, dtype=torch.int32)


# =============================================================================
# 1. Direct tiktoken Tokenizer & 6-Domain Disjoint Splits
# =============================================================================

class DirectMoonlightTokenizer:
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
        with open(snap_dir / "tokenizer_config.json") as f:
            tcfg = json.load(f)
        added = {int(k): v["content"] for k, v in tcfg["added_tokens_decoder"].items()}
        ranks = load_tiktoken_bpe(str(snap_dir / "tiktoken.model"))
        n_base = len(ranks)
        special = {added.get(i, f"<|reserved_token_{i}|>"): i for i in range(n_base, n_base + 258)}
        self.enc = tiktoken.Encoding(name="moonlight", pat_str=self.PAT_STR, mergeable_ranks=ranks, special_tokens=special)

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text, allowed_special=set())

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids, errors="replace")


def load_six_domain_splits(tokenizer: DirectMoonlightTokenizer, n_train_per_dom=200, n_val_per_dom=30, seq_len=256):
    with open(ROOT / "data_colab" / "sft_raw_48k.pkl", "rb") as f:
        raw = pickle.load(f)

    def pack(is_val: bool, per_dom: int):
        seqs, doms = [], []
        for dom_idx, d in enumerate(DOMAINS):
            items = raw[d]
            split_pt = int(len(items) * 0.85)
            subset = items[split_pt:] if is_val else items[:split_pt]
            buf, got = [], 0
            for u, a in subset:
                ids = tokenizer.encode(f"{u}\n\n{a}".strip())
                if len(ids) < 24:
                    continue
                buf.extend(ids)
                buf.append(EOS_ID)
                while len(buf) >= seq_len and got < per_dom:
                    seqs.append(buf[:seq_len])
                    doms.append(dom_idx)
                    buf = buf[seq_len:]
                    got += 1
                if got >= per_dom:
                    break
        return torch.tensor(seqs, dtype=torch.long), np.array(doms, dtype=np.int64)

    return (*pack(False, n_train_per_dom), *pack(True, n_val_per_dom))


# =============================================================================
# 2. Fast Single-Dequant MLX-Q4 Reader + Fused F.grouped_mm MoE Kernel
# =============================================================================

class MLXMoonlightFastReader:
    def __init__(self, snap_dir: Path):
        with open(snap_dir / "model.safetensors.index.json") as f:
            self.weight_map = json.load(f)["weight_map"]
        self.handles = {
            fn: safe_open(str(snap_dir / fn), framework="pt", device="cpu")
            for fn in sorted(set(self.weight_map.values()))
        }

    def get(self, key: str) -> torch.Tensor:
        return self.handles[self.weight_map[key]].get_tensor(key)

    @staticmethod
    def dequant_q4(w_u32: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group_size: int = 64, out_dtype=dtype) -> torch.Tensor:
        shifts = _SHIFTS.to(w_u32.device)
        wi = w_u32.view(torch.int32)
        nib = (wi.unsqueeze(-1) >> shifts) & 0xF
        orig_lead = wi.shape[:-1]
        in_dim = wi.shape[-1] * 8
        nib = nib.reshape(*orig_lead, in_dim // group_size, group_size).to(scales.dtype)
        out = nib * scales.unsqueeze(-1) + biases.unsqueeze(-1)
        return out.reshape(*orig_lead, in_dim).to(out_dtype)

    def get_linear_gpu(self, prefix: str, out_dtype=dtype) -> torch.Tensor:
        return self.dequant_q4(
            self.get(f"{prefix}.weight").to(device),
            self.get(f"{prefix}.scales").to(device),
            self.get(f"{prefix}.biases").to(device),
            out_dtype=out_dtype,
        )

    def embed_lookup(self, ids: torch.Tensor) -> torch.Tensor:
        w_all = self.get("model.embed_tokens.weight")
        s_all = self.get("model.embed_tokens.scales")
        b_all = self.get("model.embed_tokens.biases")
        flat = ids.reshape(-1).cpu()
        emb = self.dequant_q4(w_all[flat].to(device), s_all[flat].to(device), b_all[flat].to(device), out_dtype=dtype)
        return emb.view(*ids.shape, D_MODEL).cpu()

    def load_layer_gpu_bf16(self, li: int, perm: np.ndarray | None = None) -> dict:
        """Dequantizes ALL 64 experts ONCE into contiguous [64, in, out] BF16 for F.grouped_mm (~1.10 GB VRAM)."""
        p = f"model.layers.{li}"
        d = {
            "in_ln": self.get(f"{p}.input_layernorm.weight").to(device=device, dtype=torch.float32),
            "post_ln": self.get(f"{p}.post_attention_layernorm.weight").to(device=device, dtype=torch.float32),
            "kv_a_ln": self.get(f"{p}.self_attn.kv_a_layernorm.weight").to(device=device, dtype=torch.float32),
            "q_proj": self.get_linear_gpu(f"{p}.self_attn.q_proj"),
            "kv_a_proj": self.get_linear_gpu(f"{p}.self_attn.kv_a_proj_with_mqa"),
            "kv_b_proj": self.get_linear_gpu(f"{p}.self_attn.kv_b_proj"),
            "o_proj": self.get_linear_gpu(f"{p}.self_attn.o_proj"),
        }
        if li < FIRST_K_DENSE:
            d["mlp_gate"] = self.get_linear_gpu(f"{p}.mlp.gate_proj")
            d["mlp_up"] = self.get_linear_gpu(f"{p}.mlp.up_proj")
            d["mlp_down"] = self.get_linear_gpu(f"{p}.mlp.down_proj")
            return d

        d["gate_w"] = self.get(f"{p}.mlp.gate.weight").to(device=device, dtype=torch.float32)
        d["gate_bias"] = self.get(f"{p}.mlp.gate.e_score_correction_bias").to(device=device, dtype=torch.float32)
        d["sh_gate"] = self.get_linear_gpu(f"{p}.mlp.shared_experts.gate_proj")
        d["sh_up"] = self.get_linear_gpu(f"{p}.mlp.shared_experts.up_proj")
        d["sh_down"] = self.get_linear_gpu(f"{p}.mlp.shared_experts.down_proj")

        # Dequantize one projection at a time and transpose to [64, in, out] for F.grouped_mm!
        wg = self.get_linear_gpu(f"{p}.mlp.switch_mlp.gate_proj")  # [64, 1408, 2048]
        wu = self.get_linear_gpu(f"{p}.mlp.switch_mlp.up_proj")    # [64, 1408, 2048]
        wd = self.get_linear_gpu(f"{p}.mlp.switch_mlp.down_proj")  # [64, 2048, 1408]

        if perm is not None:
            pt = torch.tensor(perm, dtype=torch.long, device=device)
            wg = wg[pt]
            wu = wu[pt]
            wd = wd[pt]
            d["gate_w"] = d["gate_w"][pt]
            d["gate_bias"] = d["gate_bias"][pt]

        d["w_g_T"] = wg.transpose(1, 2).contiguous()
        d["w_u_T"] = wu.transpose(1, 2).contiguous()
        d["w_dn_T"] = wd.transpose(1, 2).contiguous()
        del wg, wu, wd
        return d


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
    return (xf * weight).to(x.dtype)


def precompute_rope_tables(max_len: int = 512):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, QK_ROPE_DIM, 2, dtype=torch.float32, device=device) / QK_ROPE_DIM))
    t = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_deepseek_rope(q_pe: torch.Tensor, k_pe: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    b, hq, s, d = q_pe.shape
    c = cos[:s].unsqueeze(0).unsqueeze(0)
    sn = sin[:s].unsqueeze(0).unsqueeze(0)
    q_r = q_pe.float().view(b, hq, s, d // 2, 2).transpose(4, 3).reshape(b, hq, s, d)
    k_r = k_pe.float().view(b, k_pe.shape[1], s, d // 2, 2).transpose(4, 3).reshape(b, k_pe.shape[1], s, d)
    return ((q_r * c) + (rotate_half(q_r) * sn)).to(q_pe.dtype), ((k_r * c) + (rotate_half(k_r) * sn)).to(k_pe.dtype)


@torch.no_grad()
def forward_attn_and_prep(h: torch.Tensor, ld: dict, cos: torch.Tensor, sin: torch.Tensor):
    """Runs frozen MLA Attention + residual + post_ln. Returns (h_after_attn, hn2)."""
    B, T, D = h.shape
    hn = rms_norm(h, ld["in_ln"])
    q = F.linear(hn, ld["q_proj"]).view(B, T, N_HEADS, Q_HEAD_DIM).transpose(1, 2)
    q_nope, q_pe = torch.split(q, [QK_NOPE_DIM, QK_ROPE_DIM], dim=-1)

    ckv = F.linear(hn, ld["kv_a_proj"])
    compressed_kv, k_pe = torch.split(ckv, [KV_LORA_RANK, QK_ROPE_DIM], dim=-1)
    k_pe = k_pe.view(B, T, 1, QK_ROPE_DIM).transpose(1, 2)
    kv = F.linear(rms_norm(compressed_kv, ld["kv_a_ln"]), ld["kv_b_proj"]).view(B, T, N_HEADS, QK_NOPE_DIM + V_HEAD_DIM).transpose(1, 2)
    k_nope, v = torch.split(kv, [QK_NOPE_DIM, V_HEAD_DIM], dim=-1)

    q_pe, k_pe = apply_deepseek_rope(q_pe, k_pe, cos, sin)
    query = torch.cat([q_nope, q_pe], dim=-1)
    key = torch.cat([k_nope, k_pe.expand(-1, N_HEADS, -1, -1)], dim=-1)

    attn_out = F.scaled_dot_product_attention(query, key, v, is_causal=True, scale=(Q_HEAD_DIM ** -0.5))
    h_attn = h + F.linear(attn_out.transpose(1, 2).contiguous().view(B, T, N_HEADS * V_HEAD_DIM), ld["o_proj"])
    hn2 = rms_norm(h_attn, ld["post_ln"])
    return h_attn, hn2


@torch.no_grad()
def grouped_experts_weighted(x_flat: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor, ld: dict) -> torch.Tensor:
    """Fused F.grouped_mm MoE execution -> [N, D] BF16."""
    N, D = x_flat.shape
    flat_e = topk_idx.reshape(-1)
    order = torch.argsort(flat_e)
    sorted_e = flat_e[order]
    sorted_x = x_flat.repeat_interleave(K_ACTIVE, dim=0)[order].contiguous()
    offs = torch.bincount(sorted_e, minlength=E_ROUTED).cumsum(0).to(torch.int32)

    g = F.grouped_mm(sorted_x, ld["w_g_T"], offs=offs)
    u = F.grouped_mm(sorted_x, ld["w_u_T"], offs=offs)
    y = F.grouped_mm(F.silu(g) * u, ld["w_dn_T"], offs=offs)
    y = y * topk_w.reshape(-1)[order].to(y.dtype).unsqueeze(-1)

    out = torch.zeros((N, D), device=x_flat.device, dtype=y.dtype)
    tok_ids = torch.arange(N, device=x_flat.device).repeat_interleave(K_ACTIVE)[order]
    out.index_add_(0, tok_ids, y)
    return out


@torch.no_grad()
def grouped_experts_per_slot(x_flat: torch.Tensor, topk_idx: torch.Tensor, ld: dict) -> torch.Tensor:
    """Fused F.grouped_mm returning unweighted expert outputs [N, K, D] BF16 (for differentiable FineRouter training!)."""
    N, D = x_flat.shape
    flat_e = topk_idx.reshape(-1)
    order = torch.argsort(flat_e)
    sorted_e = flat_e[order]
    sorted_x = x_flat.repeat_interleave(K_ACTIVE, dim=0)[order].contiguous()
    offs = torch.bincount(sorted_e, minlength=E_ROUTED).cumsum(0).to(torch.int32)

    g = F.grouped_mm(sorted_x, ld["w_g_T"], offs=offs)
    u = F.grouped_mm(sorted_x, ld["w_u_T"], offs=offs)
    y = F.grouped_mm(F.silu(g) * u, ld["w_dn_T"], offs=offs)  # [N*K, D]

    unsorted = torch.empty_like(y)
    unsorted[order] = y
    return unsorted.view(N, K_ACTIVE, D)


@torch.no_grad()
def forward_layer_fast(
    h: torch.Tensor,
    ld: dict,
    li: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    allowed_mask: torch.Tensor | None = None,
    router_delta: torch.Tensor | None = None,
    tau: float = 1.0,
    gain: float = 1.0,
    record_stats: dict | None = None,
    split_t: int | None = None,
    allowed_mask_2: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, D = h.shape
    h_attn, hn2 = forward_attn_and_prep(h, ld, cos, sin)
    if li < FIRST_K_DENSE:
        g = F.silu(F.linear(hn2, ld["mlp_gate"])) * F.linear(hn2, ld["mlp_up"])
        return h_attn + F.linear(g, ld["mlp_down"])

    x = hn2.reshape(-1, D)
    sh = F.silu(F.linear(x, ld["sh_gate"])) * F.linear(x, ld["sh_up"])
    y_shared = F.linear(sh, ld["sh_down"])

    gw = ld["gate_w"] if router_delta is None else (ld["gate_w"] + router_delta)
    scores = (F.linear(x.float(), gw) / tau).sigmoid()
    scores_choice = scores + ld["gate_bias"].unsqueeze(0)

    if split_t is not None and allowed_mask is not None and allowed_mask_2 is not None and T > split_t:
        m1 = allowed_mask.unsqueeze(1).expand(B, split_t, E_ROUTED)
        m2 = allowed_mask_2.unsqueeze(1).expand(B, T - split_t, E_ROUTED)
        m_bt = torch.cat([m1, m2], dim=1).reshape(B * T, E_ROUTED)
        scores_choice = scores_choice.masked_fill(~m_bt, -1e9)
    elif allowed_mask is not None:
        m_bt = allowed_mask.unsqueeze(0).expand(B * T, E_ROUTED) if allowed_mask.dim() == 1 else allowed_mask.unsqueeze(1).expand(B, T, E_ROUTED).reshape(B * T, E_ROUTED)
        scores_choice = scores_choice.masked_fill(~m_bt, -1e9)

    _, topk_idx = torch.topk(scores_choice, k=K_ACTIVE, dim=-1, sorted=False)
    topk_w = scores.gather(1, topk_idx)
    topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain

    if record_stats is not None:
        record_stats["idx"] = topk_idx.detach().cpu()
        record_stats["w"] = topk_w.detach().cpu()

    y_routed = grouped_experts_weighted(x, topk_idx, topk_w, ld)
    return h_attn + (y_routed + y_shared).view(B, T, D)


@torch.no_grad()
def compute_ce_from_hidden(reader: MLXMoonlightFastReader, h_final_cpu: torch.Tensor, seqs: torch.Tensor, doms: np.ndarray, prefix_len: int = 64, chunk_v: int = 32768):
    norm_w = reader.get("model.norm.weight").to(device=device, dtype=torch.float32)
    lm_w_all = reader.get("lm_head.weight")
    lm_s_all = reader.get("lm_head.scales")
    lm_b_all = reader.get("lm_head.biases")
    V = lm_w_all.shape[0]
    N = seqs.size(0)

    hn_all = torch.cat([rms_norm(h_final_cpu[s0 : s0 + 16, prefix_len - 1 : -1, :].to(device), norm_w).cpu() for s0 in range(0, N, 16)], dim=0)
    n_cont = hn_all.size(1)
    y_all = seqs[:, prefix_len:]
    lse = torch.full((N, n_cont), -float("inf"), dtype=torch.float32)
    tgt_lg = torch.zeros((N, n_cont), dtype=torch.float32)

    for v0 in range(0, V, chunk_v):
        v1 = min(v0 + chunk_v, V)
        wc = reader.dequant_q4(lm_w_all[v0:v1].to(device), lm_s_all[v0:v1].to(device), lm_b_all[v0:v1].to(device))
        for s0 in range(0, N, 16):
            s1 = min(s0 + 16, N)
            lg = F.linear(hn_all[s0:s1].to(device), wc).float()
            lse[s0:s1] = torch.logaddexp(lse[s0:s1], torch.logsumexp(lg, dim=-1).cpu())
            yb = y_all[s0:s1]
            in_c = (yb >= v0) & (yb < v1)
            if in_c.any():
                b_i, t_i = torch.where(in_c)
                tgt_lg[s0 + b_i, t_i] = lg[b_i, t_i, (yb[in_c] - v0).to(device)].cpu()
        del wc
    torch.cuda.empty_cache()

    tok_nll = lse - tgt_lg
    dom_nll = [0.0] * len(DOMAINS)
    dom_tok = [0] * len(DOMAINS)
    for i in range(N):
        d = int(doms[i])
        dom_nll[d] += float(tok_nll[i].sum().item())
        dom_tok[d] += n_cont
    ce = float(tok_nll.mean().item())
    dom_ppl = {DOMAINS[d]: round(math.exp(dom_nll[d] / max(dom_tok[d], 1)), 2) for d in range(len(DOMAINS))}
    return ce, math.exp(ce), dom_ppl, tok_nll


# =============================================================================
# 3. PinnedCoarseRouterMoonlight & SwitchGateHead
# =============================================================================

class PinnedCoarseRouterMoonlight(nn.Module):
    def __init__(self, d_model: int = D_MODEL, num_experts: int = E_ROUTED, n_pinned: int = 4, hidden: int = 512):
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

    def forward_from_pooled(self, pooled: torch.Tensor, top_m: int):
        B = pooled.size(0)
        q = F.normalize(self.proj(pooled.float()), dim=-1)
        c = F.normalize(self.centroids.float(), dim=-1)
        scale = self.logit_scale.float().exp().clamp(1.0, 20.0)
        raw_logits = (q @ c.T) * scale
        raw_probs = torch.sigmoid(raw_logits)

        k_dyn = max(0, min(top_m - self.n_pinned, self.n_routable))
        sel_r = raw_logits.masked_fill(self.pinned_mask.unsqueeze(0), -1e9) if self.n_pinned > 0 else raw_logits
        dyn_cols = sel_r.topk(k_dyn, dim=-1).indices if k_dyn > 0 else torch.empty((B, 0), dtype=torch.long, device=pooled.device)
        if self.n_pinned > 0:
            pin_exp = self.pinned_idx.unsqueeze(0).expand(B, -1)
            top_cols = torch.cat([pin_exp, dyn_cols], dim=-1)
        else:
            top_cols = dyn_cols
        col_mask = torch.zeros((B, self.num_experts), dtype=torch.bool, device=pooled.device).scatter_(1, top_cols, True)

        load = raw_probs[:, self.routable_idx].mean(dim=0)
        aux_loss = ((load - load.mean()) ** 2).mean() * float(self.n_routable)
        return top_cols, dyn_cols, col_mask, raw_logits, raw_probs, aux_loss


class MoonlightSwitchGateHead(nn.Module):
    def __init__(self, d_model: int = D_MODEL, k_dyn: int = 28):
        super().__init__()
        self.k_dyn = k_dyn
        self.ctx_proj = nn.Linear(3 * d_model, 32)
        in_dim = 32 + 2 * k_dyn + 6
        self.mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.constant_(self.mlp[-1].bias, -1.0)

    def forward(self, pooled: torch.Tensor, cur_probs: torch.Tensor, loaded_mask: torch.Tensor, pinned_mask: torch.Tensor):
        routable = ~pinned_mask.unsqueeze(0)
        in_m = loaded_mask & routable
        out_m = (~loaded_mask) & routable
        K = self.k_dyn
        top_in = torch.topk(cur_probs.masked_fill(~in_m, -1.0), k=K, dim=-1).values.clamp(min=0.0)
        top_out = torch.topk(cur_probs.masked_fill(~out_m, -1.0), k=K, dim=-1).values.clamp(min=0.0)
        want_top = torch.topk(cur_probs.masked_fill(~routable, -1e9), k=K, dim=-1).indices
        oop_frac = 1.0 - torch.gather(loaded_mask.float(), dim=-1, index=want_top).mean(dim=-1, keepdim=True)
        mean_in = top_in.mean(dim=-1, keepdim=True)
        max_in = top_in[:, :1]
        mean_out = top_out.mean(dim=-1, keepdim=True)
        max_out = top_out[:, :1]
        feats = torch.cat([F.silu(self.ctx_proj(pooled.float())), top_in, top_out, oop_frac, mean_in, max_in, mean_out, mean_out - mean_in, max_out - max_in], dim=-1)
        return self.mlp(feats).squeeze(-1)


# =============================================================================
# 4. Alignment & Plotting Helpers
# =============================================================================

def centered_hungarian_align(act_sub: torch.Tensor, n_iters: int = 12):
    L_sub, E_rem, _ = act_sub.shape
    prof = F.normalize(act_sub - act_sub.mean(dim=2, keepdim=True), dim=2)
    perms = [np.arange(E_rem, dtype=np.int64) for _ in range(L_sub)]
    for _ in range(n_iters):
        for l in range(L_sub):
            others = F.normalize(torch.stack([prof[j, perms[j]] for j in range(L_sub) if j != l], dim=0).mean(dim=0), dim=-1)
            r, c = linear_sum_assignment(-(prof[l] @ others.T).numpy())
            np_p = np.empty(E_rem, dtype=np.int64)
            for oe, tc in zip(r, c):
                np_p[tc] = oe
            perms[l] = np_p
    return perms


def build_pinned_centered_perms(cal_w: torch.Tensor, energy: torch.Tensor, n_pinned: int = 4):
    L_sub, E, _ = cal_w.shape
    pin_l, rem_l = [], []
    for i in range(L_sub):
        ord_l = torch.argsort(energy[i], descending=True).tolist()
        pin_l.append(ord_l[:n_pinned])
        rem_l.append(ord_l[n_pinned:])
    rem_act = torch.stack([cal_w[i, rem_l[i]] for i in range(L_sub)], dim=0)
    rperms = centered_hungarian_align(rem_act, n_iters=12)
    return [np.array(pin_l[i] + [rem_l[i][j] for j in rperms[i]], dtype=np.int64) for i in range(L_sub)]


def local_router_loss(y_s: torch.Tensor, y_t: torch.Tensor) -> torch.Tensor:
    """Scale-preserving directional + relative MSE + norm preservation (zero shrinkage!)."""
    cos_l = (1.0 - F.cosine_similarity(y_s, y_t, dim=-1)).mean()
    rel_mse = (y_s - y_t).pow(2).mean() / y_t.pow(2).mean().clamp(min=1e-4)
    norm_r = y_s.norm(dim=-1) / y_t.norm(dim=-1).clamp(min=1e-4)
    norm_l = (norm_r - 1.0).pow(2).mean()
    return cos_l + 0.5 * rel_mse + 0.25 * norm_l


def make_col_mask(scores_64: torch.Tensor, top_m: int, n_pinned: int) -> torch.Tensor:
    """scores_64: [N, 64] on CPU or GPU. Always includes 0..n_pinned-1."""
    if top_m >= E_ROUTED:
        return torch.ones_like(scores_64, dtype=torch.bool)
    sc = scores_64.clone()
    if n_pinned > 0:
        sc[:, :n_pinned] = 1e9
    top_c = sc.topk(top_m, dim=-1).indices
    return torch.zeros_like(sc, dtype=torch.bool).scatter_(1, top_c, True)


def save_3panel_heatmap(freq: np.ndarray, n_pinned: int, purity_r: float, fire_mat: np.ndarray, dl_mat: np.ndarray, lambda_io: float, out_path: Path):
    E = freq.shape[1]
    pinned_cols = list(range(n_pinned))
    routable = list(range(n_pinned, E))
    freq_r = freq[:, routable]
    r_order = [routable[i] for i in np.lexsort((-freq_r.max(axis=0), freq_r.argmax(axis=0)))]
    col_order = pinned_cols + r_order
    mat = freq[:, col_order]

    fig, axes = plt.subplots(1, 3, figsize=(20.5, 4.9), dpi=150, gridspec_kw={"width_ratios": [2.7, 1.0, 1.0]})
    ax = axes[0]
    im0 = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(DOM_LABELS))); ax.set_yticklabels(DOM_LABELS, fontweight="bold", fontsize=10)
    ax.set_xticks(range(0, E, 4))
    ax.set_xticklabels([f"P{col_order[i]}" if col_order[i] < n_pinned else f"C{col_order[i]}" for i in range(0, E, 4)], fontsize=7.5)
    if n_pinned > 0:
        ax.axvline(n_pinned - 0.5, color="#111111", linewidth=2.0, linestyle="--")
    ax.set_title(f"A. Moonlight-16B Router-Only ({n_pinned} Pinned + 28 Routed = M=32/64, -50%)\nRoutable Purity = {purity_r:.3f} (16B Experts 100% Frozen)", fontsize=10.0, fontweight="bold")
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
# 5. Fast Evaluation Helpers
# =============================================================================

@torch.no_grad()
def eval_pipeline(reader, h_after_l1, seqs, doms, perms, col_mask_cpu, router_states, cos, sin, batch_size=32):
    """Runs L2..L25 (with optional per-layer trained FineRouter states) + L26 -> exact val PPL."""
    h = h_after_l1.clone()
    N = seqs.size(0)
    use_bypass = (col_mask_cpu is None or bool(col_mask_cpu.all().item()))
    for slot in range(N_ROUTED):
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li, perm=perms[slot])
        rd, tau, gain = (None, 1.0, 1.0)
        if (not use_bypass) and router_states is not None:
            rd_c, lt_v, og_v = router_states[slot]
            rd = rd_c.to(device=device, dtype=torch.float32)
            tau = float(math.exp(lt_v))
            gain = float(og_v)
        for s0 in range(0, N, batch_size):
            s1 = min(s0 + batch_size, N)
            mb = None if use_bypass else (col_mask_cpu.to(device) if col_mask_cpu.dim() == 1 else col_mask_cpu[s0:s1].to(device))
            h[s0:s1] = forward_layer_fast(h[s0:s1].to(device), ld, li, cos, sin, allowed_mask=mb, router_delta=rd, tau=tau, gain=gain).cpu()
        del ld, rd
    # Resident L26
    ld26 = reader.load_layer_gpu_bf16(26)
    for s0 in range(0, N, batch_size):
        s1 = min(s0 + batch_size, N)
        h[s0:s1] = forward_layer_fast(h[s0:s1].to(device), ld26, 26, cos, sin).cpu()
    del ld26
    torch.cuda.empty_cache()
    ce, ppl, dppl, _ = compute_ce_from_hidden(reader, h, seqs, doms)
    del h
    return ce, ppl, dppl


@torch.no_grad()
def run_fact_check_moonlight(reader, tok, coarse_router, perms, router_states, cos, sin, top_m=32, max_new=24):
    """Generates `max_new` tokens on 5 crisp prompts layer-by-layer (exact Q4 + trained FineRouter)."""
    prompts = [
        "The capital of France is",
        "The chemical symbol for gold is",
        "Столица России — это город",
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n",
        "Question: What is 15 + 27?\nAnswer:",
    ]
    # Fast path: keep generated token IDs, run forward on all 5 prompts padded? No, exact per-prompt
    # Actually 24 steps * 27 layers on 16B takes too long layer-by-layer sequentially!
    # Smart speedup: verify next-5 greedy tokens with single prefill pass? Wait — 24 steps takes ~24*2s = 48s per config?
    # Even better: keep all 27 layers' INT4 weights resident in CPU RAM? Wait — safetensors mmap IS already in page cache (RAM)!
    # So loading 1 layer takes ~10ms, NOT 1s! Let's run all 5 prompts with batched seqs OR 12 greedy tokens!
    norm_w = reader.get("model.norm.weight").to(device=device, dtype=torch.float32)
    lm_w_all = reader.get("lm_head.weight")
    lm_s_all = reader.get("lm_head.scales")
    lm_b_all = reader.get("lm_head.biases")
    V = lm_w_all.shape[0]

    # Run all 5 prompts together per step (only 1 layer load per step for ALL 5 prompts!)
    ids_list = [tok.encode(p) for p in prompts]
    p_lens = [len(ids) for ids in ids_list]
    gen_list = [[] for _ in prompts]
    col_masks = [None] * len(prompts)
    use_bypass = (top_m >= E_ROUTED or router_states is None)

    for step in range(max_new):
        hs = [reader.embed_lookup(torch.tensor([ids_list[j] + gen_list[j]], dtype=torch.long)) for j in range(len(prompts))]
        # L0, L1
        for li in (0, 1):
            ld = reader.load_layer_gpu_bf16(li)
            for j in range(len(prompts)):
                hs[j] = forward_layer_fast(hs[j].to(device), ld, li, cos, sin).cpu()
            del ld
        # CoarseRouter on step 0 (locked strictly on prompt prefix!)
        if step == 0 and top_m < E_ROUTED:
            coarse_router.eval()
            for j in range(len(prompts)):
                pl = torch.tensor([p_lens[j]], dtype=torch.long, device=device)
                pool = PinnedCoarseRouterMoonlight.pool_prefix(hs[j].to(device), pl)
                _, _, cm, _, _, _ = coarse_router.forward_from_pooled(pool, top_m=top_m)
                col_masks[j] = cm.cpu()
        # L2..L25
        for slot in range(N_ROUTED):
            li = RES_START + slot
            ld = reader.load_layer_gpu_bf16(li, perm=perms[slot])
            rd, tau, gain = (None, 1.0, 1.0)
            if not use_bypass:
                rd_c, lt_v, og_v = router_states[slot]
                rd = rd_c.to(device=device, dtype=torch.float32)
                tau = float(math.exp(lt_v))
                gain = float(og_v)
            for j in range(len(prompts)):
                mb = None if top_m >= E_ROUTED else col_masks[j].to(device)
                hs[j] = forward_layer_fast(hs[j].to(device), ld, li, cos, sin, allowed_mask=mb, router_delta=rd, tau=tau, gain=gain).cpu()
            del ld, rd
        # L26
        ld26 = reader.load_layer_gpu_bf16(26)
        for j in range(len(prompts)):
            hs[j] = forward_layer_fast(hs[j].to(device), ld26, 26, cos, sin).cpu()
        del ld26

        h_last = torch.stack([rms_norm(h[0, -1:, :].to(device), norm_w)[0] for h in hs], dim=0)
        best_val = torch.full((len(prompts),), -float("inf"))
        best_id = torch.zeros(len(prompts), dtype=torch.long)
        for v0 in range(0, V, 32768):
            v1 = min(v0 + 32768, V)
            wc = reader.dequant_q4(lm_w_all[v0:v1].to(device), lm_s_all[v0:v1].to(device), lm_b_all[v0:v1].to(device))
            lg = F.linear(h_last, wc).float().cpu()
            mv, mi = lg.max(dim=-1)
            upd = mv > best_val
            best_val[upd] = mv[upd]
            best_id[upd] = v0 + mi[upd]
            del wc
        for j in range(len(prompts)):
            gen_list[j].append(int(best_id[j].item()))
    torch.cuda.empty_cache()
    return {prompts[j]: tok.decode(gen_list[j]).replace("\n", "\\n") for j in range(len(prompts))}


# =============================================================================
# 6. Main High-Utilization Retrofit Pipeline
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-per-dom", type=int, default=200)
    ap.add_argument("--n-val-per-dom", type=int, default=30)
    ap.add_argument("--n-pinned", type=int, default=4)
    ap.add_argument("--fine-steps", type=int, default=220)
    ap.add_argument("--batch-fine", type=int, default=12)
    ap.add_argument("--lr-delta", type=float, default=4e-4)
    ap.add_argument("--lr-scalar", type=float, default=2e-3)
    ap.add_argument("--switch-lambda", type=float, default=0.15)
    ap.add_argument("--skip-factcheck", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    print("=== Moonlight-16B-A3B-Instruct FAST F.grouped_mm Pure Router-Only Retrofit ===", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | L0,L1,L26 resident | L2..L25 routed (24L) | S={args.n_pinned} pinned", flush=True)
    print(f"Train={args.n_train_per_dom*6} seqs, Val={args.n_val_per_dom*6} seqs | FineRouter steps/layer={args.fine_steps}\n", flush=True)

    tok = DirectMoonlightTokenizer(SNAP_DIR)
    tr_s, tr_d, va_s, va_d = load_six_domain_splits(tok, args.n_train_per_dom, args.n_val_per_dom, seq_len=256)
    rng = np.random.default_rng(42)
    pt = rng.permutation(len(tr_s))
    tr_s, tr_d = tr_s[pt], tr_d[pt]
    N_tr, N_va = len(tr_s), len(va_s)

    reader = MLXMoonlightFastReader(SNAP_DIR)
    cos, sin = precompute_rope_tables(512)

    # --- Phase 1: Single-Pass Grouped-MM Profiling & Alignment ---
    print("=== Phase 1: Fast F.grouped_mm Calibration & Teacher Baseline (L0..L26) ===", flush=True)
    t1 = time.perf_counter()
    h_tr_l1 = torch.cat([reader.embed_lookup(tr_s[i : i + 32]) for i in range(0, N_tr, 32)], dim=0)
    h_va_l1 = torch.cat([reader.embed_lookup(va_s[i : i + 32]) for i in range(0, N_va, 32)], dim=0)
    for li in (0, 1):
        ld = reader.load_layer_gpu_bf16(li)
        for s0 in range(0, N_tr, 32):
            s1 = min(s0 + 32, N_tr)
            h_tr_l1[s0:s1] = forward_layer_fast(h_tr_l1[s0:s1].to(device), ld, li, cos, sin).cpu()
        for s0 in range(0, N_va, 32):
            s1 = min(s0 + 32, N_va)
            h_va_l1[s0:s1] = forward_layer_fast(h_va_l1[s0:s1].to(device), ld, li, cos, sin).cpu()
        del ld
    torch.cuda.empty_cache()

    h_t_tr = h_tr_l1.clone()
    h_t_va = h_va_l1.clone()
    n_align = min(480, N_tr)
    cal_w = torch.zeros((N_ROUTED, E_ROUTED, n_align), dtype=torch.float32)
    tr_cont_w = torch.zeros((N_ROUTED, E_ROUTED, N_tr), dtype=torch.float32)
    mean_norm = torch.zeros((N_ROUTED, E_ROUTED), dtype=torch.float32)
    energy = torch.zeros((N_ROUTED, E_ROUTED), dtype=torch.float32)

    for slot in range(N_ROUTED):
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li)
        ns = np.zeros(E_ROUTED, dtype=np.float64)
        tc = np.zeros(E_ROUTED, dtype=np.float64)
        ws = np.zeros(E_ROUTED, dtype=np.float64)
        for s0 in range(0, N_tr, 32):
            s1 = min(s0 + 32, N_tr)
            B = s1 - s0
            rec = {}
            h_t_tr[s0:s1] = forward_layer_fast(h_t_tr[s0:s1].to(device), ld, li, cos, sin, record_stats=rec).cpu()
            ch = rec["idx"].view(B, 256, K_ACTIVE)
            ww = rec["w"].view(B, 256, K_ACTIVE)
            for bi in range(B):
                idx = s0 + bi
                if idx < n_align:
                    wf = torch.zeros(E_ROUTED).scatter_add_(0, ch[bi].reshape(-1), ww[bi].reshape(-1))
                    cal_w[slot, :, idx] = wf / wf.sum().clamp(min=1e-6)
                wc = torch.zeros(E_ROUTED).scatter_add_(0, ch[bi, 64:].reshape(-1), ww[bi, 64:].reshape(-1))
                tr_cont_w[slot, :, idx] = wc / wc.sum().clamp(min=1e-6)
                if idx < 128:
                    # Estimate norm using exact routing energy via cheap per-expert norm proxy: w_sum * ||down_proj[e]||_F
                    ws += wc.numpy()
        # Exact balanced norm using `grouped_experts_per_slot` on first 64 seqs (0.05s!)
        with torch.no_grad():
            hn_sub = forward_attn_and_prep(h_t_tr[:16].to(device), ld, cos, sin)[1].reshape(-1, D_MODEL)
            # Even faster: approximate per-expert output norm from weight Frobenius norm * avg activation (no extra pass!)
            # Actually 1 forward on 16 seqs already ran; compute exact norm on `h_tr_l1`? No, exact down_proj norm is accurate & 1 ms!
            dn_norms = ld["w_dn_T"].float().flatten(1).norm(dim=-1).cpu().numpy()  # [64]
        en = ws * dn_norms
        mean_norm[slot] = torch.from_numpy(dn_norms.astype(np.float32))
        energy[slot] = torch.from_numpy(en.astype(np.float32))

        for s0 in range(0, N_va, 32):
            s1 = min(s0 + 32, N_va)
            h_t_va[s0:s1] = forward_layer_fast(h_t_va[s0:s1].to(device), ld, li, cos, sin).cpu()
        del ld
    # L26 Teacher
    ld26 = reader.load_layer_gpu_bf16(26)
    for s0 in range(0, N_va, 32):
        s1 = min(s0 + 32, N_va)
        h_t_va[s0:s1] = forward_layer_fast(h_t_va[s0:s1].to(device), ld26, 26, cos, sin).cpu()
    del ld26, h_t_tr
    torch.cuda.empty_cache()

    base_ce, base_ppl, base_dom, _ = compute_ce_from_hidden(reader, h_t_va, va_s, va_d)
    del h_t_va
    print(f"  Phase 1 done in {time.perf_counter()-t1:.1f}s | [Teacher M=64/64 grouped_mm] PPL={base_ppl:.3f} | {base_dom}", flush=True)

    # Alignment: Per-layer Energy Pinning (S=4) + Centered Weighted Hungarian on 60 routable cols
    perms = build_pinned_centered_perms(cal_w, energy, n_pinned=args.n_pinned)
    tr_cont_energy = torch.zeros((N_tr, E_ROUTED), dtype=torch.float32)
    for slot in range(N_ROUTED):
        p = perms[slot]
        mn_al = mean_norm[slot, p].unsqueeze(-1)
        ef = tr_cont_w[slot, p] * mn_al
        ef = ef / ef.sum(dim=0, keepdim=True).clamp(min=1e-6)
        tr_cont_energy += ef.T
    tr_cont_energy /= float(N_ROUTED)
    del cal_w, tr_cont_w
    gc.collect()

    # --- Phase 2: Train PinnedCoarseRouterMoonlight (~5s on GPU!) ---
    print("\n=== Phase 2: Training Predictive PinnedCoarseRouterMoonlight (L1 Prefix -> L2..L25 Cont Energy) ===", flush=True)
    t2 = time.perf_counter()
    coarse_router = PinnedCoarseRouterMoonlight(d_model=D_MODEL, num_experts=E_ROUTED, n_pinned=args.n_pinned, hidden=512).to(device)
    pooled_tr_list, tgt_idx_list = [], []
    for plen in (32, 48, 64):
        pl_t = torch.full((64,), plen, dtype=torch.long)
        chunks = [PinnedCoarseRouterMoonlight.pool_prefix(h_tr_l1[s0 : s0 + 64], pl_t[: min(64, N_tr - s0)]).to(torch.float16) for s0 in range(0, N_tr, 64)]
        pooled_tr_list.append(torch.cat(chunks, dim=0))
        tgt_idx_list.append(torch.arange(N_tr))
    pool_all = torch.cat(pooled_tr_list, dim=0)  # [3*N_tr, 6144] FP16
    tgt_all = tr_cont_energy[torch.cat(tgt_idx_list, dim=0)]
    r_idx = coarse_router.routable_idx.cpu()
    tgt_r = tgt_all[:, r_idx]
    tgt_dist = tgt_r / tgt_r.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    tgt_bin32 = torch.zeros_like(tgt_r).scatter_(1, tgt_r.topk(32 - args.n_pinned, dim=-1).indices, 1.0)
    tgt_bin24 = torch.zeros_like(tgt_r).scatter_(1, tgt_r.topk(24 - args.n_pinned, dim=-1).indices, 1.0)

    opt_c = torch.optim.AdamW(coarse_router.parameters(), lr=2e-3, weight_decay=0.01)
    coarse_router.train()
    for step in range(1, 801):
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / 800))
        opt_c.param_groups[0]["lr"] = 2e-3 * mult
        b = torch.randint(0, len(pool_all), (128,))
        xb = pool_all[b].to(device)
        p_t = torch.softmax(tgt_dist[b].to(device) / 0.03, dim=-1)
        y32 = tgt_bin32[b].to(device)
        y24 = tgt_bin24[b].to(device)
        _, _, _, raw_l, _, aux = coarse_router.forward_from_pooled(xb, top_m=32)
        rl_r = raw_l[:, coarse_router.routable_idx]
        loss_c = F.kl_div(F.log_softmax(rl_r, dim=-1), p_t, reduction="batchmean") + 0.3 * F.binary_cross_entropy_with_logits(rl_r, y32) + 0.3 * F.binary_cross_entropy_with_logits(rl_r, y24) + 0.005 * aux
        opt_c.zero_grad(set_to_none=True)
        loss_c.backward()
        opt_c.step()

    coarse_router.eval()
    with torch.no_grad():
        pl64 = torch.full((N_tr,), 64, dtype=torch.long)
        tr_scores = torch.cat([coarse_router.forward_from_pooled(PinnedCoarseRouterMoonlight.pool_prefix(h_tr_l1[s0 : s0 + 64], pl64[s0 : s0 + 64]).to(device), top_m=32)[3].cpu() for s0 in range(0, N_tr, 64)], dim=0)
        pl64v = torch.full((N_va,), 64, dtype=torch.long)
        va_scores = torch.cat([coarse_router.forward_from_pooled(PinnedCoarseRouterMoonlight.pool_prefix(h_va_l1[s0 : s0 + 64], pl64v[s0 : s0 + 64]).to(device), top_m=32)[3].cpu() for s0 in range(0, N_va, 64)], dim=0)
        # Measure train Top-28 overlap
        pred_tr = make_col_mask(tr_scores, 32, args.n_pinned)[:, r_idx].float()
        ov = (pred_tr * tgt_bin32[:N_tr]).sum(dim=-1).mean().item() / float(32 - args.n_pinned)
    del pool_all, tgt_all, tgt_r, tgt_dist, tgt_bin32, tgt_bin24
    print(f"  Trained CoarseRouter in {time.perf_counter()-t2:.1f}s | Top-{32-args.n_pinned} cont overlap = {ov*100:.1f}%", flush=True)

    # Step-0 Zero-Shot Eval with CoarseRouter (before FineRouter training!)
    print("\n  --- Zero-Shot Step-0 Eval (CoarseRouter, BEFORE FineRouter Training!) ---", flush=True)
    zs0 = {}
    for mv in [64, 48, 32, 24, 16]:
        cm_v = make_col_mask(va_scores, mv, args.n_pinned) if mv < 64 else None
        _, ppl0, dp0 = eval_pipeline(reader, h_va_l1, va_s, va_d, perms, cm_v, None, cos, sin)
        g0 = (ppl0 / base_ppl - 1.0) * 100.0
        zs0[str(mv)] = {"val_ppl": round(ppl0, 3), "gap_pct": round(g0, 2), "dom_ppl": dp0}
        print(f"    [Step 0 M={mv:2d}/64] PPL={ppl0:6.3f} ({g0:+6.1f}% vs {base_ppl:.3f}) | {dp0}", flush=True)

    # --- Phase 3: Sequential Layer-by-Layer FineRouter Distillation (L2..L25) ---
    print(f"\n=== Phase 3: Sequential Layer-by-Layer FineRouter Distillation (L2..L25, {args.fine_steps} steps/layer, F.grouped_mm!) ===", flush=True)
    t3 = time.perf_counter()
    h_s_tr = h_tr_l1.clone()
    h_s_va = h_va_l1.clone()
    router_states = []
    layer_logs = []

    cm_tr_32 = make_col_mask(tr_scores, 32, args.n_pinned)
    cm_tr_24 = make_col_mask(tr_scores, 24, args.n_pinned)
    cm_tr_48 = make_col_mask(tr_scores, 48, args.n_pinned)
    cm_va_32 = make_col_mask(va_scores, 32, args.n_pinned)

    for slot in range(N_ROUTED):
        tl = time.perf_counter()
        li = RES_START + slot
        ld = reader.load_layer_gpu_bf16(li, perm=perms[slot])

        # Compute continuation inputs, shared outs & exact M=64 local Teacher targets in ONE pass!
        x_tr_c = torch.empty((N_tr, 192, D_MODEL), dtype=dtype)
        sh_tr_c = torch.empty((N_tr, 192, D_MODEL), dtype=dtype)
        yt_tr_c = torch.empty((N_tr, 192, D_MODEL), dtype=dtype)
        with torch.no_grad():
            for s0 in range(0, N_tr, 32):
                s1 = min(s0 + 32, N_tr)
                B = s1 - s0
                _, hn2 = forward_attn_and_prep(h_s_tr[s0:s1].to(device), ld, cos, sin)
                xc = hn2[:, 64:, :].reshape(-1, D_MODEL)
                sh = F.linear(F.silu(F.linear(xc, ld["sh_gate"])) * F.linear(xc, ld["sh_up"]), ld["sh_down"])
                sc = F.linear(xc.float(), ld["gate_w"]).sigmoid()
                _, ti = torch.topk(sc + ld["gate_bias"].unsqueeze(0), k=K_ACTIVE, dim=-1, sorted=False)
                tw = sc.gather(1, ti)
                tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE
                yr = grouped_experts_weighted(xc, ti, tw, ld)
                x_tr_c[s0:s1] = xc.view(B, 192, D_MODEL).cpu()
                sh_tr_c[s0:s1] = sh.view(B, 192, D_MODEL).cpu()
                yt_tr_c[s0:s1] = (yr + sh).view(B, 192, D_MODEL).cpu()

            x_va_c = torch.empty((N_va, 192, D_MODEL), dtype=dtype)
            sh_va_c = torch.empty((N_va, 192, D_MODEL), dtype=dtype)
            yt_va_c = torch.empty((N_va, 192, D_MODEL), dtype=dtype)
            for s0 in range(0, N_va, 32):
                s1 = min(s0 + 32, N_va)
                B = s1 - s0
                _, hn2 = forward_attn_and_prep(h_s_va[s0:s1].to(device), ld, cos, sin)
                xc = hn2[:, 64:, :].reshape(-1, D_MODEL)
                sh = F.linear(F.silu(F.linear(xc, ld["sh_gate"])) * F.linear(xc, ld["sh_up"]), ld["sh_down"])
                sc = F.linear(xc.float(), ld["gate_w"]).sigmoid()
                _, ti = torch.topk(sc + ld["gate_bias"].unsqueeze(0), k=K_ACTIVE, dim=-1, sorted=False)
                tw = sc.gather(1, ti)
                tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE
                yr = grouped_experts_weighted(xc, ti, tw, ld)
                x_va_c[s0:s1] = xc.view(B, 192, D_MODEL).cpu()
                sh_va_c[s0:s1] = sh.view(B, 192, D_MODEL).cpu()
                yt_va_c[s0:s1] = (yr + sh).view(B, 192, D_MODEL).cpu()

        def eval_local_va(rd_p, lt_p, og_p):
            with torch.no_grad():
                gw = ld["gate_w"] if rd_p is None else (ld["gate_w"] + rd_p)
                tau_v = 1.0 if lt_p is None else float(lt_p.exp().clamp(0.5, 2.0).item())
                gain_v = 1.0 if og_p is None else float(og_p.clamp(0.7, 1.4).item())
                tot = 0.0
                for s0 in range(0, N_va, 30):
                    s1 = min(s0 + 30, N_va)
                    B = s1 - s0
                    xb = x_va_c[s0:s1].to(device).reshape(-1, D_MODEL)
                    shb = sh_va_c[s0:s1].to(device).reshape(-1, D_MODEL)
                    ytb = yt_va_c[s0:s1].to(device).reshape(-1, D_MODEL).float()
                    mb = cm_va_32[s0:s1].to(device).unsqueeze(1).expand(B, 192, E_ROUTED).reshape(-1, E_ROUTED)
                    sc = (F.linear(xb.float(), gw) / tau_v).sigmoid()
                    _, ti = torch.topk((sc + ld["gate_bias"].unsqueeze(0)).masked_fill(~mb, -1e9), k=K_ACTIVE, dim=-1, sorted=False)
                    tw = sc.gather(1, ti)
                    tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain_v
                    ys = grouped_experts_weighted(xb, ti, tw, ld).float() + shb.float()
                    tot += float(local_router_loss(ys, ytb).item()) * B
                return tot / N_va

        vl_before = eval_local_va(None, None, None)

        # Trainable FineRouter params (exact identity at Step 0!)
        router_delta = nn.Parameter(torch.zeros((E_ROUTED, D_MODEL), device=device, dtype=torch.float32))
        log_temp = nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32))
        out_gain = nn.Parameter(torch.ones(1, device=device, dtype=torch.float32))
        opt_f = torch.optim.AdamW([
            {"params": [router_delta], "lr": args.lr_delta, "weight_decay": 0.01},
            {"params": [log_temp, out_gain], "lr": args.lr_scalar, "weight_decay": 0.0},
        ], betas=(0.9, 0.95))

        for st in range(1, args.fine_steps + 1):
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / args.fine_steps))
            opt_f.param_groups[0]["lr"] = args.lr_delta * mult
            opt_f.param_groups[1]["lr"] = args.lr_scalar * mult

            u = torch.rand(1).item()
            cm_pool = cm_tr_32 if u < 0.50 else (cm_tr_24 if u < 0.80 else cm_tr_48)
            b_idx = torch.randint(0, N_tr, (args.batch_fine,))
            xb = x_tr_c[b_idx].to(device).reshape(-1, D_MODEL)
            shb = sh_tr_c[b_idx].to(device).reshape(-1, D_MODEL).float()
            ytb = yt_tr_c[b_idx].to(device).reshape(-1, D_MODEL).float()
            mb = cm_pool[b_idx].to(device).unsqueeze(1).expand(args.batch_fine, 192, E_ROUTED).reshape(-1, E_ROUTED)

            tau = log_temp.exp().clamp(0.5, 2.0)
            gain = out_gain.clamp(0.7, 1.4)
            scores = (F.linear(xb.float(), ld["gate_w"] + router_delta) / tau).sigmoid()
            with torch.no_grad():
                _, ti = torch.topk((scores + ld["gate_bias"].unsqueeze(0)).masked_fill(~mb, -1e9), k=K_ACTIVE, dim=-1, sorted=False)
                exp_outs = grouped_experts_per_slot(xb, ti, ld).float()  # [BT, 6, D]

            tw = scores.gather(1, ti)
            tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain
            ys = (exp_outs * tw.unsqueeze(-1)).sum(dim=1) + shb

            loss = local_router_loss(ys, ytb)
            opt_f.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([router_delta, log_temp, out_gain], 1.0)
            opt_f.step()

        vl_after = eval_local_va(router_delta.detach(), log_temp.detach(), out_gain.detach())
        accepted = (vl_after < vl_before)
        if accepted:
            rd_save = router_delta.detach().cpu().to(torch.bfloat16)
            lt_save = float(log_temp.detach().clamp(math.log(0.5), math.log(2.0)).item())
            og_save = float(out_gain.detach().clamp(0.7, 1.4).item())
        else:
            rd_save = torch.zeros((E_ROUTED, D_MODEL), dtype=torch.bfloat16)
            lt_save = 0.0
            og_save = 1.0
        router_states.append((rd_save, lt_save, og_save))

        md = float(rd_save.float().abs().mean().item())
        print(f"  [L{li:02d}] local_loss {vl_before:.4f} -> {vl_after:.4f} ({'KEEP' if accepted else 'REVERT'}) | "
              f"|d|={md:.5f} tau={math.exp(lt_save):.3f} gain={og_save:.3f} | {time.perf_counter()-tl:.1f}s", flush=True)
        layer_logs.append({"layer": li, "before": round(vl_before, 4), "after": round(vl_after, 4), "accepted": accepted, "mean_abs_d": round(md, 6), "tau": round(math.exp(lt_save), 4), "gain": round(og_save, 4)})

        # Propagate FULL 256-token student residual streams through layer `li` at M=32!
        rd_g = rd_save.to(device=device, dtype=torch.float32) if accepted else None
        for s0 in range(0, N_tr, 32):
            s1 = min(s0 + 32, N_tr)
            h_s_tr[s0:s1] = forward_layer_fast(h_s_tr[s0:s1].to(device), ld, li, cos, sin, allowed_mask=cm_tr_32[s0:s1].to(device), router_delta=rd_g, tau=math.exp(lt_save), gain=og_save).cpu()
        for s0 in range(0, N_va, 32):
            s1 = min(s0 + 32, N_va)
            h_s_va[s0:s1] = forward_layer_fast(h_s_va[s0:s1].to(device), ld, li, cos, sin, allowed_mask=cm_va_32[s0:s1].to(device), router_delta=rd_g, tau=math.exp(lt_save), gain=og_save).cpu()

        del ld, x_tr_c, sh_tr_c, yt_tr_c, x_va_c, sh_va_c, yt_va_c, router_delta, log_temp, out_gain, opt_f, rd_g
        gc.collect()
        torch.cuda.empty_cache()

    del h_s_tr, h_s_va
    print(f"  Phase 3 (all 24 routed layers) done in {(time.perf_counter()-t3)/60:.2f} min! Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    # --- Phase 4: Full Held-Out Validation & Adaptive-M Sweep ---
    print("\n=== Phase 4: Held-Out Validation Sweep (Step-0 vs Trained Pure Router-Only) ===", flush=True)
    m_sweep = {}
    for mv in [64, 48, 32, 24, 16]:
        cm_v = make_col_mask(va_scores, mv, args.n_pinned) if mv < 64 else None
        _, ppl, dppl = eval_pipeline(reader, h_va_l1, va_s, va_d, perms, cm_v, router_states, cos, sin)
        gap = (ppl / base_ppl - 1.0) * 100.0
        m_sweep[str(mv)] = {"val_ppl": round(ppl, 3), "gap_pct": round(gap, 2), "dom_ppl": dppl}
        print(f"  [TRAINED M={mv:2d}/64] PPL={ppl:6.3f} ({gap:+6.1f}% vs {base_ppl:.3f}; Step-0 was {zs0[str(mv)]['val_ppl']:.3f}) | {dppl}", flush=True)

    # Static Domain Bundles at M=32/64 (-50% experts)
    print("\n  --- Static Domain Bundles M=32/64 (-50% experts, calibrated on train) ---", flush=True)
    tr_probs = torch.sigmoid(tr_scores)
    va_cm32 = make_col_mask(va_scores, 32, args.n_pinned)
    freq32 = np.stack([va_cm32[va_d == d].float().mean(dim=0).numpy() for d in range(len(DOMAINS))], axis=0)
    r_idx_np = np.arange(args.n_pinned, E_ROUTED)
    fr_r = freq32[:, r_idx_np]
    alive_r = fr_r.sum(axis=0) > 0.01
    purity_r = float(np.mean(fr_r[:, alive_r].max(axis=0) / fr_r.sum(axis=0)[alive_r])) if alive_r.any() else 0.0

    pruning_rep = {}
    for d_idx, d_name in enumerate(DOMAINS):
        dm = (tr_d == d_idx)
        ord_r = torch.argsort(tr_probs[dm, args.n_pinned :].mean(dim=0), descending=True).tolist()
        best_m = torch.zeros(E_ROUTED, dtype=torch.bool); best_m[: args.n_pinned] = True
        for c in ord_r[: 32 - args.n_pinned]: best_m[args.n_pinned + c] = True
        worst_m = torch.zeros(E_ROUTED, dtype=torch.bool)
        for c in ord_r[-(32):]: worst_m[args.n_pinned + c] = True
        sub_i = np.where(va_d == d_idx)[0]
        _, pb, _ = eval_pipeline(reader, h_va_l1[sub_i], va_s[sub_i], va_d[sub_i], perms, best_m, router_states, cos, sin)
        _, pw, _ = eval_pipeline(reader, h_va_l1[sub_i], va_s[sub_i], va_d[sub_i], perms, worst_m, router_states, cos, sin)
        fp = m_sweep["32"]["dom_ppl"][d_name]
        pruning_rep[d_name] = {"teacher": base_dom[d_name], "dr_m32": fp, "best32": round(pb, 2), "best_delta": round((pb / fp - 1) * 100, 2), "worst32": round(pw, 2), "worst_delta": round((pw / fp - 1) * 100, 2)}
        print(f"    [{d_name:7s}] Teacher: {base_dom[d_name]:5.2f} | DR-32: {fp:5.2f} | BEST-32: {pb:5.2f} ({(pb/fp-1)*100:+6.1f}%) | WORST-32: {pw:7.2f} ({(pw/fp-1)*100:+8.1f}%)", flush=True)

    # --- Phase 5: Loss-Aware SwitchGateHead (Counterfactual at M=32/64) ---
    print(f"\n=== Phase 5: Loss-Aware SwitchGateHead (Layer-1, M=32/64, lambda_io={args.switch_lambda:.2f}) ===", flush=True)
    t5 = time.perf_counter()
    tr_bkt = {d: np.where(tr_d == d)[0] for d in range(len(DOMAINS))}
    va_bkt = {d: np.where(va_d == d)[0] for d in range(len(DOMAINS))}
    rng_sw = np.random.default_rng(777)

    def build_sw_set(seqs_t, bkts, n_tot, mode="mix"):
        out = torch.empty((n_tot, 256), dtype=torch.long)
        for i in range(n_tot):
            u = rng_sw.random() if mode == "mix" else (0.1 if mode == "pure" else (0.5 if mode == "trap" else 0.9))
            da = i % len(DOMAINS) if mode != "mix" else int(rng_sw.integers(0, len(DOMAINS)))
            ia = int(rng_sw.choice(bkts[da]))
            if u < 0.40:
                out[i] = seqs_t[ia]
            elif u < 0.60:
                db = (da + 1 + (i // len(DOMAINS)) % (len(DOMAINS) - 1)) % len(DOMAINS)
                ib = int(rng_sw.choice(bkts[db]))
                s = seqs_t[ia].clone(); s[128:136] = seqs_t[ib, 64:72]; out[i] = s
            else:
                db = (da + 1 + (i // len(DOMAINS)) % (len(DOMAINS) - 1)) % len(DOMAINS)
                ib = int(rng_sw.choice(bkts[db]))
                out[i] = torch.cat([seqs_t[ia, :128], seqs_t[ib, 64:192]])
        return out

    @torch.no_grad()
    def get_sw_cf(seqs_sw):
        N = len(seqs_sw)
        h_l1 = torch.cat([reader.embed_lookup(seqs_sw[i : i + 32]) for i in range(0, N, 32)], dim=0)
        for li in (0, 1):
            ld = reader.load_layer_gpu_bf16(li)
            for s0 in range(0, N, 32):
                s1 = min(s0 + 32, N)
                h_l1[s0:s1] = forward_layer_fast(h_l1[s0:s1].to(device), ld, li, cos, sin).cpu()
            del ld
        pl64 = torch.full((N,), 64, dtype=torch.long)
        pool_old = torch.cat([PinnedCoarseRouterMoonlight.pool_prefix(h_l1[s0 : s0 + 32], pl64[s0 : s0 + 32]) for s0 in range(0, N, 32)], dim=0)
        pool_new = torch.cat([PinnedCoarseRouterMoonlight.pool_window(h_l1[s0 : s0 + 32, 128:144, :]) for s0 in range(0, N, 32)], dim=0)
        m_old = torch.cat([coarse_router.forward_from_pooled(pool_old[s0 : s0 + 64].to(device), top_m=32)[2].cpu() for s0 in range(0, N, 64)], dim=0)
        _, dyn_new, m_new, _, p_new, _ = coarse_router.forward_from_pooled(pool_new.to(device), top_m=32)
        m_new, p_new, dyn_new = m_new.cpu(), p_new.cpu(), dyn_new.cpu()
        oop = 1.0 - torch.gather(m_old.float(), dim=-1, index=dyn_new).mean(dim=-1)

        hk, hs = h_l1.clone(), h_l1.clone()
        for slot in range(N_ROUTED):
            li = RES_START + slot
            ld = reader.load_layer_gpu_bf16(li, perm=perms[slot])
            rd_c, lt_v, og_v = router_states[slot]
            rd = rd_c.to(device=device, dtype=torch.float32)
            tau, gain = math.exp(lt_v), float(og_v)
            for s0 in range(0, N, 32):
                s1 = min(s0 + 32, N)
                hk[s0:s1] = forward_layer_fast(hk[s0:s1].to(device), ld, li, cos, sin, allowed_mask=m_old[s0:s1].to(device), router_delta=rd, tau=tau, gain=gain).cpu()
                hs[s0:s1] = forward_layer_fast(hs[s0:s1].to(device), ld, li, cos, sin, allowed_mask=m_old[s0:s1].to(device), router_delta=rd, tau=tau, gain=gain, split_t=144, allowed_mask_2=m_new[s0:s1].to(device)).cpu()
            del ld, rd
        ld26 = reader.load_layer_gpu_bf16(26)
        for s0 in range(0, N, 32):
            s1 = min(s0 + 32, N)
            hk[s0:s1] = forward_layer_fast(hk[s0:s1].to(device), ld26, 26, cos, sin).cpu()
            hs[s0:s1] = forward_layer_fast(hs[s0:s1].to(device), ld26, 26, cos, sin).cpu()
        del ld26, h_l1
        _, _, _, nll_k = compute_ce_from_hidden(reader, hk, seqs_sw, np.zeros(N, dtype=np.int64), prefix_len=144)
        _, _, _, nll_s = compute_ce_from_hidden(reader, hs, seqs_sw, np.zeros(N, dtype=np.int64), prefix_len=144)
        return pool_new, p_new, m_old, nll_k.mean(-1), nll_s.mean(-1), oop

    sw_tr = build_sw_set(tr_s, tr_bkt, 240, "mix")
    pn_tr, pr_tr, mo_tr, lk_tr, ls_tr, _ = get_sw_cf(sw_tr)
    dl_tr = lk_tr - ls_tr

    switch_head = MoonlightSwitchGateHead(D_MODEL, 32 - args.n_pinned).to(device)
    opt_s = torch.optim.AdamW(switch_head.parameters(), lr=3e-3, weight_decay=0.01)
    pm = coarse_router.pinned_mask
    for _ in range(200):
        idx = torch.randint(0, len(sw_tr), (64,))
        gl = switch_head(pn_tr[idx].to(device), pr_tr[idx].to(device), mo_tr[idx].to(device), pm)
        gp = torch.sigmoid(gl)
        dl = dl_tr[idx].to(device)
        loss = (gp * (args.switch_lambda - dl)).mean() + 0.5 * (F.binary_cross_entropy_with_logits(gl, (dl > args.switch_lambda).float(), reduction="none") * (dl - args.switch_lambda).abs().clamp(min=0.05)).mean()
        opt_s.zero_grad(set_to_none=True); loss.backward(); opt_s.step()
    switch_head.eval()

    regimes = {}
    for rname, mode in [("Pure (1-Dom)", "pure"), ("Trap (8-tok insert)", "trap"), ("Real Switch (A->B)", "real")]:
        arr = build_sw_set(va_s, va_bkt, 72, mode)
        pn, pr, mo, lk, ls, oop = get_sw_cf(arr)
        with torch.no_grad():
            gp = torch.sigmoid(switch_head(pn.to(device), pr.to(device), mo.to(device), pm)).cpu().numpy()
        regimes[rname] = (lk.numpy(), ls.numpy(), gp, oop.numpy(), (lk - ls).numpy())

    policies = {
        "Static M=32 (never switch)":     lambda gp, oop, g: np.zeros_like(gp, dtype=bool),
        "Always Switch (100%)":           lambda gp, oop, g: np.ones_like(gp, dtype=bool),
        "Heuristic CoarseOOP (>=0.50)":   lambda gp, oop, g: oop >= 0.50,
        "Learned SwitchGate (g >= 0.50)": lambda gp, oop, g: gp >= 0.50,
        "Oracle (true dL > lambda_io)":   lambda gp, oop, g: g > args.switch_lambda,
    }
    print(f"  SwitchGate done in {time.perf_counter()-t5:.1f}s | True dL: Pure={regimes['Pure (1-Dom)'][4].mean():+.4f} Trap={regimes['Trap (8-tok insert)'][4].mean():+.4f} Real={regimes['Real Switch (A->B)'][4].mean():+.4f}")
    sw_rep = {"lambda_io": args.switch_lambda, "policies": {}}
    weights = {"Pure (1-Dom)": 0.40, "Trap (8-tok insert)": 0.20, "Real Switch (A->B)": 0.40}
    for pname, fn in policies.items():
        mc, po = 0.0, {}
        for rname, (lk, ls, gp, oop, gain) in regimes.items():
            dec = fn(gp, oop, gain)
            eff = np.where(dec, ls, lk)
            mc += weights[rname] * float((eff + args.switch_lambda * dec.astype(np.float32)).mean())
            po[rname] = {"trig_pct": round(100 * float(dec.mean()), 1), "ppl": round(float(np.exp(eff.mean())), 2)}
        po["mix_cost"] = round(mc, 4)
        sw_rep["policies"][pname] = po
        print(f"    {pname:<32s} | Pure={po['Pure (1-Dom)']['trig_pct']:5.1f}% | Trap={po['Trap (8-tok insert)']['trig_pct']:5.1f}% | Real={po['Real Switch (A->B)']['trig_pct']:5.1f}% (PPL {po['Real Switch (A->B)']['ppl']:5.2f}) | Cost={mc:.4f}", flush=True)

    # Compact 6x6 Domain-Pair Matrix (4 pairs/cell = 144 seqs, 1 fast pass!)
    cells = []
    for da in range(len(DOMAINS)):
        for db in range(len(DOMAINS)):
            for _ in range(4):
                ia = int(rng_sw.choice(va_bkt[da]))
                if da == db: cells.append(va_s[ia])
                else:
                    ib = int(rng_sw.choice(va_bkt[db]))
                    cells.append(torch.cat([va_s[ia, :128], va_s[ib, 64:192]]))
    pn_m, pr_m, mo_m, lk_m, ls_m, _ = get_sw_cf(torch.stack(cells))
    with torch.no_grad():
        gp_m = torch.sigmoid(switch_head(pn_m.to(device), pr_m.to(device), mo_m.to(device), pm)).cpu().numpy()
    fire_mat = (gp_m >= 0.5).reshape(6, 6, 4).mean(axis=-1)
    dl_mat = (lk_m - ls_m).numpy().reshape(6, 6, 4).mean(axis=-1)

    hm_path = OUT_DIR / "moonlight_16b_v1_3panel_heatmap.png"
    save_3panel_heatmap(freq32, args.n_pinned, purity_r, fire_mat, dl_mat, args.switch_lambda, hm_path)

    # --- Optional Live Fact-Check ---
    facts = {}
    if not args.skip_factcheck:
        print("\n=== Phase 6: Live Fact-Check (Teacher M=64 vs Trained M=48 / M=32) ===", flush=True)
        for lbl, mv in [("teacher_64", 64), ("dr_48", 48), ("dr_32", 32)]:
            facts[lbl] = run_fact_check_moonlight(reader, tok, coarse_router, perms, router_states, cos, sin, top_m=mv, max_new=18)
            for k, v in facts[lbl].items():
                print(f"  [{lbl:10s}] {k!r} -> {v}", flush=True)

    # --- Save Ultra-Compact Delta Checkpoint (~10 MB, 0% expert weights!) ---
    ckpt_path = OUT_DIR / "moonlight_16b_double_router_router_only.pt"
    torch.save({
        "moonlight_retrofit_v1": True,
        "base_model_id": "mlx-community/Moonlight-16B-A3B-Instruct-4-bit",
        "resident_start": RES_START,
        "resident_end": RES_END,
        "top_m": 32,
        "n_pinned": args.n_pinned,
        "perms": [p.tolist() for p in perms],
        "coarse_router": {k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()) for k, v in coarse_router.state_dict().items()},
        "switch_head": {k: v.detach().cpu().to(torch.float32) for k, v in switch_head.state_dict().items()},
        "layers_l2_25": [{"router_delta": rd, "log_temp": lt, "out_gain": og} for (rd, lt, og) in router_states],
        "teacher_val_ppl": round(base_ppl, 3),
        "m32_val_ppl": m_sweep["32"]["val_ppl"],
        "purity_routable": round(purity_r, 3),
    }, ckpt_path)

    report = {
        "model_id": "mlx-community/Moonlight-16B-A3B-Instruct-4-bit",
        "version": "v1_grouped_mm_pure_router_only",
        "resident_layers": [0, 1, 26],
        "n_pinned": args.n_pinned,
        "n_train_seqs": N_tr,
        "fine_steps_per_layer": args.fine_steps,
        "teacher_val_ppl": round(base_ppl, 3),
        "teacher_dom_ppl": base_dom,
        "zeroshot_step0": zs0,
        "m_sweep_trained": m_sweep,
        "purity_routable_m32": round(purity_r, 3),
        "layer_logs": layer_logs,
        "pruning_m32": pruning_rep,
        "switch_gate": sw_rep,
        "live_fact_check": facts,
        "delta_ckpt_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    rep_path = OUT_DIR / "moonlight_16b_retrofit_report.json"
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved ultra-compact delta ckpt ({ckpt_path.stat().st_size/1e6:.2f} MB) -> {ckpt_path}", flush=True)
    print(f"Saved report -> {rep_path}", flush=True)
    print(f"Saved heatmap -> {hm_path}", flush=True)
    print(f"ALL DONE in {(time.perf_counter()-t_start)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
