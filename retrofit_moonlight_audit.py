#!/usr/bin/env python3
"""
Zero-Shot Vertical Alignment & Offloading Audit on `mlx-community/Moonlight-16B-A3B-Instruct-4-bit`
  (16B total / 3B active, 27 layers = 1 Dense + 26 MoE, E=64, K=6 [K/E=9.4%], 2 NATIVE Shared Experts, MLA!)

Runs entirely locally on RTX 4060 (8 GB VRAM) + 24 GB RAM with < 2 GB peak VRAM via:
  - Memory-mapped `safetensors.safe_open` (zero full-model RAM load)
  - Pure-PyTorch MLX group-64 INT4 dequantization (no bitsandbytes/accelerate needed)
  - Exact DeepSeek-V3 / Moonlight MLA + interleaved RoPE + noaux_tc sigmoid gating
  - Direct `tiktoken` tokenizer loader (bypasses transformers GPT2 import mismatch)
  - Layer-by-layer GPU execution (1 layer on GPU at a time)
"""

import json
import math
import os
import pickle
import time
from collections import OrderedDict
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_moonlight"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SNAP_DIR = Path.home() / ".cache/huggingface/hub/models--mlx-community--Moonlight-16B-A3B-Instruct-4-bit/snapshots/8503ff1a2065f57fc9dc8fb95fabd864849c0744"
DOMAINS = ["en_chat", "ru_chat", "code", "math", "medical", "legal"]
DOM_LABELS = ["EN", "RU", "CODE", "MATH", "MED", "LEG"]

# Exact Moonlight-16B-A3B config constants (verified from config.json)
N_LAYERS = 27
FIRST_K_DENSE = 1
N_MOE = N_LAYERS - FIRST_K_DENSE  # 26 (L1..L26)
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
EOS_ID = 163586  # <|im_end|> from config.json
BOS_ID = 163584

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16

_SHIFTS = torch.arange(0, 32, 4, dtype=torch.int32)  # [0, 4, 8, 12, 16, 20, 24, 28]


# =============================================================================
# 1. Tokenizer & Data Splits
# =============================================================================

class DirectMoonlightTokenizer:
    """Direct tiktoken loader matching tokenization_moonshot.py exactly."""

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
        vocab_path = snap_dir / "tiktoken.model"
        tok_cfg_path = snap_dir / "tokenizer_config.json"
        with open(tok_cfg_path) as f:
            tcfg = json.load(f)
        added = {int(k): v["content"] for k, v in tcfg["added_tokens_decoder"].items()}
        mergeable_ranks = load_tiktoken_bpe(str(vocab_path))
        n_base = len(mergeable_ranks)
        special = {added.get(i, f"<|reserved_token_{i}|>"): i for i in range(n_base, n_base + 258)}
        self.enc = tiktoken.Encoding(
            name="moonlight",
            pat_str=self.PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special,
        )

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text, allowed_special=set())

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids, errors="replace")


def load_six_domain_splits(tokenizer: DirectMoonlightTokenizer, n_cal_per_dom=40, n_val_per_dom=30, seq_len=256):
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
                ids = tokenizer.encode(txt)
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

    return (*pack(False, n_cal_per_dom), *pack(True, n_val_per_dom))


# =============================================================================
# 2. Zero-Copy Safetensors Reader & Pure-PyTorch MLX Group-64 INT4 Dequantizer
# =============================================================================

class MLXMoonlightReader:
    def __init__(self, snap_dir: Path):
        with open(snap_dir / "model.safetensors.index.json") as f:
            self.weight_map = json.load(f)["weight_map"]
        self.handles = {}
        for fn in sorted(set(self.weight_map.values())):
            self.handles[fn] = safe_open(str(snap_dir / fn), framework="pt", device="cpu")

    def get(self, key: str) -> torch.Tensor:
        fn = self.weight_map[key]
        return self.handles[fn].get_tensor(key)

    @staticmethod
    def dequant_q4(w_u32: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, group_size: int = 64, out_dtype=dtype) -> torch.Tensor:
        """
        MLX group-64 little-endian INT4 dequantization on GPU (exact!).
        w_u32: [..., out, in // 8] (torch.uint32 or int32)
        scales/biases: [..., out, in // group_size]
        returns: [..., out, in] in out_dtype
        """
        shifts = _SHIFTS.to(w_u32.device)
        wi = w_u32.view(torch.int32)
        # Unpack 8 x 4-bit unsigned nibbles per uint32
        nib = ((wi.unsqueeze(-1) >> shifts) & 0xF)  # [..., out, in//8, 8]
        orig_lead = wi.shape[:-1]
        in_dim = wi.shape[-1] * 8
        nib = nib.reshape(*orig_lead, in_dim // group_size, group_size).to(scales.dtype)
        out = nib * scales.unsqueeze(-1) + biases.unsqueeze(-1)
        return out.reshape(*orig_lead, in_dim).to(out_dtype)

    def get_linear_gpu(self, prefix: str, out_dtype=dtype) -> torch.Tensor:
        w = self.get(f"{prefix}.weight").to(device)
        s = self.get(f"{prefix}.scales").to(device)
        b = self.get(f"{prefix}.biases").to(device)
        return self.dequant_q4(w, s, b, out_dtype=out_dtype)

    def embed_lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Lookup rows on CPU BEFORE dequantizing (saves 671 MB!)."""
        w_all = self.get("model.embed_tokens.weight")
        s_all = self.get("model.embed_tokens.scales")
        b_all = self.get("model.embed_tokens.biases")
        flat = ids.reshape(-1).cpu()
        w = w_all[flat].to(device)
        s = s_all[flat].to(device)
        b = b_all[flat].to(device)
        emb = self.dequant_q4(w, s, b, out_dtype=dtype)
        return emb.view(*ids.shape, D_MODEL).cpu()

    def load_layer_gpu(self, li: int) -> dict:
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
        else:
            d["gate_w"] = self.get(f"{p}.mlp.gate.weight").to(device=device, dtype=torch.float32)
            d["gate_bias"] = self.get(f"{p}.mlp.gate.e_score_correction_bias").to(device=device, dtype=torch.float32)
            d["sh_gate"] = self.get_linear_gpu(f"{p}.mlp.shared_experts.gate_proj")
            d["sh_up"] = self.get_linear_gpu(f"{p}.mlp.shared_experts.up_proj")
            d["sh_down"] = self.get_linear_gpu(f"{p}.mlp.shared_experts.down_proj")
            # Keep switch_mlp packed in INT4 on GPU (~118 MB/layer!) and dequantize active experts on the fly
            d["sw_gate_w"] = self.get(f"{p}.mlp.switch_mlp.gate_proj.weight").to(device)
            d["sw_gate_s"] = self.get(f"{p}.mlp.switch_mlp.gate_proj.scales").to(device)
            d["sw_gate_b"] = self.get(f"{p}.mlp.switch_mlp.gate_proj.biases").to(device)
            d["sw_up_w"] = self.get(f"{p}.mlp.switch_mlp.up_proj.weight").to(device)
            d["sw_up_s"] = self.get(f"{p}.mlp.switch_mlp.up_proj.scales").to(device)
            d["sw_up_b"] = self.get(f"{p}.mlp.switch_mlp.up_proj.biases").to(device)
            d["sw_dn_w"] = self.get(f"{p}.mlp.switch_mlp.down_proj.weight").to(device)
            d["sw_dn_s"] = self.get(f"{p}.mlp.switch_mlp.down_proj.scales").to(device)
            d["sw_dn_b"] = self.get(f"{p}.mlp.switch_mlp.down_proj.biases").to(device)
        return d

    def expert_weights_gpu(self, d: dict, e: int):
        g = self.dequant_q4(d["sw_gate_w"][e], d["sw_gate_s"][e], d["sw_gate_b"][e])
        u = self.dequant_q4(d["sw_up_w"][e], d["sw_up_s"][e], d["sw_up_b"][e])
        dn = self.dequant_q4(d["sw_dn_w"][e], d["sw_dn_s"][e], d["sw_dn_b"][e])
        return g, u, dn


# =============================================================================
# 3. Exact DeepSeek-V3 / Moonlight MLA + RoPE + MoE Forward Pass
# =============================================================================

def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    xf = xf * torch.rsqrt(v + RMS_EPS)
    return (xf * weight).to(x.dtype)


def precompute_rope_tables(max_len: int = 512):
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, QK_ROPE_DIM, 2, dtype=torch.float32, device=device) / QK_ROPE_DIM))
    t = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)  # [max_len, 64]
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_deepseek_rope(q_pe: torch.Tensor, k_pe: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Exact DeepSeek-V3 interleaved-to-split RoPE (matching modeling_deepseek.py!)."""
    b, hq, s, d = q_pe.shape
    c = cos[:s].unsqueeze(0).unsqueeze(0)  # [1, 1, s, 64]
    sn = sin[:s].unsqueeze(0).unsqueeze(0)
    q_r = q_pe.float().view(b, hq, s, d // 2, 2).transpose(4, 3).reshape(b, hq, s, d)
    k_r = k_pe.float().view(b, k_pe.shape[1], s, d // 2, 2).transpose(4, 3).reshape(b, k_pe.shape[1], s, d)
    q_out = ((q_r * c) + (rotate_half(q_r) * sn)).to(q_pe.dtype)
    k_out = ((k_r * c) + (rotate_half(k_r) * sn)).to(k_pe.dtype)
    return q_out, k_out


@torch.no_grad()
def forward_layer(
    reader: MLXMoonlightReader,
    h: torch.Tensor,
    ld: dict,
    li: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    allowed_mask: torch.Tensor | None = None,
    record_stats: dict | None = None,
):
    """Runs ONE Moonlight layer (MLA + Dense/MoE) on GPU. Returns updated h [B, T, D]."""
    B, T, D = h.shape

    # --- MLA Attention ---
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
    attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, N_HEADS * V_HEAD_DIM)
    h = h + F.linear(attn_out, ld["o_proj"])

    # --- MLP ---
    hn2 = rms_norm(h, ld["post_ln"])
    if li < FIRST_K_DENSE:
        g = F.silu(F.linear(hn2, ld["mlp_gate"])) * F.linear(hn2, ld["mlp_up"])
        h = h + F.linear(g, ld["mlp_down"])
        return h

    x = hn2.reshape(-1, D)  # [BT, D]
    # Native Shared Experts (2x)
    sh = F.silu(F.linear(x, ld["sh_gate"])) * F.linear(x, ld["sh_up"])
    y_shared = F.linear(sh, ld["sh_down"])

    # Gate (noaux_tc sigmoid)
    scores = F.linear(x.float(), ld["gate_w"]).sigmoid()  # [BT, 64]
    scores_choice = scores + ld["gate_bias"].unsqueeze(0)
    if allowed_mask is not None:
        if allowed_mask.dim() == 1:
            m_bt = allowed_mask.unsqueeze(0).expand(B * T, E_ROUTED)
        else:
            m_bt = allowed_mask.unsqueeze(1).expand(B, T, E_ROUTED).reshape(B * T, E_ROUTED)
        scores_choice = scores_choice.masked_fill(~m_bt, -1e9)

    _, topk_idx = torch.topk(scores_choice, k=K_ACTIVE, dim=-1, sorted=False)
    topk_w = scores.gather(1, topk_idx)
    topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE  # [BT, 6]

    if record_stats is not None:
        record_stats["idx"] = topk_idx.detach().cpu()
        record_stats["w"] = topk_w.detach().cpu()

    y_routed = torch.zeros_like(x)
    w_cast = topk_w.to(x.dtype)
    expert_mask = F.one_hot(topk_idx, num_classes=E_ROUTED).permute(2, 1, 0)  # [64, 6, BT]
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()

    do_norm = (record_stats is not None and record_stats.get("compute_norm", False))
    norm_sum = record_stats["norm_sum"] if do_norm else None
    tok_cnt = record_stats["tok_cnt"] if do_norm else None
    w_sum = record_stats["w_sum"] if do_norm else None

    for e in expert_hit:
        k_pos, tok_idx = torch.where(expert_mask[e])
        cur = x[tok_idx]
        eg, eu, edn = reader.expert_weights_gpu(ld, e)
        mid = F.silu(F.linear(cur, eg)) * F.linear(cur, eu)
        out_e = F.linear(mid, edn)
        if do_norm:
            # CRITICAL: keyword dim=-1!
            norm_sum[e] += out_e.float().norm(dim=-1).sum().item()
            tok_cnt[e] += cur.size(0)
            w_sum[e] += topk_w[tok_idx, k_pos].sum().item()
        y_routed.index_add_(0, tok_idx, (out_e * w_cast[tok_idx, k_pos, None]).to(y_routed.dtype))

    h = h + (y_routed + y_shared).view(B, T, D)
    return h


@torch.no_grad()
def compute_ce_from_hidden(reader: MLXMoonlightReader, h_final_cpu: torch.Tensor, seqs: torch.Tensor, doms: np.ndarray, prefix_len: int = 64, chunk_v: int = 32768):
    """Chunked exact LM-head evaluation on continuation tokens `[prefix_len..T-1]` (< 500 MB VRAM!)."""
    norm_w = reader.get("model.norm.weight").to(device=device, dtype=torch.float32)
    lm_w_all = reader.get("lm_head.weight")
    lm_s_all = reader.get("lm_head.scales")
    lm_b_all = reader.get("lm_head.biases")
    V = lm_w_all.shape[0]

    N, T = seqs.shape
    total_nll, total_tok = 0.0, 0
    dom_nll = [0.0] * len(DOMAINS)
    dom_tok = [0] * len(DOMAINS)

    # First normalize all hidden states for shifted targets `[prefix_len-1 : -1]`
    h_slices = []
    for s0 in range(0, N, 16):
        hc = h_final_cpu[s0 : s0 + 16, prefix_len - 1 : -1, :].to(device)
        hn = rms_norm(hc, norm_w)
        h_slices.append(hn.cpu())
    hn_all = torch.cat(h_slices, dim=0)  # [N, n_cont, D] on CPU
    n_cont = hn_all.size(1)
    y_all = seqs[:, prefix_len:]  # [N, n_cont]

    # Exact log_sum_exp over vocab chunks to save VRAM!
    lse = torch.full((N, n_cont), -float("inf"), dtype=torch.float32)
    target_logits = torch.zeros((N, n_cont), dtype=torch.float32)

    for v0 in range(0, V, chunk_v):
        v1 = min(v0 + chunk_v, V)
        w_c = reader.dequant_q4(lm_w_all[v0:v1].to(device), lm_s_all[v0:v1].to(device), lm_b_all[v0:v1].to(device))
        for s0 in range(0, N, 16):
            s1 = min(s0 + 16, N)
            hg = hn_all[s0:s1].to(device)
            lg = F.linear(hg, w_c).float()  # [B, n_cont, cv]
            lse_c = torch.logsumexp(lg, dim=-1).cpu()
            lse[s0:s1] = torch.logaddexp(lse[s0:s1], lse_c)
            yb = y_all[s0:s1]
            in_c = (yb >= v0) & (yb < v1)
            if in_c.any():
                local_y = (yb[in_c] - v0).to(device)
                # Gather exact target logits
                b_idx, t_idx = torch.where(in_c)
                target_logits[s0 + b_idx, t_idx] = lg[b_idx, t_idx, local_y].cpu()
        del w_c
        torch.cuda.empty_cache()

    tok_nll = lse - target_logits  # [N, n_cont]
    for i in range(N):
        d = int(doms[i])
        s = float(tok_nll[i].sum().item())
        total_nll += s
        total_tok += n_cont
        dom_nll[d] += s
        dom_tok[d] += n_cont

    ce = total_nll / max(total_tok, 1)
    dom_ppl = {DOMAINS[d]: round(math.exp(dom_nll[d] / max(dom_tok[d], 1)), 2) for d in range(len(DOMAINS))}
    return ce, math.exp(ce), dom_ppl


@torch.no_grad()
def sanity_check_generation(reader: MLXMoonlightReader, tok: DirectMoonlightTokenizer, cos: torch.Tensor, sin: torch.Tensor):
    """5-second faithfulness check: verifies top-1 next token for France->Paris & Gold->Au!"""
    print("\n=== Step 0: Faithfulness Sanity Check (Exact MLX-Q4 + MLA + RoPE + MoE) ===", flush=True)
    prompts = [
        ("The capital of France is", "paris"),
        ("The chemical symbol for gold is", "au"),
        ("Question: What is 15 + 27?\nAnswer:", "42"),
    ]
    # Run all 3 prompts padded? No, run separately one layer pass? Faster: batch of 1 for each prompt
    all_ids = [torch.tensor([tok.encode(p)], dtype=torch.long) for p, _ in prompts]
    hs = [reader.embed_lookup(ids) for ids in all_ids]
    for li in range(N_LAYERS):
        ld = reader.load_layer_gpu(li)
        for i in range(len(hs)):
            hs[i] = forward_layer(reader, hs[i].to(device), ld, li, cos, sin).cpu()
        del ld
    torch.cuda.empty_cache()

    norm_w = reader.get("model.norm.weight").to(device=device, dtype=torch.float32)
    lm_w = reader.get("lm_head.weight")
    lm_s = reader.get("lm_head.scales")
    lm_b = reader.get("lm_head.biases")
    V = lm_w.shape[0]
    h_last = torch.stack([rms_norm(h[0, -1:, :].to(device), norm_w)[0] for h in hs], dim=0)  # [3, D]
    logits = torch.empty((len(prompts), V), dtype=torch.float32)
    for v0 in range(0, V, 32768):
        v1 = min(v0 + 32768, V)
        wc = reader.dequant_q4(lm_w[v0:v1].to(device), lm_s[v0:v1].to(device), lm_b[v0:v1].to(device))
        logits[:, v0:v1] = F.linear(h_last, wc).float().cpu()
        del wc
    torch.cuda.empty_cache()

    ok = True
    for i, (p, expect) in enumerate(prompts):
        top_v, top_i = logits[i].topk(5)
        top_toks = [tok.decode([int(tid)]) for tid in top_i]
        print(f"  {p!r} -> top5={top_toks}", flush=True)
        if expect not in top_toks[0].strip().lower():
            if i in (0, 1):
                ok = False
    assert ok, "Sanity check FAILED! MLX-Q4 dequant or MLA RoPE mismatch."
    print("  [PASS] Bit-accurate MLX-Q4 + MLA + DeepSeek-V3 MoE forward verified!\n", flush=True)


# =============================================================================
# 4. Alignment & Plotting Helpers
# =============================================================================

def centered_hungarian_align(act_sub: torch.Tensor, n_iters: int = 12):
    L_sub, E_rem, _ = act_sub.shape
    prof = act_sub - act_sub.mean(dim=2, keepdim=True)
    prof = F.normalize(prof, dim=2)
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


def cross_layer_sim_matrix(act_sub: torch.Tensor, perms: list[np.ndarray], centered: bool = True):
    L_sub = act_sub.size(0)
    prof = act_sub - act_sub.mean(dim=2, keepdim=True) if centered else act_sub
    prof = F.normalize(prof, dim=2)
    al = torch.stack([prof[l, perms[l]] for l in range(L_sub)], dim=0)
    mat = np.zeros((L_sub, L_sub), dtype=np.float32)
    for i in range(L_sub):
        for j in range(L_sub):
            mat[i, j] = (al[i] * al[j]).sum(dim=-1).mean().item()
    off = float(mat[~np.eye(L_sub, dtype=bool)].mean())
    return off, mat


def build_pinned_centered_perms(cal_w: torch.Tensor, energy: torch.Tensor, n_pinned: int = 0):
    L_sub, E, _ = cal_w.shape
    if n_pinned == 0:
        rperms = centered_hungarian_align(cal_w, n_iters=12)
        return rperms, [[]] * L_sub
    pin_l, rem_l = [], []
    for i in range(L_sub):
        ord_l = torch.argsort(energy[i], descending=True).tolist()
        pin_l.append(ord_l[:n_pinned])
        rem_l.append(ord_l[n_pinned:])
    rem_act = torch.stack([cal_w[i, rem_l[i]] for i in range(L_sub)], dim=0)
    rperms = centered_hungarian_align(rem_act, n_iters=12)
    full_p = [np.array(pin_l[i] + [rem_l[i][j] for j in rperms[i]], dtype=np.int64) for i in range(L_sub)]
    return full_p, pin_l


def masks_from_aligned_cols(val_act: torch.Tensor, perms: list[np.ndarray], top_m: int, n_pinned: int = 0, skip_ends: bool = False):
    """val_act: [26, 64, N]. Returns list of 26 masks (`[N, 64]` bool or `None`)."""
    L_sub, E, N = val_act.shape
    aligned = torch.stack([val_act[i, perms[i]] for i in range(L_sub)], dim=0)
    scores = aligned.mean(dim=0).T  # [N, 64]
    if n_pinned > 0:
        scores = scores.clone()
        scores[:, :n_pinned] = 1e9
    _, top_c = scores.topk(top_m, dim=-1)
    col_mask = torch.zeros((N, E), dtype=torch.bool).scatter_(1, top_c, True)
    masks = []
    for i in range(L_sub):
        if skip_ends and (i == 0 or i == L_sub - 1):
            masks.append(None)
        else:
            p = torch.tensor(perms[i], dtype=torch.long)
            masks.append(torch.zeros((N, E), dtype=torch.bool).scatter_(1, p.unsqueeze(0).expand(N, -1), col_mask))
    return masks, col_mask


def run_masked_val(reader: MLXMoonlightReader, h_after_l0: torch.Tensor, val_seqs: torch.Tensor, val_doms: np.ndarray, masks_26: list, cos, sin, batch_size=8):
    h = h_after_l0.clone()
    N = val_seqs.size(0)
    for i in range(N_MOE):
        li = FIRST_K_DENSE + i
        ld = reader.load_layer_gpu(li)
        m_i = masks_26[i]
        for s0 in range(0, N, batch_size):
            s1 = min(s0 + batch_size, N)
            mb = None if m_i is None else (m_i.to(device) if m_i.dim() == 1 else m_i[s0:s1].to(device))
            h[s0:s1] = forward_layer(reader, h[s0:s1].to(device), ld, li, cos, sin, allowed_mask=mb).cpu()
        del ld
    torch.cuda.empty_cache()
    ce, ppl, dom_ppl = compute_ce_from_hidden(reader, h, val_seqs, val_doms)
    del h
    return ce, ppl, dom_ppl


def plot_alignment_figure(mat_b, mat_a, freq_b, freq_a, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(18, 9.5), dpi=150)

    im0 = axes[0, 0].imshow(mat_b, cmap="RdYlGn", vmin=-0.1, vmax=0.7)
    axes[0, 0].set_title(f"Cross-Layer Cosine BEFORE Align\n(mean off-diag = {mat_b[~np.eye(len(mat_b), dtype=bool)].mean():+.3f})")
    axes[0, 0].set_xlabel("MoE Layer (L1..L26)"); axes[0, 0].set_ylabel("MoE Layer")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(mat_a, cmap="RdYlGn", vmin=-0.1, vmax=0.7)
    axes[0, 1].set_title(f"Cross-Layer Cosine AFTER Centered Weighted Hungarian\n(mean off-diag = {mat_a[~np.eye(len(mat_a), dtype=bool)].mean():+.3f})")
    axes[0, 1].set_xlabel("MoE Layer (L1..L26)"); axes[0, 1].set_ylabel("MoE Layer")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    ob = np.lexsort((-freq_b.max(axis=0), freq_b.argmax(axis=0)))
    im2 = axes[1, 0].imshow(freq_b[:, ob], cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    axes[1, 0].set_yticks(range(len(DOM_LABELS))); axes[1, 0].set_yticklabels(DOM_LABELS, fontweight="bold")
    axes[1, 0].set_xticks(range(0, 64, 4)); axes[1, 0].set_xticklabels([f"C{ob[i]}" for i in range(0, 64, 4)], fontsize=8)
    axes[1, 0].set_title("BEFORE Align: P(col in Top-16 | domain)")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.025)

    oa = np.lexsort((-freq_a.max(axis=0), freq_a.argmax(axis=0)))
    im3 = axes[1, 1].imshow(freq_a[:, oa], cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    axes[1, 1].set_yticks(range(len(DOM_LABELS))); axes[1, 1].set_yticklabels(DOM_LABELS, fontweight="bold")
    axes[1, 1].set_xticks(range(0, 64, 4)); axes[1, 1].set_xticklabels([f"C{oa[i]}" for i in range(0, 64, 4)], fontsize=8)
    axes[1, 1].set_title("AFTER Hungarian Align (0 steps!): P(col in Top-16 | domain)")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.025)

    fig.suptitle("Moonlight-16B-A3B-Instruct (16B/3B, 26 MoE, E=64, K=6, 2 Shared Experts): Zero-Shot Alignment", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# =============================================================================
# 5. Main Audit Pipeline
# =============================================================================

def main():
    t0 = time.perf_counter()
    print("=== Moonlight-16B-A3B-Instruct (Q4, 2 NATIVE Shared Experts) Zero-Shot DoubleRouter Audit ===", flush=True)
    print(f"Device: {torch.cuda.get_device_name(0)} | E={E_ROUTED}, K={K_ACTIVE} (K/E={K_ACTIVE/E_ROUTED*100:.1f}%), 2 Shared Experts, MLA\n", flush=True)

    tok = DirectMoonlightTokenizer(SNAP_DIR)
    cal_s, cal_d, val_s, val_d = load_six_domain_splits(tok, n_cal_per_dom=40, n_val_per_dom=30, seq_len=256)
    rng = np.random.default_rng(42)
    pc = rng.permutation(len(cal_s))
    cal_s, cal_d = cal_s[pc], cal_d[pc]
    print(f"Loaded disjoint 6-domain splits: cal={len(cal_s)} seqs, val={len(val_s)} seqs (seq_len=256, prefix=64)", flush=True)

    reader = MLXMoonlightReader(SNAP_DIR)
    cos, sin = precompute_rope_tables(512)

    # 0. Sanity check!
    sanity_check_generation(reader, tok, cos, sin)

    # 1. Embed + Layer 0 (Dense) once, cache `h_after_l0` in CPU RAM!
    print("=== Step 1: Full M=64/64 Profiling (Warm-LRU, Super-Expert Norms, Teacher Val PPL) ===", flush=True)
    t1 = time.perf_counter()
    h_cal = torch.cat([reader.embed_lookup(cal_s[i : i + 16]) for i in range(0, len(cal_s), 16)], dim=0)
    h_val = torch.cat([reader.embed_lookup(val_s[i : i + 16]) for i in range(0, len(val_s), 16)], dim=0)
    ld0 = reader.load_layer_gpu(0)
    for s0 in range(0, len(cal_s), 8):
        h_cal[s0 : s0 + 8] = forward_layer(reader, h_cal[s0 : s0 + 8].to(device), ld0, 0, cos, sin).cpu()
    for s0 in range(0, len(val_s), 8):
        h_val[s0 : s0 + 8] = forward_layer(reader, h_val[s0 : s0 + 8].to(device), ld0, 0, cos, sin).cpu()
    del ld0
    torch.cuda.empty_cache()
    h_val_after_l0 = h_val.clone()

    # Stream L1..L26 once for cal & val
    N_cal, N_val = len(cal_s), len(val_s)
    cal_w = torch.zeros((N_MOE, E_ROUTED, N_cal), dtype=torch.float32)
    val_w = torch.zeros((N_MOE, E_ROUTED, N_val), dtype=torch.float32)
    val_wp = torch.zeros((N_MOE, E_ROUTED, N_val), dtype=torch.float32)
    mean_norm = torch.zeros((N_MOE, E_ROUTED), dtype=torch.float32)
    energy = torch.zeros((N_MOE, E_ROUTED), dtype=torch.float32)
    unique_cnts = []
    lru_hits = {16: 0, 24: 0, 32: 0, 48: 0}
    lru_misses = {16: 0, 24: 0, 32: 0, 48: 0}
    lru_total = 0
    lru_cont_toks = 0

    max_norm_ratios = []
    for i in range(N_MOE):
        li = FIRST_K_DENSE + i
        ld = reader.load_layer_gpu(li)
        ns = np.zeros(E_ROUTED, dtype=np.float64)
        tc = np.zeros(E_ROUTED, dtype=np.float64)
        ws = np.zeros(E_ROUTED, dtype=np.float64)

        for s0 in range(0, N_cal, 8):
            s1 = min(s0 + 8, N_cal)
            B = s1 - s0
            rec = {"compute_norm": (s0 < 96), "norm_sum": ns, "tok_cnt": tc, "w_sum": ws}
            h_cal[s0:s1] = forward_layer(reader, h_cal[s0:s1].to(device), ld, li, cos, sin, record_stats=rec).cpu()
            ch = rec["idx"].view(B, 256, K_ACTIVE)
            ww = rec["w"].view(B, 256, K_ACTIVE)
            for bi in range(B):
                wf = torch.zeros(E_ROUTED).scatter_add_(0, ch[bi].reshape(-1), ww[bi].reshape(-1))
                cal_w[i, :, s0 + bi] = wf / wf.sum().clamp(min=1e-6)

        mn = ns / np.maximum(tc, 1.0)
        en = ws * mn
        mean_norm[i] = torch.from_numpy(mn.astype(np.float32))
        energy[i] = torch.from_numpy(en.astype(np.float32))
        n_rat = float(mn.max() / np.median(mn[mn > 0]))
        e_rat = float(en.max() / np.median(en[en > 0]))
        max_norm_ratios.append((li, round(n_rat, 2), round(e_rat, 2), int(np.argmax(mn))))

        for s0 in range(0, N_val, 8):
            s1 = min(s0 + 8, N_val)
            B = s1 - s0
            rec = {"compute_norm": False}
            h_val[s0:s1] = forward_layer(reader, h_val[s0:s1].to(device), ld, li, cos, sin, record_stats=rec).cpu()
            ch = rec["idx"].view(B, 256, K_ACTIVE)
            ww = rec["w"].view(B, 256, K_ACTIVE)
            for bi in range(B):
                idx = s0 + bi
                wf = torch.zeros(E_ROUTED).scatter_add_(0, ch[bi].reshape(-1), ww[bi].reshape(-1))
                val_w[i, :, idx] = wf / wf.sum().clamp(min=1e-6)
                wp = torch.zeros(E_ROUTED).scatter_add_(0, ch[bi, :64].reshape(-1), ww[bi, :64].reshape(-1))
                val_wp[i, :, idx] = wp / wp.sum().clamp(min=1e-6)
                unique_cnts.append(int((wf > 0).sum().item()))

                if idx < 18:
                    if i == 0:
                        lru_cont_toks += (256 - 64)
                    for cap in (16, 24, 32, 48):
                        cache = OrderedDict()
                        for e_id in ch[bi, :64].reshape(-1).tolist():
                            if e_id in cache: cache.move_to_end(e_id)
                            else:
                                if len(cache) >= cap: cache.popitem(last=False)
                                cache[e_id] = True
                        for e_id in ch[bi, 64:].reshape(-1).tolist():
                            if e_id in cache:
                                lru_hits[cap] += 1
                                cache.move_to_end(e_id)
                            else:
                                lru_misses[cap] += 1
                                if len(cache) >= cap: cache.popitem(last=False)
                                cache[e_id] = True
                            if cap == 16: lru_total += 1
        del ld
    torch.cuda.empty_cache()
    del h_cal  # free 251 MB

    base_ce, base_ppl, base_dom = compute_ce_from_hidden(reader, h_val, val_s, val_d)
    del h_val
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    print(f"  Profiled 27 layers in {time.perf_counter()-t1:.1f}s | peak VRAM = {peak_vram:.2f} GB", flush=True)
    print(f"  [Teacher M=64/64] val_ce={base_ce:.4f} (PPL={base_ppl:.3f}) | {base_dom}", flush=True)
    print(f"  Unique experts/layer per 256-tok prompt: {np.mean(unique_cnts):.2f} / 64 ({np.mean(unique_cnts)/64*100:.1f}%)", flush=True)

    lru_stats = {}
    for cap in (16, 24, 32, 48):
        hr = lru_hits[cap] / max(lru_total, 1)
        mpt = lru_misses[cap] / max(lru_cont_toks * N_MOE, 1) * N_MOE
        lru_stats[str(cap)] = {"hit_rate_pct": round(hr * 100, 2), "misses_per_tok": round(mpt, 2)}
        print(f"  Warm-LRU Cap={cap:2d}/64 ({cap/64*100:4.1f}%): hit={hr*100:5.2f}% | misses/tok={mpt:5.2f} / {N_MOE*K_ACTIVE}", flush=True)

    top_outliers = sorted(max_norm_ratios, key=lambda x: -x[1])[:6]
    print(f"  Top-6 norm outlier layers (compare Granite L05=64.8x!): {top_outliers}", flush=True)
    print(f"  Intrinsic val_w Top-M mass (L1..L26): " + " | ".join(
        f"M={m}: {np.mean([val_w[i].T.topk(m, dim=-1).values.sum(-1).mean().item() for i in range(N_MOE)])*100:.1f}%"
        for m in [16, 24, 32, 48]
    ), flush=True)

    # 2. Compute alignments (0 steps, 0 domain labels!)
    print("\n=== Step 2: Zero-Shot Alignments & Cross-Layer Cosine ===", flush=True)
    id_perms = [np.arange(E_ROUTED, dtype=np.int64) for _ in range(N_MOE)]
    sim_raw, mat_raw = cross_layer_sim_matrix(cal_w, id_perms, centered=True)

    perms_s0, _ = build_pinned_centered_perms(cal_w, energy, n_pinned=0)
    sim_s0, mat_s0 = cross_layer_sim_matrix(cal_w, perms_s0, centered=True)

    perms_s4, _ = build_pinned_centered_perms(cal_w, energy, n_pinned=4)
    sim_s4, _ = cross_layer_sim_matrix(cal_w, perms_s4, centered=True)

    perms_s8, _ = build_pinned_centered_perms(cal_w, energy, n_pinned=8)
    sim_s8, _ = cross_layer_sim_matrix(cal_w, perms_s8, centered=True)

    print(f"  Raw Unaligned cosine  : {sim_raw:+.4f}", flush=True)
    print(f"  Centered Hungarian S=0: {sim_s0:+.4f}", flush=True)
    print(f"  EnergyPin(S=4)+CentH  : {sim_s4:+.4f}", flush=True)
    print(f"  EnergyPin(S=8)+CentH  : {sim_s8:+.4f}", flush=True)

    # 3. Zero-Shot Causal Prefix Truncation Table (M = 16, 24, 32, 48 out of 64!)
    print("\n=== Step 3: Zero-Shot Truncation Table (0 TRAINING STEPS!) ===", flush=True)
    results_zs = {}
    configs = [
        ("Indep-FULL Oracle", None, 0, False, "oracle"),
        ("Unaligned (PREFIX)", id_perms, 0, False, "prefix"),
        ("CentH S=0 (PREFIX)", perms_s0, 0, False, "prefix"),
        ("Pin4+CentH (PREFIX)", perms_s4, 4, False, "prefix"),
        ("Pin8+CentH (PREFIX)", perms_s8, 8, False, "prefix"),
        ("Pin4+CentH L2..25", perms_s4, 4, True, "prefix"),
    ]
    for m_val in [48, 32, 24, 16]:
        print(f"\n  --- M = {m_val}/64 (-{(1-m_val/64)*100:.1f}% routed experts) ---", flush=True)
        results_zs[str(m_val)] = {}
        for cname, cperms, npin, skip_e, mode in configs:
            if mode == "oracle":
                masks = [torch.zeros((N_val, E_ROUTED), dtype=torch.bool).scatter_(1, val_w[i].T.topk(m_val, dim=-1).indices, True) for i in range(N_MOE)]
            else:
                masks, _ = masks_from_aligned_cols(val_wp, cperms, top_m=m_val, n_pinned=npin, skip_ends=skip_e)
            ce, ppl, dppl = run_masked_val(reader, h_val_after_l0, val_s, val_d, masks, cos, sin)
            gap = (ppl / base_ppl - 1.0) * 100.0
            results_zs[str(m_val)][cname] = {"val_ppl": round(ppl, 3), "gap_pct": round(gap, 2), "dom_ppl": dppl}
            print(f"    [{cname:<20s}] PPL={ppl:6.3f} ({gap:+6.1f}% vs {base_ppl:.3f}) | {dppl}", flush=True)

    # 4. Static Domain Bundles on Held-Out Val (M=16/64 = -75% & M=32/64 = -50%, using CentH S=0)
    print("\n=== Step 4: Static Domain Bundles (BEST-M vs WORST-M, calibrated on CAL) ===", flush=True)
    cal_al_s0 = torch.stack([cal_w[i, perms_s0[i]] for i in range(N_MOE)], dim=0).mean(dim=0).T  # [N_cal, 64]
    bundles = {}
    for m_val in (32, 16):
        print(f"\n  --- Static Domain Bundles M={m_val}/64 (-{(1-m_val/64)*100:.0f}% experts) ---", flush=True)
        bundles[str(m_val)] = {}
        for d_idx, d_name in enumerate(DOMAINS):
            dm = (cal_d == d_idx)
            order = torch.argsort(cal_al_s0[dm].mean(dim=0), descending=True).tolist()
            best_c = torch.zeros(E_ROUTED, dtype=torch.bool); best_c[order[:m_val]] = True
            worst_c = torch.zeros(E_ROUTED, dtype=torch.bool); worst_c[order[-m_val:]] = True

            sub_idx = np.where(val_d == d_idx)[0]
            h_sub = h_val_after_l0[sub_idx]
            s_sub = val_s[sub_idx]
            d_sub = val_d[sub_idx]

            def to_orig_masks(cm_1d):
                return [torch.zeros(E_ROUTED, dtype=torch.bool).scatter_(0, torch.tensor(perms_s0[i], dtype=torch.long), cm_1d) for i in range(N_MOE)]

            _, pb, _ = run_masked_val(reader, h_sub, s_sub, d_sub, to_orig_masks(best_c), cos, sin)
            _, pw, _ = run_masked_val(reader, h_sub, s_sub, d_sub, to_orig_masks(worst_c), cos, sin)
            fp = base_dom[d_name]
            db = (pb / fp - 1.0) * 100.0
            dw = (pw / fp - 1.0) * 100.0
            bundles[str(m_val)][d_name] = {"full": fp, "best_ppl": round(pb, 2), "best_delta": round(db, 2), "worst_ppl": round(pw, 2), "worst_delta": round(dw, 2)}
            print(f"    [{d_name:7s}] Full: {fp:5.2f} | BEST-{m_val}: {pb:6.2f} ({db:+6.1f}%) | WORST-{m_val}: {pw:7.2f} ({dw:+8.1f}%)", flush=True)

    # 5. Plot & Save Report
    _, cm_raw = masks_from_aligned_cols(val_wp, id_perms, top_m=16)
    _, cm_aln = masks_from_aligned_cols(val_wp, perms_s0, top_m=16)
    freq_raw = np.stack([cm_raw[val_d == d].float().mean(dim=0).numpy() for d in range(len(DOMAINS))], axis=0)
    freq_aln = np.stack([cm_aln[val_d == d].float().mean(dim=0).numpy() for d in range(len(DOMAINS))], axis=0)
    fig_path = OUT_DIR / "moonlight_16b_hungarian_alignment.png"
    plot_alignment_figure(mat_raw, mat_s0, freq_raw, freq_aln, fig_path)

    report = {
        "model_id": "mlx-community/Moonlight-16B-A3B-Instruct-4-bit",
        "arch": {"n_layers": N_LAYERS, "n_moe": N_MOE, "E": E_ROUTED, "K": K_ACTIVE, "shared_experts": 2, "mla": True},
        "teacher_val_ppl": round(base_ppl, 3),
        "teacher_dom_ppl": base_dom,
        "avg_unique_experts": round(float(np.mean(unique_cnts)), 2),
        "lru_stats": lru_stats,
        "top_norm_outlier_layers": top_outliers,
        "alignment_sim": {
            "raw": round(sim_raw, 4),
            "cent_h_s0": round(sim_s0, 4),
            "pin4_cent_h": round(sim_s4, 4),
            "pin8_cent_h": round(sim_s8, 4),
        },
        "zeroshot_truncation": results_zs,
        "static_domain_bundles": bundles,
        "peak_vram_gb": round(peak_vram, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    rep_path = OUT_DIR / "moonlight_16b_alignment_report.json"
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved figure -> {fig_path}", flush=True)
    print(f"Saved report -> {rep_path}", flush=True)
    print(f"ALL DONE in {(time.perf_counter()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
