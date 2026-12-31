#!/usr/bin/env python3
"""
Experiment: Retrofitting a Pretrained Classic Token-MoE into a DoubleRouterTransformer!

Tests on the exact 50M E=32/K=3 twin models (`results/token_moe_e32.pt` vs native `results/double_router_v4.pt`):
  0. Baselines: Original Token-MoE (M=32/32) vs Native DoubleRouter from scratch (M=8/32).
  1. Unsupervised Hungarian Vertical Alignment across all 6 MoE layers (0 training steps, exact ΔPPL=0.000).
  2. Zero-shot M=8 vertical-column truncation: Unaligned vs Hungarian-Aligned.
  3. Self-Distillation retrofits (Teacher = Original Token-MoE):
       (A) Naive (Unaligned) + Full Self-Distillation (400 steps)
       (B) Hungarian-Aligned + Router-Only / Frozen Experts (400 steps)
       (C) Hungarian-Aligned + Full Self-Distillation @ M=8 (400 steps)
       (D) Hungarian-Aligned + Annealed Self-Distillation M=16->12->8 (450 steps)
  4. Full diagnostics on best retrofitted model: per-domain PPL, purity, heatmap, -75% pruning & anti-pruning!
"""

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_retrofit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import DoubleRouterLM, ModelConfig
from train_eval import load_data, make_batch, evaluate

DOMAINS = ["en", "ru", "code", "math"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")


@torch.no_grad()
def collect_teacher_profiles(teacher: DoubleRouterLM, seqs: np.ndarray, n_samples: int = 512, batch_size: int = 32):
    """
    Unsupervised profiling: records for every MoE layer l and expert e how strongly
    it activates on each of `n_samples` training prompts -> matrix [L_moe, E, N].
    Zero domain labels used!
    """
    teacher.eval()
    n_moe = teacher.cfg.n_layers - teacher.cfg.n_dense_layers
    E = teacher.cfg.num_experts
    rng = np.random.default_rng(123)
    idxs = rng.choice(len(seqs), size=min(n_samples, len(seqs)), replace=False)
    N = len(idxs)
    act = torch.zeros((n_moe, E, N), dtype=torch.float32)

    offset = 0
    for start in range(0, N, batch_size):
        b_idxs = idxs[start : start + batch_size]
        x, _, p = make_batch(seqs, b_idxs, device, rng, fixed_prefix=64)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, _, info = teacher(x, prefix_lens=p, update_bias=False, return_routing_info=True)
        B = x.size(0)
        for l_idx, chosen in enumerate(info["fine_choices"]):
            # chosen: [B, T, K]
            ch_cpu = chosen.cpu()
            for b in range(B):
                counts = torch.bincount(ch_cpu[b].reshape(-1), minlength=E).float()
                act[l_idx, :, offset + b] = counts / counts.sum().clamp(min=1.0)
        offset += B
    return act  # [L_moe, E, N]


def compute_hungarian_alignment(act: torch.Tensor, n_iters: int = 6):
    """
    Iterative Hungarian Alignment across all MoE layers:
    Finds a permutation perm[l] of [0..E-1] for each layer l so that column c across all
    layers activates on the same prompts (maximizing cosine similarity to the column consensus).
    """
    L_moe, E, N = act.shape
    # L2-normalize each expert's prompt-activation profile (centered to emphasize specialization!)
    prof = act - act.mean(dim=2, keepdim=True)
    prof = F.normalize(prof, dim=2)  # [L_moe, E, N]

    perms = [np.arange(E) for _ in range(L_moe)]

    def mean_cross_layer_sim(cur_perms):
        aligned = torch.stack([prof[l, cur_perms[l]] for l in range(L_moe)], dim=0)  # [L, E, N]
        # Pairwise cosine across layers for each column
        sims = []
        for l1 in range(L_moe):
            for l2 in range(l1 + 1, L_moe):
                sims.append((aligned[l1] * aligned[l2]).sum(dim=-1).mean().item())
        return float(np.mean(sims))

    sim_before = mean_cross_layer_sim(perms)

    for _ in range(n_iters):
        for l in range(L_moe):
            # Consensus of all OTHER layers
            others = torch.stack([prof[j, perms[j]] for j in range(L_moe) if j != l], dim=0).mean(dim=0)  # [E, N]
            others = F.normalize(others, dim=-1)
            # Cost matrix: [E_layer_l, E_columns]
            sim_mat = (prof[l] @ others.T).numpy()
            row_ind, col_ind = linear_sum_assignment(-sim_mat)
            # perm[l][col] = original expert index in layer l placed into column `col`
            new_p = np.empty(E, dtype=np.int64)
            for orig_e, target_col in zip(row_ind, col_ind):
                new_p[target_col] = orig_e
            perms[l] = new_p

    sim_after = mean_cross_layer_sim(perms)
    return perms, sim_before, sim_after


def apply_expert_permutations(model: DoubleRouterLM, perms: list[np.ndarray]) -> DoubleRouterLM:
    """In-place exact mathematical permutation of experts inside each MoE layer."""
    m = copy.deepcopy(model)
    l_moe = 0
    with torch.no_grad():
        for blk in m.blocks:
            if not blk.is_moe:
                continue
            p = torch.tensor(perms[l_moe], dtype=torch.long, device=blk.ffn.w13.device)
            blk.ffn.w13.data.copy_(blk.ffn.w13.data[p])
            blk.ffn.w2.data.copy_(blk.ffn.w2.data[p])
            blk.ffn.fine_router.weight.data.copy_(blk.ffn.fine_router.weight.data[p])
            if blk.ffn.expert_bias is not None:
                blk.ffn.expert_bias.data.copy_(blk.ffn.expert_bias.data[p])
            l_moe += 1
    return m


def build_double_router_from_token_moe(token_moe: DoubleRouterLM, top_m: int = 8) -> DoubleRouterLM:
    """Transfers ALL pretrained weights (embeddings, attention, dense FFN, shared FFN, experts, fine_router) into DoubleRouterLM."""
    cfg_dict = copy.deepcopy(token_moe.cfg.__dict__)
    cfg_dict["arch"] = "double_router"
    cfg_dict["coarse_top_m"] = top_m
    dr_cfg = ModelConfig(**cfg_dict)
    dr = DoubleRouterLM(dr_cfg).to(device)

    src_sd = token_moe.state_dict()
    dst_sd = dr.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k].copy_(v)
            copied += 1
    dr.load_state_dict(dst_sd)
    return dr


@torch.no_grad()
def eval_oracle_column_truncation(teacher_aligned: DoubleRouterLM, val_seqs: np.ndarray, val_doms: np.ndarray, top_m: int = 8):
    """
    Zero-shot test (0 training steps!):
    For each validation prompt, picks the Top-M vertical columns most used across all 6 layers
    by the teacher, then restricts EVERY MoE layer to choose top-K strictly within those M columns!
    """
    dr = build_double_router_from_token_moe(teacher_aligned, top_m=top_m)
    dr.eval()
    teacher_aligned.eval()
    E = teacher_aligned.cfg.num_experts
    n = len(val_seqs)
    total_ce = 0.0
    dom_ce = {d: 0.0 for d in range(4)}
    dom_cnt = {d: 0 for d in range(4)}

    for start in range(0, n, 32):
        end = min(start + 32, n)
        idxs = np.arange(start, end)
        x, y, p = make_batch(val_seqs, idxs, device, np.random.default_rng(0), fixed_prefix=64)
        B, T = x.shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, _, info = teacher_aligned(x, prefix_lens=p, update_bias=False, return_routing_info=True)
            # Oracle column counts across all 6 layers on prefix [0..P] (causal!)
            col_scores = torch.zeros((B, E), device=device, dtype=torch.float32)
            for chosen in info["fine_choices"]:
                # chosen: [B, T, K], use prefix tokens [:, :64, :] so it's strictly causal
                ch_pref = chosen[:, :64, :].reshape(B, -1)
                col_scores.scatter_add_(1, ch_pref, torch.ones_like(ch_pref, dtype=torch.float32))
            top_m_idx = torch.topk(col_scores, k=top_m, dim=-1).indices  # [B, M]
            ones_scale = torch.ones((B, top_m), device=device, dtype=torch.bfloat16)

            # Run DoubleRouter forward with oracle top_m_idx and uniform scale=1.0
            h = dr.tok_emb(x)
            for blk in dr.blocks:
                if blk.is_moe:
                    h, _, _ = blk(h, dr.rope_cos, dr.rope_sin, coarse_idx=top_m_idx, coarse_scale=ones_scale, update_bias=False)
                else:
                    h, _, _ = blk(h, dr.rope_cos, dr.rope_sin, update_bias=False)
            logits = dr.lm_head(dr.final_norm(h))

        pos = torch.arange(T, device=device).unsqueeze(0)
        ans_mask = pos >= p.unsqueeze(1)
        tok_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view(B, T)
        s_loss = (tok_loss * ans_mask).sum(dim=1) / ans_mask.sum(dim=1).clamp(min=1)
        total_ce += s_loss.sum().item()
        for l_val, d_val in zip(s_loss.cpu().tolist(), val_doms[idxs].tolist()):
            dom_ce[d_val] += l_val
            dom_cnt[d_val] += 1

    overall = total_ce / n
    return overall, {d: dom_ce[d] / dom_cnt[d] for d in range(4)}


@torch.no_grad()
def evaluate_routing_and_pruning(model: DoubleRouterLM, val_seqs: np.ndarray, val_doms: np.ndarray):
    model.eval()
    E = model.cfg.num_experts
    M = model.cfg.coarse_top_m
    overall, dom_avg = evaluate(model, val_seqs, val_doms, device, batch_size=32, fixed_prefix=64)

    # Collect coarse routing frequencies per domain
    freq = np.zeros((4, E), dtype=np.float64)
    dom_n = np.zeros(4, dtype=np.float64)
    for start in range(0, len(val_seqs), 32):
        end = min(start + 32, len(val_seqs))
        idxs = np.arange(start, end)
        x, _, p = make_batch(val_seqs, idxs, device, np.random.default_rng(0), fixed_prefix=64)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, _, info = model(x, prefix_lens=p, update_bias=False, return_routing_info=True)
        c_idx = info["coarse_idx"].cpu().numpy()
        for row, d in zip(c_idx, val_doms[idxs]):
            dom_n[d] += 1
            for c in row:
                freq[d, c] += 1
    freq /= np.maximum(dom_n[:, None], 1.0)
    col_sums = freq.sum(axis=0)
    alive = int((col_sums > 0.05).sum())
    purity = float(np.mean(freq.max(axis=0)[col_sums > 0.05] / col_sums[col_sums > 0.05])) if alive > 0 else 0.0

    # Pruning & Anti-Pruning
    pruning = {}
    for d in range(4):
        mask_d = val_doms == d
        d_s, d_d = val_seqs[mask_d], val_doms[mask_d]
        rank = np.argsort(-freq[d])
        base_ppl = math.exp(dom_avg[d])

        def _eval_cols(cols):
            m_t = torch.zeros(E, dtype=torch.bool, device=device)
            m_t[cols.tolist()] = True
            tot_l = 0.0
            for st in range(0, len(d_s), 32):
                en = min(st + 32, len(d_s))
                x, y, p = make_batch(d_s, np.arange(st, en), device, np.random.default_rng(0), fixed_prefix=64)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, ce, _, _ = model(x, targets=y, prefix_lens=p, allowed_columns=m_t, update_bias=False)
                tot_l += ce.item() * (en - st)
            ppl = math.exp(tot_l / len(d_s))
            return round(ppl, 2), round((ppl - base_ppl) / base_ppl * 100.0, 2)

        pruning[DOMAINS[d]] = {
            "full": round(base_ppl, 2),
            "best_8": _eval_cols(rank[:M]),
            "drop_top4": _eval_cols(rank[M // 2 :]),
            "worst_8": _eval_cols(rank[-M:]),
        }

    return overall, dom_avg, freq, purity, alive, pruning


def retrofit_self_distill(
    student: DoubleRouterLM,
    teacher: DoubleRouterLM,
    train_seqs: np.ndarray,
    val_seqs: np.ndarray,
    val_doms: np.ndarray,
    steps: int = 400,
    batch_size: int = 32,
    lr: float = 3e-4,
    router_only: bool = False,
    kl_weight: float = 0.55,
    anneal_schedule: list[tuple[int, int]] | None = None,
    warmup_router_steps: int = 60,
    label: str = "retrofit",
):
    """
    Phase 1 (60 steps): Warm-up CoarseRouter alone via BCE distillation against the teacher's
                        actual column activation distribution on the prompt.
    Phase 2 (N steps):  Self-distillation (0.5 * KL(student || teacher, T=2) + 0.5 * CE + aux)
                        with cosine LR schedule.
    """
    t0 = time.perf_counter()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    rng = np.random.default_rng(42)
    E = student.cfg.num_experts

    # --- Phase 1: CoarseRouter warm-up (teaches CoarseRouter which aligned columns the teacher uses!) ---
    if warmup_router_steps > 0:
        for p in student.parameters():
            p.requires_grad_(False)
        for p in student.coarse_router.parameters():
            p.requires_grad_(True)
        opt_r = torch.optim.AdamW(student.coarse_router.parameters(), lr=3e-3, weight_decay=0.01)
        student.train()
        for st in range(1, warmup_router_steps + 1):
            idxs = rng.integers(0, len(train_seqs), size=batch_size)
            x, _, p_lens = make_batch(train_seqs, idxs, device, rng)
            B = x.size(0)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, _, t_info = teacher(x, prefix_lens=p_lens, update_bias=False, return_routing_info=True)
                # Target soft distribution over columns used by teacher across all 6 layers
                col_cnt = torch.zeros((B, E), device=device, dtype=torch.float32)
                for ch in t_info["fine_choices"]:
                    col_cnt.scatter_add_(1, ch.reshape(B, -1), torch.ones((B, ch.numel() // B), device=device))
                # Top-8 binary/soft target for sigmoid coarse router
                top_vals = torch.topk(col_cnt, k=student.cfg.coarse_top_m, dim=-1).values[:, -1:]
                targets_bin = (col_cnt >= top_vals).float()

                h = student.tok_emb(x)
                for i in range(student.cfg.n_dense_layers):
                    h, _, _ = student.blocks[i](h, student.rope_cos, student.rope_sin, update_bias=False)

            opt_r.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, probs, c_aux = student.coarse_router(h, prefix_lens=p_lens, update_bias=True)
            bce = F.binary_cross_entropy(probs.float().clamp(1e-5, 1.0 - 1e-5), targets_bin)
            loss_r = bce + 0.02 * c_aux.float()
            loss_r.backward()
            torch.nn.utils.clip_grad_norm_(student.coarse_router.parameters(), 1.0)
            opt_r.step()

    # --- Phase 2: Self-Distillation (KL + CE) ---
    if router_only:
        for p in student.parameters():
            p.requires_grad_(False)
        for p in student.coarse_router.parameters():
            p.requires_grad_(True)
        for blk in student.blocks:
            if blk.is_moe:
                for p in blk.ffn.fine_router.parameters():
                    p.requires_grad_(True)
        trainable = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr * 3.0, weight_decay=0.01)
    else:
        for p in student.parameters():
            p.requires_grad_(True)
        # Higher LR for fresh CoarseRouter, gentle LR for pretrained backbone/experts
        coarse_params = list(student.coarse_router.parameters())
        coarse_ids = {id(p) for p in coarse_params}
        rest_params = [p for p in student.parameters() if id(p) not in coarse_ids]
        opt = torch.optim.AdamW([
            {"params": coarse_params, "lr": lr * 4.0},
            {"params": rest_params, "lr": lr},
        ], weight_decay=0.05)

    student.train()
    T_kl = 2.0
    for st in range(1, steps + 1):
        # Cosine LR decay
        prog = st / steps
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg_i, pg in enumerate(opt.param_groups):
            base = (lr * 4.0 if (not router_only and pg_i == 0) else (lr * 3.0 if router_only else lr))
            pg["lr"] = base * mult

        cur_m = student.cfg.coarse_top_m
        if anneal_schedule:
            for th, m_val in anneal_schedule:
                if st >= th:
                    cur_m = m_val

        idxs = rng.integers(0, len(train_seqs), size=batch_size)
        x, y, p_lens = make_batch(train_seqs, idxs, device, rng)
        B, T = x.shape

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_logits, _, _, _ = teacher(x, prefix_lens=p_lens, update_bias=False)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_logits, s_ce, s_tot, _ = student(
                x, targets=y, prefix_lens=p_lens, active_top_m=cur_m, update_bias=True
            )
            aux_only = s_tot - s_ce

            # Masked KL distillation strictly on continuation tokens (pos >= p_lens)
            pos = torch.arange(T, device=device).unsqueeze(0)
            ans_mask = (pos >= p_lens.unsqueeze(1)).unsqueeze(-1)  # [B, T, 1]
            s_logp = F.log_softmax(s_logits.float() / T_kl, dim=-1)
            t_prob = F.softmax(t_logits.float() / T_kl, dim=-1)
            kl_tok = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1)  # [B, T]
            kl_loss = (kl_tok * ans_mask.squeeze(-1)).sum() / ans_mask.sum().clamp(min=1) * (T_kl * T_kl)

            loss = kl_weight * kl_loss + (1.0 - kl_weight) * s_ce + aux_only

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

    elapsed = time.perf_counter() - t0
    val_ce, dom_avg, freq, purity, alive, pruning = evaluate_routing_and_pruning(student, val_seqs, val_doms)
    print(
        f"  [{label:28s}] {elapsed:5.1f}s | val_ppl={math.exp(val_ce):6.2f} (ce={val_ce:.4f}) | "
        f"EN={math.exp(dom_avg[0]):5.1f} RU={math.exp(dom_avg[1]):5.1f} CODE={math.exp(dom_avg[2]):5.1f} MATH={math.exp(dom_avg[3]):5.1f} | "
        f"purity={purity:.3f} alive={alive}/32",
        flush=True,
    )
    student.cpu()
    del opt
    torch.cuda.empty_cache()
    return {
        "label": label,
        "elapsed_s": round(elapsed, 1),
        "val_ce": round(val_ce, 4),
        "val_ppl": round(math.exp(val_ce), 2),
        "dom_ppl": {DOMAINS[d]: round(math.exp(dom_avg[d]), 2) for d in range(4)},
        "purity": round(purity, 3),
        "alive": alive,
        "pruning": pruning,
        "freq": freq,
    }


def continue_token_moe_control(tok_model: DoubleRouterLM, train_seqs: np.ndarray, val_seqs: np.ndarray, val_doms: np.ndarray, steps: int = 400, lr: float = 4e-4):
    """Fair iso-step control: continue training Original Token-MoE (M=32/32) for +400 steps on the exact same data."""
    t0 = time.perf_counter()
    m = copy.deepcopy(tok_model).to(device)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05)
    rng = np.random.default_rng(42)
    for st in range(1, steps + 1):
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        opt.param_groups[0]["lr"] = lr * mult
        idxs = rng.integers(0, len(train_seqs), size=32)
        x, y, p_lens = make_batch(train_seqs, idxs, device, rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, tot, _ = m(x, targets=y, prefix_lens=p_lens, update_bias=True)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    val_ce, dom_avg = evaluate(m, val_seqs, val_doms, device, batch_size=32, fixed_prefix=64)
    elapsed = time.perf_counter() - t0
    print(
        f"  [{'CTRL: Token-MoE +400 steps':28s}] {elapsed:5.1f}s | val_ppl={math.exp(val_ce):6.2f} (ce={val_ce:.4f}) | "
        f"EN={math.exp(dom_avg[0]):5.1f} RU={math.exp(dom_avg[1]):5.1f} CODE={math.exp(dom_avg[2]):5.1f} MATH={math.exp(dom_avg[3]):5.1f} | (M=32/32)",
        flush=True,
    )
    m.cpu()
    del m, opt
    torch.cuda.empty_cache()
    return round(math.exp(val_ce), 2), {DOMAINS[d]: round(math.exp(dom_avg[d]), 2) for d in range(4)}


def save_heatmap(freq: np.ndarray, purity: float, title: str, path: Path):
    col_order = np.lexsort((-freq.max(axis=0), np.argmax(freq, axis=0)))
    mat = freq[:, col_order]
    fig, ax = plt.subplots(figsize=(14, 3.8), dpi=160)
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(4))
    ax.set_yticklabels([d.upper() for d in DOMAINS], fontsize=11, fontweight="bold")
    ax.set_xticks(range(freq.shape[1]))
    ax.set_xticklabels([f"C{c}" for c in col_order], fontsize=8, rotation=45)
    ax.set_title(f"{title} — purity={purity:.3f}", fontsize=11, fontweight="bold")
    for i in range(4):
        for j in range(freq.shape[1]):
            if mat[i, j] >= 0.15:
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                        color=("white" if mat[i, j] > 0.55 else "black"), fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    print(f"=== Retrofitting Classic Token-MoE (E=32, K=3) -> DoubleRouter (M=8/32) on {torch.cuda.get_device_name(0)} ===\n")
    train_seqs, train_doms, val_seqs, val_doms, _ = load_data(ROOT / "data")

    # 0. Load Baselines
    ck_tok = torch.load(ROOT / "results" / "token_moe_e32.pt", map_location="cpu", weights_only=False)
    tok_model = DoubleRouterLM(ModelConfig(**ck_tok["cfg"])).to(device)
    tok_model.load_state_dict(ck_tok["state_dict"])

    ck_dr = torch.load(ROOT / "results" / "double_router_v4.pt", map_location="cpu", weights_only=False)
    dr_native = DoubleRouterLM(ModelConfig(**ck_dr["cfg"])).to(device)
    dr_native.load_state_dict(ck_dr["state_dict"])

    tok_ce, tok_dom = evaluate(tok_model, val_seqs, val_doms, device, batch_size=32, fixed_prefix=64)
    dr_ce, dr_dom, dr_freq, dr_pur, dr_alive, dr_prune = evaluate_routing_and_pruning(dr_native, val_seqs, val_doms)

    print("=== 0. Baselines (1,500 pretrain steps = 12.3M tokens) ===")
    print(f"  [Original Token-MoE M=32/32] val_ppl={math.exp(tok_ce):6.2f} (ce={tok_ce:.4f}) | EN={math.exp(tok_dom[0]):5.1f} RU={math.exp(tok_dom[1]):5.1f} CODE={math.exp(tok_dom[2]):5.1f} MATH={math.exp(tok_dom[3]):5.1f}")
    print(f"  [Native DoubleRouter M=8/32] val_ppl={math.exp(dr_ce):6.2f} (ce={dr_ce:.4f}) | EN={math.exp(dr_dom[0]):5.1f} RU={math.exp(dr_dom[1]):5.1f} CODE={math.exp(dr_dom[2]):5.1f} MATH={math.exp(dr_dom[3]):5.1f} | purity={dr_pur:.3f} alive={dr_alive}/32\n")

    # 1. Unsupervised Hungarian Vertical Alignment (0 training steps!)
    print("=== 1. Unsupervised Hungarian Vertical Alignment (0 training steps!) ===")
    act = collect_teacher_profiles(tok_model, train_seqs, n_samples=512)
    perms, sim_before, sim_after = compute_hungarian_alignment(act, n_iters=8)
    tok_aligned = apply_expert_permutations(tok_model, perms)
    aligned_ce, _ = evaluate(tok_aligned, val_seqs, val_doms, device, batch_size=32, fixed_prefix=64)
    print(f"  Cross-layer column cosine similarity : {sim_before:+.4f} -> {sim_after:+.4f}")
    print(f"  Exact equivalence check after perm   : Δval_ce = {abs(aligned_ce - tok_ce):.6f} (PPL {math.exp(tok_ce):.2f} -> {math.exp(aligned_ce):.2f})\n")

    # 2. Zero-Shot Oracle Top-8 Column Truncation (0 training steps!)
    print("=== 2. Zero-Shot M=8 Truncation (-75% columns, 0 training steps!) ===")
    zs_raw_ce, zs_raw_dom = eval_oracle_column_truncation(tok_model, val_seqs, val_doms, top_m=8)
    zs_aln_ce, zs_aln_dom = eval_oracle_column_truncation(tok_aligned, val_seqs, val_doms, top_m=8)
    print(f"  [Zero-Shot M=8 UNALIGNED   ] val_ppl={math.exp(zs_raw_ce):6.2f} (+{(math.exp(zs_raw_ce)/math.exp(tok_ce)-1)*100:5.1f}%) | EN={math.exp(zs_raw_dom[0]):5.1f} RU={math.exp(zs_raw_dom[1]):5.1f} CODE={math.exp(zs_raw_dom[2]):5.1f} MATH={math.exp(zs_raw_dom[3]):5.1f}")
    print(f"  [Zero-Shot M=8 ALIGNED     ] val_ppl={math.exp(zs_aln_ce):6.2f} (+{(math.exp(zs_aln_ce)/math.exp(tok_ce)-1)*100:5.1f}%) | EN={math.exp(zs_aln_dom[0]):5.1f} RU={math.exp(zs_aln_dom[1]):5.1f} CODE={math.exp(zs_aln_dom[2]):5.1f} MATH={math.exp(zs_aln_dom[3]):5.1f}\n")

    dr_native.cpu()
    del dr_native
    torch.cuda.empty_cache()

    # 3. Fair Control + Self-Distillation Retrofits
    print("=== 3. Fair Iso-Step Control & Self-Distillation Retrofits (+400 steps = 3.3M tok) ===")
    ctrl_ppl, ctrl_dom = continue_token_moe_control(tok_model, train_seqs, val_seqs, val_doms, steps=400, lr=4e-4)

    res_a = retrofit_self_distill(
        build_double_router_from_token_moe(tok_model, top_m=8), tok_model,
        train_seqs, val_seqs, val_doms, steps=400, lr=4e-4, router_only=False, kl_weight=0.55, label="A: Naive Unaligned (KL+CE)"
    )
    res_b = retrofit_self_distill(
        build_double_router_from_token_moe(tok_aligned, top_m=8), tok_aligned,
        train_seqs, val_seqs, val_doms, steps=400, lr=4e-4, router_only=True, kl_weight=0.55, label="B: Aligned Router-Only"
    )
    res_p = retrofit_self_distill(
        build_double_router_from_token_moe(tok_aligned, top_m=8), tok_aligned,
        train_seqs, val_seqs, val_doms, steps=400, lr=4e-4, router_only=False, kl_weight=1.0, label="C1: Aligned PURE-KL (0% CE)"
    )
    res_c = retrofit_self_distill(
        build_double_router_from_token_moe(tok_aligned, top_m=8), tok_aligned,
        train_seqs, val_seqs, val_doms, steps=400, lr=4e-4, router_only=False, kl_weight=0.55, label="C2: Aligned Full (KL+CE)"
    )
    res_d = retrofit_self_distill(
        build_double_router_from_token_moe(tok_aligned, top_m=8), tok_aligned,
        train_seqs, val_seqs, val_doms, steps=450, lr=4e-4, router_only=False, kl_weight=0.55,
        anneal_schedule=[(1, 16), (151, 12), (281, 8)], label="D: Aligned Anneal 16->12->8"
    )

    all_res = [res_a, res_b, res_p, res_c, res_d]
    best = min(all_res, key=lambda r: r["val_ppl"])
    print(f"\n=== 4. Surgical -75% Pruning & Anti-Pruning on Best Retrofit ({best['label']}) vs Native DoubleRouter ===")
    for dom in DOMAINS:
        bp = best["pruning"][dom]
        np_ = dr_prune[dom]
        print(
            f"  [{dom.upper():4s}] Retrofit: Full {bp['full']:5.1f} | BEST-8 {bp['best_8'][0]:5.1f} ({bp['best_8'][1]:+5.2f}%) | "
            f"Drop TOP-4 ({bp['drop_top4'][1]:+6.2f}%) | WORST-8 ({bp['worst_8'][1]:+6.2f}%)  ||  "
            f"Native: Full {np_['full']:5.1f} | BEST-8 ({np_['best_8'][1]:+5.2f}%) | WORST-8 ({np_['worst_8'][1]:+6.2f}%)"
        )

    hm_path = OUT_DIR / "heatmap_retrofitted_moe.png"
    save_heatmap(best["freq"], best["purity"], f"Retrofitted Token-MoE -> DoubleRouter ({best['label']})", hm_path)
    print(f"\nSaved heatmap -> {hm_path}")

    summary = {
        "original_token_moe_ppl": round(math.exp(tok_ce), 2),
        "continued_token_moe_ctrl_ppl": ctrl_ppl,
        "continued_token_moe_ctrl_dom": ctrl_dom,
        "native_double_router_ppl": round(math.exp(dr_ce), 2),
        "native_double_router_purity": round(dr_pur, 3),
        "alignment_sim_before": round(sim_before, 4),
        "alignment_sim_after": round(sim_after, 4),
        "zeroshot_m8_unaligned_ppl": round(math.exp(zs_raw_ce), 2),
        "zeroshot_m8_aligned_ppl": round(math.exp(zs_aln_ce), 2),
        "retrofits": [{k: v for k, v in r.items() if k != "freq"} for r in all_res],
    }
    out_json = OUT_DIR / "retrofit_moe_results.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved JSON -> {out_json}\nDONE!")


if __name__ == "__main__":
    main()
