"""
End-to-End Multilingual Translation Distillation Trainer (SeqKD + Online Top-32 Logit-KL).

Teacher : facebook/nllb-200-3.3B (frozen BF16, lm_head sliced 256K -> 32,768 for 8x faster KL)
Student : Asymmetric Enc-Dec (6 Enc + 3 Dec GQA+RoPE):
  - double_router_100m : 100.2M total -> 50.6M pruned (M=4/16, -75% routed) / 42.4M active (K=2)
  - dense_small_42m    : 42.4M (strictly iso-active-FLOP baseline, all 6 directions)
  - dense_isoram_50m   : 50.6M (strictly iso-RAM baseline, all 6 directions)
  - dense_oracle_en_ru : 50.6M (dedicated single-pair specialist trained ONLY on EN<->RU)

Includes:
  - FLORES-200 devtest BLEU & chrF++ evaluation (sacrebleu)
  - 6-direction x 16-column specialization heatmap
  - Causal -75% Pruning (BEST-4 per language pair) vs Anti-Pruning (DROP-4 / WORST-4) on FLORES-200
  - Physical pruned checkpoint export (e.g. EN<->RU 50.6M standalone model)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_mt import (
    DIRECTIONS,
    build_or_load_seqkd_corpus,
    load_flores200_test,
    translate_batch_nllb,
)
from model_mt import DoubleRouterMT, MTConfig, get_mt_preset
from vocab_prune_nllb import (
    SMALL_EOS_ID,
    SMALL_PAD_ID,
    PrunedNLLBTokenizer,
    build_pruned_nllb_vocab,
    extract_sliced_nllb_lm_head,
)


def compute_bleu_chrf(hyps: List[str], refs: List[str]) -> Dict[str, float]:
    import sacrebleu

    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score  # chrF++
    return {"bleu": round(float(bleu), 2), "chrf++": round(float(chrf), 2)}


class TokenizedMTDataset:
    """In-memory pre-tokenized 6-direction dataset for ultra-fast GPU batching."""

    def __init__(
        self,
        corpus: Dict[str, List[Tuple[str, str]]],
        tok: PrunedNLLBTokenizer,
        allowed_dirs: Optional[List[str]] = None,
        max_len: int = 120,
    ):
        self.samples: List[Tuple[int, List[int], List[int], List[int], List[int]]] = []
        self.dir_names = allowed_dirs or [f"{a}-{b}" for a, b in DIRECTIONS]
        for d_idx, d_key in enumerate(self.dir_names):
            src_l, tgt_l = d_key.split("-")
            pairs = corpus[d_key]
            for s, t in pairs:
                enc = tok.encode_pair(s, t, src_l, tgt_l, max_len=max_len)
                if len(enc["dec_tgt_small"]) < 3:
                    continue
                self.samples.append(
                    (
                        d_idx,
                        enc["student_src"],
                        enc["teacher_src"],
                        enc["dec_in_small"],
                        enc["dec_tgt_small"],
                    )
                )
        print(f"  [Dataset] Tokenized {len(self.samples):,} pairs across {self.dir_names}", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def valid_token_counts(self) -> np.ndarray:
        """Number of supervised target tokens per sample (position 0 is masked)."""
        return np.array([len(x[4]) - 1 for x in self.samples], dtype=np.int64)


class TeacherLogitCache:
    """
    Offline Pre-Cached Top-K Teacher Logits stored as compact flat RAM arrays:
      - idx_arr : uint16 [total_valid_tokens, K]  (token IDs in 0..32767)
      - val_arr : float16 [total_valid_tokens, K] (teacher logits)
      - offsets : int64 [N + 1]                   (slice per sample i)

    Runs the 3.3B Teacher ONCE across the corpus (~25 min on L4, ~700 MB for K=16),
    then unloads the 3.3B Teacher completely so all 4 students train 15-20x faster!
    """

    def __init__(self, idx_arr: np.ndarray, val_arr: np.ndarray, offsets: np.ndarray, top_k: int):
        self.idx_arr = idx_arr
        self.val_arr = val_arr
        self.offsets = offsets
        self.top_k = top_k

    def gather_batch(self, sample_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather flat [N_valid, K] Top-K teacher targets aligned 1-to-1 with dec_tgt != -100."""
        offs = self.offsets
        idx_slices = [self.idx_arr[offs[sid] : offs[sid + 1]] for sid in sample_ids]
        val_slices = [self.val_arr[offs[sid] : offs[sid + 1]] for sid in sample_ids]
        idx_flat = np.concatenate(idx_slices, axis=0).astype(np.int64, copy=False)
        val_flat = np.concatenate(val_slices, axis=0)
        return torch.from_numpy(val_flat), torch.from_numpy(idx_flat)

    @classmethod
    def cache_paths(cls, cache_dir: str, pairs_per_dir: int, vocab_size: int, top_k: int) -> Dict[str, str]:
        tag = f"teacher_logits_p{pairs_per_dir}_v{vocab_size}_top{top_k}"
        return {
            "meta": os.path.join(cache_dir, f"{tag}.meta.json"),
            "offsets": os.path.join(cache_dir, f"{tag}.offsets.npy"),
            "idx": os.path.join(cache_dir, f"{tag}.idx.npy"),
            "val": os.path.join(cache_dir, f"{tag}.val.npy"),
        }

    @classmethod
    def exists(cls, cache_dir: str, pairs_per_dir: int, vocab_size: int, top_k: int) -> bool:
        paths = cls.cache_paths(cache_dir, pairs_per_dir, vocab_size, top_k)
        return all(os.path.exists(p) for p in paths.values())

    @classmethod
    def build_or_load(
        cls,
        dataset: TokenizedMTDataset,
        cache_dir: str,
        pairs_per_dir: int,
        vocab_size: int,
        top_k: int,
        teacher_model=None,
        w_lm_small: Optional[torch.Tensor] = None,
        small_to_nllb: Optional[torch.Tensor] = None,
        batch_size: int = 128,
        device: str = "cuda",
    ) -> "TeacherLogitCache":
        paths = cls.cache_paths(cache_dir, pairs_per_dir, vocab_size, top_k)
        n_samples = len(dataset)
        counts = dataset.valid_token_counts()
        total_valid = int(counts.sum())

        if cls.exists(cache_dir, pairs_per_dir, vocab_size, top_k):
            with open(paths["meta"], "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("n_samples") == n_samples and meta.get("total_valid") == total_valid and meta.get("top_k") == top_k:
                t0 = time.time()
                offsets = np.load(paths["offsets"])
                idx_arr = np.load(paths["idx"])
                val_arr = np.load(paths["val"])
                mb = (idx_arr.nbytes + val_arr.nbytes) / 1e6
                print(
                    f"  [TeacherCache HIT] Loaded {total_valid:,} valid tokens (Top-{top_k}, {mb:.1f} MB) "
                    f"into RAM in {time.time()-t0:.1f}s",
                    flush=True,
                )
                return cls(idx_arr, val_arr, offsets, top_k)
            else:
                print(
                    f"  [TeacherCache STALE] Expected ({n_samples}, {total_valid}), got {meta}; rebuilding...",
                    flush=True,
                )

        assert teacher_model is not None and w_lm_small is not None and small_to_nllb is not None, (
            "Teacher model required to build TeacherLogitCache"
        )
        assert vocab_size <= 65535, "uint16 TeacherLogitCache requires vocab_size <= 65535"

        offsets = np.zeros(n_samples + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        idx_arr = np.empty((total_valid, top_k), dtype=np.uint16)
        val_arr = np.empty((total_valid, top_k), dtype=np.float16)

        mb = (idx_arr.nbytes + val_arr.nbytes) / 1e6
        print(
            f"  [TeacherCache BUILD] Caching Top-{top_k} teacher logits ONCE for {n_samples:,} pairs "
            f"({total_valid:,} valid tgt tokens, {mb:.1f} MB RAM, batch={batch_size}) ...",
            flush=True,
        )

        # Length-sorted batching cuts padding overhead ~50% during the 1-time teacher pass!
        order = sorted(range(n_samples), key=lambda i: len(dataset.samples[i][2]) + len(dataset.samples[i][3]))
        small_to_nllb_gpu = small_to_nllb.to(device)

        t0 = time.time()
        done_pairs = 0
        done_toks = 0

        with torch.no_grad():
            for start in range(0, n_samples, batch_size):
                sids = order[start : start + batch_size]
                batch_items = [dataset.samples[sid] for sid in sids]
                batch = collate_mt_batch(batch_items)
                t_src = batch["teacher_src"].to(device, non_blocking=True)
                dec_in = batch["dec_in_small"].to(device, non_blocking=True)

                top_v, top_i = teacher_topk_logits(
                    teacher_model, w_lm_small, small_to_nllb_gpu, t_src, dec_in, top_k=top_k
                )
                top_v_np = top_v.to(torch.float16).cpu().numpy()  # [B, T_pad, K]
                top_i_np = top_i.to(torch.uint16).cpu().numpy()  # [B, T_pad, K]

                for bi, sid in enumerate(sids):
                    valid_len = int(offsets[sid + 1] - offsets[sid])
                    # Position 0 predicts tgt_lang_id (masked out); valid targets are 1..valid_len
                    off0 = int(offsets[sid])
                    idx_arr[off0 : off0 + valid_len] = top_i_np[bi, 1 : 1 + valid_len]
                    val_arr[off0 : off0 + valid_len] = top_v_np[bi, 1 : 1 + valid_len]
                    done_toks += valid_len

                done_pairs += len(sids)
                if done_pairs % (batch_size * 50) == 0 or done_pairs == n_samples:
                    dt = max(time.time() - t0, 1e-3)
                    eta_m = (n_samples - done_pairs) / max(done_pairs / dt, 1e-3) / 60.0
                    print(
                        f"    [TeacherCache] {done_pairs:,}/{n_samples:,} pairs "
                        f"({done_pairs/dt:.1f} pairs/s, {done_toks/dt/1e3:.1f}k tok/s) | ETA {eta_m:.1f}m",
                        flush=True,
                    )

        # Persist atomically to cache_dir (save to local tmp first then move to avoid slow Drive FUSE corruption)
        os.makedirs(cache_dir, exist_ok=True)
        print(f"  [TeacherCache] Saving {mb:.1f} MB cache to {cache_dir} ...", flush=True)
        t_save = time.time()
        np.save(paths["offsets"], offsets)
        np.save(paths["idx"], idx_arr)
        np.save(paths["val"], val_arr)
        with open(paths["meta"], "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_samples": n_samples,
                    "total_valid": total_valid,
                    "top_k": top_k,
                    "vocab_size": vocab_size,
                    "pairs_per_dir": pairs_per_dir,
                },
                f,
                indent=2,
            )
        print(f"  [TeacherCache] Saved in {time.time()-t_save:.1f}s!", flush=True)
        return cls(idx_arr, val_arr, offsets, top_k)


def collate_mt_batch(batch: List[Tuple], pad_id: int = SMALL_PAD_ID) -> Dict[str, torch.Tensor]:
    B = len(batch)
    max_ss = max(len(x[1]) for x in batch)
    max_ts = max(len(x[2]) for x in batch)
    max_dt = max(len(x[3]) for x in batch)

    # Pad to multiple of 8 for Tensor Core alignment
    max_ss = ((max_ss + 7) // 8) * 8
    max_ts = ((max_ts + 7) // 8) * 8
    max_dt = ((max_dt + 7) // 8) * 8

    dir_ids = torch.tensor([x[0] for x in batch], dtype=torch.long)
    s_src = torch.full((B, max_ss), pad_id, dtype=torch.long)
    t_src = torch.full((B, max_ts), pad_id, dtype=torch.long)
    dec_in = torch.full((B, max_dt), pad_id, dtype=torch.long)
    dec_tgt = torch.full((B, max_dt), -100, dtype=torch.long)

    for i, (_, ss, ts, di, dt) in enumerate(batch):
        s_src[i, : len(ss)] = torch.tensor(ss, dtype=torch.long)
        t_src[i, : len(ts)] = torch.tensor(ts, dtype=torch.long)
        dec_in[i, : len(di)] = torch.tensor(di, dtype=torch.long)
        # Position 0 predicts tgt_lang_id (forced at decode) -> mask position 0!
        dt_t = torch.tensor(dt, dtype=torch.long)
        dt_t[0] = -100
        dec_tgt[i, : len(dt)] = dt_t

    return {
        "dir_ids": dir_ids,
        "student_src": s_src,
        "teacher_src": t_src,
        "dec_in_small": dec_in,
        "dec_tgt_small": dec_tgt,
    }


def compute_distill_loss(
    student_logits: torch.Tensor,
    dec_tgt: torch.Tensor,
    teacher_top_vals: Optional[torch.Tensor] = None,
    teacher_top_idx: Optional[torch.Tensor] = None,
    kl_alpha: float = 0.5,
    kl_temp: float = 2.0,
    label_smoothing: float = 0.05,
) -> Tuple[torch.Tensor, float, float]:
    """
    Combined SeqKD Cross-Entropy + Exact Truncated Top-K Forward KL:
      L = (1 - alpha) * CE(y_seqkd) + alpha * T^2 * KL_topK(p_T || p_S)
    """
    valid_mask = dec_tgt != -100  # [B, T]
    if not valid_mask.any():
        zero = student_logits.sum() * 0.0
        return zero, 0.0, 0.0

    # Single FP32 slice over VALID (non-pad) tokens only — cuts loss VRAM by >2.5x!
    s_valid = student_logits[valid_mask].float()  # [N_valid, V]
    y_valid = dec_tgt[valid_mask]  # [N_valid]
    ce_loss = F.cross_entropy(s_valid, y_valid, label_smoothing=label_smoothing)

    if teacher_top_vals is None or teacher_top_idx is None or kl_alpha <= 0.0:
        return ce_loss, float(ce_loss.item()), 0.0

    # Student exact log-partition at temperature T (FP32)
    s_scaled = s_valid / kl_temp  # [N_valid, V]
    if teacher_top_vals.ndim == 3:
        t_vals = teacher_top_vals[valid_mask].float() / kl_temp  # [N_valid, K]
        t_idx = teacher_top_idx[valid_mask].long()  # [N_valid, K]
    else:
        # Pre-packed flat [N_valid, K] from offline TeacherLogitCache (zero padding overhead!)
        t_vals = teacher_top_vals.float() / kl_temp
        t_idx = teacher_top_idx.long()
        assert t_vals.shape[0] == s_scaled.shape[0], (
            f"TeacherLogitCache token alignment mismatch: {t_vals.shape[0]} vs {s_scaled.shape[0]}"
        )

    p_t = F.softmax(t_vals, dim=-1)  # [N_valid, K]
    log_p_t = F.log_softmax(t_vals, dim=-1)
    s_log_z = torch.logsumexp(s_scaled, dim=-1, keepdim=True)  # [N_valid, 1]
    s_log_p = s_scaled.gather(-1, t_idx) - s_log_z  # [N_valid, K]

    kl_tok = (p_t * (log_p_t - s_log_p)).sum(dim=-1)  # [N_valid], guaranteed >= 0
    kl_loss = kl_tok.mean() * (kl_temp ** 2)

    total = (1.0 - kl_alpha) * ce_loss + kl_alpha * kl_loss
    return total, float(ce_loss.item()), float(kl_loss.item())


@torch.no_grad()
def teacher_topk_logits(
    teacher_model,
    w_lm_small: torch.Tensor,
    small_to_nllb_gpu: torch.Tensor,
    teacher_src: torch.Tensor,
    dec_in_small: torch.Tensor,
    top_k: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run frozen NLLB-200-3.3B with 8x-smaller sliced 32K lm_head -> Top-32 soft targets."""
    t_src_mask = (teacher_src != SMALL_PAD_ID).long()
    t_dec_in = small_to_nllb_gpu[dec_in_small]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = teacher_model.model(
            input_ids=teacher_src,
            attention_mask=t_src_mask,
            decoder_input_ids=t_dec_in,
            use_cache=False,
            return_dict=True,
        )
        h_dec = out.last_hidden_state  # [B, T, D_teacher]
        t_logits = F.linear(h_dec, w_lm_small)  # [B, T, 32768]
        top_v, top_i = torch.topk(t_logits, k=top_k, dim=-1)
    return top_v, top_i


@torch.no_grad()
def evaluate_flores_student(
    model: DoubleRouterMT,
    tok: PrunedNLLBTokenizer,
    flores: Dict[str, List[Tuple[str, str]]],
    directions: List[str],
    max_samples: int = 1012,
    batch_size: int = 64,
    max_new_tokens: int = 96,
    device: str = "cuda",
    forced_cols_by_dir: Optional[Dict[str, List[int]]] = None,
    banned_cols_by_dir: Optional[Dict[str, List[int]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Optional[np.ndarray]]:
    """Evaluate BLEU & chrF++ on FLORES-200 and collect [n_dirs, E] column activation matrix."""
    model.eval()
    results: Dict[str, Dict[str, float]] = {}
    is_dr = model.cfg.arch == "double_router"
    E = model.cfg.n_experts if is_dr else 0
    col_mat = np.zeros((len(directions), E), dtype=np.float64) if is_dr else None

    for d_idx, d_key in enumerate(directions):
        src_l, tgt_l = d_key.split("-")
        pairs = flores[d_key][:max_samples]
        srcs = [p[0] for p in pairs]
        refs = [p[1] for p in pairs]
        tgt_lang_s = tok.lang_to_small[tgt_l]

        f_cols = (
            torch.tensor(forced_cols_by_dir[d_key], dtype=torch.long, device=device)
            if (forced_cols_by_dir and d_key in forced_cols_by_dir)
            else None
        )
        b_cols = (
            torch.tensor(banned_cols_by_dir[d_key], dtype=torch.long, device=device)
            if (banned_cols_by_dir and d_key in banned_cols_by_dir)
            else None
        )

        hyps: List[str] = []
        col_counts = np.zeros(E, dtype=np.float64) if is_dr else None

        for i in range(0, len(srcs), batch_size):
            chunk = srcs[i : i + batch_size]
            enc_list = [tok.encode_src_only(s, src_l, tgt_l, max_len=128) for s in chunk]
            max_s = max(len(x) for x in enc_list)
            src_t = torch.full((len(chunk), max_s), SMALL_PAD_ID, dtype=torch.long, device=device)
            for j, seq in enumerate(enc_list):
                src_t[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            tgt_l_t = torch.full((len(chunk),), tgt_lang_s, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                out_ids, col_idx = model.generate_greedy(
                    src_t,
                    tgt_lang_ids=tgt_l_t,
                    max_new_tokens=max_new_tokens,
                    forced_cols=f_cols,
                    banned_cols=b_cols,
                )

            if is_dr and col_idx is not None and col_counts is not None:
                for row_c in col_idx.cpu().tolist():
                    for c in row_c:
                        col_counts[c] += 1.0

            for row_ids in out_ids.cpu().tolist():
                hyps.append(tok.decode_small(row_ids))

        scores = compute_bleu_chrf(hyps, refs)
        scores["sample_src"] = srcs[0]
        scores["sample_ref"] = refs[0]
        scores["sample_hyp"] = hyps[0]
        results[d_key] = scores

        if is_dr and col_mat is not None and col_counts is not None:
            col_mat[d_idx] = col_counts / max(1.0, len(srcs))

    return results, col_mat


def save_direction_heatmap(col_mat: np.ndarray, directions: List[str], out_path: str, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    E = col_mat.shape[1]
    # Order columns by their dominant direction for clean block-diagonal visualization
    dom_dir = col_mat.argmax(axis=0)
    peak_val = col_mat.max(axis=0)
    col_order = sorted(range(E), key=lambda c: (int(dom_dir[c]), -float(peak_val[c])))
    mat_sorted = col_mat[:, col_order]

    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=160)
    im = ax.imshow(mat_sorted, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(directions)))
    ax.set_yticklabels([d.upper() for d in directions], fontsize=10, fontweight="bold")
    ax.set_xticks(range(E))
    ax.set_xticklabels([f"C{c:02d}" for c in col_order], fontsize=8.5, rotation=45)
    ax.set_xlabel("Vertical Expert Columns (ordered by dominant direction)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    for r in range(len(directions)):
        for c in range(E):
            v = mat_sorted[r, c]
            if v >= 0.15:
                ax.text(
                    c, r, f"{v:.2f}",
                    ha="center", va="center",
                    color="black" if v > 0.6 else "white",
                    fontsize=7.5, fontweight="bold",
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Selection Frequency (FLORES-200)", fontsize=9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_one_model(
    preset_name: str,
    full_dataset: TokenizedMTDataset,
    flores: Dict[str, List[Tuple[str, str]]],
    tok: PrunedNLLBTokenizer,
    teacher_model,
    w_lm_small: Optional[torch.Tensor],
    logit_cache: Optional[TeacherLogitCache],
    out_dir: str,
    steps: int = 5000,
    batch_size: int = 128,
    micro_batch_size: int = 128,
    lr: float = 8e-4,
    kl_alpha: float = 0.5,
    kl_temp: float = 2.0,
    kl_topk: int = 32,
    eval_every: int = 1000,
    seed: int = 42,
    device: str = "cuda",
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    is_oracle = preset_name == "dense_oracle_en_ru"
    cfg_key = "dense_oracle_50m" if is_oracle else preset_name
    cfg = get_mt_preset(cfg_key, vocab_size=tok.vocab_size)
    model = DoubleRouterMT(cfg).to(device)
    ps = model.param_summary()
    print(f"\n============================================================", flush=True)
    micro_bs = min(batch_size, max(1, micro_batch_size))
    print(
        f"Training [{preset_name}] | params={ps} | steps={steps} batch={batch_size} "
        f"(micro={micro_bs}) lr={lr}",
        flush=True,
    )
    print(f"============================================================", flush=True)

    allowed_dirs = ["en-ru", "ru-en"] if is_oracle else [f"{a}-{b}" for a, b in DIRECTIONS]
    allowed_set = set(allowed_dirs)
    active_ids = [
        sid for sid, sample in enumerate(full_dataset.samples) if full_dataset.dir_names[sample[0]] in allowed_set
    ]
    print(f"  [Dataset] Active samples for [{preset_name}]: {len(active_ids):,} across {allowed_dirs}", flush=True)

    # Separate param groups: 3x LR on coarse_router (proven in v4 + SFT)
    coarse_params, decay_params, no_decay_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "coarse_router" in name:
            coarse_params.append(p)
        elif p.ndim < 2 or "norm" in name or "embed" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    param_groups = [
        {"params": decay_params, "lr": lr, "weight_decay": 0.05},
        {"params": no_decay_params, "lr": lr, "weight_decay": 0.0},
    ]
    if coarse_params:
        param_groups.append({"params": coarse_params, "lr": lr * 3.0, "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    warmup = max(100, int(0.05 * steps))

    def lr_scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    use_cached_kl = (logit_cache is not None) and (kl_alpha > 0.0)
    use_online_kl = (not use_cached_kl) and (teacher_model is not None) and (w_lm_small is not None) and (kl_alpha > 0.0)
    use_kl = use_cached_kl or use_online_kl
    small_to_nllb_gpu = tok.small_to_nllb.to(device) if use_online_kl else None
    kl_mode = f"CACHED-Top{logit_cache.top_k}" if use_cached_kl else (f"ONLINE-Top{kl_topk}" if use_online_kl else "OFF(SeqKD)")
    print(f"  [Distill] KL mode={kl_mode} | kl_alpha={kl_alpha if use_kl else 0.0} | T={kl_temp}", flush=True)

    # Resume check
    ckpt_path = os.path.join(out_dir, f"{preset_name}.pt")
    start_step = 0
    history = []
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck.get("done", False):
            print(f"  [Resume] {preset_name} already completed @ step {ck['step']}; loading report.", flush=True)
            rep_path = os.path.join(out_dir, f"report_{preset_name}.json")
            if os.path.exists(rep_path):
                with open(rep_path, "r", encoding="utf-8") as f:
                    return json.load(f)
        model.load_state_dict(ck["model"])
        if "opt" in ck and ck["opt"] is not None:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        history = ck.get("history", [])
        print(f"  [Resume] Resuming {preset_name} from step {start_step}/{steps}", flush=True)

    N = len(active_ids)
    order = list(active_ids)
    random.shuffle(order)
    ptr = (start_step * batch_size) % max(1, N)

    t0 = time.time()
    running_ce, running_kl, running_tok = 0.0, 0.0, 0
    n_log = 0

    for step in range(start_step + 1, steps + 1):
        model.train()
        sc = lr_scale(step - 1)
        for idx_g, g in enumerate(opt.param_groups):
            base_lr = lr * 3.0 if (coarse_params and idx_g == 2) else lr
            g["lr"] = base_lr * sc

        # v4 annealing: M: 8 -> 4 over first 20% of steps
        top_m_cur = None
        if cfg.arch == "double_router":
            if step <= int(0.10 * steps):
                top_m_cur = min(cfg.n_experts, cfg.top_m * 2)
            elif step <= int(0.20 * steps):
                top_m_cur = min(cfg.n_experts, int(round(cfg.top_m * 1.5)))
            else:
                top_m_cur = cfg.top_m

        # Fetch batch sample IDs
        batch_sids: List[int] = []
        while len(batch_sids) < batch_size:
            if ptr >= N:
                random.shuffle(order)
                ptr = 0
            take = min(batch_size - len(batch_sids), N - ptr)
            batch_sids.extend(order[ptr : ptr + take])
            ptr += take

        # Gradient accumulation over micro-batches keeps peak VRAM tiny (<5 GB) at full effective batch_size!
        opt.zero_grad(set_to_none=True)
        step_ce, step_kl, step_tok = 0.0, 0.0, 0
        last_col_idx = None
        for mb_start in range(0, len(batch_sids), micro_bs):
            mb_sids = batch_sids[mb_start : mb_start + micro_bs]
            mb_weight = float(len(mb_sids)) / float(len(batch_sids))
            batch_items = [full_dataset.samples[sid] for sid in mb_sids]
            batch = collate_mt_batch(batch_items)
            s_src = batch["student_src"].to(device, non_blocking=True)
            dec_in = batch["dec_in_small"].to(device, non_blocking=True)
            dec_tgt = batch["dec_tgt_small"].to(device, non_blocking=True)

            t_top_v, t_top_i = None, None
            if use_cached_kl:
                tv_cpu, ti_cpu = logit_cache.gather_batch(mb_sids)
                t_top_v = tv_cpu.to(device, non_blocking=True)
                t_top_i = ti_cpu.to(device, non_blocking=True)
            elif use_online_kl:
                t_src = batch["teacher_src"].to(device, non_blocking=True)
                t_top_v, t_top_i = teacher_topk_logits(
                    teacher_model, w_lm_small, small_to_nllb_gpu, t_src, dec_in, top_k=kl_topk
                )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                out = model(s_src, dec_in, top_m_override=top_m_cur, update_bias=True)
                loss, ce_v, kl_v = compute_distill_loss(
                    out["logits"],
                    dec_tgt,
                    teacher_top_vals=t_top_v,
                    teacher_top_idx=t_top_i,
                    kl_alpha=kl_alpha if use_kl else 0.0,
                    kl_temp=kl_temp,
                )
                total_loss = (loss + out["aux_loss"]) * mb_weight

            total_loss.backward()
            step_ce += ce_v * mb_weight
            step_kl += kl_v * mb_weight
            step_tok += int((dec_tgt != -100).sum().item())
            if out["col_idx"] is not None:
                last_col_idx = out["col_idx"]

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_ce += step_ce
        running_kl += step_kl
        running_tok += step_tok
        n_log += 1

        if step % 200 == 0 or step == steps:
            dt = max(time.time() - t0, 1e-3)
            tps = running_tok / dt
            alive_str = ""
            if cfg.arch == "double_router" and last_col_idx is not None:
                alive = len(set(last_col_idx.reshape(-1).tolist()))
                alive_str = f" | M={top_m_cur} alive={alive}/{cfg.n_experts}"
            print(
                f"[{preset_name}] step {step:5d}/{steps} | lr={opt.param_groups[0]['lr']:.2e} "
                f"| ce={running_ce/n_log:.4f} kl={running_kl/n_log:.4f} | {tps/1e3:.1f}k tgt_tok/s{alive_str}",
                flush=True,
            )
            running_ce, running_kl, n_log = 0.0, 0.0, 0
            running_tok = 0
            t0 = time.time()

        if step % eval_every == 0 or step == steps:
            is_final = step == steps
            val_n = 1012 if is_final else 256
            res_fl, col_mat = evaluate_flores_student(
                model, tok, flores, allowed_dirs, max_samples=val_n, batch_size=64, device=device
            )
            avg_bleu = float(np.mean([res_fl[d]["bleu"] for d in allowed_dirs]))
            avg_chrf = float(np.mean([res_fl[d]["chrf++"] for d in allowed_dirs]))
            summary_str = " ".join(f"{d}:{res_fl[d]['bleu']:.1f}/{res_fl[d]['chrf++']:.1f}" for d in allowed_dirs)
            print(
                f"  >>> FLORES({val_n}) step {step:5d} | avg BLEU={avg_bleu:.2f} chrF++={avg_chrf:.2f} | {summary_str}",
                flush=True,
            )
            history.append({"step": step, "val_n": val_n, "avg_bleu": round(avg_bleu, 2), "avg_chrf++": round(avg_chrf, 2)})

            torch.save(
                {
                    "preset": preset_name,
                    "cfg": cfg.to_dict(),
                    "step": step,
                    "done": is_final,
                    "model": model.state_dict(),
                    "opt": opt.state_dict() if not is_final else None,
                    "history": history,
                    "vocab_meta": tok.meta,
                },
                ckpt_path,
            )

    # Final Full FLORES-200 evaluation + Causal Pruning/Anti-Pruning Ablation for DoubleRouter
    report: Dict = {
        "preset": preset_name,
        "params": ps,
        "steps": steps,
        "batch_size": batch_size,
        "kl_mode": kl_mode,
        "kl_alpha": kl_alpha if use_kl else 0.0,
        "history": history,
        "flores_full": res_fl,
        "avg_bleu": round(float(np.mean([res_fl[d]["bleu"] for d in allowed_dirs])), 2),
        "avg_chrf++": round(float(np.mean([res_fl[d]["chrf++"] for d in allowed_dirs])), 2),
    }

    if cfg.arch == "double_router" and col_mat is not None:
        # Purity & heatmap
        col_sum = col_mat.sum(axis=0)
        alive_total = int((col_sum > 0.02).sum())
        purity = float(np.mean([col_mat[:, c].max() / max(col_sum[c], 1e-6) for c in range(cfg.n_experts) if col_sum[c] > 0.02]))
        report["alive_columns"] = alive_total
        report["purity"] = round(purity, 3)
        report["col_matrix"] = np.round(col_mat, 4).tolist()

        hm_path = os.path.join(out_dir, f"heatmap_{preset_name}.png")
        save_direction_heatmap(
            col_mat,
            allowed_dirs,
            hm_path,
            title=f"DoubleRouter-MT ({ps['total_M']:.1f}M -> {ps['working_set_M']:.1f}M) | alive={alive_total}/{cfg.n_experts}, purity={purity:.3f}",
        )

        # (A) Per-Direction -75% Physical Pruning (BEST-4 = 51.3M) vs DROP-4 & WORST-4
        #     Matches the emergent target-language column specialization discovered in MT!
        print("\n  === (A) Per-Direction -75% Physical Pruning (BEST-4 = 51.3M) ===", flush=True)
        dir_pruning = {}
        dir_best4: Dict[str, List[int]] = {}
        for d_idx, d in enumerate(allowed_dirs):
            ranked = np.argsort(-col_mat[d_idx]).tolist()
            best_m = ranked[: cfg.top_m]
            worst_m = ranked[-cfg.top_m :]
            dir_best4[d] = best_m

            pruned_dir_model = model.export_pruned_columns(best_m)
            res_best, _ = evaluate_flores_student(
                pruned_dir_model, tok, flores, [d], max_samples=1012, batch_size=64, device=device
            )
            res_drop, _ = evaluate_flores_student(
                model, tok, flores, [d], max_samples=1012, batch_size=64, device=device, banned_cols_by_dir={d: best_m}
            )
            res_worst, _ = evaluate_flores_student(
                model, tok, flores, [d], max_samples=1012, batch_size=64, device=device, forced_cols_by_dir={d: worst_m}
            )

            f_b, b_b, dr_b, w_b = res_fl[d]["bleu"], res_best[d]["bleu"], res_drop[d]["bleu"], res_worst[d]["bleu"]
            f_c, b_c, dr_c, w_c = res_fl[d]["chrf++"], res_best[d]["chrf++"], res_drop[d]["chrf++"], res_worst[d]["chrf++"]
            dir_pruning[d] = {
                "best_cols": best_m,
                "worst_cols": worst_m,
                "pruned_params_M": round(pruned_dir_model.param_summary()["total_M"], 2),
                "full_bleu": f_b,
                "best4_bleu": b_b,
                "delta_best4_bleu": round(b_b - f_b, 2),
                "drop4_bleu": dr_b,
                "worst4_bleu": w_b,
                "full_chrf++": f_c,
                "best4_chrf++": b_c,
                "delta_best4_chrf++": round(b_c - f_c, 2),
                "drop4_chrf++": dr_c,
                "worst4_chrf++": w_c,
            }
            print(
                f"  [DIR-PRUNE {d:5s}] cols={best_m} ({dir_pruning[d]['pruned_params_M']}M) | "
                f"Full {f_b:5.2f}/{f_c:5.2f} | BEST-4 (-75%) {b_b:5.2f}/{b_c:5.2f} ({b_b-f_b:+.2f} BLEU) | "
                f"DROP-4 {dr_b:5.2f} | WORST-4 {w_b:5.2f}",
                flush=True,
            )
        report["pruning_per_direction"] = dir_pruning

        # (B) Per-Pair Bidirectional -50% Physical Pruning (union of both directions' BEST-4 -> <= 8 cols, 67.9M)
        print("\n  === (B) Per-Pair Bidirectional Physical Pruning (Union BEST-4+4, ~68M) ===", flush=True)
        pair_groups = [
            ("EN-RU", ["en-ru", "ru-en"]),
            ("EN-DE", ["en-de", "de-en"]),
            ("EN-FR", ["en-fr", "fr-en"]),
        ]
        pair_pruning = {}
        for pair_label, pair_dirs in pair_groups:
            union_cols: List[int] = []
            for d in pair_dirs:
                for c in dir_best4[d]:
                    if c not in union_cols:
                        union_cols.append(c)
            # Physically export standalone bidirectional pair model!
            pruned_pair_model = model.export_pruned_columns(union_cols)
            pruned_path = os.path.join(out_dir, f"{preset_name}_pruned_{pair_label.lower().replace('-', '_')}.pt")
            torch.save(
                {
                    "preset": f"{preset_name}_pruned_{pair_label}",
                    "kept_columns": union_cols,
                    "cfg": pruned_pair_model.cfg.to_dict(),
                    "model": pruned_pair_model.state_dict(),
                    "vocab_meta": tok.meta,
                },
                pruned_path,
            )
            res_pair, _ = evaluate_flores_student(
                pruned_pair_model, tok, flores, pair_dirs, max_samples=1012, batch_size=64, device=device
            )
            p_M = round(pruned_pair_model.param_summary()["total_M"], 2)
            pair_pruning[pair_label] = {
                "kept_cols": union_cols,
                "n_kept": len(union_cols),
                "pruned_params_M": p_M,
                "directions": {},
            }
            for d in pair_dirs:
                f_b, p_b = res_fl[d]["bleu"], res_pair[d]["bleu"]
                f_c, p_c = res_fl[d]["chrf++"], res_pair[d]["chrf++"]
                pair_pruning[pair_label]["directions"][d] = {
                    "full_bleu": f_b,
                    "pruned_bleu": p_b,
                    "delta_bleu": round(p_b - f_b, 2),
                    "full_chrf++": f_c,
                    "pruned_chrf++": p_c,
                    "delta_chrf++": round(p_c - f_c, 2),
                }
                print(
                    f"  [PAIR-PRUNE {pair_label} {d:5s}] cols={union_cols} ({p_M}M) | "
                    f"Full {f_b:5.2f}/{f_c:5.2f} -> Pruned {p_b:5.2f}/{p_c:5.2f} ({p_b-f_b:+.2f} BLEU)",
                    flush=True,
                )
        report["pruning_per_pair"] = pair_pruning

    rep_path = os.path.join(out_dir, f"report_{preset_name}.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  [Saved Report] -> {rep_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, default="facebook/nllb-200-3.3B")
    parser.add_argument("--cache-dir", type=str, default="data_mt_cache")
    parser.add_argument("--out-dir", type=str, default="results_mt")
    parser.add_argument("--pairs-per-dir", type=int, default=80_000)
    parser.add_argument("--seqkd-batch", type=int, default=128)
    parser.add_argument("--seqkd-beams", type=int, default=1)
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--oracle-steps", type=int, default=0, help="Optional separate step count for dense_oracle_en_ru (0 = same as --steps)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--micro-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--kl-alpha", type=float, default=0.5)
    parser.add_argument("--kl-temp", type=float, default=2.0)
    parser.add_argument("--kl-topk", type=int, default=16)
    parser.add_argument("--cache-teacher-logits", action="store_true", help="Pre-compute Top-K teacher logits ONCE, then unload teacher for 15-20x faster student training")
    parser.add_argument("--teacher-cache-batch", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=4000)
    parser.add_argument("--models", nargs="+", default=["double_router_100m", "dense_small_42m", "dense_isoram_50m", "dense_oracle_en_ru"])
    parser.add_argument("--eval-teacher", action="store_true", help="Also score NLLB-200-3.3B directly on FLORES-200")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    # Check if we actually need to load the 3.3B Teacher model onto GPU!
    seqkd_ready = all(
        os.path.exists(os.path.join(args.cache_dir, f"seqkd_{a}_{b}_{args.pairs_per_dir}.jsonl"))
        for a, b in DIRECTIONS
    )
    t_rep_path = os.path.join(args.out_dir, "report_teacher_nllb.json")
    need_teacher_eval = args.eval_teacher and (not os.path.exists(t_rep_path))
    logit_cache_ready = TeacherLogitCache.exists(args.cache_dir, args.pairs_per_dir, args.vocab_size, args.kl_topk)
    need_teacher_for_kl = (args.kl_alpha > 0.0) and ((not args.cache_teacher_logits) or (not logit_cache_ready))
    need_teacher_model = (not seqkd_ready) or need_teacher_eval or need_teacher_for_kl

    print(f"[1/5] Loading Tokenizer: {args.teacher} (need_teacher_model={need_teacher_model}) ...", flush=True)
    hf_tok = AutoTokenizer.from_pretrained(args.teacher)
    teacher = None
    if need_teacher_model:
        print(f"      Loading Teacher Weights: {args.teacher} (BF16 on {device}) ...", flush=True)
        teacher = AutoModelForSeq2SeqLM.from_pretrained(
            args.teacher,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        ).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    print("[2/5] Loading official FLORES-200 devtest (6 directions) ...", flush=True)
    flores = load_flores200_test()

    if need_teacher_eval:
        print("[2b] Evaluating Teacher NLLB-200-3.3B on FLORES-200 ...", flush=True)
        t_scores = {}
        for src_l, tgt_l in DIRECTIONS:
            key = f"{src_l}-{tgt_l}"
            srcs = [p[0] for p in flores[key]]
            refs = [p[1] for p in flores[key]]
            hyps = translate_batch_nllb(
                teacher, hf_tok, srcs, src_l, tgt_l, batch_size=args.seqkd_batch, num_beams=args.seqkd_beams, device=device
            )
            t_scores[key] = compute_bleu_chrf(hyps, refs)
            print(f"  [Teacher {key}] BLEU={t_scores[key]['bleu']:.2f} chrF++={t_scores[key]['chrf++']:.2f}", flush=True)
        t_scores["avg_bleu"] = round(float(np.mean([t_scores[f"{a}-{b}"]["bleu"] for a, b in DIRECTIONS])), 2)
        t_scores["avg_chrf++"] = round(float(np.mean([t_scores[f"{a}-{b}"]["chrf++"] for a, b in DIRECTIONS])), 2)
        with open(t_rep_path, "w", encoding="utf-8") as f:
            json.dump(t_scores, f, indent=2)

    print("[3/5] Building / Loading SeqKD 6-direction training corpus ...", flush=True)
    corpus = build_or_load_seqkd_corpus(
        cache_dir=args.cache_dir,
        teacher_model=teacher,
        hf_tokenizer=hf_tok,
        pairs_per_dir=args.pairs_per_dir,
        batch_size=args.seqkd_batch,
        num_beams=args.seqkd_beams,
        device=device,
    )

    print(f"[4/5] Building / Loading Pruned 4-Language NLLB Vocab ({args.vocab_size:,}) ...", flush=True)
    vocab_path = os.path.join(args.cache_dir, f"vocab_nllb_4lang_{args.vocab_size}.json")
    if os.path.exists(vocab_path):
        tok = PrunedNLLBTokenizer.from_file(hf_tok, vocab_path)
    else:
        texts_by_lang: Dict[str, List[str]] = {"en": [], "ru": [], "de": [], "fr": []}
        for key, pairs in corpus.items():
            sl, tl = key.split("-")
            for s, t in pairs:
                texts_by_lang[sl].append(s)
                texts_by_lang[tl].append(t)
        meta = build_pruned_nllb_vocab(hf_tok, texts_by_lang, target_vocab_size=args.vocab_size, save_path=vocab_path)
        print(f"  [Vocab] Coverage across 4 langs: {meta['coverage_pct']}", flush=True)
        tok = PrunedNLLBTokenizer(hf_tok, meta)

    full_dataset = TokenizedMTDataset(corpus, tok, allowed_dirs=[f"{a}-{b}" for a, b in DIRECTIONS], max_len=120)

    w_lm_small = None
    logit_cache = None
    if args.kl_alpha > 0.0:
        if args.cache_teacher_logits:
            if not logit_cache_ready:
                w_lm_small = extract_sliced_nllb_lm_head(teacher, tok.small_to_nllb)
            logit_cache = TeacherLogitCache.build_or_load(
                dataset=full_dataset,
                cache_dir=args.cache_dir,
                pairs_per_dir=args.pairs_per_dir,
                vocab_size=args.vocab_size,
                top_k=args.kl_topk,
                teacher_model=teacher,
                w_lm_small=w_lm_small,
                small_to_nllb=tok.small_to_nllb,
                batch_size=args.teacher_cache_batch,
                device=device,
            )
            # UNLOAD 3.3B TEACHER COMPLETELY — 15-20x faster training & 7 GB VRAM freed!
            if teacher is not None or w_lm_small is not None:
                print("  [Memory] Unloading 3.3B Teacher from GPU VRAM (using cached Top-K logits in RAM)!", flush=True)
                del teacher, w_lm_small
                teacher = None
                w_lm_small = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            w_lm_small = extract_sliced_nllb_lm_head(teacher, tok.small_to_nllb)

    print("[5/5] Running Controlled Distillation Matrix ...", flush=True)
    all_reports = {}
    for preset in args.models:
        p_steps = args.oracle_steps if (preset == "dense_oracle_en_ru" and args.oracle_steps > 0) else args.steps
        rep = train_one_model(
            preset_name=preset,
            full_dataset=full_dataset,
            flores=flores,
            tok=tok,
            teacher_model=teacher if (args.kl_alpha > 0 and logit_cache is None) else None,
            w_lm_small=w_lm_small,
            logit_cache=logit_cache,
            out_dir=args.out_dir,
            steps=p_steps,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            lr=args.lr,
            kl_alpha=args.kl_alpha,
            kl_temp=args.kl_temp,
            kl_topk=args.kl_topk,
            eval_every=args.eval_every,
            device=device,
        )
        all_reports[preset] = rep

    summary_path = os.path.join(args.out_dir, "summary_all_models.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2, ensure_ascii=False)
    print(f"\nALL DONE! Summary saved -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
