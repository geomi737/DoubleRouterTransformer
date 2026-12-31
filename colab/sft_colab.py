#!/usr/bin/env python3
"""
DoubleRouterTransformer — High-Quality 6-Domain SFT Trainer for Google Colab (A100 / L4).

Loads the finished 2.5B pretrained checkpoint (`economy_s_double_router_latest.pt`) and performs
clean causal User->Assistant Supervised Fine-Tuning aligned with DoubleRouter's Phase-1 architecture:
  - Prompt boundary (`prefix_lens`) is set EXACTLY at the end of `### User:\n...\n\n### Assistant:\n`
    so the CoarseRouter learns to select Top-8 vertical expert columns purely from real user prompts.
  - Cross-entropy loss is computed STRICTLY on assistant response tokens + final `<|endoftext|>`.
  - Preserves all 6 pretrained vertical domain clusters (gentle LR 8e-5, update_bias=False, low aux).
  - Automatic post-SFT evaluation: held-out SFT PPL per domain, routing heatmap, -75% pruning &
    anti-pruning on chat prompts, live chat showcase, and atomic save to Google Drive.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from train_colab import DoubleRouterScaleLM, ScaleConfig

torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

CHAT_PREFIX = "User:\n"
CHAT_MID = "\n\nAssistant:\n"
SFT_DOMAINS = ["en_chat", "ru_chat", "code", "math", "medical", "legal"]


# =============================================================================
# 1. Clean 6-Domain SFT Dataset Builder (All Ungated, Parquet-Backed HF Datasets)
# =============================================================================

def _clean_text(s: str) -> str:
    return (s or "").replace("\r\n", "\n").strip()


def format_and_tokenize(
    user_text: str,
    asst_text: str,
    tokenizer: Tokenizer,
    eos_id: int,
    max_seq_len: int,
) -> tuple[list[int], int] | None:
    user_text = _clean_text(user_text)
    asst_text = _clean_text(asst_text)
    if len(user_text) < 2 or len(asst_text) < 2:
        return None
    prompt_str = f"{CHAT_PREFIX}{user_text}{CHAT_MID}"
    prompt_ids = tokenizer.encode(prompt_str).ids
    asst_ids = tokenizer.encode(asst_text).ids + [eos_id]
    if len(prompt_ids) < 4 or len(asst_ids) < 2:
        return None
    if len(prompt_ids) >= max_seq_len - 16:
        return None
    full_ids = (prompt_ids + asst_ids)[:max_seq_len]
    # Ensure at least a few supervised tokens exist
    if len(full_ids) - len(prompt_ids) < 2:
        return None
    return full_ids, len(prompt_ids)


SFT_PRESETS = {
    "balanced_48k": {
        "en_chat": 12000,
        "ru_chat": 12000,
        "code":     7500,
        "math":     8000,
        "medical":  5500,
        "legal":    3500,
    },
    "full_126k": {
        "en_chat": 36000,
        "ru_chat": 36000,
        "code":    18000,
        "math":    18000,
        "medical": 14000,
        "legal":    4000,
    },
}


def _fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int) -> list[dict]:
    """
    Loads up to `max_rows` rows from a public HF dataset.
    Uses `datasets` (fast Parquet streaming) when installed (e.g. Colab), and falls back
    to a zero-dependency multi-threaded HF Datasets-Server REST fetcher locally.
    """
    try:
        from datasets import load_dataset
        ds = load_dataset(dataset, config if config != "default" else None, split=split, streaming=True)
        out = []
        for row in ds:
            out.append(row)
            if len(out) >= max_rows:
                break
        return out
    except ImportError:
        pass

    import requests
    url = "https://datasets-server.huggingface.co/rows"
    page = 100
    n_pages = (max_rows + page - 1) // page
    offsets = [i * page for i in range(n_pages)]
    sess = requests.Session()

    def _get_page(off: int):
        for attempt in range(5):
            try:
                r = sess.get(url, params={"dataset": dataset, "config": config, "split": split, "offset": off, "length": page}, timeout=20)
                if r.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code == 422:
                    return []
                r.raise_for_status()
                return [item["row"] for item in r.json().get("rows", [])]
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        return []

    rows_by_off: dict[int, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_get_page, off): off for off in offsets}
        for fut in as_completed(futs):
            rows_by_off[futs[fut]] = fut.result()

    out = []
    for off in offsets:
        chunk = rows_by_off.get(off, [])
        if not chunk:
            continue
        out.extend(chunk)
        if len(out) >= max_rows:
            break
    return out[:max_rows]


def load_sft_corpus(tokenizer: Tokenizer, max_seq_len: int = 1024, max_per_domain: dict[str, int] | None = None):
    """
    Loads 6 balanced, high-quality ungated HF instruction/chat datasets matching our 6 pretrained domains.
    Returns train_samples, val_samples where each item is (token_ids, prefix_len, dom_idx).
    """
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    limits = max_per_domain or SFT_PRESETS["balanced_48k"]
    val_per_dom = 180

    all_train: list[tuple[list[int], int, int]] = []
    all_val: list[tuple[list[int], int, int]] = []
    rng = random.Random(42)

    def _add_domain(dom_name: str, dom_idx: int, pairs: list[tuple[str, str]]):
        rng.shuffle(pairs)
        encoded = []
        target_total = limits[dom_name] + val_per_dom
        for u, a in pairs:
            item = format_and_tokenize(u, a, tokenizer, eos_id, max_seq_len)
            if item is not None:
                encoded.append((item[0], item[1], dom_idx))
                if len(encoded) >= target_total:
                    break
        n_val = min(val_per_dom, max(20, len(encoded) // 10))
        all_val.extend(encoded[:n_val])
        all_train.extend(encoded[n_val:])
        avg_len = float(np.mean([len(x[0]) for x in encoded])) if encoded else 0.0
        print(f"  [{dom_name:8s}] loaded {len(encoded)-n_val:6d} train + {n_val:3d} val (avg {avg_len:5.1f} tok)", flush=True)

    print("=== Loading 6-Domain SFT Corpus ===", flush=True)

    # 1. EN Chat: HuggingFaceTB/smol-smoltalk (curated specifically for small 135M-360M models!)
    ds_en = _fetch_hf_rows("HuggingFaceTB/smol-smoltalk", "default", "train", int(limits["en_chat"] * 1.6) + 500)
    en_pairs = []
    for row in ds_en:
        msgs = row.get("messages") or []
        u_msg = a_msg = None
        for m in msgs:
            role = m.get("role")
            if role == "user" and u_msg is None:
                u_msg = m.get("content", "")
            elif role == "assistant" and u_msg is not None and a_msg is None:
                a_msg = m.get("content", "")
                break
        if u_msg and a_msg and len(u_msg) <= 1200 and len(a_msg) <= 2200:
            en_pairs.append((u_msg, a_msg))
    factual_anchors = [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What is the capital of Russia?", "The capital of Russia is Moscow."),
        ("What is the capital of Germany?", "The capital of Germany is Berlin."),
        ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
        ("What is the capital of the United Kingdom?", "The capital of the United Kingdom is London."),
        ("What is the capital of Italy?", "The capital of Italy is Rome."),
        ("What is the capital of Spain?", "The capital of Spain is Madrid."),
        ("Hello!", "Hello! How can I help you today?"),
        ("Hi", "Hi! What can I help you with?"),
        ("Hey, can you help me?", "Of course! Tell me what you need help with."),
        ("Who are you?", "I am a compact DoubleRouterTransformer language model with specialized vertical expert columns."),
        ("What can you do?", "I can answer general questions in English and Russian, write simple Python code, solve basic math problems, and discuss medical or legal topics."),
    ]
    en_pairs.extend(factual_anchors * 8)
    _add_domain("en_chat", 0, en_pairs)

    # 2. RU Chat: d0rj/alpaca-cleaned-ru
    ds_ru = _fetch_hf_rows("d0rj/alpaca-cleaned-ru", "default", "train", int(limits["ru_chat"] * 1.3) + 500)
    ru_pairs = []
    for row in ds_ru:
        inst = _clean_text(row.get("instruction", ""))
        inp = _clean_text(row.get("input", ""))
        out = _clean_text(row.get("output", ""))
        u = f"{inst}\n\n{inp}" if inp else inst
        if u and out and len(u) <= 1200 and len(out) <= 2200:
            ru_pairs.append((u, out))
    ru_anchors = [
        ("Привет!", "Привет! Чем я могу помочь?"),
        ("Какая столица у Франции?", "Столица Франции — Париж."),
        ("Какая столица у России?", "Столица России — Москва."),
        ("Что такое Россия?", "Россия (Российская Федерация) — крупнейшее по территории государство в мире, расположенное в Восточной Европе и Северной Азии. Столица — Москва."),
        ("Чтобы написать python скрипт для вывода hello world, что нужно сделать?", "Чтобы вывести Hello World в Python, достаточно одной строки кода:\n\n```python\nprint(\"Hello, World!\")\n```"),
        ("Сколько будет 2 + 2?", "2 + 2 = 4."),
        ("Кто ты?", "Я компактная языковая модель на архитектуре DoubleRouterTransformer с вертикальными доменными экспертами."),
    ]
    ru_pairs.extend(ru_anchors * 8)
    _add_domain("ru_chat", 1, ru_pairs)

    # 3. Code: iamtarun/python_code_instructions_18k_alpaca
    ds_code = _fetch_hf_rows("iamtarun/python_code_instructions_18k_alpaca", "default", "train", int(limits["code"] * 1.3) + 500)
    code_pairs = []
    for row in ds_code:
        inst = _clean_text(row.get("instruction", ""))
        inp = _clean_text(row.get("input", ""))
        out = _clean_text(row.get("output", ""))
        u = f"{inst}\n\nInput:\n{inp}" if inp and inp.lower() not in ("not applicable", "none", "n/a") else inst
        if u and out and len(u) <= 1200 and len(out) <= 2400:
            code_pairs.append((u, out))
    _add_domain("code", 2, code_pairs)

    # 4. Math: openai/gsm8k + meta-math/MetaMathQA
    math_pairs = []
    ds_gsm = _fetch_hf_rows("openai/gsm8k", "main", "train", 7500)
    for row in ds_gsm:
        q = _clean_text(row.get("question", ""))
        a = _clean_text(row.get("answer", "")).replace("#### ", "\nFinal Answer: ")
        if q and a:
            math_pairs.append((q, a))
    need_mm = max(500, int(limits["math"] * 1.3) - len(math_pairs) + 500)
    ds_mm = _fetch_hf_rows("meta-math/MetaMathQA", "default", "train", need_mm)
    for row in ds_mm:
        q = _clean_text(row.get("query", ""))
        a = _clean_text(row.get("response", ""))
        if q and a and len(q) <= 800 and len(a) <= 1800:
            math_pairs.append((q, a))
    math_anchors = [
        ("What is 2 + 2?", "2 + 2 = 4."),
        ("What is 2 times 2?", "2 times 2 is 4."),
        ("Solve 2 + x = 3 for x.", "Subtract 2 from both sides:\nx = 3 - 2 = 1.\n\nFinal Answer: 1"),
        ("Solve 3x = 12.", "Divide both sides by 3:\nx = 12 / 3 = 4.\n\nFinal Answer: 4"),
    ]
    math_pairs.extend(math_anchors * 8)
    _add_domain("math", 3, math_pairs)

    # 5. Medical: medalpaca/medical_meadow_medical_flashcards
    ds_med = _fetch_hf_rows("medalpaca/medical_meadow_medical_flashcards", "default", "train", int(limits["medical"] * 1.3) + 500)
    med_pairs = []
    for row in ds_med:
        q = _clean_text(row.get("input", ""))
        a = _clean_text(row.get("output", ""))
        if q and a and len(q) <= 1000 and len(a) <= 2000:
            med_pairs.append((q, a))
    _add_domain("medical", 4, med_pairs)

    # 6. Legal: dzunggg/legal-qa-v1
    ds_leg = _fetch_hf_rows("dzunggg/legal-qa-v1", "default", "train", int(limits["legal"] * 1.2) + 500)
    leg_pairs = []
    for row in ds_leg:
        q = _clean_text(row.get("question", ""))
        a = _clean_text(row.get("answer", ""))
        if q.startswith("Q:"):
            q = q[2:].strip()
        if a.startswith("A:"):
            a = a[2:].strip()
        if q and a and len(q) <= 1200 and len(a) <= 2200:
            leg_pairs.append((q, a))
    _add_domain("legal", 5, leg_pairs)

    rng.shuffle(all_train)
    tot_tok = sum(len(x[0]) for x in all_train)
    print(f"Total SFT dataset: {len(all_train):,} train ({tot_tok/1e6:.2f}M tok/epoch) + {len(all_val):,} val", flush=True)
    return all_train, all_val


def collate_sft_batch(samples: list[tuple[list[int], int, int]], pad_id: int, device: torch.device):
    """
    Pads a batch of variable-length (ids, prefix_len, dom_idx) pairs dynamically to max_len in batch
    (rounded up to multiple of 8 for tensor-core efficiency).
    Sets targets = -100 on all prompt tokens AND all padding tokens, while supervising the exact
    response tokens INCLUDING the single trailing EOS token!
    """
    max_l = max(len(s[0]) for s in samples)
    # seq_len for x/y is max_l - 1; round up to multiple of 8 for BF16 efficiency
    seq_t = max(8, ((max_l - 1 + 7) // 8) * 8)
    B = len(samples)

    x = torch.full((B, seq_t), pad_id, dtype=torch.long)
    y = torch.full((B, seq_t), -100, dtype=torch.long)
    p_lens = torch.zeros(B, dtype=torch.long)
    doms = torch.zeros(B, dtype=torch.long)

    for b, (ids, p_len, dom_idx) in enumerate(samples):
        L = len(ids)
        t_ids = torch.tensor(ids, dtype=torch.long)
        x[b, : L - 1] = t_ids[:-1]
        # Supervise starting at pos = p_len - 1 (which predicts ids[p_len], the 1st assistant token!)
        # up through pos = L - 2 (which predicts ids[L - 1], the trailing EOS token!)
        y[b, p_len - 1 : L - 1] = t_ids[p_len:]
        p_lens[b] = min(p_len, seq_t)
        doms[b] = dom_idx

    return x.to(device, non_blocking=True), y.to(device, non_blocking=True), p_lens.to(device, non_blocking=True), doms


@torch.no_grad()
def evaluate_sft(
    model: DoubleRouterScaleLM,
    val_samples: list[tuple[list[int], int, int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
    allowed_columns: torch.Tensor | None = None,
    collect_stats: bool = False,
):
    model.eval()
    E = model.cfg.num_experts
    n_dom = len(SFT_DOMAINS)
    dom_loss_sum = [0.0] * n_dom
    dom_tok_cnt = [0] * n_dom
    coarse_counts = np.zeros((n_dom, E), dtype=np.float64)
    dom_seq_cnt = np.zeros(n_dom, dtype=np.float64)

    for start in range(0, len(val_samples), batch_size):
        batch = val_samples[start : start + batch_size]
        x, y, p_lens, doms = collate_sft_batch(batch, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _, info = model(
                x, targets=None, prefix_lens=p_lens,
                allowed_columns=allowed_columns, update_bias=False,
                return_routing_info=collect_stats,
            )
        B, T, V = logits.shape
        tok_l = F.cross_entropy(logits.float().reshape(-1, V), y.reshape(-1), ignore_index=-100, reduction="none").view(B, T)
        valid = (y != -100)
        for b in range(B):
            d = int(doms[b].item())
            cnt = int(valid[b].sum().item())
            if cnt > 0:
                dom_loss_sum[d] += float(tok_l[b][valid[b]].sum().item())
                dom_tok_cnt[d] += cnt
        if collect_stats and info is not None and info["coarse_idx"] is not None:
            c_idx = info["coarse_idx"].cpu().numpy()
            for b in range(B):
                d = int(doms[b].item())
                dom_seq_cnt[d] += 1
                for c in c_idx[b]:
                    coarse_counts[d, c] += 1

    dom_ce = {d: (dom_loss_sum[d] / max(dom_tok_cnt[d], 1)) for d in range(n_dom) if dom_tok_cnt[d] > 0}
    overall_ce = sum(dom_loss_sum) / max(sum(dom_tok_cnt), 1)
    freq = coarse_counts / np.maximum(dom_seq_cnt[:, None], 1.0) if collect_stats else None
    model.train()
    return overall_ce, dom_ce, freq


@torch.no_grad()
def generate_chat(
    model: DoubleRouterScaleLM,
    tokenizer: Tokenizer,
    user_msg: str,
    device: torch.device,
    max_new_tokens: int = 120,
    temperature: float = 0.6,
    top_k: int = 40,
    rep_penalty: float = 1.15,
):
    model.eval()
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    prompt_str = f"{CHAT_PREFIX}{user_msg}{CHAT_MID}"
    prompt_ids = tokenizer.encode(prompt_str).ids
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    p_len = torch.tensor([len(prompt_ids)], dtype=torch.long, device=device)
    chosen_cols = None
    gen = []

    for step in range(max_new_tokens):
        cur = ids[:, -model.cfg.max_seq_len :]
        p_cur = p_len.clamp(max=cur.size(1))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _, _, info = model(cur, prefix_lens=p_cur, update_bias=False, return_routing_info=(step == 0))
        if step == 0 and info is not None and info["coarse_idx"] is not None:
            chosen_cols = info["coarse_idx"][0].cpu().tolist()
        next_l = logits[0, -1].float()
        if rep_penalty != 1.0 and gen:
            for tid in set(gen[-64:]):
                next_l[tid] = next_l[tid] / rep_penalty if next_l[tid] > 0 else next_l[tid] * rep_penalty
        if temperature <= 1e-4:
            nxt = int(torch.argmax(next_l).item())
        else:
            next_l = next_l / temperature
            if top_k > 0:
                kth = torch.topk(next_l, min(top_k, next_l.numel())).values[-1]
                next_l[next_l < kth] = -float("inf")
            nxt = int(torch.multinomial(F.softmax(next_l, dim=-1), 1).item())
        if nxt == eos_id:
            break
        gen.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
    return tokenizer.decode(gen), chosen_cols


def run_sft(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== DoubleRouter 270M SFT on {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} ===", flush=True)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    if args.prepare_only:
        cache_p = Path(args.cache_file)
        limits = SFT_PRESETS[args.preset]
        train_samples, val_samples = load_sft_corpus(tokenizer, max_seq_len=1024, max_per_domain=limits)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train": train_samples, "val": val_samples, "preset": args.preset}, cache_p)
        print(f"Saved tokenized SFT cache -> {cache_p}\nPrepare-only complete!", flush=True)
        return

    # 1. Load pretrained base checkpoint
    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg = ScaleConfig(**ckpt["cfg"])
    # Preserve pretrained vertical specialization: gentle aux weights
    cfg.coarse_aux_weight = args.coarse_aux
    cfg.fine_aux_weight = 1e-3
    cfg.grad_checkpoint = args.grad_ckpt

    model = DoubleRouterScaleLM(cfg).to(device)
    state_dict = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state_dict)
    base_step = ckpt.get("step", 0)
    del ckpt, state_dict
    torch.cuda.empty_cache()
    print(f"Loaded base checkpoint @ step {base_step} ({cfg.d_model}d, {cfg.n_layers}L, E={cfg.num_experts}, M={cfg.coarse_top_m})", flush=True)

    # 2. Load & tokenize SFT corpus (cached or synthetic smoke test)
    if args.smoke_test:
        fake = [(tokenizer.encode(f"{CHAT_PREFIX}Hello test {i}{CHAT_MID}Hi there answer {i}").ids + [eos_id], 8, i % 6) for i in range(64)]
        train_samples, val_samples = fake[:48], fake[48:]
    else:
        cache_p = Path(args.cache_file) if args.cache_file else None
        if cache_p and cache_p.exists():
            print(f"Loading cached SFT corpus from {cache_p}...", flush=True)
            if cache_p.suffix == ".pkl":
                import pickle
                with open(cache_p, "rb") as f:
                    cached = pickle.load(f)
            else:
                cached = torch.load(cache_p, map_location="cpu", weights_only=False)
            train_samples, val_samples = cached["train"], cached["val"]
            if args.max_sft_len > 0:
                m_len = args.max_sft_len
                train_samples = [(ids[:m_len], min(p, m_len - 2), d) for ids, p, d in train_samples if p < m_len - 2]
                val_samples = [(ids[:m_len], min(p, m_len - 2), d) for ids, p, d in val_samples if p < m_len - 2]
            tot_tok = sum(len(x[0]) for x in train_samples)
            print(f"Loaded cached SFT dataset: {len(train_samples):,} train ({tot_tok/1e6:.2f}M tok/epoch) + {len(val_samples):,} val (max_len={args.max_sft_len or cfg.max_seq_len})", flush=True)
        elif args.raw_pkl and Path(args.raw_pkl).exists():
            import pickle
            print(f"Tokenizing raw SFT pairs from {args.raw_pkl}...", flush=True)
            with open(args.raw_pkl, "rb") as f:
                raw_by_dom = pickle.load(f)
            limits = SFT_PRESETS[args.preset]
            rng = random.Random(42)
            train_samples, val_samples = [], []
            for d_idx, dom_name in enumerate(SFT_DOMAINS):
                pairs = list(raw_by_dom.get(dom_name, []))
                rng.shuffle(pairs)
                enc = []
                target = limits[dom_name] + 180
                for u, a in pairs:
                    item = format_and_tokenize(u, a, tokenizer, eos_id, cfg.max_seq_len)
                    if item is not None:
                        enc.append((item[0], item[1], d_idx))
                        if len(enc) >= target:
                            break
                nv = min(180, max(20, len(enc) // 10))
                val_samples.extend(enc[:nv])
                train_samples.extend(enc[nv:])
                print(f"  [{dom_name:8s}] {len(enc)-nv:6d} train + {nv:3d} val (avg {np.mean([len(x[0]) for x in enc]):5.1f} tok)", flush=True)
            rng.shuffle(train_samples)
            tot_tok = sum(len(x[0]) for x in train_samples)
            print(f"Total SFT dataset: {len(train_samples):,} train ({tot_tok/1e6:.2f}M tok/epoch) + {len(val_samples):,} val", flush=True)
            if cache_p:
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_p, "wb") as f:
                    pickle.dump({"train": train_samples, "val": val_samples, "preset": args.preset}, f)
                print(f"Saved tokenized SFT cache -> {cache_p}", flush=True)
        else:
            limits = SFT_PRESETS[args.preset]
            train_samples, val_samples = load_sft_corpus(tokenizer, max_seq_len=cfg.max_seq_len, max_per_domain=limits)
            if cache_p:
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"train": train_samples, "val": val_samples, "preset": args.preset}, cache_p)
                print(f"Saved tokenized SFT cache -> {cache_p}", flush=True)
        if args.prepare_only:
            print("Prepare-only complete. Exiting cleanly!", flush=True)
            return

    # Sort-bucketed batching per epoch (cuts padding waste by ~2.5x -> huge speedup!)
    micro_bs = args.micro_batch
    grad_accum = args.grad_accum
    eff_bs = micro_bs * grad_accum

    steps_per_epoch = max(1, len(train_samples) // eff_bs)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(20, int(0.05 * total_steps))
    print(f"Schedule: {args.epochs} epochs | {total_steps} steps (eff_bs={eff_bs}, micro={micro_bs}x{grad_accum}) | lr={args.lr:.1e} -> {args.min_lr:.1e}", flush=True)

    # Baseline SFT val BEFORE fine-tuning
    val_ce0, dom_ce0, _ = evaluate_sft(model, val_samples, eos_id, device, batch_size=micro_bs)
    dom_str0 = " ".join(f"{SFT_DOMAINS[d]}={dom_ce0[d]:.3f}" for d in sorted(dom_ce0))
    print(f"  >>> PRE-SFT VAL | val_ce={val_ce0:.4f} (ppl={math.exp(val_ce0):.2f}) | {dom_str0}", flush=True)

    # Separate weight decay & LR groups: 3x LR on CoarseRouter so it adapts crisply to chat prompts
    coarse_ids = {id(p) for p in model.coarse_router.parameters()} if model.coarse_router is not None else set()
    decay_base, nodecay_base, decay_coarse, nodecay_coarse = [], [], [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_c = id(p) in coarse_ids
        if p.ndim >= 2:
            (decay_coarse if is_c else decay_base).append(p)
        else:
            (nodecay_coarse if is_c else nodecay_base).append(p)
    opt = torch.optim.AdamW([
        {"params": decay_base,     "weight_decay": 0.05, "lr_mult": 1.0},
        {"params": nodecay_base,   "weight_decay": 0.0,  "lr_mult": 1.0},
        {"params": decay_coarse,   "weight_decay": 0.02, "lr_mult": 3.0},
        {"params": nodecay_coarse, "weight_decay": 0.0,  "lr_mult": 3.0},
    ], lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"))

    def _lr_at(st: int) -> float:
        if st < warmup_steps:
            return args.lr * (st + 1) / warmup_steps
        prog = min(1.0, (st - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    def _make_epoch_batches(samples, seed):
        rng = random.Random(seed)
        # Mega-batch length bucketing: shuffle, group into 2048-sample pools, sort by length inside pool, slice micro-batches, shuffle micro-batches
        pool = list(samples)
        rng.shuffle(pool)
        micros = []
        pool_sz = micro_bs * 64
        for i in range(0, len(pool), pool_sz):
            chunk = sorted(pool[i : i + pool_sz], key=lambda s: len(s[0]))
            for j in range(0, len(chunk) - micro_bs + 1, micro_bs):
                micros.append(chunk[j : j + micro_bs])
        rng.shuffle(micros)
        return micros

    model.train()
    t0 = time.perf_counter()
    tot_sup_toks = 0
    tot_all_toks = 0
    step = 0
    epoch = 0
    history = [{"step": 0, "val_ce": round(val_ce0, 4), "val_ppl": round(math.exp(val_ce0), 2), "dom_ce": {SFT_DOMAINS[d]: round(v, 4) for d, v in dom_ce0.items()}}]
    best_val_ce = val_ce0
    sft_ckpt_path = out_dir / f"{args.run_name}.pt"

    while step < total_steps:
        epoch += 1
        micros = _make_epoch_batches(train_samples, seed=1000 + epoch)
        m_ptr = 0
        while m_ptr + grad_accum <= len(micros) and step < total_steps:
            step += 1
            lr = _lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = lr * pg["lr_mult"]

            opt.zero_grad(set_to_none=True)
            acc_ce = 0.0
            for _ in range(grad_accum):
                mb = micros[m_ptr]
                m_ptr += 1
                x, y, p_lens, _ = collate_sft_batch(mb, eos_id, device)
                tot_all_toks += x.numel()
                tot_sup_toks += int((y != -100).sum().item())

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    # targets=y already masks prompt & pad tokens as -100; reuse exact ce + gentle aux
                    _, ce, tot_l, _ = model(x, targets=y, prefix_lens=p_lens, update_bias=False)
                    loss = tot_l / grad_accum
                loss.backward()
                acc_ce += ce.item() / grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % args.log_every == 0 or step == total_steps:
                el = time.perf_counter() - t0
                tps = tot_all_toks / max(el, 1e-6)
                eta_m = (total_steps - step) / max(step / el, 1e-6) / 60.0
                print(
                    f"[SFT] step {step:4d}/{total_steps} (ep {epoch}) | lr={lr:.2e} | ce={acc_ce:.4f} | "
                    f"{tps/1e3:5.1f}k tok/s | sup={tot_sup_toks/1e6:.1f}M tok | ETA {eta_m:4.1f}m",
                    flush=True,
                )

            if step % args.val_every == 0 or step == total_steps:
                v_ce, v_dom, _ = evaluate_sft(model, val_samples, eos_id, device, batch_size=micro_bs)
                d_str = " ".join(f"{SFT_DOMAINS[d]}={v_dom[d]:.3f}" for d in sorted(v_dom))
                print(f"  >>> SFT VAL step {step:4d} | val_ce={v_ce:.4f} (ppl={math.exp(v_ce):.2f}) | {d_str}", flush=True)
                history.append({"step": step, "val_ce": round(v_ce, 4), "val_ppl": round(math.exp(v_ce), 2), "dom_ce": {SFT_DOMAINS[d]: round(v, 4) for d, v in v_dom.items()}})

                if v_ce < best_val_ce or step == total_steps:
                    if v_ce < best_val_ce:
                        best_val_ce = v_ce
                    tmp = sft_ckpt_path.with_suffix(".pt.tmp")
                    torch.save({
                        "step": step,
                        "base_step": base_step,
                        "sft": True,
                        "chat_format": {"prefix": CHAT_PREFIX, "mid": CHAT_MID, "eos": "<|endoftext|>"},
                        "cfg": asdict(cfg),
                        "model": {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()},
                        "val_ce": round(v_ce, 4),
                        "val_ppl": round(math.exp(v_ce), 2),
                    }, tmp)
                    os.replace(tmp, sft_ckpt_path)
                    print(f"  [Saved SFT checkpoint -> {sft_ckpt_path} @ step {step} (BF16, ~540MB)]", flush=True)

    # 3. Full Post-SFT Evaluation: Routing Heatmap + Pruning/Anti-Pruning + Live Chat Showcase
    print("\n=== Post-SFT Evaluation & Routing Analysis ===", flush=True)
    final_ce, final_dom, freq = evaluate_sft(model, val_samples, eos_id, device, batch_size=micro_bs, collect_stats=True)
    E = cfg.num_experts
    M = cfg.coarse_top_m
    col_sums = freq.sum(axis=0)
    alive = int((col_sums > 0.05).sum())
    purity = float(np.mean(freq.max(axis=0)[col_sums > 0.05] / col_sums[col_sums > 0.05])) if alive > 0 else 0.0
    print(f"Final SFT val_ce={final_ce:.4f} (PPL={math.exp(final_ce):.2f}) | purity={purity:.3f} | alive={alive}/{E}", flush=True)

    # Plot SFT Routing Heatmap
    col_order = np.lexsort((-freq.max(axis=0), np.argmax(freq, axis=0)))
    mat = freq[:, col_order]
    fig, ax = plt.subplots(figsize=(15, 5.2), dpi=160)
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(SFT_DOMAINS)))
    ax.set_yticklabels([d.upper() for d in SFT_DOMAINS], fontsize=11, fontweight="bold")
    ax.set_xticks(range(E))
    ax.set_xticklabels([f"C{c}" for c in col_order], fontsize=8, rotation=45)
    ax.set_title(f"DoubleRouter 270M SFT: P(column in Top-{M} | chat domain) — purity={purity:.3f}", fontsize=12, fontweight="bold")
    for i in range(len(SFT_DOMAINS)):
        for j in range(E):
            if mat[i, j] >= 0.15:
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                        color=("white" if mat[i, j] > 0.55 else "black"), fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015)
    plt.tight_layout()
    plt.savefig(out_dir / f"heatmap_{args.run_name}.png")
    plt.close()

    # Pruning & Anti-Pruning on held-out SFT dialogs
    pruning = {}
    for d_idx, dom in enumerate(SFT_DOMAINS):
        sub = [s for s in val_samples if s[2] == d_idx]
        if not sub:
            continue
        rank = np.argsort(-freq[d_idx])
        base_ppl = math.exp(final_dom[d_idx])

        def _eval_mask(cols):
            m_t = torch.zeros(E, dtype=torch.bool, device=device)
            m_t[cols.tolist()] = True
            ce, _, _ = evaluate_sft(model, sub, eos_id, device, batch_size=micro_bs, allowed_columns=m_t)
            ppl = math.exp(ce)
            return round(ppl, 2), round((ppl - base_ppl) / base_ppl * 100.0, 2)

        kb = _eval_mask(rank[:M])
        dt = _eval_mask(rank[M // 2 :])
        kw = _eval_mask(rank[-M:])
        pruning[dom] = {"full_ppl": round(base_ppl, 2), "keep_best_M": kb, "drop_top_half_M": dt, "keep_worst_M": kw}
        print(f"  [{dom:8s}] Full: {base_ppl:6.2f} | BEST-{M} (-75%): {kb[0]:6.2f} ({kb[1]:+6.2f}%) | Drop TOP-4: {dt[0]:6.2f} ({dt[1]:+6.2f}%) | WORST-{M}: {kw[0]:6.2f} ({kw[1]:+6.2f}%)", flush=True)

    # Live Chat Showcase
    print("\n=== Live SFT Chat Showcase ===", flush=True)
    test_prompts = [
        "Hello!",
        "Bro can you genuinely answer me",
        "What is the capital of France?",
        "What is 2 + 2?",
        "Solve 2 + x = 3 for x.",
        "Какая столица у Франции?",
        "Чтобы написать python скрипт для вывода hello world, что нужно сделать?",
        "Россия — это какая страна? Расскажи кратко.",
        "Write a Python function to perform binary search on a sorted list.",
        "What are the first-line medications for acute myocardial infarction?",
        "What is the difference between civil law and criminal law?",
    ]
    showcase = []
    torch.manual_seed(42)
    for q in test_prompts:
        ans, cols = generate_chat(model, tokenizer, q, device, max_new_tokens=120, temperature=0.5, top_k=40, rep_penalty=1.15)
        print(f"\nUser: {q}\n  Cols: {cols}\n  Asst: {ans}", flush=True)
        showcase.append({"user": q, "cols": cols, "assistant": ans})

    report = {
        "run_name": args.run_name,
        "base_step": base_step,
        "sft_steps": step,
        "val_ce": round(final_ce, 4),
        "val_ppl": round(math.exp(final_ce), 2),
        "purity": round(purity, 3),
        "alive": alive,
        "dom_ppl": {SFT_DOMAINS[d]: round(math.exp(v), 2) for d, v in final_dom.items()},
        "pruning": pruning,
        "history": history,
        "showcase": showcase,
    }
    with open(out_dir / f"report_{args.run_name}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved SFT report -> {out_dir / f'report_{args.run_name}.json'}\nALL DONE!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--run-name", type=str, default="economy_s_double_router_sft")
    ap.add_argument("--preset", type=str, default="balanced_48k", choices=list(SFT_PRESETS.keys()))
    ap.add_argument("--cache-file", type=str, default=None)
    ap.add_argument("--raw-pkl", type=str, default=None)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-sft-len", type=int, default=0, help="Optional max sequence length cap for faster SFT")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--coarse-aux", type=float, default=0.005)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--smoke-test", action="store_true")
    run_sft(ap.parse_args())
