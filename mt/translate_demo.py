#!/usr/bin/env python3
"""
Interactive & Batch Local Translator for DoubleRouter-MT (100.9M -> 51.4M).

Usage:
  # Run a quick 6-direction live test suite (EN<->RU, EN<->DE, EN<->FR) + CPU speed check:
  python3 mt/translate_demo.py --batch

  # Interactive CLI translator (shows selected Top-4 vertical columns per prompt):
  python3 mt/translate_demo.py
  python3 mt/translate_demo.py --device cpu --threads 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_mt import DoubleRouterMT, MTConfig
from vocab_prune_nllb import PrunedNLLBTokenizer

DEFAULT_CKPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "checkpoints",
    "double_router_mt_100m.pt",
)

# Default column labels from v2 FLORES-200 heatmap (auto-refined if report exists)
DEFAULT_COL_LABELS = {
    0: "->EN", 1: "->EN", 2: "EN->DE/FR", 3: "EN->RU",
    4: "EN->RU/DE", 5: "->EN", 6: "->EN", 7: "EN->RU",
    8: "EN->DE/FR", 9: "EN->FR/RU", 10: "EN->DE", 11: "EN->RU",
    12: "->EN", 13: "EN->DE", 14: "->EN", 15: "EN->FR",
}

DEMO_TESTS: List[Tuple[str, str, str]] = [
    ("en", "ru", "Artificial intelligence is rapidly transforming software engineering and scientific research."),
    ("en", "ru", "Can you recommend a quiet cafe near the train station where I can work on my laptop?"),
    ("ru", "en", "Сегодня утром в центре города прошёл сильный дождь, но к обеду снова вышло солнце."),
    ("ru", "en", "Эта архитектура позволяет загружать в память телефона только четверть весов модели без потери качества."),
    ("en", "de", "The train to Berlin departs from platform four at half past seven in the morning."),
    ("de", "en", "Die neue Brücke über den Fluss wurde nach drei Jahren Bauzeit endlich eröffnet."),
    ("en", "fr", "We need to finish this report before Friday afternoon so the team can review it."),
    ("fr", "en", "Les chercheurs ont découvert une méthode beaucoup plus rapide pour entraîner des modèles compacts."),
]


def load_model_and_tok(ckpt_path: str, device: str, quant_int8: bool = False):
    t0 = time.perf_counter()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = MTConfig(**ckpt["cfg"])
    model = DoubleRouterMT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if quant_int8:
        device = "cpu"
        model = torch.ao.quantization.quantize_dynamic(model.float(), {torch.nn.Linear}, dtype=torch.qint8)
    elif device == "cuda":
        model = model.to(device="cuda", dtype=torch.float32)
    else:
        model = model.to(device="cpu", dtype=torch.float32)

    hf_tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
    tok = PrunedNLLBTokenizer(hf_tok, ckpt["vocab_meta"])
    load_s = time.perf_counter() - t0
    return model, tok, ckpt, load_s


def build_fallback_encoder(tok: PrunedNLLBTokenizer):
    piece_to_small: Dict[str, int] = {}
    for s_id, n_id in enumerate(tok._s2n_list):
        if s_id < 8:
            continue
        piece = tok.hf_tok.convert_ids_to_tokens(n_id)
        if piece:
            piece_to_small[piece] = s_id

    def encode_src_zero_unk(text: str, src_lang: str, tgt_lang: str, max_len: int = 160) -> List[int]:
        raw = tok.hf_tok.encode(text, add_special_tokens=False)[:max_len]
        body: List[int] = []
        n2s = tok._n2s_list
        for n_id in raw:
            s_id = n2s[n_id] if n_id < len(n2s) else 3
            if s_id != 3:
                body.append(s_id)
            else:
                piece = tok.hf_tok.convert_ids_to_tokens(n_id) or ""
                i = 0
                while i < len(piece):
                    matched = None
                    for j in range(len(piece), i, -1):
                        sub = piece[i:j]
                        if sub in piece_to_small:
                            matched = piece_to_small[sub]
                            i = j
                            break
                    if matched is not None:
                        body.append(matched)
                    else:
                        body.append(3)
                        i += 1
        return [tok.lang_to_small[src_lang], tok.lang_to_small[tgt_lang]] + body[:max_len] + [2]

    return encode_src_zero_unk


@torch.no_grad()
def translate_one(
    model: DoubleRouterMT,
    tok: PrunedNLLBTokenizer,
    text: str,
    src_lang: str,
    tgt_lang: str,
    device: str,
    max_new_tokens: int = 96,
    forced_cols: Optional[List[int]] = None,
    encode_fn=None,
) -> Dict:
    src_ids_list = (
        encode_fn(text, src_lang, tgt_lang, max_len=160)
        if encode_fn is not None
        else tok.encode_src_only(text, src_lang, tgt_lang, max_len=160)
    )
    src_ids = torch.tensor([src_ids_list], dtype=torch.long, device=device)
    tgt_lang_id = torch.tensor([tok.lang_to_small[tgt_lang]], dtype=torch.long, device=device)
    fc = torch.tensor([forced_cols], dtype=torch.long, device=device) if forced_cols is not None else None

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_ids, col_idx = model.generate_greedy(
        src_ids, tgt_lang_id, max_new_tokens=max_new_tokens, forced_cols=fc
    )
    if device == "cuda":
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    gen_list = out_ids[0].tolist()
    n_tok = 0
    for t in gen_list:
        if t == 2:
            break
        n_tok += 1
    n_tok = max(1, n_tok)

    # Decode without noisy BPE clean_up_tokenization_spaces warning
    s2n = tok._s2n_list
    nllb_ids = [
        s2n[int(t)]
        for t in gen_list[:n_tok]
        if int(t) not in (0, 1, 2) and int(t) not in tok.lang_to_small.values() and 0 <= int(t) < len(s2n)
    ]
    translation = tok.hf_tok.decode(nllb_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    cols = col_idx[0].tolist() if col_idx is not None else []
    return {
        "translation": translation,
        "cols": cols,
        "n_tok": n_tok,
        "ms": dt_ms,
        "tok_s": n_tok / (dt_ms / 1000.0),
    }


def fmt_cols(cols: List[int]) -> str:
    return ", ".join(f"C{c:02d}({DEFAULT_COL_LABELS.get(c, '?')})" for c in cols)


def run_batch(model, tok, device: str):
    encode_fn = build_fallback_encoder(tok)
    print("\n=== Live 6-Direction Translation Test (Greedy, KV-cached, Zero-UNK Fallback) ===")
    # Warmup
    _ = translate_one(model, tok, "Hello world.", "en", "ru", device, encode_fn=encode_fn)

    for src_l, tgt_l, text in DEMO_TESTS:
        res = translate_one(model, tok, text, src_l, tgt_l, device, encode_fn=encode_fn)
        print(f"\n[{src_l.upper()} -> {tgt_l.upper()}]  cols: {fmt_cols(res['cols'])}")
        print(f"  SRC: {text}")
        print(f"  OUT: {res['translation']}")
        print(f"  ⚡ {res['tok_s']:.1f} tok/s | {res['ms']:.1f} ms | {res['n_tok']} tok")

    # Quick physical pruning check (-75%, 100.9M -> 51.4M) on EN->RU
    if model.cfg.arch == "double_router" and device != "int8":
        sample_text = DEMO_TESTS[0][2]
        full_res = translate_one(model, tok, sample_text, "en", "ru", device, encode_fn=encode_fn)
        pruned = model.export_pruned_columns(full_res["cols"])
        pruned_res = translate_one(pruned, tok, sample_text, "en", "ru", device, encode_fn=encode_fn)
        ps_full = model.param_summary()
        ps_pruned = pruned.param_summary()
        print("\n=== Physical -75% Pruning Verification (EN->RU) ===")
        print(f"  Full   ({ps_full['total_M']:.1f}M): {full_res['translation']}")
        print(f"  Pruned ({ps_pruned['total_M']:.1f}M): {pruned_res['translation']}")
        print(f"  Exact string match: {full_res['translation'] == pruned_res['translation']}")


def run_repl(model, tok, device: str):
    encode_fn = build_fallback_encoder(tok)
    src_l, tgt_l = "en", "ru"
    print("\nInteractive DoubleRouter-MT Translator (Zero-UNK subword fallback enabled)")
    print("  Commands: /dir en->ru | /dir ru->en | /dir en->de | /dir de->en | /dir en->fr | /dir fr->en | /quit")
    print("  Or prefix any line with 'ru->en: ваш текст'\n")
    while True:
        try:
            line = input(f"[{src_l.upper()}->{tgt_l.upper()}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "quit", "exit"):
            break
        if line.startswith("/dir "):
            parts = line.split(None, 1)[1].lower().replace(" ", "").split("->")
            if len(parts) == 2 and parts[0] in ("en", "ru", "de", "fr") and parts[1] in ("en", "ru", "de", "fr"):
                src_l, tgt_l = parts[0], parts[1]
                print(f"  Direction set to {src_l.upper()} -> {tgt_l.upper()}")
            else:
                print("  Use e.g. /dir ru->en (langs: en, ru, de, fr)")
            continue

        cur_s, cur_t, text = src_l, tgt_l, line
        if ":" in line[:10] and "->" in line[:10]:
            prefix, rest = line.split(":", 1)
            parts = prefix.strip().lower().split("->")
            if len(parts) == 2 and parts[0] in ("en", "ru", "de", "fr") and parts[1] in ("en", "ru", "de", "fr"):
                cur_s, cur_t, text = parts[0], parts[1], rest.strip()

        res = translate_one(model, tok, text, cur_s, cur_t, device, encode_fn=encode_fn)
        print(f"  => {res['translation']}")
        print(f"     cols: {fmt_cols(res['cols'])} | ⚡ {res['tok_s']:.1f} tok/s ({res['ms']:.1f} ms)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--int8", action="store_true", help="Run CPU dynamic INT8 quantized")
    parser.add_argument("--batch", action="store_true", help="Run 6-direction test suite and exit")
    args = parser.parse_args()

    if args.device == "cpu" or args.int8:
        torch.set_num_threads(args.threads)

    model, tok, ckpt, load_s = load_model_and_tok(args.ckpt, args.device, quant_int8=args.int8)
    ps = model.param_summary()
    dev_label = f"CPU INT8 ({args.threads}T)" if args.int8 else (
        f"CUDA ({torch.cuda.get_device_name(0)}, bf16)" if args.device == "cuda" else f"CPU FP32 ({args.threads}T)"
    )
    print(f"Loaded {os.path.basename(args.ckpt)} (step {ckpt.get('step', '?')}) in {load_s:.2f}s on {dev_label}")
    print(f"Params: {ps['total_M']:.1f}M total | {ps['working_set_M']:.1f}M working set (M={model.cfg.top_m}/{model.cfg.n_experts}) | {ps['active_M']:.1f}M active (K={model.cfg.top_k})")

    run_dev = "cpu" if args.int8 else args.device
    if args.batch:
        run_batch(model, tok, run_dev)
    else:
        run_repl(model, tok, run_dev)


if __name__ == "__main__":
    main()
