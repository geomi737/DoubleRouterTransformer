"""
High-Quality 4-Language Parallel Data Pipeline (EN, RU, DE, FR -> 6 Directions)
+ NLLB-200-3.3B SeqKD Generator + Official FLORES-200 Evaluation Loader.

Sources per language pair (clean ungated Parquet on Hugging Face):
  - 65% WMT (news/Europarl/UN): wmt/wmt19 (ru-en, de-en), wmt/wmt14 (fr-en)
  - 35% OPUS-100 (conversational/books/web): Helsinki-NLP/opus-100 (en-ru, de-en, en-fr)
All raw pairs pass strict length, ratio, script-purity, and deduplication filters
before NLLB-200-3.3B SeqKD translation.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from typing import Dict, Iterable, List, Optional, Tuple

import torch

from vocab_prune_nllb import LANG_TO_NLLB

DIRECTIONS = [
    ("en", "ru"),
    ("ru", "en"),
    ("en", "de"),
    ("de", "en"),
    ("en", "fr"),
    ("fr", "en"),
]

PAIR_SOURCES = {
    ("en", "ru"): [
        ("wmt/wmt19", "ru-en", "train", 0.65),
        ("Helsinki-NLP/opus-100", "en-ru", "train", 0.35),
    ],
    ("en", "de"): [
        ("wmt/wmt19", "de-en", "train", 0.65),
        ("Helsinki-NLP/opus-100", "de-en", "train", 0.35),
    ],
    ("en", "fr"): [
        ("wmt/wmt14", "fr-en", "train", 0.65),
        ("Helsinki-NLP/opus-100", "en-fr", "train", 0.35),
    ],
}

_URL_HTML_RE = re.compile(r"(https?://|www\.|<[^>]+>|&\w+;)")
_CYR_RE = re.compile(r"[\u0400-\u04FF]")
_LAT_RE = re.compile(r"[A-Za-z\u00C0-\u024F]")
_ALPHA_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_DIGIT_RE = re.compile(r"\d")


def _script_ok(text: str, lang: str) -> bool:
    letters = _ALPHA_RE.findall(text)
    if len(letters) < 8:
        return False
    n_let = len(letters)
    n_cyr = len(_CYR_RE.findall(text))
    n_lat = len(_LAT_RE.findall(text))
    if lang == "ru":
        return (n_cyr / n_let) >= 0.55
    else:
        return (n_lat / n_let) >= 0.75 and (n_cyr / n_let) < 0.05


def is_clean_pair(src: str, tgt: str, src_lang: str, tgt_lang: str) -> bool:
    if not src or not tgt:
        return False
    src = " ".join(src.split())
    tgt = " ".join(tgt.split())
    ls, lt = len(src), len(tgt)
    if not (16 <= ls <= 260 and 16 <= lt <= 260):
        return False
    if len(src.split()) < 3 or len(tgt.split()) < 3:
        return False
    ratio = ls / float(lt)
    if not (0.45 <= ratio <= 2.25):
        return False
    if src.lower() == tgt.lower():
        return False
    # Reject near-identical untranslated copies (common in OPUS subtitles for Latin pairs)
    w_src = set(re.findall(r"[A-Za-z\u00C0-\u024F\u0400-\u04FF]{3,}", src.lower()))
    w_tgt = set(re.findall(r"[A-Za-z\u00C0-\u024F\u0400-\u04FF]{3,}", tgt.lower()))
    if w_src and w_tgt:
        overlap = len(w_src & w_tgt) / float(min(len(w_src), len(w_tgt)))
        if overlap >= 0.70:
            return False
    if _URL_HTML_RE.search(src) or _URL_HTML_RE.search(tgt):
        return False
    if len(_DIGIT_RE.findall(src)) / ls > 0.30 or len(_DIGIT_RE.findall(tgt)) / lt > 0.30:
        return False
    if not _script_ok(src, src_lang) or not _script_ok(tgt, tgt_lang):
        return False
    return True


def _clean_text(s: str) -> str:
    return " ".join(str(s).replace("\r", " ").replace("\n", " ").split())


def stream_clean_pairs_for_pair(
    lang_a: str,
    lang_b: str,
    target_count: int,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """
    Stream & filter `target_count` high-quality (lang_a, lang_b) parallel pairs
    mixing WMT (65%) and OPUS-100 (35%).
    """
    from datasets import load_dataset

    sources = PAIR_SOURCES[(lang_a, lang_b)]
    collected: List[Tuple[str, str]] = []
    seen = set()

    for repo, cfg, split, frac in sources:
        quota = int(round(target_count * frac))
        if len(collected) + quota > target_count:
            quota = target_count - len(collected)
        if quota <= 0:
            continue

        print(f"  [Data] Streaming {repo} ({cfg}) for {lang_a}-{lang_b}, target={quota:,} ...", flush=True)
        ds = load_dataset(repo, cfg, split=split, streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=20_000)

        got = 0
        scanned = 0
        max_scan = quota * 15
        for row in ds:
            scanned += 1
            tr = row.get("translation", row)
            a_txt = _clean_text(tr.get(lang_a, ""))
            b_txt = _clean_text(tr.get(lang_b, ""))
            if not is_clean_pair(a_txt, b_txt, lang_a, lang_b):
                if scanned >= max_scan:
                    break
                continue
            h = hashlib.md5(f"{a_txt.lower()}|||{b_txt.lower()}".encode("utf-8")).digest()
            if h in seen:
                continue
            seen.add(h)
            collected.append((a_txt, b_txt))
            got += 1
            if got >= quota or scanned >= max_scan:
                break
        print(f"    -> kept {got:,} / scanned {scanned:,} ({100.0*got/max(1,scanned):.1f}%)", flush=True)

    rng = random.Random(seed)
    rng.shuffle(collected)
    return collected[:target_count]


def load_flores200_test(directions: Optional[List[Tuple[str, str]]] = None) -> Dict[str, List[Tuple[str, str]]]:
    """
    Load official held-out FLORES-200 devtest (1,012 sentences/direction) from
    ungated Parquet mirror `haoranxu/FLORES-200`.
    Returns dict: {"en-ru": [(src, ref), ...], ...}
    """
    from datasets import load_dataset

    dirs = directions or DIRECTIONS
    out: Dict[str, List[Tuple[str, str]]] = {}
    for src_l, tgt_l in dirs:
        key = f"{src_l}-{tgt_l}"
        ds = load_dataset("haoranxu/FLORES-200", key, split="test")
        pairs: List[Tuple[str, str]] = []
        for row in ds:
            item = row[key] if key in row else row.get("translation", row)
            pairs.append((_clean_text(item[src_l]), _clean_text(item[tgt_l])))
        out[key] = pairs
    return out


@torch.no_grad()
def translate_batch_nllb(
    teacher_model,
    hf_tokenizer,
    texts: List[str],
    src_lang: str,
    tgt_lang: str,
    batch_size: int = 128,
    max_src_len: int = 128,
    max_new_tokens: int = 128,
    num_beams: int = 1,
    device: str = "cuda",
) -> List[str]:
    """Length-sorted fast BF16 batched translation using NLLB-200-3.3B."""
    teacher_model.eval()
    src_code = LANG_TO_NLLB[src_lang]
    tgt_code = LANG_TO_NLLB[tgt_lang]
    hf_tokenizer.src_lang = src_code
    forced_bos = hf_tokenizer.convert_tokens_to_ids(tgt_code)

    # Sort by length to minimize padding waste (huge speedup!)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    results = [""] * len(texts)

    t0 = time.time()
    done = 0
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        batch_txt = [texts[i] for i in idxs]
        enc = hf_tokenizer(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_src_len,
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.startswith("cuda"))):
            gen = teacher_model.generate(
                **enc,
                forced_bos_token_id=forced_bos,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
                use_cache=True,
            )
        decoded = hf_tokenizer.batch_decode(gen, skip_special_tokens=True)
        for i, d in zip(idxs, decoded):
            results[i] = _clean_text(d)
        done += len(idxs)
        if done % (batch_size * 40) == 0 or done == len(order):
            dt = max(time.time() - t0, 1e-3)
            print(
                f"    [SeqKD {src_lang}->{tgt_lang}] {done:,}/{len(order):,} ({done/dt:.1f} sent/s)",
                flush=True,
            )
    return results


def build_or_load_seqkd_corpus(
    cache_dir: str,
    teacher_model,
    hf_tokenizer,
    pairs_per_dir: int = 80_000,
    batch_size: int = 128,
    num_beams: int = 1,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, List[Tuple[str, str]]]:
    """
    Build (or resume from Drive cache) the 6-direction SeqKD training corpus.
    For each language pair (e.g. EN-RU):
      - Streams `2 * pairs_per_dir` disjoint clean pairs so EN->RU and RU->EN use
        completely disjoint source sentences (zero trivial round-trip leakage!).
      - Runs NLLB-200-3.3B to produce crisp teacher translations for every direction.
      - Saves each direction to `{cache_dir}/seqkd_{src}_{tgt}_{pairs_per_dir}.jsonl`.
    """
    os.makedirs(cache_dir, exist_ok=True)
    corpus: Dict[str, List[Tuple[str, str]]] = {}

    raw_by_pair: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for lang_a, lang_b in [("en", "ru"), ("en", "de"), ("en", "fr")]:
        p_ab = os.path.join(cache_dir, f"seqkd_{lang_a}_{lang_b}_{pairs_per_dir}.jsonl")
        p_ba = os.path.join(cache_dir, f"seqkd_{lang_b}_{lang_a}_{pairs_per_dir}.jsonl")
        if os.path.exists(p_ab) and os.path.exists(p_ba):
            continue
        raw_by_pair[(lang_a, lang_b)] = stream_clean_pairs_for_pair(
            lang_a, lang_b, target_count=pairs_per_dir * 2, seed=seed
        )

    for lang_a, lang_b in [("en", "ru"), ("en", "de"), ("en", "fr")]:
        for idx_dir, (src_l, tgt_l) in enumerate([(lang_a, lang_b), (lang_b, lang_a)]):
            key = f"{src_l}-{tgt_l}"
            fpath = os.path.join(cache_dir, f"seqkd_{src_l}_{tgt_l}_{pairs_per_dir}.jsonl")
            if os.path.exists(fpath):
                rows = []
                with open(fpath, "r", encoding="utf-8") as f:
                    for line in f:
                        obj = json.loads(line)
                        rows.append((obj["src"], obj["tgt"]))
                print(f"  [Cache HIT] {key}: loaded {len(rows):,} SeqKD pairs from {fpath}", flush=True)
                corpus[key] = rows
                continue

            raw = raw_by_pair[(lang_a, lang_b)]
            half = len(raw) // 2
            slice_raw = raw[:half] if idx_dir == 0 else raw[half : half * 2]
            src_texts = [a if src_l == lang_a else b for a, b in slice_raw]

            print(f"  [SeqKD] Generating {len(src_texts):,} teacher translations for {key} ...", flush=True)
            tgt_texts = translate_batch_nllb(
                teacher_model,
                hf_tokenizer,
                src_texts,
                src_lang=src_l,
                tgt_lang=tgt_l,
                batch_size=batch_size,
                num_beams=num_beams,
                device=device,
            )

            # Final sanity filter on teacher outputs
            clean_rows: List[Tuple[str, str]] = []
            for s, t in zip(src_texts, tgt_texts):
                if is_clean_pair(s, t, src_l, tgt_l):
                    clean_rows.append((s, t))

            tmp_path = fpath + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                for s, t in clean_rows:
                    f.write(json.dumps({"src": s, "tgt": t}, ensure_ascii=False) + "\n")
            os.replace(tmp_path, fpath)
            print(f"  [SeqKD Saved] {key}: {len(clean_rows):,} clean pairs -> {fpath}", flush=True)
            corpus[key] = clean_rows

    return corpus
