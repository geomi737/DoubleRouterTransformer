#!/usr/bin/env python3
"""
Download a compact 4-domain dataset (English, Russian, Python Code, Math)
via HuggingFace Datasets Server API, train an 8192-vocab BPE tokenizer,
and save binary token arrays + domain metadata for fast training on RTX 4060.
"""

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

DATA_DIR = Path(__file__).parent / "data"
TARGET_BYTES_PER_DOMAIN = 8_000_000  # ~8 MB per domain (~32 MB total, ~9-12M tokens)
VOCAB_SIZE = 8192
SEQ_LEN = 256
VAL_FRACTION = 0.08
SEED = 42

# Each entry: (dataset, config, split, text_fields)
DOMAIN_CANDIDATES = {
    "en": [
        ("wikimedia/wikipedia", "20231101.en", "train", ["text"]),
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ["text"]),
    ],
    "ru": [
        ("wikimedia/wikipedia", "20231101.ru", "train", ["text"]),
        ("IlyaGusev/ru_turbo_saiga", "default", "train", ["messages"]),
    ],
    "code": [
        ("codeparrot/codeparrot-clean-valid", "default", "train", ["content"]),
        ("flytech/python-codes-25k", "default", "train", ["instruction", "output"]),
        ("nampdn-ai/tiny-codes", "default", "train", ["prompt", "response"]),
    ],
    "math": [
        ("HuggingFaceTB/finemath", "finemath-4plus", "train", ["text"]),
        ("meta-math/MetaMathQA", "default", "train", ["query", "response"]),
        ("openai/gsm8k", "main", "train", ["question", "answer"]),
    ],
}

DOMAIN_NAMES = ["en", "ru", "code", "math"]
API_URL = "https://datasets-server.huggingface.co/rows"


def extract_text(row: dict, fields: list[str]) -> str:
    parts = []
    for f in fields:
        val = row.get(f)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return "\n\n".join(parts)


def fetch_page(session: requests.Session, dataset: str, config: str, split: str, offset: int, length: int = 100):
    params = {
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    }
    for attempt in range(4):
        try:
            r = session.get(API_URL, params=params, timeout=30)
            if r.status_code == 200:
                return r.json().get("rows", [])
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


def download_domain(domain: str, target_bytes: int) -> list[str]:
    cache_file = DATA_DIR / f"raw_{domain}.jsonl"
    if cache_file.exists() and cache_file.stat().st_size >= target_bytes * 0.8:
        print(f"[{domain}] Using cached {cache_file} ({cache_file.stat().st_size / 1e6:.1f} MB)")
        docs = []
        with open(cache_file, "r", encoding="utf-8") as f:
            for line in f:
                docs.append(json.loads(line))
        return docs

    session = requests.Session()
    session.headers.update({"User-Agent": "DoubleRouterPrototype/1.0"})

    for dataset, config, split, fields in DOMAIN_CANDIDATES[domain]:
        print(f"[{domain}] Probing {dataset} ({config}/{split})...")
        first_page = fetch_page(session, dataset, config, split, offset=0, length=100)
        if not first_page:
            print(f"[{domain}] Failed {dataset}, trying next candidate...")
            continue

        docs = []
        total_bytes = 0
        for item in first_page:
            txt = extract_text(item["row"], fields)
            if len(txt) >= 200:
                docs.append(txt)
                total_bytes += len(txt.encode("utf-8"))

        if not docs:
            print(f"[{domain}] No valid text in {dataset}, trying next...")
            continue

        avg_doc_bytes = max(total_bytes / len(docs), 300)
        est_pages = int((target_bytes - total_bytes) / (avg_doc_bytes * 80)) + 4
        est_pages = min(max(est_pages, 10), 120)

        print(f"[{domain}] Connected to {dataset}! Page 0 gave {total_bytes/1e3:.0f} KB ({len(docs)} docs). Fetching ~{est_pages} pages...")

        offset = 100
        batch_pages = 8
        exhausted = False
        while total_bytes < target_bytes and offset < 50_000 and not exhausted:
            offsets = [offset + i * 100 for i in range(batch_pages)]
            offset += batch_pages * 100
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = {ex.submit(fetch_page, session, dataset, config, split, off, 100): off for off in offsets}
                page_results = {}
                for fut in as_completed(futs):
                    page_results[futs[fut]] = fut.result()

            for off in sorted(page_results.keys()):
                rows = page_results[off]
                if not rows:
                    exhausted = True
                    continue
                for item in rows:
                    txt = extract_text(item["row"], fields)
                    if len(txt) >= 200:
                        # Clip giant outlier docs so one huge doc doesn't dominate
                        if len(txt) > 12_000:
                            txt = txt[:12_000]
                        docs.append(txt)
                        total_bytes += len(txt.encode("utf-8"))
                        if total_bytes >= target_bytes:
                            break
                if total_bytes >= target_bytes:
                    break

        print(f"[{domain}] Downloaded {len(docs)} docs ({total_bytes / 1e6:.2f} MB) from {dataset}")
        with open(cache_file, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return docs

    raise RuntimeError(f"All candidates failed for domain {domain}")


def train_tokenizer(all_train_texts: list[str], tok_path: Path) -> Tokenizer:
    if tok_path.exists():
        print(f"Loading cached tokenizer from {tok_path}")
        return Tokenizer.from_file(str(tok_path))

    print(f"Training ByteLevel BPE tokenizer (vocab={VOCAB_SIZE})...")
    t0 = time.time()
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<|endoftext|>", "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(all_train_texts, trainer=trainer)
    tokenizer.save(str(tok_path))
    print(f"Tokenizer trained in {time.time() - t0:.1f}s -> {tok_path}")
    return tokenizer


def pack_domain_sequences(docs: list[str], tokenizer: Tokenizer, seq_len: int, eos_id: int) -> np.ndarray:
    """
    Encode documents into contiguous chunks of length (seq_len + 1) so each chunk
    belongs cleanly to a single domain (and mostly a single document).
    """
    chunks = []
    buf = []
    target_len = seq_len + 1
    # Batch encode for speed
    batch_size = 512
    for i in range(0, len(docs), batch_size):
        encs = tokenizer.encode_batch(docs[i : i + batch_size])
        for enc in encs:
            ids = enc.ids
            if len(ids) < 64:
                continue
            buf.extend(ids)
            buf.append(eos_id)
            while len(buf) >= target_len:
                chunks.append(buf[:target_len])
                buf = buf[target_len:]
    if not chunks:
        return np.zeros((0, target_len), dtype=np.uint16)
    return np.array(chunks, dtype=np.uint16)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    domain_docs = {}
    for dom in DOMAIN_NAMES:
        docs = download_domain(dom, TARGET_BYTES_PER_DOMAIN)
        rng.shuffle(docs)
        domain_docs[dom] = docs

    # Split docs into train / val BEFORE tokenization (zero doc overlap)
    train_docs_by_dom = {}
    val_docs_by_dom = {}
    tok_sample = []
    for dom in DOMAIN_NAMES:
        docs = domain_docs[dom]
        n_val = max(40, int(len(docs) * VAL_FRACTION))
        val_docs_by_dom[dom] = docs[:n_val]
        train_docs_by_dom[dom] = docs[n_val:]
        # Balanced sample for tokenizer training (~1.5 MB per domain)
        acc = 0
        for d in train_docs_by_dom[dom]:
            tok_sample.append(d)
            acc += len(d.encode("utf-8"))
            if acc >= 1_500_000:
                break

    tok_path = DATA_DIR / "tokenizer.json"
    tokenizer = train_tokenizer(tok_sample, tok_path)
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    # Pack sequences per domain
    train_seqs_list, train_doms_list = [], []
    val_seqs_list, val_doms_list = [], []
    val_by_dom = {}

    for dom_id, dom in enumerate(DOMAIN_NAMES):
        tr = pack_domain_sequences(train_docs_by_dom[dom], tokenizer, SEQ_LEN, eos_id)
        va = pack_domain_sequences(val_docs_by_dom[dom], tokenizer, SEQ_LEN, eos_id)
        val_by_dom[dom] = va
        print(f"[{dom}] train seqs: {len(tr):,} ({len(tr)*SEQ_LEN/1e6:.2f}M tok) | val seqs: {len(va):,} ({len(va)*SEQ_LEN/1e6:.2f}M tok)")
        train_seqs_list.append(tr)
        train_doms_list.append(np.full(len(tr), dom_id, dtype=np.uint8))
        val_seqs_list.append(va)
        val_doms_list.append(np.full(len(va), dom_id, dtype=np.uint8))

    # Balance training domains by capping to 1.25x the smallest domain so no single domain dominates
    min_tr = min(len(x) for x in train_seqs_list)
    cap_tr = int(min_tr * 1.25)
    bal_tr_seqs, bal_tr_doms = [], []
    for dom_id, (tr, dm) in enumerate(zip(train_seqs_list, train_doms_list)):
        n = min(len(tr), cap_tr)
        bal_tr_seqs.append(tr[:n])
        bal_tr_doms.append(dm[:n])
        print(f"[{DOMAIN_NAMES[dom_id]}] balanced train seqs: {n:,} ({n*SEQ_LEN/1e6:.2f}M tok)")

    train_seqs = np.concatenate(bal_tr_seqs, axis=0)
    train_doms = np.concatenate(bal_tr_doms, axis=0)
    perm = np.random.default_rng(SEED).permutation(len(train_seqs))
    train_seqs = train_seqs[perm]
    train_doms = train_doms[perm]

    # Cap val per domain evenly for crisp apples-to-apples evaluation
    min_va = min(min(len(x) for x in val_seqs_list), 400)
    val_seqs = np.concatenate([v[:min_va] for v in val_seqs_list], axis=0)
    val_doms = np.concatenate([np.full(min_va, i, dtype=np.uint8) for i in range(len(DOMAIN_NAMES))], axis=0)

    # Create domain-switch eval set: first 64 tokens from domain A, remaining 193 from domain B (A != B)
    rng_np = np.random.default_rng(SEED + 1)
    switch_seqs = []
    switch_meta = []  # (prompt_dom, answer_dom)
    prefix_split = 64
    for a in range(len(DOMAIN_NAMES)):
        for b in range(len(DOMAIN_NAMES)):
            if a == b:
                continue
            va_a = val_by_dom[DOMAIN_NAMES[a]]
            va_b = val_by_dom[DOMAIN_NAMES[b]]
            n_pairs = min(30, len(va_a), len(va_b))
            for k in range(n_pairs):
                seq = np.concatenate([va_a[k, :prefix_split], va_b[k, prefix_split:]], axis=0)
                switch_seqs.append(seq)
                switch_meta.append([a, b])
    switch_seqs = np.array(switch_seqs, dtype=np.uint16)
    switch_meta = np.array(switch_meta, dtype=np.uint8)

    np.save(DATA_DIR / "train_seqs.npy", train_seqs)
    np.save(DATA_DIR / "train_doms.npy", train_doms)
    np.save(DATA_DIR / "val_seqs.npy", val_seqs)
    np.save(DATA_DIR / "val_doms.npy", val_doms)
    np.save(DATA_DIR / "switch_seqs.npy", switch_seqs)
    np.save(DATA_DIR / "switch_meta.npy", switch_meta)

    meta = {
        "vocab_size": VOCAB_SIZE,
        "seq_len": SEQ_LEN,
        "domains": DOMAIN_NAMES,
        "train_seqs": int(len(train_seqs)),
        "train_tokens": int(len(train_seqs) * SEQ_LEN),
        "val_seqs": int(len(val_seqs)),
        "val_per_domain": int(min_va),
        "switch_seqs": int(len(switch_seqs)),
    }
    with open(DATA_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDataset ready:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
