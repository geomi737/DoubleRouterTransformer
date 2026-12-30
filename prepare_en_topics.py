#!/usr/bin/env python3
"""
Download a 4-topic SINGLE-LANGUAGE (100% English prose) dataset to test whether
DoubleRouter v4 clusters pure semantic topics when alphabet and syntax are identical:
  0. wiki    - General encyclopedia (reused from data/raw_en.jsonl if cached)
  1. fiction - Creative stories / narrative prose
  2. medical - Biomedical / clinical articles (PubMed)
  3. legal   - Court rulings / legal prose (ECtHR / EUR-Lex / CaseHOLD)
"""

import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).parent
OLD_DATA_DIR = ROOT / "data"
DATA_DIR = ROOT / "data_en"
TARGET_BYTES_PER_TOPIC = 8_000_000  # ~8 MB per topic (~32 MB total)
VOCAB_SIZE = 8192
SEQ_LEN = 256
VAL_FRACTION = 0.08
SEED = 42

TOPIC_NAMES = ["wiki", "fiction", "medical", "legal"]

TOPIC_CANDIDATES = {
    "wiki": [
        ("wikimedia/wikipedia", "20231101.en", "train", ["text"]),
    ],
    "fiction": [
        ("euclaise/writingprompts", "default", "train", ["story"]),
        ("roneneldan/TinyStories", "default", "train", ["text"]),
        ("qwedsacf/story-generation", "default", "train", ["story"]),
    ],
    "medical": [
        ("ccdv/pubmed-summarization", "section", "train", ["article"]),
        ("ccdv/pubmed-summarization", "document", "train", ["article"]),
        ("medalpaca/medical_meadow_wikidoc", "default", "train", ["input", "output"]),
        ("qiaojin/PubMedQA", "pqa_artificial", "train", ["long_answer"]),
    ],
    "legal": [
        ("coastalcph/lex_glue", "ecthr_a", "train", ["text"]),
        ("coastalcph/lex_glue", "eurlex", "train", ["text"]),
        ("coastalcph/lex_glue", "scotus", "train", ["text"]),
        ("abisee/cnn_dailymail", "3.0.0", "train", ["article"]),
    ],
}

API_URL = "https://datasets-server.huggingface.co/rows"


def extract_text(row: dict, fields: list[str]) -> str:
    parts = []
    for f in fields:
        val = row.get(f)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
        elif isinstance(val, list):
            joined = "\n".join(str(x).strip() for x in val if isinstance(x, str) and x.strip())
            if joined:
                parts.append(joined)
    return "\n\n".join(parts)


def fetch_page(session: requests.Session, dataset: str, config: str, split: str, offset: int, length: int = 100):
    params = {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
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


def download_topic(topic: str, target_bytes: int) -> list[str]:
    cache_file = DATA_DIR / f"raw_{topic}.jsonl"
    if topic == "wiki" and not cache_file.exists() and (OLD_DATA_DIR / "raw_en.jsonl").exists():
        shutil.copy2(OLD_DATA_DIR / "raw_en.jsonl", cache_file)

    if cache_file.exists() and cache_file.stat().st_size >= target_bytes * 0.8:
        print(f"[{topic}] Using cached {cache_file} ({cache_file.stat().st_size / 1e6:.1f} MB)")
        with open(cache_file, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    session = requests.Session()
    session.headers.update({"User-Agent": "DoubleRouterPrototype/1.0"})

    for dataset, config, split, fields in TOPIC_CANDIDATES[topic]:
        print(f"[{topic}] Probing {dataset} ({config}/{split})...")
        first_page = fetch_page(session, dataset, config, split, offset=0, length=100)
        if not first_page:
            print(f"[{topic}] Failed {dataset}, trying next...")
            continue

        docs = []
        total_bytes = 0
        for item in first_page:
            txt = extract_text(item["row"], fields)
            if len(txt) >= 250:
                if len(txt) > 12_000:
                    txt = txt[:12_000]
                docs.append(txt)
                total_bytes += len(txt.encode("utf-8"))

        if not docs:
            print(f"[{topic}] No valid text in {dataset}, trying next...")
            continue

        print(f"[{topic}] Connected to {dataset}! Page 0 gave {total_bytes/1e3:.0f} KB ({len(docs)} docs).")
        offset = 100
        batch_pages = 8
        exhausted = False
        while total_bytes < target_bytes and offset < 50_000 and not exhausted:
            offsets = [offset + i * 100 for i in range(batch_pages)]
            offset += batch_pages * 100
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = {ex.submit(fetch_page, session, dataset, config, split, off, 100): off for off in offsets}
                page_results = {futs[fut]: fut.result() for fut in as_completed(futs)}

            for off in sorted(page_results.keys()):
                rows = page_results[off]
                if not rows:
                    exhausted = True
                    continue
                for item in rows:
                    txt = extract_text(item["row"], fields)
                    if len(txt) >= 250:
                        if len(txt) > 12_000:
                            txt = txt[:12_000]
                        docs.append(txt)
                        total_bytes += len(txt.encode("utf-8"))
                        if total_bytes >= target_bytes:
                            break
                if total_bytes >= target_bytes:
                    break

        print(f"[{topic}] Downloaded {len(docs)} docs ({total_bytes / 1e6:.2f} MB) from {dataset}")
        with open(cache_file, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        return docs

    raise RuntimeError(f"All candidates failed for topic {topic}")


def train_tokenizer(texts: list[str], tok_path: Path) -> Tokenizer:
    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path))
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
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save(str(tok_path))
    print(f"English-topic tokenizer trained in {time.time() - t0:.1f}s -> {tok_path}")
    return tokenizer


def pack_sequences(docs: list[str], tokenizer: Tokenizer, seq_len: int, eos_id: int) -> np.ndarray:
    chunks = []
    buf = []
    target_len = seq_len + 1
    for i in range(0, len(docs), 512):
        encs = tokenizer.encode_batch(docs[i : i + 512])
        for enc in encs:
            ids = enc.ids
            if len(ids) < 64:
                continue
            buf.extend(ids)
            buf.append(eos_id)
            while len(buf) >= target_len:
                chunks.append(buf[:target_len])
                buf = buf[target_len:]
    return np.array(chunks, dtype=np.uint16) if chunks else np.zeros((0, target_len), dtype=np.uint16)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    topic_docs = {}
    for topic in TOPIC_NAMES:
        docs = download_topic(topic, TARGET_BYTES_PER_TOPIC)
        rng.shuffle(docs)
        topic_docs[topic] = docs

    train_by_t, val_by_t = {}, {}
    tok_sample = []
    for topic in TOPIC_NAMES:
        docs = topic_docs[topic]
        n_val = max(40, int(len(docs) * VAL_FRACTION))
        val_by_t[topic] = docs[:n_val]
        train_by_t[topic] = docs[n_val:]
        acc = 0
        for d in train_by_t[topic]:
            tok_sample.append(d)
            acc += len(d.encode("utf-8"))
            if acc >= 1_500_000:
                break

    tokenizer = train_tokenizer(tok_sample, DATA_DIR / "tokenizer.json")
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    tr_list, tr_doms, va_list, va_doms = [], [], [], []
    for tid, topic in enumerate(TOPIC_NAMES):
        tr = pack_sequences(train_by_t[topic], tokenizer, SEQ_LEN, eos_id)
        va = pack_sequences(val_by_t[topic], tokenizer, SEQ_LEN, eos_id)
        print(f"[{topic:7s}] train seqs: {len(tr):,} ({len(tr)*SEQ_LEN/1e6:.2f}M tok) | val seqs: {len(va):,} ({len(va)*SEQ_LEN/1e6:.2f}M tok)")
        tr_list.append(tr)
        tr_doms.append(np.full(len(tr), tid, dtype=np.uint8))
        va_list.append(va)
        va_doms.append(np.full(len(va), tid, dtype=np.uint8))

    min_tr = min(len(x) for x in tr_list)
    cap_tr = int(min_tr * 1.15)
    bal_tr = [t[: min(len(t), cap_tr)] for t in tr_list]
    bal_dm = [d[: min(len(d), cap_tr)] for d in tr_doms]

    train_seqs = np.concatenate(bal_tr, axis=0)
    train_doms = np.concatenate(bal_dm, axis=0)
    perm = np.random.default_rng(SEED).permutation(len(train_seqs))
    train_seqs, train_doms = train_seqs[perm], train_doms[perm]

    min_va = min(min(len(x) for x in va_list), 400)
    val_seqs = np.concatenate([v[:min_va] for v in va_list], axis=0)
    val_doms = np.concatenate([np.full(min_va, i, dtype=np.uint8) for i in range(len(TOPIC_NAMES))], axis=0)

    np.save(DATA_DIR / "train_seqs.npy", train_seqs)
    np.save(DATA_DIR / "train_doms.npy", train_doms)
    np.save(DATA_DIR / "val_seqs.npy", val_seqs)
    np.save(DATA_DIR / "val_doms.npy", val_doms)

    meta = {
        "vocab_size": VOCAB_SIZE,
        "seq_len": SEQ_LEN,
        "domains": TOPIC_NAMES,
        "train_seqs": int(len(train_seqs)),
        "train_tokens": int(len(train_seqs) * SEQ_LEN),
        "val_seqs": int(len(val_seqs)),
        "val_per_domain": int(min_va),
    }
    with open(DATA_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("\nEnglish 4-topic dataset ready:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
