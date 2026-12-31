"""
Real CPU Speed (tok/s), Memory Footprint (RAM / INT8), and Latency Benchmark
for DoubleRouter-MT (Physically Pruned -75%) vs Dense-Small (Iso-Active) vs Dense-IsoRAM.

Runs single-sentence autoregressive KV-cached translation on real CPU threads
(e.g. 1 thread & 4 threads, FP32 & INT8 Dynamic Quantization) — directly measuring
the on-device iPhone/CPU metrics that matter for deployment!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_mt import DoubleRouterMT, get_mt_preset


def _state_dict_mb(model: nn.Module, bytes_per_param: float) -> float:
    n = sum(p.numel() for p in model.parameters())
    return n * bytes_per_param / (1024.0 ** 2)


def benchmark_model_cpu(
    model: DoubleRouterMT,
    name: str,
    src_len: int = 32,
    gen_len: int = 32,
    n_warmup: int = 3,
    n_runs: int = 15,
    threads: int = 4,
    quantize_int8: bool = False,
) -> Dict:
    torch.set_num_threads(threads)
    m = model.cpu().float().eval()

    if quantize_int8:
        # Dynamic INT8 quantization on all nn.Linear layers (Attention, Dense FFN, Shared, LM-head)
        m = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)

    ps = model.param_summary()
    src_ids = torch.randint(8, model.cfg.vocab_size, (1, src_len), dtype=torch.long)
    src_ids[0, 0] = 4  # en
    src_ids[0, 1] = 5  # ru
    src_ids[0, -1] = 2  # eos
    tgt_lang = torch.tensor([5], dtype=torch.long)

    # Force exact `gen_len` decode steps (no early EOS) for apples-to-apples timing
    def _run_exact():
        enc_out, col_idx, col_scale, _, _ = m.encode(src_ids, update_bias=False)
        dec_prefix = torch.tensor([[2, 5]], dtype=torch.long)
        logits, _, kvs = m.decode(
            dec_prefix, enc_out=enc_out, col_idx=col_idx, col_scale=col_scale, use_cache=True, pos_offset=0
        )
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for step in range(gen_len - 1):
            logits, _, kvs = m.decode(
                tok, enc_out=None, col_idx=col_idx, col_scale=col_scale, past_kvs=kvs, use_cache=True, pos_offset=2 + step
            )
            tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)

    with torch.no_grad():
        for _ in range(n_warmup):
            _run_exact()

        times_total = []
        times_enc = []
        times_dec = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            enc_out, col_idx, col_scale, _, _ = m.encode(src_ids, update_bias=False)
            t1 = time.perf_counter()
            dec_prefix = torch.tensor([[2, 5]], dtype=torch.long)
            logits, _, kvs = m.decode(
                dec_prefix, enc_out=enc_out, col_idx=col_idx, col_scale=col_scale, use_cache=True, pos_offset=0
            )
            tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for step in range(gen_len - 1):
                logits, _, kvs = m.decode(
                    tok, enc_out=None, col_idx=col_idx, col_scale=col_scale, past_kvs=kvs, use_cache=True, pos_offset=2 + step
                )
                tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            t2 = time.perf_counter()
            times_enc.append((t1 - t0) * 1000.0)
            times_dec.append((t2 - t1) * 1000.0)
            times_total.append((t2 - t0) * 1000.0)

    enc_ms = sorted(times_enc)[len(times_enc) // 2]
    dec_ms = sorted(times_dec)[len(times_dec) // 2]
    tot_ms = sorted(times_total)[len(times_total) // 2]
    dec_tps = gen_len / (dec_ms / 1000.0)
    e2e_tps = gen_len / (tot_ms / 1000.0)

    return {
        "name": name,
        "threads": threads,
        "quant": "INT8-dyn" if quantize_int8 else "FP32",
        "total_params_M": round(ps["total_M"], 2),
        "active_params_M": round(ps["active_M"], 2),
        "ram_int8_MB": round(_state_dict_mb(model, 1.0), 1),
        "ram_int4_MB": round(_state_dict_mb(model, 0.5), 1),
        "enc_ms": round(enc_ms, 2),
        "dec_ms": round(dec_ms, 2),
        "total_ms": round(tot_ms, 2),
        "decode_tok_s": round(dec_tps, 1),
        "e2e_tok_s": round(e2e_tps, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--src-len", type=int, default=32)
    parser.add_argument("--gen-len", type=int, default=32)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--out", type=str, default="results_mt/cpu_benchmark.json")
    args = parser.parse_args()

    dr_full = DoubleRouterMT(get_mt_preset("double_router_100m"))
    dr_pruned = dr_full.export_pruned_columns([0, 1, 2, 3])  # Physical -75% single-pair bundle
    dense_small = DoubleRouterMT(get_mt_preset("dense_small_42m"))
    dense_isoram = DoubleRouterMT(get_mt_preset("dense_isoram_50m"))

    models = [
        ("Dense-Small (Iso-Active 42.4M)", dense_small),
        ("Dense-IsoRAM (50.6M)", dense_isoram),
        ("DoubleRouter-MT Pruned (-75%, 50.6M / 42.4M act)", dr_pruned),
        ("DoubleRouter-MT Full (100.2M / 42.4M act)", dr_full),
    ]

    rows = []
    for quant in [False, True]:
        print(f"\n=== CPU Benchmark ({args.threads} threads | {'INT8-dyn' if quant else 'FP32'} | src={args.src_len}, gen={args.gen_len}) ===")
        print(f"{'Model':<48} | {'Params':>7} | {'INT8':>6} | {'Enc':>6} | {'Dec':>6} | {'Dec tok/s':>9} | {'E2E tok/s':>9}")
        print("-" * 108)
        for label, mdl in models:
            r = benchmark_model_cpu(
                mdl, label, src_len=args.src_len, gen_len=args.gen_len, n_runs=args.runs, threads=args.threads, quantize_int8=quant
            )
            rows.append(r)
            print(
                f"{r['name']:<48} | {r['total_params_M']:6.1f}M | {r['ram_int8_MB']:5.1f}M | "
                f"{r['enc_ms']:5.1f}ms | {r['dec_ms']:5.1f}ms | {r['decode_tok_s']:8.1f} | {r['e2e_tok_s']:8.1f}"
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
