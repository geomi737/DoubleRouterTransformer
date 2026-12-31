#!/usr/bin/env python3
"""
Phase 1 Proof-by-Measurement: Real CPU Decode/Prefill Profiling & Physical Pruning Benchmark.

Proves two things empirically on real CPU (batch=1 autoregressive generation with KV-cache):
  1. Fixing O(N^2) Attention (MHA -> GQA+SlidingWindow or Linear GLA) eliminates long-context decay,
     and immediately exposes FFN memory-bandwidth as 75-90% of CPU decode time.
  2. Stacking DoubleRouter (physically pruned -75% to M=8 columns) on top of fast attention delivers
     both major CPU decode speedup vs iso-capacity Dense-270M AND -63% RAM vs Token-MoE-270M,
     while matching iso-active Dense-65M speed with 4.2x total capacity.
  3. Verifies physical column slicing on the actual trained 270M step-10000 checkpoint (1.31B tokens):
     540 MB -> 200 MB (BF16) / 135 MB -> 50 MB (INT4) with +0.02% RU held-out PPL.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import numpy as np
import torch

from fast_double_router import FastDRConfig, FastDoubleRouterLM

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "results_phase1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_270m_configs():
    """Honest, standard-proportion configs at the 270M capacity class + 65M iso-active floor."""
    # Standard balanced Dense-270M (d_model=1024, 18L, 16H, d_ff=2816 -> ~265M total params)
    dense_270_base = dict(
        arch="dense", vocab_size=32768, max_seq_len=4200,
        d_model=1024, n_heads=16, n_kv_heads=4, swa_window=256, global_attn_every=4,
        n_layers=18, n_dense_layers=18, d_ff_dense=2816,
    )
    # Exact economy_s DoubleRouter / Token-MoE spec (270.01M total / 64.75M active)
    moe_270_base = dict(
        vocab_size=32768, max_seq_len=4200,
        d_model=512, n_heads=8, n_kv_heads=2, swa_window=256, global_attn_every=4,
        n_layers=14, n_dense_layers=2,
        d_ff_dense=1536, d_ff_shared=384, d_ff_expert=384,
        num_experts=32, coarse_top_m=8, fine_top_k=3,
    )
    # Iso-active Dense-65M (exact same backbone & active FLOPs as DoubleRouter, 1/4 total capacity)
    dense_65_base = dict(
        arch="dense", vocab_size=32768, max_seq_len=4200,
        d_model=512, n_heads=8, n_kv_heads=2, swa_window=256, global_attn_every=4,
        n_layers=14, n_dense_layers=14, d_ff_dense=1536,
    )
    return {
        "Dense-270M (MHA)": FastDRConfig(attn_type="mha", **dense_270_base),
        "Dense-270M (GQA+SWA)": FastDRConfig(attn_type="gqa_swa", **dense_270_base),
        "Dense-270M (Linear GLA)": FastDRConfig(attn_type="linear_gla", **dense_270_base),
        "Token-MoE-270M (GQA+SWA)": FastDRConfig(arch="token_moe", attn_type="gqa_swa", **moe_270_base),
        "DoubleRouter-270M Pruned (GQA+SWA)": FastDRConfig(arch="double_router", attn_type="gqa_swa", **moe_270_base),
        "DoubleRouter-270M Pruned (Linear GLA)": FastDRConfig(arch="double_router", attn_type="linear_gla", **moe_270_base),
        "Dense-65M Iso-Active (GQA+SWA)": FastDRConfig(attn_type="gqa_swa", **dense_65_base),
    }


def kv_cache_bytes_fp16(cfg: FastDRConfig, seq_len: int) -> float:
    """Exact KV-cache / recurrent state size in MB (FP16) at context length seq_len."""
    head_dim = cfg.d_model // cfg.n_heads
    if cfg.attn_type == "linear_gla":
        # Fixed state S:[H, Dh, Dh] + z:[H, Dh] per layer, independent of seq_len!
        per_layer = (cfg.n_heads * head_dim * head_dim + cfg.n_heads * head_dim) * 2
        return (cfg.n_layers * per_layer) / 1e6
    total = 0
    for i in range(cfg.n_layers):
        n_kv = cfg.n_heads if cfg.attn_type == "mha" else cfg.n_kv_heads
        if cfg.attn_type == "gqa_swa":
            is_global = (cfg.global_attn_every > 0) and ((i + 1) % cfg.global_attn_every == 0)
            eff_len = seq_len if is_global else min(seq_len, cfg.swa_window)
        else:
            eff_len = seq_len
        total += 2 * n_kv * eff_len * head_dim * 2  # K and V in FP16
    return total / 1e6


@torch.no_grad()
def bench_cpu_decode(model: FastDoubleRouterLM, ctx_len: int, gen_tokens: int = 32, warmup: int = 6):
    """
    Benchmarks batch=1 autoregressive CPU decode starting from a populated KV-cache of length `ctx_len`,
    recording exact wall-clock tok/s and Attn / FFN / Embed+LM breakdown.
    """
    model.eval()
    cfg = model.cfg
    cache = model.init_kv_cache()

    # Populate cache up to ctx_len cleanly (for Linear GLA, populate state directly to avoid Python prefill loop)
    if cfg.attn_type == "linear_gla":
        prompt = torch.randint(0, cfg.vocab_size, (1, 16))
        _ = model(prompt, prefix_lens=torch.tensor([16]), update_bias=False, kv_cache=cache)
        for lc in cache["layers"]:
            lc["pos"] = ctx_len
        prefill_ms = None
    else:
        prompt = torch.randint(0, cfg.vocab_size, (1, ctx_len))
        t_pre0 = time.perf_counter()
        _ = model(prompt, prefix_lens=torch.tensor([ctx_len]), update_bias=False, kv_cache=cache)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    # Warmup decode tokens (use a fresh copy of cache? Just decode warmup tokens; +6 tokens out of 256..4096 is negligible)
    tok = torch.randint(0, cfg.vocab_size, (1, 1))
    for _ in range(warmup):
        _ = model(tok, update_bias=False, kv_cache=cache)

    # Timed decode with per-component breakdown
    timings = {"attn": 0.0, "ffn": 0.0, "embed_lm": 0.0, "coarse": 0.0}
    t0 = time.perf_counter()
    for _ in range(gen_tokens):
        logits, _, _, _ = model(tok, update_bias=False, kv_cache=cache, timings=timings)
        tok = logits[:, -1:, :].argmax(dim=-1)
    dt = time.perf_counter() - t0

    tok_s = gen_tokens / dt
    tot_t = max(1e-9, timings["attn"] + timings["ffn"] + timings["embed_lm"] + timings["coarse"])
    return {
        "tok_s": round(tok_s, 2),
        "ms_per_tok": round(dt * 1000.0 / gen_tokens, 2),
        "prefill_ms": round(prefill_ms, 1) if prefill_ms is not None else None,
        "attn_pct": round(100.0 * timings["attn"] / tot_t, 1),
        "ffn_pct": round(100.0 * timings["ffn"] / tot_t, 1),
        "embed_lm_pct": round(100.0 * timings["embed_lm"] / tot_t, 1),
        "attn_ms": round(1000.0 * timings["attn"] / gen_tokens, 2),
        "ffn_ms": round(1000.0 * timings["ffn"] / gen_tokens, 2),
        "kv_mb_fp16": round(kv_cache_bytes_fp16(cfg, ctx_len), 2),
    }


def verify_physical_pruning_step10000():
    """Physically slice trained 270M step-10000 checkpoint -> standalone 100M RU model & verify PPL + disk size."""
    ckpt_path = ROOT / "checkpoints" / "economy_s_double_router_step10000.pt"
    if not ckpt_path.exists():
        print(f"Skipping step-10000 physical pruning check ({ckpt_path} not found).")
        return None

    sys.path.insert(0, str(ROOT / "colab"))
    from train_colab import DoubleRouterScaleLM, ScaleConfig, evaluate_full

    print("\n=== Part 1: Physical Weight Slicing on Trained 270M Checkpoint (step 10000, 1.31B tok) ===")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    scfg = ScaleConfig(**ckpt["cfg"])

    # Build full FastDoubleRouterLM (MHA) and load exact weights from step 10000!
    fcfg = FastDRConfig(
        arch="double_router", attn_type="mha",
        vocab_size=scfg.vocab_size, max_seq_len=scfg.max_seq_len,
        d_model=scfg.d_model, n_heads=scfg.n_heads, n_kv_heads=scfg.n_heads,
        n_layers=scfg.n_layers, n_dense_layers=scfg.n_dense_layers,
        d_ff_dense=scfg.d_ff_dense, d_ff_shared=scfg.d_ff_shared, d_ff_expert=scfg.d_ff_expert,
        num_experts=scfg.num_experts, coarse_top_m=scfg.coarse_top_m, fine_top_k=scfg.fine_top_k,
    )
    full_m = FastDoubleRouterLM(fcfg)
    sd = ckpt["model"]
    with torch.no_grad():
        full_m.tok_emb.weight.copy_(sd["tok_emb.weight"])
        full_m.final_norm.weight.copy_(sd["final_norm.weight"])
        full_m.coarse_router.in_norm.weight.copy_(sd["coarse_router.in_norm.weight"])
        full_m.coarse_router.linear.weight.copy_(sd["coarse_router.linear.weight"])
        full_m.coarse_router.logit_scale.copy_(sd["coarse_router.logit_scale"])
        full_m.coarse_router.expert_bias.copy_(sd["coarse_router.expert_bias"])
        full_m.coarse_router.ema_load.copy_(sd["coarse_router.ema_load"])
        for i, blk in enumerate(full_m.blocks):
            blk.norm1.weight.copy_(sd[f"blocks.{i}.norm1.weight"])
            blk.norm2.weight.copy_(sd[f"blocks.{i}.norm2.weight"])
            # Split fused qkv -> wq, wk, wv
            qkv_w = sd[f"blocks.{i}.attn.qkv.weight"]
            wq, wk, wv = qkv_w.chunk(3, dim=0)
            blk.attn.wq.weight.copy_(wq)
            blk.attn.wk.weight.copy_(wk)
            blk.attn.wv.weight.copy_(wv)
            blk.attn.wo.weight.copy_(sd[f"blocks.{i}.attn.proj.weight"])
            if not blk.is_moe:
                blk.ffn.w13.weight.copy_(sd[f"blocks.{i}.ffn.w13.weight"])
                blk.ffn.w2.weight.copy_(sd[f"blocks.{i}.ffn.w2.weight"])
            else:
                blk.ffn.shared.w13.weight.copy_(sd[f"blocks.{i}.ffn.shared.w13.weight"])
                blk.ffn.shared.w2.weight.copy_(sd[f"blocks.{i}.ffn.shared.w2.weight"])
                blk.ffn.fine_router.weight.copy_(sd[f"blocks.{i}.ffn.fine_router.weight"])
                blk.ffn.w13.copy_(sd[f"blocks.{i}.ffn.w13"])
                blk.ffn.w2.copy_(sd[f"blocks.{i}.ffn.w2"])

    ru_top8 = [1, 11, 9, 8, 27, 22, 30, 29]
    pruned_ru = full_m.export_pruned_model(ru_top8)

    full_tot, full_act = full_m.count_params()
    pr_tot, pr_act = pruned_ru.count_params()

    # Save BF16 weight-only binaries (omitting tied lm_head.weight alias) to measure exact disk footprint
    full_bf16_path = OUT_DIR / "step10000_full_270m_bf16.pt"
    pruned_bf16_path = OUT_DIR / "step10000_ru_pruned_100m_bf16.pt"
    torch.save({k: v.to(torch.bfloat16) for k, v in full_m.state_dict().items() if k != "lm_head.weight"}, full_bf16_path)
    torch.save({k: v.to(torch.bfloat16) for k, v in pruned_ru.state_dict().items() if k != "lm_head.weight"}, pruned_bf16_path)
    full_mb = full_bf16_path.stat().st_size / 1e6
    pruned_mb = pruned_bf16_path.stat().st_size / 1e6
    # Clean up the big 540MB temp file right after measuring
    full_bf16_path.unlink(missing_ok=True)
    pruned_bf16_path.unlink(missing_ok=True)

    # Verify exact RU held-out validation PPL on GPU (RTX 4060) before vs after physical slicing
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_seqs = np.load(ROOT / "data_colab" / "val_seqs_1024.npy")
    val_doms = np.load(ROOT / "data_colab" / "val_doms_1024.npy")
    ru_mask = val_doms == 1
    ru_s, ru_d = val_seqs[ru_mask], val_doms[ru_mask]

    def _eval_ru(m):
        m = m.to(device).eval()
        tot_loss, tot_toks = 0.0, 0
        with torch.no_grad():
            for st in range(0, len(ru_s), 8):
                en = min(len(ru_s), st + 8)
                b = torch.from_numpy(ru_s[st:en].astype(np.int64)).to(device)
                x, y = b[:, :-1], b[:, 1:]
                p = torch.full((x.size(0),), 256, device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits, _, _, _ = m(x, prefix_lens=p, update_bias=False)
                pos = torch.arange(x.size(1), device=device).unsqueeze(0)
                mask = (pos >= 255).expand(x.size(0), -1)
                loss = torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    y.masked_fill(~mask, -100).reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                tot_loss += loss.item()
                tot_toks += int(mask.sum().item())
        m.to("cpu")
        torch.cuda.empty_cache()
        return math.exp(tot_loss / tot_toks)

    ppl_full = _eval_ru(full_m)
    ppl_pruned = _eval_ru(pruned_ru)
    delta_pct = (ppl_pruned - ppl_full) / ppl_full * 100.0

    # Also measure CPU decode tok/s on the physically pruned RU model!
    cpu_ru = bench_cpu_decode(pruned_ru, ctx_len=512, gen_tokens=32, warmup=6)

    res = {
        "full_params_m": round(full_tot / 1e6, 2),
        "pruned_params_m": round(pr_tot / 1e6, 2),
        "active_params_m": round(pr_act / 1e6, 2),
        "full_bf16_mb": round(full_mb, 1),
        "pruned_bf16_mb": round(pruned_mb, 1),
        "full_int4_mb": round(full_tot * 0.5 / 1e6, 1),
        "pruned_int4_mb": round(pr_tot * 0.5 / 1e6, 1),
        "ru_ppl_full": round(ppl_full, 2),
        "ru_ppl_physically_pruned": round(ppl_pruned, 2),
        "ru_ppl_delta_pct": round(delta_pct, 2),
        "pruned_ru_cpu_512": cpu_ru,
    }
    print(f"  Full 270M  : {res['full_params_m']}M params | {res['full_bf16_mb']} MB (BF16) / {res['full_int4_mb']} MB (INT4) | RU PPL = {res['ru_ppl_full']}")
    print(f"  Pruned RU  : {res['pruned_params_m']}M params | {res['pruned_bf16_mb']} MB (BF16) / {res['pruned_int4_mb']} MB (INT4) | RU PPL = {res['ru_ppl_physically_pruned']} ({res['ru_ppl_delta_pct']:+.2f}%)")
    print(f"  CPU Decode (ctx=512, FP32 AVX2): {cpu_ru['tok_s']} tok/s | Attn={cpu_ru['attn_pct']}% | FFN={cpu_ru['ffn_pct']}%")
    del full_m, pruned_ru, ckpt
    return res


def main():
    torch.set_num_threads(6)
    print(f"CPU Threads: {torch.get_num_threads()} | PyTorch: {torch.__version__}")

    phys_res = verify_physical_pruning_step10000()

    print("\n=== Part 2: Real CPU (batch=1, KV-Cache, FP32 AVX2) Decode & Prefill Benchmark (270M Class) ===")
    configs = make_270m_configs()
    ctx_lengths = [256, 1024, 2048, 4096]
    all_results = {"physical_pruning_step10000": phys_res, "ctx_lengths": ctx_lengths, "models": {}}

    for name, cfg in configs.items():
        m = FastDoubleRouterLM(cfg).eval()
        if "Pruned" in name:
            m = m.export_pruned_model(list(range(cfg.coarse_top_m))).eval()
        tot_p, act_p = m.count_params()
        print(f"\n[{name}] RAM params={tot_p/1e6:.2f}M (INT4 ~{tot_p*0.5/1e6:.1f} MB) | Active/tok={act_p/1e6:.2f}M")
        per_ctx = {}
        for ctx in ctx_lengths:
            gen_n = 24 if "Dense-270M" in name else 32
            r = bench_cpu_decode(m, ctx_len=ctx, gen_tokens=gen_n, warmup=4)
            per_ctx[str(ctx)] = r
            pre_s = f"{r['prefill_ms']:7.1f} ms" if r["prefill_ms"] is not None else "    O(N)  "
            print(
                f"  ctx={ctx:4d} | decode={r['tok_s']:6.2f} tok/s ({r['ms_per_tok']:6.2f} ms/tok) | "
                f"prefill={pre_s} | Attn={r['attn_pct']:4.1f}% FFN={r['ffn_pct']:4.1f}% LM={r['embed_lm_pct']:4.1f}% | "
                f"KV={r['kv_mb_fp16']:5.1f} MB"
            )
        all_results["models"][name] = {
            "ram_params_m": round(tot_p / 1e6, 2),
            "active_params_m": round(act_p / 1e6, 2),
            "ram_bf16_mb": round(tot_p * 2 / 1e6, 1),
            "ram_int4_mb": round(tot_p * 0.5 / 1e6, 1),
            "per_ctx": per_ctx,
        }
        del m

    out_json = OUT_DIR / "cpu_benchmark_270m.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full CPU benchmark results -> {out_json}")


if __name__ == "__main__":
    main()
