#!/usr/bin/env python3
"""
Train and compare Dense, Classic Token-MoE, and DoubleRouter MoE (Variant 1)
on the 4-domain dataset under identical active FLOPs, identical data stream,
and identical causal prefix-masked loss.

Supports:
  --mode sanity   : Verify zero causal leakage, gradient flow into coarse router,
                    and measure exact RTX 4060 throughput (steps/sec) to calibrate budget.
  --mode train    : Run full 3-model comparison (default calibrated for ~10-12 min total).
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from model import DoubleRouterLM, ModelConfig

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "results"


def load_data(data_dir: Path):
    train_seqs = np.load(data_dir / "train_seqs.npy")
    train_doms = np.load(data_dir / "train_doms.npy")
    val_seqs = np.load(data_dir / "val_seqs.npy")
    val_doms = np.load(data_dir / "val_doms.npy")
    with open(data_dir / "meta.json") as f:
        meta = json.load(f)
    return train_seqs, train_doms, val_seqs, val_doms, meta


def make_batch(seqs: np.ndarray, idxs: np.ndarray, device: torch.device, rng: np.random.Generator, fixed_prefix: int | None = None):
    batch = torch.from_numpy(seqs[idxs].astype(np.int64)).to(device, non_blocking=True)
    x = batch[:, :-1].contiguous()  # [B, T]
    y = batch[:, 1:].contiguous()   # [B, T]
    B, T = x.shape
    if fixed_prefix is not None:
        p = torch.full((B,), fixed_prefix, device=device, dtype=torch.long)
    else:
        p_np = rng.integers(48, 129, size=B)
        p = torch.from_numpy(p_np).to(device, non_blocking=True)
    return x, y, p


@torch.no_grad()
def evaluate(model: DoubleRouterLM, val_seqs: np.ndarray, val_doms: np.ndarray, device: torch.device, batch_size: int = 32, fixed_prefix: int = 64):
    model.eval()
    n = len(val_seqs)
    per_dom_loss = {}
    per_dom_count = {}
    total_loss = 0.0
    total_batches = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        idxs = np.arange(start, end)
        x, y, p = make_batch(val_seqs, idxs, device, np.random.default_rng(0), fixed_prefix=fixed_prefix)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, ce_loss, _, _ = model(x, targets=y, prefix_lens=p, update_bias=False)

        # Compute per-sample loss on answer tokens for per-domain breakdown
        B, T, V = logits.shape
        pos = torch.arange(T, device=device).unsqueeze(0)
        ans_mask = pos >= p.unsqueeze(1)
        tok_loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, V), y.reshape(-1), reduction="none"
        ).view(B, T)
        sample_loss = (tok_loss * ans_mask).sum(dim=1) / ans_mask.sum(dim=1).clamp(min=1)

        doms = val_doms[idxs]
        for s_l, d in zip(sample_loss.cpu().tolist(), doms.tolist()):
            per_dom_loss[d] = per_dom_loss.get(d, 0.0) + s_l
            per_dom_count[d] = per_dom_count.get(d, 0) + 1

        total_loss += ce_loss.item() * (end - start)
        total_batches += (end - start)

    overall = total_loss / total_batches
    dom_avg = {d: per_dom_loss[d] / per_dom_count[d] for d in sorted(per_dom_loss)}
    model.train()
    return overall, dom_avg


def run_sanity_and_benchmark(device: torch.device):
    print("=== 1. Causality & Gradient Flow Sanity Check ===")
    # Use strict FP32 during causality check so cuBLAS TF32 tile rounding doesn't mask exact 0.0 diff
    torch.set_float32_matmul_precision("highest")
    cfg = ModelConfig(arch="double_router", vocab_size=8192)
    model = DoubleRouterLM(cfg).to(device)
    model.eval()

    # Check ZERO causal leakage: changing tokens AFTER prefix_len P must NOT change coarse routing
    # and must NOT change logits at position [0..P-1]!
    B, T, P = 4, 256, 64
    x1 = torch.randint(0, cfg.vocab_size, (B, T), device=device)
    x2 = x1.clone()
    x2[:, P:] = torch.randint(0, cfg.vocab_size, (B, T - P), device=device)
    p = torch.full((B,), P, device=device, dtype=torch.long)

    with torch.no_grad():
        logits1, _, _, info1 = model(x1, prefix_lens=p, update_bias=False, return_routing_info=True)
        logits2, _, _, info2 = model(x2, prefix_lens=p, update_bias=False, return_routing_info=True)

    coarse_diff = (info1["coarse_probs"] - info2["coarse_probs"]).abs().max().item()
    prefix_logit_diff = (logits1[:, :P] - logits2[:, :P]).abs().max().item()
    print(f"Coarse probs max diff when future tokens change: {coarse_diff:.2e} (must be 0)")
    print(f"Prefix logits [0..P-1] max diff when future tokens change: {prefix_logit_diff:.2e} (must be ~0)")
    assert coarse_diff < 1e-6, "CAUSAL LEAKAGE DETECTED in coarse router!"
    assert prefix_logit_diff < 1e-4, "CAUSAL LEAKAGE DETECTED in logits!"

    torch.set_float32_matmul_precision("high")

    # Check gradient flow into coarse router
    model.train()
    y = torch.randint(0, cfg.vocab_size, (B, T), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, ce, tot, _ = model(x1, targets=y, prefix_lens=p)
    tot.backward()
    coarse_grad_norm = model.coarse_router.linear.weight.grad.norm().item()
    print(f"Coarse router grad norm: {coarse_grad_norm:.4f} (must be > 0)")
    assert coarse_grad_norm > 0, "Zero gradient in coarse router!"
    del model, x1, x2, y, p, logits1, logits2, info1, info2, ce, tot
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print("Sanity checks PASSED!\n")

    print("=== 2. Parameter Count & RTX 4060 Speed Benchmark (micro_batch=8 x accum=4 = eff 32) ===")
    micro_b = 8
    accum = 4
    for arch in ["dense", "token_moe", "double_router"]:
        c = ModelConfig(arch=arch, vocab_size=8192)
        m = DoubleRouterLM(c).to(device)
        tot_p, act_p = m.count_params()
        opt = torch.optim.AdamW(m.parameters(), lr=8e-4, fused=True)
        bx = torch.randint(0, c.vocab_size, (micro_b, 256), device=device)
        by = torch.randint(0, c.vocab_size, (micro_b, 256), device=device)
        bp = torch.full((micro_b,), 64, device=device, dtype=torch.long)

        # Warmup
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, _, loss, _ = m(bx, targets=by, prefix_lens=bp)
                (loss / accum).backward()
            opt.step()
        torch.cuda.synchronize()

        n_bench = 15
        t0 = time.time()
        for _ in range(n_bench):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, _, loss, _ = m(bx, targets=by, prefix_lens=bp)
                (loss / accum).backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        steps_per_sec = n_bench / dt
        toks_per_sec = steps_per_sec * micro_b * accum * 256
        vram_mb = torch.cuda.max_memory_allocated() / 1e6
        torch.cuda.reset_peak_memory_stats()
        print(
            f"[{arch:13s}] total={tot_p/1e6:5.2f}M | active={act_p/1e6:5.2f}M | "
            f"{steps_per_sec:5.2f} step/s ({toks_per_sec/1e3:6.1f}k tok/s) | peak VRAM={vram_mb:.0f} MB"
        )
        del m, opt, bx, by, bp
        torch.cuda.empty_cache()


def train_one_model(
    arch: str,
    train_seqs: np.ndarray,
    val_seqs: np.ndarray,
    val_doms: np.ndarray,
    meta: dict,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
    cfg_overrides: dict | None = None,
    out_name: str | None = None,
    out_dir: Path = OUT_DIR,
):
    assert batch_size % micro_batch_size == 0
    grad_accum = batch_size // micro_batch_size
    run_name = out_name or arch
    print(f"\n{'='*60}\nTraining [{run_name}] (arch={arch}) for {steps} steps (batch={batch_size} = {micro_batch_size}x{grad_accum}, {steps*batch_size*256/1e6:.2f}M tokens)\n{'='*60}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    cfg_kwargs = dict(arch=arch, vocab_size=meta["vocab_size"], max_seq_len=meta["seq_len"])
    if cfg_overrides:
        cfg_kwargs.update(cfg_overrides)
    cfg = ModelConfig(**cfg_kwargs)
    model = DoubleRouterLM(cfg).to(device)
    tot_p, act_p = model.count_params()
    print(f"Params: total={tot_p/1e6:.2f}M, active={act_p/1e6:.2f}M")

    # Separate weight decay: no decay on norms / embeddings / biases
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "tok_emb" not in n]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "tok_emb" in n)]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    warmup_steps = max(50, int(steps * 0.05))
    bias_freeze_step = int(steps * 0.85)  # Freeze aux-loss-free bias in final 15% so train==eval
    eval_every = max(100, steps // 10)
    n_train = len(train_seqs)

    # Identical epoch-shuffled stream across all 3 architectures (same seed!)
    order = rng.permutation(n_train)
    cursor = 0

    history = []
    t_start = time.time()
    running_ce = 0.0
    running_n = 0

    model.train()
    for step in range(1, steps + 1):
        # Cosine LR schedule
        if step <= warmup_steps:
            cur_lr = lr * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if cursor + batch_size > n_train:
            order = rng.permutation(n_train)
            cursor = 0
        idxs = order[cursor : cursor + batch_size]
        cursor += batch_size

        # Gentle annealing for DoubleRouter during first 10% of steps (start M=8 -> M=4)
        # so all 16 columns receive rich early gradients before locking tightly to M=4
        active_m = None
        if arch == "double_router":
            anneal_end = int(steps * 0.10)
            if step <= anneal_end:
                active_m = min(cfg.num_experts, cfg.coarse_top_m * 2)
            else:
                active_m = cfg.coarse_top_m

        update_bias = step < bias_freeze_step

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        for acc_i in range(grad_accum):
            mb_idxs = idxs[acc_i * micro_batch_size : (acc_i + 1) * micro_batch_size]
            x, y, p = make_batch(train_seqs, mb_idxs, device, rng, fixed_prefix=None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, ce_loss, total_loss, _ = model(
                    x, targets=y, prefix_lens=p, active_top_m=active_m, update_bias=(update_bias and acc_i == grad_accum - 1)
                )
            (total_loss / grad_accum).backward()
            step_ce += ce_loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_ce += step_ce
        running_n += 1

        if step % eval_every == 0 or step == steps:
            val_loss, dom_losses = evaluate(model, val_seqs, val_doms, device, batch_size=16, fixed_prefix=64)
            elapsed = time.time() - t_start
            train_ce = running_ce / max(1, running_n)
            running_ce = 0.0
            running_n = 0

            dom_str = " ".join(f"{meta['domains'][d]}={dom_losses[d]:.3f}" for d in sorted(dom_losses))
            extra = ""
            if arch == "double_router":
                loads = model.coarse_router.ema_load.cpu().numpy()
                alive = int((loads > 0.01).sum())
                extra = f" | cols_alive={alive}/{cfg.num_experts} min/max_load={loads.min():.3f}/{loads.max():.3f}"

            print(
                f"[{arch:13s}] step {step:4d}/{steps} ({elapsed:5.1f}s) | "
                f"train_ce={train_ce:.4f} | val_ce={val_loss:.4f} (ppl={math.exp(val_loss):.2f}) | {dom_str}{extra}"
            )
            history.append(
                {
                    "step": step,
                    "tokens": step * batch_size * meta["seq_len"],
                    "elapsed_s": round(elapsed, 2),
                    "train_ce": round(train_ce, 5),
                    "val_ce": round(val_loss, 5),
                    "val_ppl": round(math.exp(val_loss), 3),
                    "dom_losses": {meta["domains"][d]: round(v, 5) for d, v in dom_losses.items()},
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{run_name}.pt"
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict(), "history": history}, ckpt_path)
    print(f"Saved checkpoint -> {ckpt_path} (total time: {time.time() - t_start:.1f}s)")
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sanity", "train"], default="train")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--archs", nargs="+", default=["dense", "token_moe", "double_router"])
    parser.add_argument("--d-ff-shared", type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--coarse-top-m", type=int, default=None)
    parser.add_argument("--fine-top-k", type=int, default=None)
    parser.add_argument("--out-name", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    if args.mode == "sanity":
        run_sanity_and_benchmark(device)
        return

    overrides = {}
    if args.d_ff_shared is not None:
        overrides["d_ff_shared"] = args.d_ff_shared
    if args.num_experts is not None:
        overrides["num_experts"] = args.num_experts
    if args.coarse_top_m is not None:
        overrides["coarse_top_m"] = args.coarse_top_m
    if args.fine_top_k is not None:
        overrides["fine_top_k"] = args.fine_top_k

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_seqs, train_doms, val_seqs, val_doms, meta = load_data(data_dir)
    hist_path = out_dir / "train_histories.json"
    if hist_path.exists():
        with open(hist_path) as f:
            all_histories = json.load(f)
    else:
        all_histories = {}
    t_all = time.time()
    for arch in args.archs:
        key = args.out_name or arch
        all_histories[key] = train_one_model(
            arch=arch,
            train_seqs=train_seqs,
            val_seqs=val_seqs,
            val_doms=val_doms,
            meta=meta,
            steps=args.steps,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            lr=args.lr,
            device=device,
            cfg_overrides=overrides if overrides else None,
            out_name=args.out_name,
            out_dir=out_dir,
        )
        torch.cuda.empty_cache()

    with open(hist_path, "w") as f:
        json.dump(all_histories, f, indent=2)
    print(f"\nAll models finished in {(time.time() - t_all)/60:.2f} minutes!")


if __name__ == "__main__":
    main()
