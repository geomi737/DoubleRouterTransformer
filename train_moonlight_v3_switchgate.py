#!/usr/bin/env python3
"""
Train `PerLayerSwitchGateHead` directly on top of finished `Moonlight-16B v3`
(`results_moonlight/moonlight_16b_v3_shared_lora.pt`, zero retraining of v3!).

Evaluates counterfactual mid-generation switching (A -> B at t=144) on exact v3
(Per-Layer Hybrid + Budget-Scaled Shared-Expert LoRA r=16 + FineRouter, M=32/64)
and updates the v3 checkpoint in-place with `switch_head` + `switch_head_type="perlayer_v3"`.
"""

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from retrofit_moonlight_router import (
    DOMAINS,
    DOM_LABELS,
    D_MODEL,
    E_ROUTED,
    K_ACTIVE,
    N_ROUTED,
    OUT_DIR,
    RES_END,
    RES_START,
    ROUTED_SCALE,
    SNAP_DIR,
    DirectMoonlightTokenizer,
    MLXMoonlightFastReader,
    compute_ce_from_hidden,
    device,
    dtype,
    forward_attn_and_prep,
    forward_layer_fast,
    grouped_experts_weighted,
    load_six_domain_splits,
    precompute_rope_tables,
)
from retrofit_moonlight_perlayer import LayerLocalHybridHead, OneShotL1PerLayerRouter
from retrofit_moonlight_v3_shared_lora import LORA_BASE_SCALE, budget_lora_factor, shared_mlp_with_lora


class PerLayerSwitchGateHead(nn.Module):
    """Decides mid-generation whether to trigger a partial per-layer RAM->VRAM swap."""

    def __init__(self, d_model: int = D_MODEL, n_layers: int = N_ROUTED, k_dyn: int = 28):
        super().__init__()
        self.n_layers = n_layers
        self.k_dyn = k_dyn
        self.ctx_proj = nn.Linear(3 * d_model, 32)
        in_dim = 32 + 2 * n_layers + 6
        self.mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.constant_(self.mlp[-1].bias, -1.0)

    def forward(
        self,
        pooled_l1: torch.Tensor,
        cur_probs_24: torch.Tensor,
        loaded_masks_24: torch.Tensor,
        pinned_mask_24: torch.Tensor,
    ) -> torch.Tensor:
        # cur_probs_24, loaded_masks_24: [B, 24, 64]; pinned_mask_24: [24, 64]
        routable = ~pinned_mask_24.unsqueeze(0)
        in_m = loaded_masks_24 & routable
        out_m = (~loaded_masks_24) & routable
        K = self.k_dyn

        top_in = torch.topk(cur_probs_24.masked_fill(~in_m, -1.0), k=K, dim=-1).values.clamp(min=0.0)
        top_out = torch.topk(cur_probs_24.masked_fill(~out_m, -1.0), k=K, dim=-1).values.clamp(min=0.0)
        want_top = torch.topk(cur_probs_24.masked_fill(~routable, -1e9), k=K, dim=-1).indices
        oop_l = 1.0 - torch.gather(loaded_masks_24.float(), dim=-1, index=want_top).mean(dim=-1)  # [B, 24]
        gap_l = top_out.mean(dim=-1) - top_in.mean(dim=-1)  # [B, 24]

        s_oop_mean = oop_l.mean(dim=-1, keepdim=True)
        s_oop_max = oop_l.max(dim=-1, keepdim=True).values
        s_in_mean = top_in.mean(dim=(-2, -1)).unsqueeze(-1)
        s_out_mean = top_out.mean(dim=(-2, -1)).unsqueeze(-1)
        s_gap_mean = gap_l.mean(dim=-1, keepdim=True)
        s_gap_top1 = (top_out[..., 0] - top_in[..., 0]).mean(dim=-1, keepdim=True)

        ctx = F.silu(self.ctx_proj(pooled_l1.float()))
        feats = torch.cat([ctx, oop_l, gap_l, s_oop_mean, s_oop_max, s_in_mean, s_out_mean, s_gap_mean, s_gap_top1], dim=-1)
        return self.mlp(feats).squeeze(-1)


@torch.no_grad()
def forward_layer_v3_split(
    h: torch.Tensor,
    ld: dict,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask_1: torch.Tensor,
    router_delta: torch.Tensor,
    tau: float,
    gain: float,
    lora_p: dict | None,
    l_scale: float,
    split_t: int | None = None,
    mask_2: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, D = h.shape
    h_attn, hn2 = forward_attn_and_prep(h, ld, cos, sin)
    x = hn2.reshape(-1, D)
    y_sh = shared_mlp_with_lora(x, ld, lora_p, l_scale)

    gw = ld["gate_w"] + router_delta
    sc = (F.linear(x.float(), gw) / tau).sigmoid()
    sc_ch = sc + ld["gate_bias"].unsqueeze(0)

    if split_t is not None and mask_2 is not None and T > split_t:
        m1 = mask_1.unsqueeze(1).expand(B, split_t, E_ROUTED)
        m2 = mask_2.unsqueeze(1).expand(B, T - split_t, E_ROUTED)
        m_bt = torch.cat([m1, m2], dim=1).reshape(B * T, E_ROUTED)
    else:
        m_bt = mask_1.unsqueeze(1).expand(B, T, E_ROUTED).reshape(B * T, E_ROUTED)
    sc_ch = sc_ch.masked_fill(~m_bt, -1e9)
    _, ti = torch.topk(sc_ch, k=K_ACTIVE, dim=-1, sorted=False)
    tw = sc.gather(1, ti)
    tw = (tw / (tw.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE * gain
    y_ro = grouped_experts_weighted(x, ti, tw, ld)
    return h_attn + (y_ro + y_sh).view(B, T, D)


def select_mask_from_scores(sc: torch.Tensor, pins: list[int], m_val: int = 32) -> torch.Tensor:
    B = sc.size(0)
    mk = torch.zeros((B, E_ROUTED), dtype=torch.bool, device=sc.device)
    sc_c = sc.clone()
    if pins:
        mk[:, pins] = True
        sc_c[:, pins] = -1e9
    mk.scatter_(1, sc_c.topk(m_val - len(pins), dim=-1).indices, True)
    return mk


def save_3panel_switch_chart(fire_mat: np.ndarray, dl_mat: np.ndarray, sw_rep: dict, out_path: Path):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: 6x6 Fire Rate %
    ax = axes[0]
    im = ax.imshow(fire_mat * 100.0, cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_xticks(range(6)); ax.set_xticklabels(DOM_LABELS)
    ax.set_yticks(range(6)); ax.set_yticklabels(DOM_LABELS)
    ax.set_xlabel("New Domain (B)"); ax.set_ylabel("Initial Domain (A)")
    ax.set_title("A. PerLayerSwitchGate Fire Rate (%)")
    for r in range(6):
        for c in range(6):
            v = fire_mat[r, c] * 100.0
            ax.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=8, color=("white" if v > 55 else "#111827"), fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: 6x6 True Counterfactual dL (nll_keep - nll_switch)
    ax = axes[1]
    vmax = max(0.5, float(np.abs(dl_mat).max()))
    im2 = ax.imshow(dl_mat, cmap="RdYlGn", vmin=-0.3, vmax=vmax)
    ax.set_xticks(range(6)); ax.set_xticklabels(DOM_LABELS)
    ax.set_yticks(range(6)); ax.set_yticklabels(DOM_LABELS)
    ax.set_xlabel("New Domain (B)"); ax.set_ylabel("Initial Domain (A)")
    ax.set_title("B. True Counterfactual Gain ΔLoss (nats)")
    for r in range(6):
        for c in range(6):
            v = dl_mat[r, c]
            ax.text(c, r, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color="#111827", fontweight="bold")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    # Panel C: Policy Mix Cost & Real-Switch PPL
    ax = axes[2]
    pnames = list(sw_rep["policies"].keys())
    short_names = ["Static\nM=32", "Always\nSwitch", "Heur.\nMeanOOP", "Learned\nSwitchGate", "Oracle\n(upper)"]
    costs = [sw_rep["policies"][k]["mix_cost"] for k in pnames]
    clrs = ["#94a3b8", "#f97316", "#facc15", "#2563eb", "#16a34a"]
    bars = ax.bar(range(len(pnames)), costs, color=clrs, edgecolor="#111827", lw=0.7)
    for b, k in zip(bars, pnames):
        h = b.get_height()
        rp = sw_rep["policies"][k]["Real Switch (A->B)"]["ppl"]
        ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}\n(PPL {rp:.1f})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(range(len(pnames))); ax.set_xticklabels(short_names, fontsize=8.2)
    ax.set_ylabel("Expected Mix Cost (lower is better ↓)")
    ax.set_title(f"C. Policy Comparison (λ_io={sw_rep['lambda_io']})")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    lo = min(costs) - 0.12
    hi = max(costs) + 0.14
    ax.set_ylim(max(0.0, lo), hi)

    fig.suptitle("Moonlight-16B v3 (Per-Layer Hybrid + Shared-LoRA) — PerLayerSwitchGate Evaluation", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-io", type=float, default=0.15)
    ap.add_argument("--n-train-sw", type=int, default=240)
    ap.add_argument("--n-val-regime", type=int, default=72)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ckpt_path = OUT_DIR / "moonlight_16b_v3_shared_lora.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print("=== Training PerLayerSwitchGateHead on Moonlight-16B v3 ===", flush=True)

    tok = DirectMoonlightTokenizer(SNAP_DIR)
    tr_s, tr_d, va_s, va_d = load_six_domain_splits(tok, 200, 30, seq_len=256)
    tr_bkt = [np.where(tr_d == d)[0] for d in range(len(DOMAINS))]
    va_bkt = [np.where(va_d == d)[0] for d in range(len(DOMAINS))]

    reader = MLXMoonlightFastReader(SNAP_DIR)
    cos, sin = precompute_rope_tables(512)

    oneshot = OneShotL1PerLayerRouter(D_MODEL, N_ROUTED, E_ROUTED, hidden=512).to(device)
    oneshot.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["oneshot_router"].items()}, strict=True)
    oneshot.eval()

    hybrids = []
    for sd in ckpt["hybrid_routers"]:
        hr = LayerLocalHybridHead(D_MODEL, bottleneck=128, num_experts=E_ROUTED).to(device)
        hr.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
        hr.eval()
        hybrids.append(hr)

    pinned_ids = ckpt["pinned_ids"]
    pinned_mask_24 = torch.zeros((N_ROUTED, E_ROUTED), dtype=torch.bool, device=device)
    for slot, pins in enumerate(pinned_ids):
        pinned_mask_24[slot, pins] = True

    layer_deltas = ckpt["layers_l2_25"]
    shared_loras = ckpt["shared_lora_l2_25"]
    l_scale = budget_lora_factor(32) * LORA_BASE_SCALE

    rng_sw = np.random.default_rng(777)

    def build_sw_set(s_arr, bkt, n: int, mode: str):
        out = []
        for i in range(n):
            da = int(rng_sw.integers(0, 6))
            ia = int(rng_sw.choice(bkt[da]))
            cur = "pure" if (mode == "mix" and i % 10 < 4) else ("trap" if (mode == "mix" and i % 10 < 6) else ("real" if mode == "mix" else mode))
            if cur == "pure":
                out.append(s_arr[ia])
            elif cur == "trap":
                db = int((da + rng_sw.integers(1, 6)) % 6)
                ib = int(rng_sw.choice(bkt[db]))
                out.append(torch.cat([s_arr[ia, :132], s_arr[ib, 64:72], s_arr[ia, 140:256]]))
            else:
                db = int((da + rng_sw.integers(1, 6)) % 6)
                ib = int(rng_sw.choice(bkt[db]))
                out.append(torch.cat([s_arr[ia, :128], s_arr[ib, 64:192]]))
        return torch.stack(out)

    @torch.no_grad()
    def get_sw_cf_v3(seqs_sw: torch.Tensor):
        N = len(seqs_sw)
        h_l1 = torch.cat([reader.embed_lookup(seqs_sw[i : i + 32]) for i in range(0, N, 32)], dim=0)
        for li in (0, 1):
            ld = reader.load_layer_gpu_bf16(li)
            for s0 in range(0, N, 32):
                s1 = min(s0 + 32, N)
                h_l1[s0:s1] = forward_layer_fast(h_l1[s0:s1].to(device), ld, li, cos, sin).cpu()
            del ld

        hw = h_l1[:, 128:144, :]
        pool_new = torch.cat([hw.mean(dim=1), hw.max(dim=1).values, hw[:, -1, :]], dim=-1)
        p_new_24 = torch.cat([oneshot(pool_new[s0 : s0 + 64].to(device)).sigmoid().cpu() for s0 in range(0, N, 64)], dim=0)  # [N, 24, 64]

        hk = h_l1.clone()
        hs = h_l1.clone()
        m_old_24 = torch.zeros((N, N_ROUTED, E_ROUTED), dtype=torch.bool)
        delta_sum = torch.zeros(N, dtype=torch.float32)

        for slot in range(N_ROUTED):
            li = RES_START + slot
            ld = reader.load_layer_gpu_bf16(li, perm=None)
            dl = layer_deltas[slot]
            rd = dl["router_delta"].to(device=device, dtype=torch.float32)
            tau, gain = float(math.exp(float(dl["log_temp"]))), float(dl["out_gain"])
            lp = {k: v.to(device=device, dtype=dtype) for k, v in shared_loras[slot].items()} if shared_loras[slot] is not None else None
            hr = hybrids[slot]
            pins = pinned_ids[slot]

            for s0 in range(0, N, 32):
                s1 = min(s0 + 32, N)
                B = s1 - s0
                _, hn2_k = forward_attn_and_prep(hk[s0:s1].to(device), ld, cos, sin)
                hp_o = hn2_k[:, :64, :]
                pl_o = torch.cat([hp_o.mean(dim=1), hp_o.max(dim=1).values, hp_o[:, -1, :]], dim=-1)
                ph_o = F.linear(hp_o.float().reshape(-1, D_MODEL), ld["gate_w"]).sigmoid().view(B, 64, E_ROUTED).mean(dim=1)
                m_old = select_mask_from_scores(hr(pl_o, ph_o), pins, 32)

                hp_n = hn2_k[:, 128:144, :]
                pl_n = torch.cat([hp_n.mean(dim=1), hp_n.max(dim=1).values, hp_n[:, -1, :]], dim=-1)
                ph_n = F.linear(hp_n.float().reshape(-1, D_MODEL), ld["gate_w"]).sigmoid().view(B, 16, E_ROUTED).mean(dim=1)
                m_new = select_mask_from_scores(hr(pl_n, ph_n), pins, 32)

                m_old_24[s0:s1, slot, :] = m_old.cpu()
                delta_sum[s0:s1] += (m_new & ~m_old).float().sum(dim=-1).cpu()

                hk[s0:s1] = forward_layer_v3_split(hk[s0:s1].to(device), ld, cos, sin, m_old, rd, tau, gain, lp, l_scale).cpu()
                hs[s0:s1] = forward_layer_v3_split(hs[s0:s1].to(device), ld, cos, sin, m_old, rd, tau, gain, lp, l_scale, split_t=144, mask_2=m_new).cpu()
            del ld, rd, lp

        ld26 = reader.load_layer_gpu_bf16(26)
        for s0 in range(0, N, 32):
            s1 = min(s0 + 32, N)
            hk[s0:s1] = forward_layer_fast(hk[s0:s1].to(device), ld26, 26, cos, sin).cpu()
            hs[s0:s1] = forward_layer_fast(hs[s0:s1].to(device), ld26, 26, cos, sin).cpu()
        del ld26, h_l1
        _, _, _, nll_k = compute_ce_from_hidden(reader, hk, seqs_sw, np.zeros(N, dtype=np.int64), prefix_len=144)
        _, _, _, nll_s = compute_ce_from_hidden(reader, hs, seqs_sw, np.zeros(N, dtype=np.int64), prefix_len=144)
        del hk, hs
        torch.cuda.empty_cache()

        routable = (~pinned_mask_24.cpu()).unsqueeze(0)
        want_top = torch.topk(p_new_24.masked_fill(~routable, -1e9), k=32 - ckpt["n_pinned"], dim=-1).indices
        mean_oop = (1.0 - torch.gather(m_old_24.float(), dim=-1, index=want_top).mean(dim=-1)).mean(dim=-1)
        avg_delta_per_l = delta_sum / float(N_ROUTED)
        return pool_new, p_new_24, m_old_24, nll_k.mean(-1), nll_s.mean(-1), mean_oop, avg_delta_per_l

    print(f"Generating counterfactuals on {args.n_train_sw} mixed train seqs...", flush=True)
    sw_tr = build_sw_set(tr_s, tr_bkt, args.n_train_sw, "mix")
    pn_tr, pr_tr, mo_tr, lk_tr, ls_tr, _, d_tr = get_sw_cf_v3(sw_tr)
    dl_tr = lk_tr - ls_tr

    head = PerLayerSwitchGateHead(D_MODEL, N_ROUTED, 32 - ckpt["n_pinned"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=0.01)
    for _ in range(250):
        idx = torch.randint(0, len(sw_tr), (64,))
        gl = head(pn_tr[idx].to(device), pr_tr[idx].to(device), mo_tr[idx].to(device), pinned_mask_24)
        gp = torch.sigmoid(gl)
        dl = dl_tr[idx].to(device)
        loss = (gp * (args.lambda_io - dl)).mean() + 0.5 * (
            F.binary_cross_entropy_with_logits(gl, (dl > args.lambda_io).float(), reduction="none")
            * (dl - args.lambda_io).abs().clamp(min=0.05)
        ).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    head.eval()

    regimes = {}
    avg_deltas = {}
    for rname, mode in [("Pure (1-Dom)", "pure"), ("Trap (8-tok insert)", "trap"), ("Real Switch (A->B)", "real")]:
        arr = build_sw_set(va_s, va_bkt, args.n_val_regime, mode)
        pn, pr, mo, lk, ls, oop, dl_e = get_sw_cf_v3(arr)
        with torch.no_grad():
            gp = torch.sigmoid(head(pn.to(device), pr.to(device), mo.to(device), pinned_mask_24)).cpu().numpy()
        regimes[rname] = (lk.numpy(), ls.numpy(), gp, oop.numpy(), (lk - ls).numpy())
        avg_deltas[rname] = round(float(dl_e.mean().item()), 2)

    policies = {
        "Static M=32 (never switch)": lambda gp, oop, g: np.zeros_like(gp, dtype=bool),
        "Always Switch (100%)": lambda gp, oop, g: np.ones_like(gp, dtype=bool),
        "Heuristic MeanOOP (>=0.35)": lambda gp, oop, g: oop >= 0.35,
        "Learned SwitchGate (g >= 0.50)": lambda gp, oop, g: gp >= 0.50,
        "Oracle (true dL > lambda_io)": lambda gp, oop, g: g > args.lambda_io,
    }
    sw_rep = {"lambda_io": args.lambda_io, "avg_delta_experts_per_layer": avg_deltas, "policies": {}}
    weights = {"Pure (1-Dom)": 0.40, "Trap (8-tok insert)": 0.20, "Real Switch (A->B)": 0.40}
    print(f"\nTrue dL: Pure={regimes['Pure (1-Dom)'][4].mean():+.4f} Trap={regimes['Trap (8-tok insert)'][4].mean():+.4f} Real={regimes['Real Switch (A->B)'][4].mean():+.4f}")
    print(f"Avg changed experts/layer on Real Switch: {avg_deltas['Real Switch (A->B)']}/32\n")
    for pname, fn in policies.items():
        mc, po = 0.0, {}
        for rname, (lk, ls, gp, oop, gain) in regimes.items():
            dec = fn(gp, oop, gain)
            eff = np.where(dec, ls, lk)
            mc += weights[rname] * float((eff + args.lambda_io * dec.astype(np.float32)).mean())
            po[rname] = {"trig_pct": round(100 * float(dec.mean()), 1), "ppl": round(float(np.exp(eff.mean())), 2)}
        po["mix_cost"] = round(mc, 4)
        sw_rep["policies"][pname] = po
        print(f"  {pname:<32s} | Pure={po['Pure (1-Dom)']['trig_pct']:5.1f}% | Trap={po['Trap (8-tok insert)']['trig_pct']:5.1f}% | Real={po['Real Switch (A->B)']['trig_pct']:5.1f}% (PPL {po['Real Switch (A->B)']['ppl']:5.2f}) | Cost={mc:.4f}", flush=True)

    # 6x6 domain-pair matrix
    cells = []
    for da in range(6):
        for db in range(6):
            for _ in range(4):
                ia = int(rng_sw.choice(va_bkt[da]))
                if da == db:
                    cells.append(va_s[ia])
                else:
                    ib = int(rng_sw.choice(va_bkt[db]))
                    cells.append(torch.cat([va_s[ia, :128], va_s[ib, 64:192]]))
    pn_m, pr_m, mo_m, lk_m, ls_m, _, _ = get_sw_cf_v3(torch.stack(cells))
    with torch.no_grad():
        gp_m = torch.sigmoid(head(pn_m.to(device), pr_m.to(device), mo_m.to(device), pinned_mask_24)).cpu().numpy()
    fire_mat = (gp_m >= 0.5).reshape(6, 6, 4).mean(axis=-1)
    dl_mat = (lk_m - ls_m).numpy().reshape(6, 6, 4).mean(axis=-1)
    sw_rep["diag_false_trigger_pct"] = round(100.0 * float(np.diag(fire_mat).mean()), 1)
    sw_rep["offdiag_trigger_pct"] = round(100.0 * float((fire_mat.sum() - np.trace(fire_mat)) / 30.0), 1)
    sw_rep["elapsed_sec"] = round(time.perf_counter() - t0, 1)

    hm_path = OUT_DIR / "moonlight_16b_v3_switchgate_heatmap.png"
    save_3panel_switch_chart(fire_mat, dl_mat, sw_rep, hm_path)

    # Update v3 checkpoint in-place!
    ckpt["switch_head"] = {k: v.detach().cpu().to(torch.float32) for k, v in head.state_dict().items()}
    ckpt["switch_head_type"] = "perlayer_v3"
    ckpt["avg_switch_delta_per_layer"] = avg_deltas["Real Switch (A->B)"]
    torch.save(ckpt, ckpt_path)

    rep_path = OUT_DIR / "moonlight_16b_v3_switchgate_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(sw_rep, f, indent=2)

    print(f"\nUpdated v3 ckpt ({ckpt_path.stat().st_size/1e6:.2f} MB) -> {ckpt_path}")
    print(f"Saved report -> {rep_path}")
    print(f"Saved chart  -> {hm_path}")
    print(f"ALL DONE in {(time.perf_counter()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
