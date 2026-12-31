#!/usr/bin/env python3
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "results_phase1"
ART_DIR = Path("/home/lesh/.gemini/antigravity/brain/ab5d1e8e-8d85-4561-aef0-fcc32378b51a")

with open(OUT_DIR / "cpu_benchmark_270m.json") as f:
    data = json.load(f)

ctxs = data["ctx_lengths"]
models = data["models"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=180, gridspec_kw={"width_ratios": [1.12, 1.0]})
fig.patch.set_facecolor("white")

# ---- Panel 1: CPU Decode tok/s vs Context Length ----
plot_specs = [
    ("DoubleRouter-270M Pruned (Linear GLA)", "#ea580c", "-o", 3.0, "DoubleRouter Pruned (Linear GLA) — 50 MB INT4"),
    ("DoubleRouter-270M Pruned (GQA+SWA)",    "#2563eb", "-s", 2.7, "DoubleRouter Pruned (GQA+SWA) — 47 MB INT4"),
    ("Dense-65M Iso-Active (GQA+SWA)",        "#64748b", "--^", 1.8, "Dense-65M Iso-Active Floor (1/4 capacity)"),
    ("Dense-270M (Linear GLA)",               "#0d9488", "-D", 2.2, "Dense-270M (Linear GLA) — Attn fixed ONLY"),
    ("Dense-270M (GQA+SWA)",                  "#7c3aed", "-v", 2.0, "Dense-270M (GQA+SWA) — Attn fixed ONLY"),
    ("Dense-270M (MHA)",                      "#dc2626", "-x", 2.2, "Dense-270M (Standard MHA) — Baseline"),
]

for key, color, fmt, lw, label in plot_specs:
    ys = [models[key]["per_ctx"][str(c)]["tok_s"] for c in ctxs]
    ax1.plot(ctxs, ys, fmt, color=color, lw=lw, markersize=6.5, label=label)

# Clean end-of-line annotations at ctx=4096
y_dr_gla = models["DoubleRouter-270M Pruned (Linear GLA)"]["per_ctx"]["4096"]["tok_s"]
y_dr_swa = models["DoubleRouter-270M Pruned (GQA+SWA)"]["per_ctx"]["4096"]["tok_s"]
y_d_gla  = models["Dense-270M (Linear GLA)"]["per_ctx"]["4096"]["tok_s"]
y_d_mha  = models["Dense-270M (MHA)"]["per_ctx"]["4096"]["tok_s"]

ax1.annotate(f"{y_dr_gla:.1f} tok/s\n(5.5× vs MHA)", xy=(4096, y_dr_gla), xytext=(3300, y_dr_gla + 3.2),
             fontsize=8.8, fontweight="bold", color="#c2410c",
             arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.2))
ax1.annotate(f"{y_d_gla:.1f} tok/s\n(FFN wall!)", xy=(4096, y_d_gla), xytext=(3220, y_d_gla + 3.5),
             fontsize=8.5, fontweight="bold", color="#0f766e",
             arrowprops=dict(arrowstyle="->", color="#0d9488", lw=1.2))
ax1.annotate(f"{y_d_mha:.1f} tok/s", xy=(4096, y_d_mha), xytext=(3450, y_d_mha - 2.6),
             fontsize=8.5, fontweight="bold", color="#b91c1c")

ax1.set_title("A. Real CPU Decode Speed (batch=1, KV-Cache, FP32 AVX2)\nFixing Attention Alone Hits FFN Wall; Adding DoubleRouter Unlocks 5.5×", fontsize=11, fontweight="bold", pad=10)
ax1.set_xlabel("Context Length N (tokens)", fontsize=10, fontweight="bold")
ax1.set_ylabel("CPU Decode Throughput (tok/s, higher is better)", fontsize=10, fontweight="bold")
ax1.set_xticks(ctxs)
ax1.set_xlim(150, 4350)
ax1.set_ylim(2, 43)
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=8.0, framealpha=0.95)

# ---- Panel 2: On-Device Memory Footprint at 4K Context (INT4 Weights + FP16 KV-Cache) ----
bar_keys = [
    ("Dense-270M (MHA)",                      "Dense-270M\n(MHA)"),
    ("Token-MoE-270M (GQA+SWA)",              "Token-MoE-270M\n(GQA+SWA)"),
    ("Dense-270M (GQA+SWA)",                  "Dense-270M\n(GQA+SWA)"),
    ("Dense-270M (Linear GLA)",               "Dense-270M\n(Linear GLA)"),
    ("DoubleRouter-270M Pruned (GQA+SWA)",    "DoubleRouter\nPruned (GQA+SWA)"),
    ("DoubleRouter-270M Pruned (Linear GLA)", "DoubleRouter\nPruned (Linear GLA)"),
]

y_pos = np.arange(len(bar_keys))
w_mb = [models[k]["ram_int4_mb"] for k, _ in bar_keys]
kv_mb = [models[k]["per_ctx"]["4096"]["kv_mb_fp16"] for k, _ in bar_keys]
tps_4k = [models[k]["per_ctx"]["4096"]["tok_s"] for k, _ in bar_keys]

bars_w = ax2.barh(y_pos, w_mb, color=["#94a3b8", "#f59e0b", "#7c3aed", "#0d9488", "#2563eb", "#ea580c"], height=0.58, label="Model Weights (INT4 MB)")
bars_kv = ax2.barh(y_pos, kv_mb, left=w_mb, color="#cbd5e1", hatch="///", edgecolor="#64748b", height=0.58, label="KV / State @ 4K (FP16 MB)")

ax2.set_yticks(y_pos)
ax2.set_yticklabels([lbl for _, lbl in bar_keys], fontsize=8.8, fontweight="bold")
ax2.invert_yaxis()
ax2.set_xlabel("Total On-Device RAM Footprint @ 4K Context (MB, lower is better)", fontsize=10, fontweight="bold")
ax2.set_title("B. Total On-Device RAM @ 4K Context (INT4 Weights + FP16 KV)\nDoubleRouter Pruned Cuts RAM 2.75× vs Token-MoE & 8.5× vs Dense-MHA", fontsize=11, fontweight="bold", pad=10)
ax2.set_xlim(0, 560)
ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

for i, (w, kv, tps) in enumerate(zip(w_mb, kv_mb, tps_4k)):
    tot = w + kv
    txt = f"{tot:.1f} MB  ({tps:.1f} tok/s)"
    ax2.text(tot + 8, i, txt, va="center", ha="left", fontsize=8.6,
             fontweight=("bold" if i >= 4 else "normal"),
             color=("#c2410c" if i == 5 else ("#1d4ed8" if i == 4 else "#1e293b")))

ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

plt.tight_layout(pad=1.6)
out_png = OUT_DIR / "phase1_cpu_proof.png"
plt.savefig(out_png)
plt.close()

shutil.copy2(out_png, ART_DIR / "phase1_cpu_proof.png")
shutil.copy2(OUT_DIR / "heatmap_gqa_swa.png", ART_DIR / "heatmap_gqa_swa.png")
print(f"Saved chart -> {out_png}")
