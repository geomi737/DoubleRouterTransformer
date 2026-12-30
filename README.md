# DoubleRouterTransformer: Two-Level Vertical-Column MoE for SSD Offloading

An R&D prototype exploring **hierarchical two-level Mixture-of-Experts (MoE) routing** designed specifically for consumer-GPU inference with SSD/RAM offloading (e.g., 8–16 GB VRAM + NVMe SSD) and surgical domain pruning.

---

## Core Architecture (Variant 1: Vertical Expert Columns)

Standard token-level MoE models activate ~90–95% of all experts over a single short response, causing random SSD I/O bottlenecks (~1.9–3.1 tok/s even with an LRU cache).

**DoubleRouter** splits routing into two levels:

```text
Prompt [0..P-1]
  │
  ▼
[Dense Prefix Layers 1..2]  ──► always resident in VRAM; builds semantic prompt state
  │
  ▼
[Single Model-Wide Coarse Router]
  concat(mean, max, last) over prompt ──► Cosine-Normalized Sigmoid Router ──► Top-M columns out of E
  │
  ├──► Load M vertical expert columns (contiguous on disk) into VRAM ONCE per request
  │    (optional 3-tier priority placement: Top-M in VRAM -> warm reserve in RAM -> rest on SSD)
  │
  ▼
[MoE Layers 3..N]  ──► Attention ──► Small Shared Expert + Per-Layer Fine Router (Top-K strictly inside M)
```

### Key Training Recipe (Discovered via v1 → v4 Ablations on RTX 4060)

| Iteration | Coarse Router Design | Failure / Breakthrough |
| :--- | :--- | :--- |
| **v1** | Softmax + bias-only balancing | Collapsed 100% into a single super-expert (`C08`), bias pushed it to `-0.94`, gradients died. |
| **v2** | Cosine Sigmoid + `2.0 * sigmoid` scale + `shared=50%` | Avoided collapse, but model pushed `sigmoid -> 0.14` to silence routed columns (`routed/shared = 0.25`) and hid inside the large `shared` expert. |
| **v3** | Cosine Sigmoid + **locked mean-1.0 `coarse_scale`** + EMA bias | Cured silencing (`routed/shared` jumped 3× to `0.75`); unsupervised domain columns emerged (`C8=0.86` EN, `C7=0.85` CODE), but `shared=50%` still absorbed most capacity. |
| **v4** | Same v3 router + **compact `shared` (25% active FFN)** + **`E=32, M=8, K=3`** | **Breakthrough:** `routed/shared` reached `1.7–2.2`, crisp block-diagonal specialization (`0.95–1.00`) emerged unsupervised on both multi-domain and single-language prose, beating `Dense` on all 8/8 tested domains. |

---

## RTX 4060 Prototype Results (Strictly Held-Out Validation)

All models matched on active compute (**~12.8M active params**, `12.3M` training tokens, causal prefix-masked loss on answer tokens `[64..255]`, `1,600` held-out val sequences per benchmark).

### 1. Held-Out Validation Perplexity (↓ lower is better)

![Held-Out Validation Scores](results/chart_scores.png)

**Benchmark A — Multi-Domain (EN / RU / Python Code / Math):**

| Model | Total / Active | Val Loss (PPL) | EN | RU | CODE | MATH | Unique Experts / Layer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense** | 12.8M / 12.8M | 4.545 (94.2) | 146.4 | 97.9 | 55.8 | 98.4 | — |
| **DoubleRouter v4** (`M=8/32`) | 50.3M / 12.9M | **4.453 (85.9)** | **134.0** | **79.1** | **54.5** | **94.1** | **7.86 / 32 (25%)** |
| **Classic Token-MoE** (`E=32`) | 50.3M / 12.9M | 4.247 (69.9) | 114.3 | 71.3 | 39.0 | 75.1 | 30.2 / 32 (94%+) |

*Closed **31.0%** of the Dense → Token-MoE(`E=32`) gap overall (**67.2%** on Russian).*

**Benchmark B — Single-Language Pure English Prose (`wiki` / `fiction` / `medical` / `legal`):**

| Model | Total / Active | Val Loss (PPL) | WIKI | FICTION | MEDICAL | LEGAL | Unique Experts / Layer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense** | 12.8M / 12.8M | 4.410 (82.3) | 130.3 | 103.5 | 101.0 | 33.6 | — |
| **DoubleRouter v4** (`M=8/32`) | 50.3M / 12.9M | **4.359 (78.2)** | **125.9** | **98.0** | **96.2** | **31.4** | **7.98 / 32 (25%)** |
| **Classic Token-MoE** (`E=32`) | 50.3M / 12.9M | 4.225 (68.4) | 105.9 | 88.8 | 81.4 | 28.5 | **30.24 / 32 (94.5%)** |

*Closed **27.5%** of the Dense → Token-MoE(`E=32`) gap on pure English prose with identical alphabet & syntax.*

### 2. Unsupervised Semantic Clustering & Surgical Pruning (REAP)

![Multi-Domain Coarse Heatmap](results/coarse_heatmap_v4.png)
![Pure English Semantic Heatmap](results_en/coarse_heatmap_en.png)

Keeping only the **top-8 columns per domain (pruning 75% of routed weights)** produces **zero degradation** (even slight PPL improvement), while disabling the **top-4 domain columns** causes severe degradation — proving causal functional specialization:

| Benchmark / Domain | Full (32/32) | Keep BEST-8 (**−75% weights**) | Drop TOP-4 domain cols | Keep WORST-8 (foreign cols) |
| :--- | :---: | :---: | :---: | :---: |
| Multi: **EN** | 134.0 | **133.4 (−0.43%)** | 163.4 (**+21.9%**) | 172.9 (**+29.0%**) |
| Multi: **RU** | 79.1 | **78.6 (−0.59%)** | 180.2 (**+127.8%**) | 198.2 (**+150.5%**) |
| Multi: **CODE** | 54.5 | **54.5 (−0.07%)** | 67.3 (**+23.4%**) | 74.0 (**+35.7%**) |
| Multi: **MATH** | 94.1 | **93.8 (−0.25%)** | 102.4 (**+8.9%**) | 109.1 (**+15.9%**) |
| English: **WIKI** | 125.9 | **126.1 (+0.17%)** | 136.3 (**+8.3%**) | 141.3 (**+12.3%**) |
| English: **FICTION** | 98.0 | **97.6 (−0.47%)** | 110.7 (**+12.9%**) | 117.7 (**+20.0%**) |
| English: **MEDICAL** | 96.3 | **96.1 (−0.18%)** | 111.8 (**+16.1%**) | 124.7 (**+29.6%**) |
| English: **LEGAL** | 31.5 | **31.4 (−0.28%)** | 44.1 (**+40.2%**) | 45.9 (**+45.9%**) |

### 3. Inference Speed (TPS): Pure VRAM vs Real SSD Offload (with Warm LRU Baseline)

![TPS Benchmark](results/chart_tps.png)

Measured on RTX 4060 + real cold-cache local disk (`32L`, `512 MB` working set = `8/32` experts/layer) using **actual routing traces** of trained `Token-MoE E=32` (warm 8-slot LRU cache achieved only **43.3%** hit rate on multi-domain and **41.1%** on pure English):
- **DoubleRouter v4** (`512 MB` loaded once in `1.00s`, 0 SSD reads during decode): **`20.4 tok/s`** (**6.6× faster than Warm LRU**, **11.0× faster than cold stream**).
- **Classic Token-MoE + Warm 8/32 LRU Cache**: **`3.1 tok/s`**.
- **Classic Token-MoE (cold stream)**: **`1.9 tok/s`**.

---

## Repository Layout

- `model.py` — Iso-FLOP `Dense`, `Token-MoE`, and `DoubleRouter` (v4 recipe, BF16 `F.grouped_mm`).
- `prepare_data.py` / `prepare_en_topics.py` — Multi-domain and pure-English dataset builders + 8K BPE tokenizer.
- `train_eval.py` — Training loop, causality & gradient sanity checks, and per-domain evaluation.
- `analyze.py` / `analyze_en_topics.py` — Heatmaps, pruning/anti-pruning ablations, SSD I/O micro-benchmark.
- `make_charts.py` — Real VRAM decode TPS, real LRU cache trace simulation, and summary charts.
- `colab/` — Scale-up training pipeline (`~110M` active / `~460M` total) + ready-to-run Colab notebook with Google Drive checkpointing.
