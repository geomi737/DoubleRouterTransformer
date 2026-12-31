# Assembly of Experts (AoE) — DoubleRouterTransformer

**Two-Level Vertical-Column MoE for Zero-Stall SSD/Flash Offloading, On-Device Inference, and Lossless −75% Domain Pruning.**

![Assembly of Experts (AoE) Architecture](results/aoe_architecture.png)

---

## Motivation: Why Standard Token-MoE Breaks Under Offloading

Standard token-level Mixture-of-Experts (MoE) models route every token independently at every layer. Even on a single-topic paragraph, they touch **90–95% of all experts per layer** (verified below: `30.24 / 32` experts/layer on pure English prose). Under consumer GPU or mobile RAM limits where full expert weights live on NVMe SSD / Flash:
- Cold streaming from disk collapses throughput to **`~1.9 tok/s`**.
- Even an **8-slot warm LRU cache** in VRAM achieves only **41–43% hit rate**, capping throughput at **`~3.1 tok/s`**.
- Pruning a standard Token-MoE down to 25% of experts severely degrades quality because experts specialize by local syntax (punctuation, prepositions, token IDs) rather than coherent domains.

**Assembly of Experts (AoE / DoubleRouter)** decouples **storage loading** from **per-token computation**:
1. **Stage 1 — Level-1 Coarse Router (once per request):** Two resident Dense prefix layers build a strictly causal representation of the prompt `[0..P-1]`. A single model-wide **Cosine-Sigmoid Coarse Router** (`concat(mean, max, last)`) selects **Top-$M$ vertical expert columns** out of $E$ **once for the entire response**. Those $M$ columns are stored contiguously on disk and loaded into VRAM/RAM in a single sequential read — **zero SSD/Flash reads during decode**.
2. **Stage 2 — Level-2 Fine Router (every token, every MoE layer):** Inside the locked $M$-column working set, each MoE layer combines a compact resident **Shared Expert** (25% of active FFN) with a per-layer **Fine Router** choosing **Top-$K$** experts strictly inside the loaded $M$ columns (75% of active FFN).

---

## Training Recipe: v1 → v4 Ablation Study (RTX 4060)

Getting unsupervised vertical columns to specialize cleanly without collapse or silencing required solving two distinct failure modes discovered through systematic ablations:

| Version | Coarse Router & Capacity Design | Outcome / Diagnosis |
| :--- | :--- | :--- |
| **v1** | Softmax + bias-only balancing | **Total collapse:** 100% of traffic collapsed into a single super-expert (`C08`); bias pushed it to `-0.94`, killing coarse gradients. |
| **v2** | Cosine-Sigmoid + `2.0 * sigmoid` scale + `shared=50%` | **Expert silencing:** avoided collapse, but the model drove `sigmoid → 0.14` (`routed/shared = 0.25`) to mute routed columns and hide inside the large `shared` expert. |
| **v3** | Cosine-Sigmoid + **mean-1.0 locked `coarse_scale`** + EMA bias + gentle batch diversity loss (`0.02`) | **Silencing cured:** `coarse_w / coarse_w.mean(-1)` forced `routed/shared` up 3× to `0.75`; first unsupervised domain columns emerged (`C8=0.86` EN, `C7=0.85` CODE), though `shared=50%` still capped capacity. |
| **v4 (Final)** | v3 router + **compact `shared` (25% active FFN)** + **`E=32, M=8, K=3`** + early `M: 16→8` annealing | **Breakthrough:** `routed/shared` reached `1.7–2.2`, crisp block-diagonal specialization (`0.95–1.00`) emerged with **zero domain labels**, beating `Dense` on **8/8 tested domains** across both multi-domain and single-language prose. |

---

## Completed Research Results (RTX 4060, Strictly Held-Out Validation)

All models are strictly **iso-FLOP matched on active compute** (`~12.8M` active params, `12.3M` training tokens, strictly causal prefix-masked loss on continuation tokens `[64..255]`, evaluated on `1,600` held-out validation sequences per benchmark).

### 1. Held-Out Validation Perplexity (↓ lower is better)

![Held-Out Validation Scores](results/chart_scores.png)

**Benchmark A — Multi-Domain (`EN` / `RU` / `Python Code` / `Math`):**

| Model | Total / Active | Val Loss (PPL) | EN | RU | CODE | MATH | Unique Experts / Layer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense** | 12.8M / 12.8M | 4.545 (94.2) | 146.4 | 97.9 | 55.8 | 98.4 | — |
| **AoE / DoubleRouter v4** (`M=8/32`) | 50.3M / 12.9M | **4.453 (85.9)** | **134.0** | **79.1** | **54.5** | **94.1** | **7.86 / 32 (25%)** |
| **Classic Token-MoE** (`E=32`) | 50.3M / 12.9M | 4.247 (69.9) | 114.3 | 71.3 | 39.0 | 75.1 | 30.2 / 32 (94%+) |

*Closes **31.0%** of the `Dense → Token-MoE(E=32)` gap overall (**67.2%** on Russian) while bounding loaded experts to strictly **25%** per request.*

**Benchmark B — Pure Single-Language English Prose (`wiki` / `fiction` / `medical` / `legal`):**

To verify that Coarse Router specialization is genuinely **semantic** (and not just trivial alphabet/token-ID detection across Russian vs Python), we ran an identical benchmark on 100% English prose:

| Model | Total / Active | Val Loss (PPL) | WIKI | FICTION | MEDICAL | LEGAL | Unique Experts / Layer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense** | 12.8M / 12.8M | 4.410 (82.3) | 130.3 | 103.5 | 101.0 | 33.6 | — |
| **AoE / DoubleRouter v4** (`M=8/32`) | 50.3M / 12.9M | **4.359 (78.2)** | **125.9** | **98.0** | **96.2** | **31.4** | **7.98 / 32 (25%)** |
| **Classic Token-MoE** (`E=32`) | 50.3M / 12.9M | 4.225 (68.4) | 105.9 | 88.8 | 81.4 | 28.5 | **30.24 / 32 (94.5%)** |

*Closes **27.5%** of the gap and beats `Dense` on **4/4** pure-English topics (`purity = 0.556`), while Classic Token-MoE touches **94.5%** of all experts per layer.*

---

### 2. Unsupervised Semantic Clustering & Lossless −75% Pruning (REAP Ablation)

![Multi-Domain Coarse Heatmap](results/coarse_heatmap_v4.png)
![Pure English Semantic Heatmap](results_en/coarse_heatmap_en.png)

Because knowledge self-organizes into vertical columns without supervision, we tested **causal functional specialization** via two ablations:
- **Surgical Pruning (`BEST-8`, −75% routed weights):** physically delete 24 of 32 columns, keeping only the domain's top 8 columns → **~0% degradation** (often slightly improving PPL!).
- **Anti-Pruning (`Drop TOP-4` / `WORST-8`):** disable the domain's top 4 columns (leaving 28/32 available!) → **severe degradation (+8.3% to +127.8% PPL)**, proving domain knowledge truly lives inside those vertical columns rather than in the `shared` expert.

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

---

### 3. Inference Throughput (TPS): Real Disk Offload & Warm-LRU Trace Benchmark

![TPS Benchmark](results/chart_tps.png)

Measured on **RTX 4060 + real cold-cache local disk** (`32L`, `512 MB` working set = `8/32` experts/layer) driven by **real routing traces** recorded from the trained `Token-MoE (E=32)` model:
- **Real Warm 8-slot LRU hit rate** of Classic Token-MoE: **`43.3%`** (multi-domain) / **`41.1%`** (pure English).
- **AoE / DoubleRouter v4** (`512 MB` loaded contiguously once in `1.00 s` @ `511 MB/s`, **0 SSD reads during decode**): **`20.38 tok/s`**.
- **Classic Token-MoE + Warm 8/32 LRU Cache**: **`3.07 tok/s`** (**AoE is 6.6× faster**).
- **Classic Token-MoE (cold stream)**: **`1.85 tok/s`** (**AoE is 11.0× faster**).

---

## Memory & Parameter Anatomy (Scale-Up `economy_s` Spec)

Exact footprint of the 14-layer (`2 Dense + 12 MoE`, `d_model=512`, `vocab=32768`, `E=32, M=8, K=3`) architecture:

| Tier | Components | Params | BF16 | INT4 |
| :--- | :--- | :---: | :---: | :---: |
| **Always-Resident Core** | Embeddings (16.8M) + 14× Attn (14.7M) + 2× Dense FFN (4.7M) + 12× Shared (7.1M) + Routers (0.3M) | **43.52M** | 87 MB | **22 MB** |
| **Single Vertical Column** | 12 MoE layers × `0.59M` (`d_ff_expert=384`) | **7.08M** | 14 MB | **3.5 MB** |
| **Working Set (1 Request / −75% Pruned)** | Core + `M=8` loaded vertical columns (`56.62M`) | **100.14M** | 200 MB | **50 MB** |
| **Active Compute / Token** | Core + `K=3` active experts (`21.23M`) | **64.75M** | — | — |
| **Full Model on Disk** | Core + all `32` vertical columns (`226.49M`) | **270.01M** | 540 MB | **135 MB** |

> **Deployment Flexibility:** Because each vertical column is self-contained (`3.5 MB` in INT4) and prunes cleanly with ~0% degradation, AoE works naturally across both consumer GPUs (8–16 GB VRAM + NVMe SSD) and RAM-constrained edge devices — allowing domain- or language-specific column bundles to be loaded on demand or shipped as standalone compact models.

---

## Repository Layout & Quick Start

- `model.py` — Iso-FLOP `Dense`, `Token-MoE`, and `DoubleRouter` (AoE v4 recipe, BF16 `F.grouped_mm`).
- `prepare_data.py` / `prepare_en_topics.py` — Multi-domain (`EN/RU/Code/Math`) and pure-English (`wiki/fiction/medical/legal`) dataset builders + 8K BPE tokenizer.
- `train_eval.py` — Local RTX 4060 trainer, causality & gradient checks, and held-out validation.
- `analyze.py` / `analyze_en_topics.py` — Coarse routing heatmaps, REAP pruning/anti-pruning ablations, and real disk I/O micro-benchmarks.
- `make_charts.py` — Real VRAM decode TPS, Warm-LRU trace simulator, and summary charts.
- `colab/` — Scale-up pretraining suite (`economy_s`: `64.75M` active / `270.01M` total, `2.5B` unique tokens across 6 ungated Parquet HF streams, `[1, 512)` prefix coverage, EOS-delimited cross-domain stitching, `torch.compile`, and Google Drive `--resume` checkpointing):
  - `colab/train_colab.py` — Standalone trainer & automatic post-training evaluator.
  - `colab/DoubleRouter_Colab_2.5B.ipynb` — Ready-to-run Colab L4/A100 notebook.
  - `colab/run_colab_24x7.sh` — Detached CLI runner with auto-resume and automatic VM stop on completion.

```bash
# Reproduce RTX 4060 prototype (multi-domain)
python3 prepare_data.py
python3 train_eval.py --model all
python3 analyze.py
python3 make_charts.py
```

---

## License

MIT License — see [LICENSE](LICENSE).
