# DoubleRouterTransformer

**Two-Level Vertical-Column MoE for Zero-Stall SSD/Flash Offloading, Lossless −75% Domain Pruning, and Pretrained Token-MoE Retrofitting.**

![DoubleRouterTransformer Architecture](results/architecture.png)

### Key Highlights
- **270M / 2.50B-Token Scale-Up (6 domains):** Reached **Val PPL `15.41`** (`32/32` alive, `purity = 0.679`) with **lossless −75% domain pruning (`−0.09%` avg PPL Δ)** vs **`+33.8%` to `+155.9%`** anti-pruning degradation (`results_2.5b/`).
- **Token-MoE → DoubleRouter Retrofit & Real Open-Weights MoE Stress-Tests (`1.3B` & `16B`):** Unsupervised **Hungarian Vertical Alignment** (`0` steps, `ΔPPL = 0.000`) + **Self-Distillation** converts our 50M `Token-MoE` into a `DoubleRouter (M=8/32)` with only **`+4.5%` PPL gap under strict `PURE-KL (0% CE)`** (`retrofit_moe.py`). On **`ibm-granite/granite-3.1-1b-a400m-base`** (10T tokens, no shared expert), **v3 Pure Router-Only (`100%` frozen experts, `6.02 MB` delta)** reaches **`M=24: 4.23 (+20.0%)`**, **`M=16: 5.87 (+66.7%)`**, and **`M=32: 3.52 (0.0% forgetting)`** (`retrofit_granite_v3.py`, `results_real_moe_v3/`). Scaling to **`Moonlight-16B-A3B-Instruct` Q4** (`16B` total / `3B` active, **2 native shared experts**, MLA) via fused `F.grouped_mm` Pure Router-Only retrofit (**`15.8 MB` delta, `2.72 GB` training VRAM, `19.1 min`** on RTX 4060!) slashes the gap to **`M=48/64: 3.911 (+2.4%)`**, **`M=32/64: 4.640 (+21.5%)`**, and **`M=64/64: 3.818 (+0.0%)`**, nails **5/5 live factual prompts**, closes **84% of the gap to Oracle** via `SwitchGateHead`, and runs **live in `infer.py` at `25.8 tok/s` pure decode (`8.83×` Triton W4A16 speedup over `2.92 tok/s` eager Q4) inside `5.27–5.30 GB` VRAM** on an 8 GB RTX 4060 with real `RAM → VRAM` swapping and **`8.29×` faster pure decode over real cold physical SSD**. Removing the single-column lock via **`v2` Per-Layer Hybrid Coarse Routing (`[24 × 64]`)** cuts the `50%` (`M=32/64`) PPL gap to **`4.381 (+14.7%)`**, and adding **`v3` Budget-Scaled Shared-Expert LoRA (`r=16, 39.85 MB` delta, `100%` frozen routed experts, `17 min` on RTX 4060)** slashes it into single digits: **`M=32/64: 4.171 (+9.2%)`**, **`M=48/64: 3.811 (−0.2%, beats full 16B Teacher `3.818`!)`**, **`M=24/64: 4.868 (beats `Indep-FULL Oracle` `4.945`!)`**, and **`M=64/64: 3.819 (+0.0%)`** (`retrofit_moonlight_audit.py`, `retrofit_moonlight_router.py`, `retrofit_moonlight_perlayer.py`, `retrofit_moonlight_v3_shared_lora.py`, `benchmark_moonlight_speed.py`, `results_moonlight/`).
- **6-Domain Chat SFT + One-File `infer.py`:** SFT drops assistant PPL from **`11.17 → 6.44`** in 41 min on a single 8 GB RTX 4060 while preserving vertical specialization (**`+213.4%` RU anti-pruning**), exhibiting emergent **compositional routing** (`CODE:5 + RU:3`, `RU:6 + MATH:2`), and running at **`50–66 tok/s`** with a live Terminal Expert HUD (`infer.py`).
- **Orthogonal Attention Compatibility (`GQA + SWA`):** Verified with Grouped-Query + Sliding-Window Attention (`fast_double_router.py`) without breaking vertical domain specialization.
- **Multilingual On-Device Translation Pilot (`DoubleRouter-MT`, 4 langs / 6 directions):** Distilled `facebook/nllb-200-3.3B` (via 1-time offline Top-16 Logit-KL + SeqKD, pruned 32K vocab) into a `100.9M` Encoder-Decoder (`6 Enc + 3 Dec` GQA+RoPE) that spontaneously partitions all `16/16` columns by **target language** (`purity = 0.667`), physically prunes **−75% routed weights (`100.9M → 51.3M`, `49 MB` INT8)** with only **`−0.11 BLEU`** on full `FLORES-200 devtest` (`18.76 → 18.65`, while `WORST-4` collapses to `2.71`), and runs at **`97.1 tok/s` FP32 / `267.1 tok/s` INT8** on 4 CPU threads. Against iso-active `Dense-Small (41.8M)` at `47.5M` tokens, `DoubleRouter-MT` wins **3/3 multi-target `EN→X` directions (`+0.53 BLEU` avg)** while trailing on shared-target `X→EN` (`−0.80 BLEU`), yielding an honest overall tie (`18.76` vs `18.90`) that pinpoints the data/language-count threshold needed for MoE capacity to dominate (`mt/`, `results_mt/`).
- **Reproducible Jupyter/Colab Suite:** 5 end-to-end `.ipynb` notebooks in [`notebooks/`](notebooks/) for pretraining, SFT, Token-MoE retrofitting, live pruning demos, and multilingual MT distillation.

---

## Motivation: Why Standard Token-MoE Breaks Under Offloading

Standard token-level Mixture-of-Experts (MoE) models route every token independently at every layer. Even on a single-topic paragraph, they touch **90–95% of all experts per layer** (verified below: `30.24 / 32` experts/layer on pure English prose). Under consumer GPU or mobile RAM limits where full expert weights live on NVMe SSD / Flash:
- Cold streaming from disk collapses throughput to **`~1.9 tok/s`**.
- Even an **8-slot warm LRU cache** in VRAM achieves only **41–43% hit rate**, capping throughput at **`~3.1 tok/s`**.
- Pruning a standard Token-MoE down to 25% of experts severely degrades quality because experts specialize by local syntax (punctuation, prepositions, token IDs) rather than coherent domains.

**DoubleRouter** decouples **storage loading** from **per-token computation**:
1. **Stage 1 — Level-1 Coarse Router (once per request):** Two resident Dense prefix layers build a strictly causal representation of the prompt `[0..P-1]`. A single model-wide **Cosine-Sigmoid Coarse Router** (`concat(mean, max, last)`) selects **Top-$M$ vertical expert columns** out of $E$ **once for the entire response**. Those $M$ columns are stored contiguously on disk and loaded into VRAM/RAM in a single sequential read — **zero SSD/Flash reads during decode**.
2. **Stage 2 — Level-2 Fine Router (every token, every MoE layer):** Inside the locked $M$-column working set, each MoE layer combines a compact resident **Shared Expert** (25% of active FFN) with a per-layer **Fine Router** choosing **Top-$K$** experts strictly inside the loaded $M$ columns (75% of active FFN).

---

## Training Recipe: v1 → v4 Ablation Study

Getting unsupervised vertical columns to specialize cleanly without collapse or silencing required solving two distinct failure modes discovered through systematic ablations on RTX 4060:

| Version | Coarse Router & Capacity Design | Outcome / Diagnosis |
| :--- | :--- | :--- |
| **v1** | Softmax + bias-only balancing | **Total collapse:** 100% of traffic collapsed into a single super-expert (`C08`); bias pushed it to `-0.94`, killing coarse gradients. |
| **v2** | Cosine-Sigmoid + `2.0 * sigmoid` scale + `shared=50%` | **Expert silencing:** avoided collapse, but the model drove `sigmoid → 0.14` (`routed/shared = 0.25`) to mute routed columns and hide inside the large `shared` expert. |
| **v3** | Cosine-Sigmoid + **mean-1.0 locked `coarse_scale`** + EMA bias + gentle batch diversity loss (`0.02`) | **Silencing cured:** `coarse_w / coarse_w.mean(-1)` forced `routed/shared` up 3× to `0.75`; first unsupervised domain columns emerged (`C8=0.86` EN, `C7=0.85` CODE), though `shared=50%` still capped capacity. |
| **v4 (Final)** | v3 router + **compact `shared` (25% active FFN)** + **`E=32, M=8, K=3`** + early `M: 16→8` annealing | **Breakthrough:** `routed/shared` reached `1.7–2.2`, crisp block-diagonal specialization (`0.95–1.00`) emerged with **zero domain labels**, beating `Dense` on **8/8 tested domains** across both multi-domain and single-language prose. |

---

## 1. Scale-Up: 270M Parameters / 2.50B Tokens (6 Domains)

We scaled the v4 recipe to **`economy_s`** (`14` layers = `2 Dense + 12 MoE`, `d_model=512`, `vocab=32768`, `max_seq_len=1024`, `E=32`, `M=8`, `K=3`, `d_ff_shared=d_ff_expert=384`) and trained for **`19,074` steps (`2.500B` unique tokens, ~1 epoch)** across 6 ungated Parquet HF streams (`FineWeb-Edu`, `Ru-Wikipedia`, `CodeParrot Python`, `FineMath-4plus`, `PubMed`, `US Caselaw`) with `[1, 512)` random prefix coverage and 10% EOS-delimited cross-domain stitching.

![2.5B Training Loss Curve](results_2.5b/loss_economy_s_double_router.png)
![2.5B 6-Domain Vertical Column Heatmap](results_2.5b/heatmap_economy_s_double_router.png)

**Final Held-Out Validation (`step 19,074`):** `val_ce = 2.7347` (**PPL `15.41`**), **`purity = 0.679`**, **`32/32` alive columns**, **`7.97 / 8.00`** average unique experts per layer.

| Domain | Full (32/32 cols) | Keep **BEST-8 (−75% routed weights)** | Δ BEST-8 | Drop TOP-4 cols | Keep **WORST-8** (Anti-Prune) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`en_edu`** | 27.05 | **27.08** | `+0.11%` | 34.92 (`+29.1%`) | 37.34 (**`+38.05%`**) |
| **`ru`** | 19.84 | **19.85** | `+0.04%` | 34.20 (`+72.4%`) | 50.78 (**`+155.94%`**) |
| **`code`** | 4.42 | **4.43** | `+0.06%` | 6.23 (`+40.8%`) | 7.29 (**`+64.91%`**) |
| **`math`** | 9.20 | **9.18** | **`−0.18%`** | 13.57 (`+47.6%`) | 13.82 (**`+50.27%`**) |
| **`medical`** | 14.52 | **14.53** | `+0.10%` | 21.07 (`+45.1%`) | 23.43 (**`+61.42%`**) |
| **`legal`** | 42.20 | **41.92** | **`−0.66%`** | 50.56 (`+19.8%`) | 56.45 (**`+33.78%`**) |
| **Average Δ** | — | — | **`−0.09%`** | `+42.5%` | **`+67.4%`** |

### Memory & Parameter Anatomy (`economy_s`)

| Tier | Components | Params | BF16 | INT4 |
| :--- | :--- | :---: | :---: | :---: |
| **Always-Resident Core** | Embeddings (16.8M) + 14× Attn (14.7M) + 2× Dense FFN (4.7M) + 12× Shared (7.1M) + Routers (0.3M) | **43.52M** | 87 MB | **22 MB** |
| **Single Vertical Column** | 12 MoE layers × `0.59M` (`d_ff_expert=384`) | **7.08M** | 14 MB | **3.5 MB** |
| **Working Set (1 Request / −75% Pruned)** | Core + `M=8` loaded vertical columns (`56.62M`) | **100.14M** | 200 MB | **50 MB** |
| **Active Compute / Token** | Core + `K=3` active experts (`21.23M`) | **64.75M** | — | — |
| **Full Model on Disk** | Core + all `32` vertical columns (`226.49M`) | **270.01M** | 540 MB | **135 MB** |

---

## 2. Breakthrough: Retrofitting Pretrained Classic `Token-MoE` → `DoubleRouter`

Can an **existing pretrained `Token-MoE`** (where every layer's expert indices are arbitrarily permuted) be converted into a `DoubleRouter` (`M=8/32`, −75% working set) *without pretraining from scratch*?

In [`retrofit_moe.py`](retrofit_moe.py), we tested a two-step **zero-label conversion pipeline** on our 50M `E=32, K=3` twins (`results/token_moe_e32.pt` vs native from-scratch `results/double_router_v4.pt`):

1. **Step 1 — Unsupervised Hungarian Vertical Alignment (0 training steps, `Δval_ce = 0.000001`):** Record each expert's prompt-activation profile `[L_moe, E, N]` on 512 unlabeled prompts and run iterative Linear Sum Assignment (`scipy.optimize.linear_sum_assignment`) to permute expert IDs per layer so column `c` fires coherently across all MoE layers.
   - Cross-layer column cosine similarity jumped from **`−0.0141` → `+0.6606`** with exact mathematical equivalence (`PPL 69.90 → 69.90`).
   - Zero-shot oracle `M=8` truncation (0 steps!) improved from **`102.48` → `87.34` PPL**.
2. **Step 2 — Self-Distillation (Teacher = Original `Token-MoE`, `M=32/32`):** Attach a `CoarseRouter` and distill into `M=8/32`, verified against both a **strict `PURE-KL (0% CE)` control** (no ground-truth labels!) and an **iso-step continued `Token-MoE` control** (`+400 steps`).

| Configuration | Loaded Cols | Val PPL | Δ vs Baseline | Purity | Alive |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Original `Token-MoE`** (1,500 steps) | 32 / 32 | **69.90** | baseline | — | 32/32 |
| **Native `DoubleRouter` from scratch** (1,500 steps) | 8 / 32 | 85.87 | `+22.8%` vs TokMoE | 0.585 | 32/32 |
| Zero-Shot `M=8` unaligned (0 steps) | 8 / 32 | 102.48 | `+46.6%` vs TokMoE | — | — |
| Zero-Shot `M=8` **Hungarian-Aligned** (0 steps) | 8 / 32 | **87.34** | `+25.0%` vs TokMoE | — | — |
| `B`: Aligned Router-Only (frozen experts, +400 steps) | 8 / 32 | 81.79 | `+17.0%` vs TokMoE | 0.849 | 32/32 |
| **`C1`: Aligned `PURE-KL` (`0% CE`, teacher logits only)** | **8 / 32** | **73.03** | **`+4.5%` vs TokMoE** | **0.855** | **32/32** |
| **`CTRL`: `Token-MoE` +400 steps** *(fair iso-step control)* | 32 / 32 | **57.08** | iso-step baseline | — | 32/32 |
| `A`: Naive Unaligned (`KL+CE`, +400 steps) | 8 / 32 | 63.68 | `+11.6%` vs CTRL | 0.821 | 32/32 |
| `C2`: Aligned Full (`KL+CE`, +400 steps) | 8 / 32 | 62.15 | `+8.9%` vs CTRL | 0.852 | 32/32 |
| **`D`: Aligned Anneal `16→12→8`** (`KL+CE`, +450 steps) | **8 / 32** | **60.94** | **`+6.8%` vs CTRL** | **0.874** | **32/32** |

![Retrofitted Token-MoE Heatmap](results_retrofit/heatmap_retrofitted_moe.png)

**Why retrofitting beats from-scratch training:** Starting from already-specialized Token-MoE experts eliminates the chicken-and-egg routing warmup. Under strict `PURE-KL (0% CE)`, the gap vs classic Token-MoE drops **5×** (`+22.8%` → **`+4.5%`**), and the resulting vertical columns are **2× sharper** under anti-pruning:

| Domain | Retrofit `D` Full | Retrofit `BEST-8` (−75%) | Retrofit `WORST-8` | Native `WORST-8` |
| :--- | :---: | :---: | :---: | :---: |
| **EN** | 101.2 | **100.7 (`−0.54%`)** | **`+56.25%`** | `+29.01%` |
| **RU** | 59.5 | **59.2 (`−0.50%`)** | **`+310.24%`** | `+150.48%` |
| **CODE** | 32.9 | **32.5 (`−1.05%`)** | **`+53.07%`** | `+35.73%` |
| **MATH** | 69.6 | **69.4 (`−0.30%`)** | **`+32.06%`** | `+15.93%` |

### Real 10T-Token Open-Weights MoE Stress-Test (`ibm-granite/granite-3.1-1b-a400m-base`) & Honest Limits

To test whether Hungarian Vertical Alignment generalizes beyond 50M models, we evaluated [`ibm-granite/granite-3.1-1b-a400m-base`](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) (`1.33B` total / `400M` active, `24` MoE layers, `E=32, K=8`, **no dedicated shared expert**, pretrained on ~10T tokens) in [`retrofit_real_moe.py`](retrofit_real_moe.py) and [`retrofit_granite_distill.py`](retrofit_granite_distill.py):

1. **Offloading Bottleneck Confirmed at 10T Scale:** Granite-3.1 touches **`31.78 / 32` (99.3%)** experts/layer per 256-token prompt, with a warm 8-slot LRU hit rate of only **`36.4%`**.
2. **Uncentered vs Centered Hungarian Alignment (0 steps, `Δval_ce = 0.000116`):** Because Granite has no shared expert, high-load implicit "super-experts" carry core syntax/facts. **Uncentered cosine Hungarian alignment** preserves those super-experts vertically across layers (`cross-layer cosine: 0.0055 → 0.5951` centered; `0.7632 → 0.8998` uncentered) and cuts zero-shot `M=16/32` (−50%) prefix truncation PPL by **62.4×** (`1,130.61 → 18.13`, `code=6.17`, `math=7.07`, `ru=19.82`):

| Zero-Shot Causal Prefix Truncation (`0` steps) | Unaligned Granite-3.1 | Centered Hungarian | **Uncentered Hungarian** | Gain vs Unaligned |
| :--- | :---: | :---: | :---: | :---: |
| Full (`M=32/32`) | 3.77 | 3.77 | **3.77** | `1.0×` |
| **`M=24/32`** (−25% experts) | 74.02 | 20.67 | **5.35** | **13.8×** |
| **`M=16/32`** (−50% experts) | 1,130.61 | 175.21 | **18.13** | **62.4×** |

![Granite-3.1 Unsupervised Hungarian Alignment](results_real_moe/granite_3.1_hungarian_alignment.png)

3. **200-Step Local RTX 4060 `PURE-KL` LoRA Retrofit (`M=16/32`, 14.4 min, `4.76 GB` VRAM, `0.61M` tok):**
   - Attaching a `CoarseRouter` (Layers 0..1 resident prefix, Layers 2..23 locked to `M=16/32`) + `LoRA r=8` (`20.2M` adapter params) and distilling via cached Top-32 Teacher logits dropped Val PPL **9×** (`93.13 → 10.44`) with sharp domain routing (`ru_chat` `BEST-16 = 17.30 (−4.47%)` vs `WORST-16 = 3,093.6 (+16,982%)`; `code` `BEST-16 = 3.95` vs `WORST-16 = 31.54`).
   - **Brutally Honest Verdict:** Despite the 9× drop, **`PPL 10.44` vs Teacher `3.52` (`+196%` gap)** causes **visible factual degradation** in live `infer.py` testing (`granite_3.1_double_router_m16.pt` runs at `28 tok/s` with `783M/1337M` working set and selects `CODE:10` / `RU:8` cleanly, but hallucinates basic world facts). **Takeaway:** 10T-token MoEs *do* possess alignable vertical structure, but retrofitting them without forgetting facts requires **cluster-scale full-weight continual distillation** (`100M–1B+` tokens), not a 15-min `LoRA r=8` patch on a single GPU. Conversely, **distilling a large teacher from scratch into a clean DoubleRouter student** avoids tearing facts out of preexisting experts entirely.

![Granite-3.1 Retrofitted Column Heatmap](results_real_moe/granite_3.1_retrofitted_heatmap.png)

4. **Granite-3.1 Retrofit v2 — Pinned Super-Columns + Hybrid `KL+CE` + Adaptive $M$ + Loss-Aware `SwitchGateHead` ([`retrofit_granite_v2.py`](retrofit_granite_v2.py), 30 min on RTX 4060, `5.07 GB` VRAM):**
   - **Root-Cause Fix for No-Shared-Expert MoEs:** Automatically pinning the top `S=6` highest-load/consistent aligned vertical columns (`mean + p25` load, zero labels) as a **Virtual Shared Expert** (excluded from load-balancing `aux_loss`) slashed **Zero-Shot Step-0 `M=16/32` PPL by 10.8×** (`93.13 → 8.61`) — already beating finished v1 (`10.44`) before a single gradient step.
   - **360-Step Hybrid `0.8*KL(T=1.0) + 0.2*CE` (`LoRA r=12` experts + `r=8` attn `o_proj`, `1.23M` tok):** Slashed the `M=16/32` (−50%) gap vs Teacher `3.52` by **>2.3×** (`+196.2%` → **`+84.8%`**, **`PPL 6.51`**, `code=2.88`, `math=3.56`, `ru=9.78`, `32/32` alive) with lossless domain pruning (`ru: −2.36%` vs `WORST-16: +415,051%`; `code: +0.51%` vs `+117,821%`; `math: −4.63%`; `legal: −0.04%`).
   - **Zero-Shot Adaptive $M$ Sweep (at inference, no retraining):** `M=16: 6.51` (`+84.8%`) → **`M=20: 5.64`** (`+60.0%`, recovers dropped facts like `"chemical symbol for gold -> Au"`) → **`M=24: 4.97`** (`+41.1%`) → `M=32: 4.17` (`+18.4%`).
   - **Loss-Aware `SwitchGateHead` (`λ_io = 0.15`, 28 s counterfactual training on Granite's `CoarseRouter`):** On held-out 6-domain switches (`A → B`), cuts `M=16` switch PPL by **−38%** (`16.92 → 10.47`), beats static, always-switch, and heuristic `CoarseOOP` baselines on total cost (`2.1824` vs `2.3207 / 2.2696 / 2.1887`), and spontaneously discovers Granite's cluster geometry (`0%` swaps on close pairs `CODE→MATH` / `MED→LEG`, `100%` on every `→RU` transition).

![Granite-3.1 v2 3-Panel Column & SwitchGate Heatmap](results_real_moe_v2/granite_3.1_v2_3panel_heatmap.png)

5. **Granite-3.1 Retrofit v3 — Per-Layer Energy Pinning + Pure Router-Only (100% Frozen Experts) ([`retrofit_granite_v3.py`](retrofit_granite_v3.py), 30.5 min on RTX 4060, `4.19 GB` VRAM, `6.02 MB` delta):**
   - **Root-Cause Autopsy of v1/v2 Gap:** Because Granite has no dedicated shared expert, it hides massive-activation *super-experts* inside ordinary routed slots — most dramatically **`L05 E04`** (`64.8×` median output norm, ranked only #13 by router weight; dropping that **single expert out of 768** explodes PPL **`52.4×`: `3.46 → 181.05`**). Additionally, Granite ships with `attention_dropout = 0.1` (requiring `model.eval()` during online distillation to avoid dual-mask KL noise) and tiny `router.weight` scale (`std = 0.0023..0.0058`).
   - **Zero-Forgetting Pure Router-Only Recipe:** Keeping **all 768 experts, Attention, Embeddings, and LM Head 100% frozen**, v3 applies: (a) **Per-Layer Energy Pinning** (`w · ||out||₂`, `S=6` per layer independently, guaranteed to pin `L05 E04`), (b) **Centered Weighted Hungarian Alignment** on the remaining `26` routable columns across `L3..L22` (`L0..L2` + `L23` resident; cross-layer cosine `+0.053 → +0.538`, `Δval_ce = 0.000251`), (c) **Zero-Distortion STE Identity Gate**, and (d) 300 steps of `0% CE` online **Full-Vocab KL + Directional Layer-Cosine + Predictive Coarse KL** training only `CoarseRouter` (`lr=1e-4`), `router_delta` (`lr=3e-5`), and per-layer `τ_l / γ_l` (`wd=0`).
   - **All Versions Side-by-Side (held-out `360` seqs, `Teacher M=32/32 = 3.524`):**

| Configuration | Delta Size | `M=16/32` (−50%) | `M=20/32` (−37.5%) | `M=24/32` (−25%) | `M=32/32` (Forgetting Check) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Teacher (`Granite-3.1` untouched)** | — | — | — | — | **`3.524`** |
| v1 `PURE-KL` (`LoRA r=8`, 200 st) | ~55 MB | `10.439` (`+196.2%`) | — | — | — |
| v2 `KL+CE` (`LoRA r=12` + Attn, 360 st) | ~80 MB | `6.512` (`+84.8%`) | `5.637` (`+60.0%`) | `4.973` (`+41.1%`) | `4.172` (`+18.4%`) |
| **v3 Step-0** *(Energy Pin + `L0..2, L23`, 0 st)* | — | **`6.541`** (`+85.6%`) | **`5.101`** (`+44.8%`) | **`4.363`** (`+23.8%`) | **`3.523` (`−0.02%`)** |
| **v3 Pure Router-Only** *(300 st, 0% CE)* | **`6.02 MB`** | **`5.874` (`+66.7%`)** | **`4.805` (`+36.4%`)** | **`4.229` (`+20.0%`)** | **`3.523` (`−0.02%`)** |

   - **Why `M=24/32` (`+20.0%` PPL) Still Gives a Major Offloading Speedup:** On real Granite-3.1 routing traces (`L3..L22`, `160` expert calls/token), even a `24/32` (75% VRAM) **Warm-LRU cache** achieves `90.78%` hit rate — which still leaves **`14.75` cache misses per token** (`46.4 MB/tok` random SSD reads → **`~6.4 tok/s`**), whereas `DoubleRouter` `M=24/32` incurs **`0.00` misses/token** (**`28.3 tok/s`, ~4.4× decode speedup** on SSD at Granite scale, **`5–10×+`** at 30B INT4) while retaining clean factual recall (`Paris`, `Au`, `42`, binary search).
   - **Pruning & `SwitchGateHead`:** Lossless domain pruning (`ru_chat: BEST-16 = 8.39 (+0.04%)` vs `WORST-16 = 152,102.8 (+1,812,806%)`; `code: +0.30%` vs `+171,186%`; `legal: −0.64%`), `purity_r = 0.511` (`32/32` alive), and Layer-2 `SwitchGateHead` cuts real-switch (`A→B`) PPL by **−32%** (`13.66 → 9.30`, `mix_cost 2.0783` vs `2.1673` static / `2.1496` always-switch).

![Granite-3.1 v3 3-Panel Column & SwitchGate Heatmap](results_real_moe_v3/granite_3.1_v3_3panel_heatmap.png)

6. **Scaling to a 16B Native Shared-Expert MoE: `Moonlight-16B-A3B-Instruct` (Q4 on 8 GB RTX 4060) ([`retrofit_moonlight_audit.py`](retrofit_moonlight_audit.py), [`retrofit_moonlight_router.py`](retrofit_moonlight_router.py), `19.1 min`, `2.72 GB` training VRAM, `15.8 MB` delta):**
   - **Why Native Shared Experts + `F.grouped_mm` Change Everything:** Unlike Granite-3.1 (no shared expert, `64.8×` super-expert outlier), `Moonlight-16B-A3B-Instruct` (`27` layers: `L0` Dense + `26` MoE, `E=64, K=6`, MLA attention, **`2` native shared experts**) shows a much gentler max norm ratio (`12.0×` at `L3`). Loading `L0, L1, L26` resident and vertically routing `L2..L25` (`24` layers, `S=4` Energy-Pinned + `60` Centered-Hungarian columns; cross-layer cosine **`0.0200 → 0.5751`** raw centered / `0.5186` `Pin4+CentH`) keeps **100% of 16B weights frozen**. Using a single MLX-Q4 → BF16 dequant per layer + fused **`F.grouped_mm`** on Tensor Cores, sequential layer-by-layer FineRouter distillation across all `24` routed layers (`220` steps/layer, `24/24` monotonic `KEEP`) finishes in **6.37 min** (`19.1 min` end-to-end including audit, pruning, `SwitchGate`, and fact-check).
   - **Warm-LRU Offloading Bottleneck at 16B Scale (`L1..L26`, `156` expert calls/tok, `55.42/64` avg unique experts):** `Cap=16` (`68.69%` hit, `48.84 misses/tok`), `Cap=24` (`81.18%`, `29.37 misses/tok`), `Cap=32` (`89.96%`, **`15.66 misses/tok`**), `Cap=48` (`98.21%`, **`2.80 misses/tok`**) — vs **`0.00` misses/tok** during decode for `DoubleRouter`.

| Budget (`L2..L25` cols) | Zero-Shot Step-0 (0 steps) | **Trained Pure Router-Only** (`15.8 MB` delta) | Δ vs Teacher (`3.818`) | Per-Domain PPL (`en / ru / code / math / med / leg`) |
| :--- | :---: | :---: | :---: | :---: |
| **`M=64/64`** *(Teacher Bypass)* | `3.818` (`+0.0%`) | **`3.818`** | **`+0.0%`** *(exact)* | `3.05 / 4.93 / 2.81 / 2.06 / 2.77 / 12.81` |
| **`M=48/64`** *(−25%)* | `3.947` (`+3.4%`) | **`3.911`** | **`+2.4%`** | `3.27 / 5.14 / 2.82 / 2.16 / 2.75* / 12.70*` |
| **`M=32/64`** *(−50%, fits 8 GB VRAM!)* | `4.756` (`+24.6%`) | **`4.640`** | **`+21.5%`** | `4.29 / 6.08 / 2.96 / 2.63 / 3.08 / 15.94` |
| `M=24/64` *(−62.5%)* | `5.895` (`+54.4%`) | `5.669` | `+48.5%` | `5.93 / 7.16 / 3.26 / 3.19 / 3.79 / 19.83` |
| `M=16/64` *(−75%)* | `9.917` (`+159.7%`) | `9.463` | `+147.8%` | `11.55 / 9.63 / 4.02 / 4.74 / 8.46 / 40.00` |

*\*At `M=48/64`, `medical` (`2.75` vs `2.77`) and `legal` (`12.70` vs `12.81`) slightly beat the untouched Teacher. Live fact-check: **5/5 nailed** at both `M=48` and `M=32` (`Paris`, `Au`, `Москва` [beating Teacher's `Санкт-Петербург`!], exact `mid = (left + right) // 2 / if arr[mid] ==`, and `42`).*

   - **Static Domain Pruning (`M=32/64`, −50% routed weights):**

| Domain | Teacher (`64/64`) | `DR M=32` | `BEST-32` | Δ `BEST-32` | `WORST-32` (Anti-Prune) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`code`** | 2.81 | 2.96 | **2.95** | **`−0.32%`** | `149.57` (**`+4,953%`**) |
| **`math`** | 2.06 | 2.63 | **2.54** | **`−3.45%`** | `33.98` (**`+1,192%`**) |
| **`legal`** | 12.81 | 15.94 | **15.92** | **`−0.14%`** | `176.69` (**`+1,008%`**) |
| **`medical`** | 2.77 | 3.08 | **3.13** | `+1.61%` | `50.18` (**`+1,529%`**) |
| **`ru_chat`** | 4.93 | 6.08 | **6.30** | `+3.57%` | `44,690.7` (**`+734,945%`**) |
| `en_chat` *(generalist)* | 3.05 | 4.29 | 5.02 | `+16.95%` | `22.54` (`+425%`) |

   - **Loss-Aware `SwitchGateHead` (`M=32/64`, `λ_io = 0.15`):** Zero false triggers across the entire `6×6` same-domain diagonal. **`Learned SwitchGate` (`Mix Cost 1.7725`)** triggers `Pure=1.4%`, `Trap=9.7%`, `Real=62.5% (PPL 8.39)` — beating `Static M=32` (`2.0692`), `Heuristic CoarseOOP>=0.50` (`1.9080`), and `Always Switch` (`1.8376`), closing **84% of the gap to Oracle (`1.7144`)**.

![Moonlight-16B Unsupervised Hungarian Alignment](results_moonlight/moonlight_16b_hungarian_alignment.png)
![Moonlight-16B v1 3-Panel Column & SwitchGate Heatmap](results_moonlight/moonlight_16b_v1_3panel_heatmap.png)

   - **Real-Hardware Speedup: Standard Token-MoE Offloading vs `DoubleRouter` `50%` & `75%` ([`benchmark_moonlight_speed.py`](benchmark_moonlight_speed.py), RTX 4060 8 GB + 24 GB RAM + real `/dev/sda2` SSD):**
     Replacing eager PyTorch Q4 dequantization (`2.92 tok/s`) with fused **Triton W4A16 GEMV kernels** + a fixed contiguous GPU column pool in `infer.py` gives an **`8.83×` kernel speedup (`25.80 tok/s`, `38.76 ms/tok`, `5.27 GB` VRAM)**. Measured on real hardware: single random expert `4.64 MB` `RAM → VRAM = 0.999 ms` (`4.87 GB/s`), bulk 28-column load `654.4 ms` (`5.00 GB/s`), and real cold physical SSD (`/dev/sda2`, `btrfs`, `posix_fadvise(DONTNEED)`, disjoint shuffled slots): sequential column read **`540.4 MB/s`** vs random per-expert `4.64 MB` read **`17.03 ms` (`285.6 MB/s`)**:

| Configuration | Decode Misses / tok | Quality (`Val PPL` Δ) | **Decode `tok/s`** (`RAM → VRAM`) | **Decode `tok/s`** (`Real SSD → VRAM`) | E2E `tok/s` @ `128` / `256` tok (`SSD`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Eager PyTorch Q4 (`DoubleRouter` baseline) | `0.00` | `+21.5%` (`4.640`) | `2.92` (`342.4 ms`) | `2.92` | — |
| Token-MoE Warm-LRU **50%** (`32/64`) | **`15.66`** | `0.0%` (`3.818`) | **`17.43`** (`57.4 ms`) | **`3.11`** (`321.2 ms`) | `3.11 / 3.11` |
| Token-MoE Warm-LRU **75%** (`48/64`) | **`2.80`** | `0.0%` (`3.818`) | **`23.73`** (`42.1 ms`) | **`11.20`** (`89.3 ms`) | `11.20 / 11.20` |
| **`DoubleRouter M=32` (50%, fits 8 GB VRAM!)** | **`0.00`** | `+21.5%` (`4.640`) | **`25.80` (`1.48×` vs LRU-50%)** | **`25.80` (`8.29×` vs LRU-50%!)** | **`10.97 / 15.40`** |
| **`DoubleRouter M=48` (75%, near-lossless!)** | **`0.00`** | **`+2.4%` (`3.911`)** | **`25.80` (`1.09×` vs LRU-75%)** | **`25.80` (`2.30×` vs LRU-75%!)** | **`8.26 / 12.51`** |

*Honest regime takeaway: When the **entire model fits in Host RAM**, fast PCIe `RAM → VRAM` makes `75%` Warm-LRU already near-optimal (`98.2%` hits, only `1.09×` gain for `DoubleRouter`), while `50%` gives a solid `1.48×` (`25.8` vs `17.4 tok/s`). Where `DoubleRouter` dominates decisively is **SSD / Flash offloading** (models larger than RAM, or mobile devices): even amortizing the cold one-time SATA SSD column load (`6.70 s` for `M=32`, `10.54 s` for `M=48`), `DoubleRouter M=32` yields **`8.29×` faster pure decode (`25.80` vs `3.11 tok/s`)** and beats `Warm-LRU 50%` end-to-end by **`3.5×` at `128` tok (`10.97` vs `3.11`)** and **`5.0×` at `256` tok (`15.40` vs `3.11`)**; at `75%` (`+2.4%` PPL), decode is **`2.30×` faster (`25.80` vs `11.20 tok/s`)**.*

![Moonlight-16B Real-Hardware Speed & Pareto Benchmark](results_moonlight/moonlight_16b_speed_benchmark.png)

   - **`v2` Breakthrough — Per-Layer Hybrid Coarse Routing (`[24 × 64]`, [`retrofit_moonlight_perlayer.py`](retrofit_moonlight_perlayer.py), `28.6 MB` delta, `15.9 min`, `100%` frozen experts):**
     Our audit revealed that inside `50%` (`32/64`) frozen experts lies **`Indep-FULL Oracle = 3.960 (+3.7%)`** — meaning v1's single global column lock left `~18%` PPL on the table. Replacing the shared vertical mask with a per-layer **`Layer-Local Hybrid`** router (`pool(hn2_l)` + free `prefix_hist_l` using always-resident `gate_w`, winning over `One-Shot L1`: zero-shot `4.448` vs `4.555`) **slashes error across every budget at the exact same `5.29 GB` VRAM, `0.00` decode misses, and `22–25+ tok/s` Triton W4A16 speed**:

| Budget (`L2..L25`, 0 misses) | v1 Global Vertical | **v2 Per-Layer Hybrid** | Δ Gap | v2 Domain PPL (`en / ru / code / math / med / leg`) |
| :--- | :---: | :---: | :---: | :---: |
| **`M=64/64`** *(Teacher Bypass)* | `3.818` (`+0.0%`) | **`3.818`** (`+0.0%`) | exact | `3.05 / 4.93 / 2.81 / 2.06 / 2.77 / 12.81` |
| **`M=48/64`** *(75%)* | `3.911` (`+2.4%`) | **`3.897`** (**`+2.1%`**) | **`−0.3%`** | `3.11 / 5.18 / 2.82 / 2.16 / 2.79 / 12.84` |
| **`M=32/64`** *(50%, 8 GB VRAM!)* | `4.640` (`+21.5%`) | **`4.381`** (**`+14.7%`**) | **`−6.8%`** | **`3.58`** / `5.84 / 2.97 / 2.52 / 3.00 / 15.12` |
| `M_avg=32/64` *(Non-Uniform `M_l`)* | — | `4.388` (`+14.9%`) | `−6.6%` | `3.59 / 5.83 / 2.96 / 2.53 / 3.01 / 15.18` |
| `M=24/64` *(37.5%)* | `5.669` (`+48.5%`) | **`5.250`** (**`+37.5%`**) | **`−11.0%`** | `4.66 / 6.88 / 3.13 / 3.05 / 3.50 / 19.52` |
| `M=16/64` *(25%)* | `9.463` (`+147.8%`) | **`7.977`** (**`+108.9%`**) | **`−38.9%`** | `8.24 / 9.79 / 3.69 / 4.34 / 5.79 / 34.37` |

*Live `infer.py` quality check at `50%` (`5.29 GB` VRAM, `22.1–25.3 tok/s`): on `"Какая столица у Франции? Ответь одним предложением."`, v1 wandered into South/North Europe geography, whereas **v2 answers cleanly `"Столицой Франции является Париж."` (`RU:10`, exact `<|im_end|>` stop in 11 tokens)**; on gold symbol it adds atomic number `79` (`"Au. The element has the atomic number 79..."`, **`25.3 tok/s`**); on Python binary search it emits documented code (`22.1 tok/s`, `CODE:7`).*

![Moonlight-16B v1 vs v2 Per-Layer Comparison](results_moonlight/moonlight_16b_perlayer_comparison.png)

   - **`v3` Breakthrough — Per-Layer Hybrid + Budget-Scaled Shared-Expert LoRA `r=16` ([`retrofit_moonlight_v3_shared_lora.py`](retrofit_moonlight_v3_shared_lora.py), `39.85 MB` delta, `17.0 min`, `100%` frozen routed experts):**
     With **all 1,664 routed experts 100% frozen** (zero factual forgetting, exact `M=64` bypass), adding a tiny budget-scaled `LoRA r=16, alpha=32` (`scale(M) = (64 − M)/32`, vanishing identically at `M=64`) **exclusively to Moonlight's 2 native shared experts** + `1.5×` training data (`1,800` seqs, `300` steps/L) + multi-prefix (`P ∈ {12, 32, 64}`) `Layer-Local Hybrid` produces a dramatic quality jump across **every** budget inside the same **`5.30 GB` VRAM**:

| Budget (`L2..L25`, 0 misses) | v1 Global Vertical | v2 Per-Layer Hybrid | **v3 + Shared-LoRA `r=16`** | vs Teacher (`3.818`) | v3 Domain PPL (`en / ru / code / math / med / leg`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`M=64/64`** *(Teacher Bypass)* | `3.818` (`+0.0%`) | `3.818` (`+0.0%`) | **`3.819`** | **`+0.0%`** *(exact)* | `3.05 / 4.93 / 2.81 / 2.06 / 2.77 / 12.81` |
| **`M=48/64`** *(75%)* | `3.911` (`+2.4%`) | `3.897` (`+2.1%`) | **`3.811`** | **`−0.2%` (beats Teacher!)** | `3.06 / 4.92 / 2.79 / 2.09 / 2.77 / 12.60` |
| **`M=32/64`** *(50%, `5.30 GB`!)* | `4.640` (`+21.5%`) | `4.381` (`+14.7%`) | **`4.171`** | **`+9.2%`** *(single-digit!)* | `3.46 /` **`5.25`** `/` **`2.91`** `/ 2.38 /` **`2.88`** `/ 14.50` |
| **`M=24/64`** *(37.5%)* | `5.669` (`+48.5%`) | `5.250` (`+37.5%`) | **`4.868`** | **`+27.5%`** *(beats Oracle `4.945`!)* | `4.46 / 6.04 / 3.03 / 2.79 / 3.31 / 17.67` |
| **`M=16/64`** *(25%)* | `9.463` (`+147.8%`) | `7.977` (`+108.9%`) | **`6.920`** | **`+81.3%`** *(−66.5% vs v1)* | `7.29 / 7.86 / 3.49 / 3.92 / 5.29 / 26.49` |

*Live `infer.py` progression at `50%` (`5.30 GB` VRAM, `21.6–21.7 tok/s` cold chat): on `"Какая столица у Франции? Ответь одним предложением."`: **v1** wandered into European geography → **v2** `"Столицой Франции является Париж."` → **v3 `"Столица Франции — Париж."`** (`RU:11`, crisp grammar & `<|im_end|>`); on gold symbol: **v3** adds exact atomic mass **`197.00`** (`"Au. ... atomic number of 79 and an relative atomic mass of 197.00."`); **5/5 live fact-check nailed even at `M=24/64` (37.5%)** (`Paris`, `Au`/`Ag`/`Hg`, `Москва`, `binary_search`, `42`).*

![Moonlight-16B v1 -> v2 -> v3 Shared-LoRA Comparison](results_moonlight/moonlight_16b_v3_comparison.png)

   - **`v3` + `PerLayerSwitchGateHead` + Complete Intelligence & Speed vs Baseline ([`train_moonlight_v3_switchgate.py`](train_moonlight_v3_switchgate.py), [`benchmark_v3_complete.py`](benchmark_v3_complete.py), `+0.81 MB` → `40.66 MB` total delta):**
     Trained in **`2.57 min`** directly on top of finished `v3` (`M=32/64`, `λ_io = 0.15`), **`PerLayerSwitchGateHead`** achieves **`0%` false triggers across the entire `6×6` same-domain diagonal** (`Pure=2.8%`, `Trap=18.1%`, `Real=63.9%`), swaps **only `8.42 / 32` changed experts/layer** on real domain switches (`190.1 ms` `RAM → VRAM`), cuts **`A → B` Real-Switch PPL by `−30%` (`8.19 → 5.74`)**, and beats `Static` (`1.6837`), `Always Switch` (`1.6456`), and `Heuristic MeanOOP` (`1.5885`) at **`Mix Cost = 1.5815`** (closing **`78%`** of the gap to Oracle `1.5521`).

| System (`Moonlight-16B Q4`, RTX 4060 8 GB) | `Val PPL` (1-Dom) | `Switch A→B` PPL | `VRAM` | Decode (`RAM → VRAM`) | Decode (`Real SSD /dev/sda2`) | E2E @ `256` tok (`SSD`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Eager PyTorch Q4 (no kernel) | `4.640` | — | `5.26 GB` | `2.92 tok/s` | `2.92 tok/s` | — |
| Bare Triton W4A16 (no LoRA/SW, 0 miss) | — | — | `5.27 GB` | `25.21 tok/s` | `25.21 tok/s` | — |
| Token-MoE Warm-LRU **50%** (`15.66 miss`) | **`3.818`** | `3.818` | `~5.3 GB` | `17.04 tok/s` | **`3.10 tok/s`** | `3.10 tok/s` |
| Token-MoE Warm-LRU **75%** (`2.80 miss`) | **`3.818`** | `3.818` | `~7.0 GB` | **`22.94 tok/s`** | **`11.09 tok/s`** | `11.09 tok/s` |
| **`v3 + Shared-LoRA + SwitchGate` (50%)** | `4.171` (`+9.2%`) | **`5.74`** *(vs `8.19`)* | **`5.31 GB`** | **`21.07 tok/s` (`1.24×`)** | **`21.07 tok/s` (`6.79×`!)** | **`13.73` (`12.50` w/ 1 sw)** |
| **`v3 + Shared-LoRA + SwitchGate` (75%)** | **`3.811` (`−0.2%`!)** | — | `~7.0 GB` | `21.07 tok/s` (`0.92×`*) | **`21.07 tok/s` (`1.90×`!)** | — |

*\*Honest tradeoff: Unfused Shared-Expert LoRA `r=16` + `SwitchGate` adds `+19.6%` compute overhead (`25.21 → 21.07 tok/s`). Over fast PCIe `RAM → VRAM`, `v3` still beats `Warm-LRU 50%` (`1.24×`), while at `75%` `Warm-LRU` wins slightly (`0.92×`). Over **real cold physical SSD (`/dev/sda2`)**, `v3` dominates decisively at **both** budgets: **`6.79×` at `50%`** (`21.07` vs `3.10 tok/s`, **`+9.2%` PPL**, fits in `5.31 GB` VRAM!) and **`1.90×` at `75%`** (`21.07` vs `11.09 tok/s`, **actually beating the full 16B Teacher `3.811` vs `3.818`!**).*

![Moonlight-16B v3 PerLayerSwitchGate Heatmap](results_moonlight/moonlight_16b_v3_switchgate_heatmap.png)
![Moonlight-16B v3 Complete Speed & Intelligence Benchmark](results_moonlight/moonlight_16b_v3_full_benchmark.png)

---

## 3. 6-Domain Chat SFT & Live Causal Pruning Demo

We fine-tuned the 270M/2.5B Base checkpoint (`colab/sft_colab.py`) for 2 epochs (`1,498` steps, `47,997` dialogs across `smol-smoltalk`, `alpaca-cleaned-ru`, `python_code_instructions_18k`, `gsm8k+MetaMathQA`, `medical_meadow`, `legal-qa-v1`) on a single **8 GB RTX 4060** (`4.6–5.3 GB` VRAM, **41 min total**). Using `3×` LR on `CoarseRouter` with `update_bias=False`, assistant Val PPL dropped from **`11.17` → `6.44`** while preserving all **`32/32`** vertical columns (`purity = 0.627`):

![Post-SFT 6-Domain Heatmap](results_sft/heatmap_economy_s_double_router_sft.png)

| SFT Domain | Full (32/32) | Keep **BEST-8 (−75%)** | Δ BEST-8 | Drop TOP-4 | Keep **WORST-8** (Anti-Prune) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ru_chat`** | 11.32 | **11.31** | **`−0.05%`** | `+77.60%` | **`+213.44%`** |
| **`code`** | 2.87 | **2.88** | `+0.22%` | `+52.76%` | **`+92.47%`** |
| **`math`** | 2.49 | **2.47** | **`−0.73%`** | `+52.88%` | **`+101.82%`** |
| **`medical`** | 5.09 | **5.06** | **`−0.51%`** | `+29.74%` | **`+88.24%`** |
| **`legal`** | 13.22 | **13.51** | `+2.22%` | `+17.22%` | **`+56.32%`** |
| **`en_chat`** *(generalist mix)* | 6.62 | 7.24 | `+9.50%` | `+16.77%` | `+64.81%` |

- **Why `en_chat` degrades `+9.50%` under 8-col pruning (honest nuance):** `smol-smoltalk` spans general QA, coding, math, and creative prompts, so no single 8-column subset covers all of it — whereas every specialized domain (`ru_chat`, `code`, `math`, `medical`) remains **lossless (`−0.73%` to `+0.22%`)** at −75% weights.
- **Emergent Compositional Routing:** On mixed prompts, the Coarse Router dynamically combines domain columns without supervision — e.g., `"Напиши hello world на python"` activates **`CODE:5 + RU:3`**, `"Сколько будет 2 + 2"` activates **`RU:6 + MATH:2`**, and `"Can you help me with my code? 'print(\"hello world)' crashes"` activates **`CODE:5 + EN:2 + MATH:1`**.
- **Live Qualitative Causality Test (`infer.py`, `T=0`, Prompt: `"Какая столица у Франции?"`):**
  - **Full Model (`32/32` cols, `270M`):** `Столица Франции — Париж.` (`RU:7 MED:1`)
  - **Pruned `RU BEST-8` (`8/32` cols, `−75%` → `100M`):** `Столица Франции — Париж.` *(bit-for-bit identical!)*
  - **Anti-Pruned (`DROP RU`, `25/32` cols still active):** `Французская компания, которая is a global branch of government.` *(loses Russian mid-sentence and falls back to English!)*
- **Honest Capability Ceiling:** With `64.7M` active params and `2.5B` pretrain tokens (vs 2T–18T tokens for production 135M–500M models like SmolLM2/Qwen2.5), this checkpoint is an architectural proof-of-concept: it handles chat formatting, simple QA/math, and clean Python syntax, but hallucinates on complex factual/legal/multi-step reasoning.

---

## 4. Controlled 50M Iso-FLOP Baselines, Pure-English Semantics, GQA+SWA & Disk Offload TPS

All prototype models are strictly **iso-FLOP matched on active compute** (`~12.8M` active params, `12.3M` tokens, strictly causal prefix-masked loss on `[64..255]`, `1,600` held-out validation sequences).

### Held-Out Validation Perplexity (↓ lower is better)

![Held-Out Validation Scores](results/chart_scores.png)

**Benchmark A — Multi-Domain (`EN` / `RU` / `Python Code` / `Math`):**

| Model | Total / Active | Val Loss (PPL) | EN | RU | CODE | MATH | Unique Experts / Layer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense** | 12.8M / 12.8M | 4.545 (94.2) | 146.4 | 97.9 | 55.8 | 98.4 | — |
| **DoubleRouter v4** (`M=8/32`) | 50.3M / 12.9M | **4.453 (85.9)** | **134.0** | **79.1** | **54.5** | **94.1** | **7.86 / 32 (25%)** |
| **DoubleRouter + GQA/SWA** (`fast_double_router.py`) | 49.1M / 11.7M | **4.337 (76.5)** | **122.1** | **72.8** | **45.7** | **84.2** | **~8 / 32 (25%)** |
| **Classic Token-MoE** (`E=32`) | 50.3M / 12.9M | 4.247 (69.9) | 114.3 | 71.3 | 39.0 | 75.1 | 30.2 / 32 (94%+) |

*Note on **GQA + Sliding-Window Attention (`fast_double_router.py`)**: DoubleRouter addresses **FFN/MoE memory footprint & disk I/O**, not attention's quadratic complexity. Pairing DoubleRouter with `GQA (4:1) + Hybrid SWA` proves the two are cleanly orthogonal: vertical domain specialization survives intact (`32/32` alive, `purity = 0.489`, `BEST-8` pruning `−0.50%` to `+0.47%`, `RU WORST-8 +70.4%`).*

**Benchmark B — Pure Single-Language English Prose (`wiki` / `fiction` / `medical` / `legal`):**

Verifies that Coarse Router specialization is genuinely **semantic** (not alphabet/token-ID detection):

| Model | Total / Active | Val Loss (PPL) | WIKI | FICTION | MEDICAL | LEGAL | Unique Experts / Layer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense** | 12.8M / 12.8M | 4.410 (82.3) | 130.3 | 103.5 | 101.0 | 33.6 | — |
| **DoubleRouter v4** (`M=8/32`) | 50.3M / 12.9M | **4.359 (78.2)** | **125.9** | **98.0** | **96.2** | **31.4** | **7.98 / 32 (25%)** |
| **Classic Token-MoE** (`E=32`) | 50.3M / 12.9M | 4.225 (68.4) | 105.9 | 88.8 | 81.4 | 28.5 | **30.24 / 32 (94.5%)** |

![Multi-Domain Coarse Heatmap](results/coarse_heatmap_v4.png)
![Pure English Semantic Heatmap](results_en/coarse_heatmap_en.png)

### Real Disk Offload & Warm-LRU Trace Benchmark (TPS)

![TPS Benchmark](results/chart_tps.png)

Measured on **RTX 4060 + real cold-cache local disk** (`32L`, `512 MB` working set = `8/32` experts/layer) driven by **real routing traces** recorded from the trained `Token-MoE (E=32)`:
- **Real Warm 8-slot LRU hit rate** of Classic Token-MoE: **`43.3%`** (multi-domain) / **`41.1%`** (pure English).
- **DoubleRouter v4** (`512 MB` loaded contiguously once in `1.00 s` @ `511 MB/s`, **0 SSD reads during decode**): **`20.38 tok/s`**.
- **Classic Token-MoE + Warm 8/32 LRU Cache**: **`3.07 tok/s`** (**DoubleRouter is 6.6× faster**).
- **Classic Token-MoE (cold stream)**: **`1.85 tok/s`** (**DoubleRouter is 11.0× faster**).

---

## 5. Multilingual On-Device Translation Pilot (`DoubleRouter-MT`)

To test whether DoubleRouter's vertical-column modularity transfers to **Encoder-Decoder neural machine translation** under strict mobile/CPU RAM budgets, we built **`DoubleRouter-MT`** (`mt/model_mt.py`): a `6 Enc + 3 Dec` GQA (`8Q/2KV`) + RoPE backbone with a lossless 4-language (`EN, RU, DE, FR`) pruned NLLB vocabulary (`256,206 → 32,768` tokens, shrinking embeddings/LM-head 8× from `131M → 16.8M`), distilled from **`facebook/nllb-200-3.3B`** via SeqKD (`466,135` pairs across 6 directions: `EN↔RU`, `EN↔DE`, `EN↔FR`) + 1-time offline **Top-16 Teacher Logit-KL** (`kl_alpha=0.5, T=2.0`, `8,000` steps @ `batch=256`, `~47.5M` target tokens).

![DoubleRouter-MT 6-Direction Vertical Column Heatmap](results_mt/heatmap_double_router_100m.png)

### Emergent Target-Language Routing & Physical Pruning (`FLORES-200 devtest`, 1,012 sents/dir)

With **zero language-routing supervision**, `CoarseDirectionRouter` cleanly separated all `16/16` columns by **target language** (`purity = 0.667`): `EN→RU`, `EN→DE`, and `EN→FR` each claimed 4 dedicated columns, while `RU→EN`, `DE→EN`, and `FR→EN` spontaneously shared a disjoint `→EN` decoder cluster (`{C00, C01, C05, C06, C12, C14}`).

| Direction | Teacher `NLLB-3.3B` | `Dense-Small (41.8M)` | `DoubleRouter-MT` Full (`100.9M`) | **DR Pruned `BEST-4` (`51.3M`, −75%)** | Δ `BEST-4` | `DROP-4` | `WORST-4` | DR − Dense |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EN → RU`** | 30.52 / 54.52 | 10.69 / 34.78 | **11.08** / 35.24 | **10.98** / 35.17 | `−0.10` | 0.60 | 0.66 | **`+0.39`** ✅ |
| **`EN → DE`** | 37.16 / 60.84 | 15.03 / 41.59 | **15.87** / 42.02 | **15.96** / 42.25 | **`+0.09`** | 0.90 | 0.80 | **`+0.84`** ✅ |
| **`EN → FR`** | 48.90 / 68.01 | 25.25 / 50.15 | **25.60** / 50.41 | **25.56** / 50.34 | `−0.04` | 1.24 | 1.27 | **`+0.35`** ✅ |
| **`RU → EN`** | 36.92 / 60.85 | **15.57** / 40.62 | 14.64 / 39.41 | 14.41 / 39.42 | `−0.23` | 13.91* | 1.29 | `−0.93` |
| **`DE → EN`** | 44.59 / 66.78 | **21.63** / 46.75 | 21.03 / 45.91 | 20.57 / 45.53 | `−0.46` | 19.03* | 9.75 | `−0.60` |
| **`FR → EN`** | 46.12 / 67.66 | **25.24** / 50.60 | 24.35 / 49.99 | 24.39 / 49.86 | **`+0.04`** | 19.95* | 2.47 | `−0.89` |
| **Average (6 dir)** | **40.70 / 63.11** | **18.90 / 44.08** | **18.76 / 43.83** | **18.65 / 43.76** | **`−0.11`** | — | **2.71** | **`−0.14`** |

*\*Bidirectional language packs (`8/16` columns, `67.9M`, −50% routed weights) also prune cleanly: `EN↔RU` (`−0.11 / −0.21`), `EN↔DE` (`+0.07 / −0.39`), `EN↔FR` (`+0.00 / +0.06` BLEU). On `X→EN`, `DROP-4` leaves 2 of the 6 shared `→EN` columns alive, whereas `WORST-4` collapses BLEU to `1.29–9.75`.*

### Real CPU Latency & Memory Benchmark (4 Threads, `src=32, gen=32`, KV-Cached)

| Model | Params (Loaded / Active) | INT8 RAM | FP32 Decode `tok/s` | INT8-dyn Decode `tok/s` | E2E Latency (32 tok, INT8) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Dense-Small`** (Iso-Active) | 41.8M / 41.8M | 39.8 MB | 107.7 | 346.5 | 98.8 ms |
| **`Dense-IsoRAM`** | 50.0M / 50.0M | 47.7 MB | 97.1 | 341.4 | 100.6 ms |
| **`DoubleRouter-MT` Pruned (−75%)** | **51.3M / 43.1M** | **49.0 MB** | **97.1** | **267.1** | **130.1 ms** |
| **`DoubleRouter-MT` Full** | 100.9M / 43.1M | 96.3 MB | 102.8 | 268.7 | 129.7 ms |

### Brutally Honest Diagnosis & Next Steps for `DoubleRouter-MT`
1. **Clear mechanistic win on multi-target generation (`EN→X`):** Where target languages compete for decoder capacity (`EN→RU`, `EN→DE`, `EN→FR`), `DoubleRouter-MT` beat `Dense-Small` on **3/3 directions (`+0.53 BLEU` avg)** while matching `Dense-IsoRAM` speed (`97.1 tok/s` FP32) at `49 MB` INT8.
2. **Why overall average tied (`18.76` vs `18.90`) — data & language-count regime:** At `47.5M` tokens (`~12M` tokens per column) and only 4 languages, `Dense-Small` is not yet capacity-saturated and gets 3× more shared decoder updates on `X→EN`, whereas `DoubleRouter-MT`'s 16 columns are under-trained. Scaling to **10–15+ languages** (where a 42–50M Dense decoder hits the *curse of multilinguality*) and **5–10× more tokens** is where `DoubleRouter-MT` will pull decisively ahead.
3. **Tokenizer `<unk>` fallback:** Our pruned 32K vocab covered `98.0–99.5%` of tokens, but rare out-of-domain words mapped to `<unk>` during training; `mt/translate_demo.py` includes a greedy zero-UNK subword fallback at inference (fixing e.g. `cafe → кафе` and transliterating `ngl → нгл` with zero retraining), which should be baked directly into `mt/vocab_prune_nllb.py` before the next scale-up run.

```bash
# Interactive local CPU/CUDA translator with live Top-4 column display & zero-UNK fallback:
python3 mt/translate_demo.py --device cpu --threads 4
```

---

## One-File Inference Engine (`infer.py`)

Zero repo dependencies (`torch`, `tokenizers`, stdlib). Auto-detects Base vs SFT checkpoints, calibrates all 32 column domain labels in `~0.3s`, streams generation at **`50–66 tok/s`** (RTX 4060 BF16), and renders a live side-by-side **Expert HUD** with interactive pruning:

```bash
# Interactive chat / completion with live Expert HUD
python3 infer.py results_sft/economy_s_double_router_sft.pt

# Recommended: Moonlight-16B-A3B-Instruct Q4 v3 (Per-Layer HYBRID + Shared-LoRA r=16 + SwitchGate)
# inside 8 GB RTX 4060 VRAM (5.31 GB VRAM, 21.07 tok/s, M=32: +9.2%, M=48: -0.2%, 6.79x SSD decode!):
python3 infer.py results_moonlight/moonlight_16b_v3_shared_lora.pt --temp 0.2

# Or v2 Per-Layer Hybrid (28.6 MB delta, 100% frozen experts):
python3 infer.py results_moonlight/moonlight_16b_perlayer_router_only.pt --temp 0.2

# Or v1 Global Vertical (15.8 MB delta, includes SwitchGateHead):
python3 infer.py results_moonlight/moonlight_16b_double_router_router_only.pt --temp 0.2

# Or Granite-3.1 v3 Pure Router-Only (6 MB delta, 100% frozen experts, exact Teacher bypass at /m 32):
python3 infer.py results_real_moe_v3/granite_3.1_double_router_v3_router_only.pt --temp 0.3 --rep 1.05

# Or Granite-3.1 v2 with 6 Pinned Super-Columns, live Adaptive M & inline SwitchGate [FIRED] markers:
python3 infer.py results_real_moe_v2/granite_3.1_double_router_v2_m16.pt --rep 1.05 --temp 0.3

# Inside the interactive session:
#   /experts            - inspect all 32 calibrated vertical columns
#   /m 16 | /m 20 | 24  - adjust Adaptive M live on the fly
#   /switch on|off|0.5  - toggle/tune mid-generation SwitchGate (shows inline [FIRED #1 ...] markers)
#   /prune RU           - lock model to Top-8 RU columns (-75% routed weights -> 100M)
#   /drop RU            - disable RU columns (live anti-pruning test!)
#   /prune off          - restore all 32 columns
#   /temp 0.2 | /greedy - adjust sampling
```

---

## Jupyter / Colab Reproduction Suite (`notebooks/`)

Every experiment in this repository has a ready-to-run Colab/Jupyter notebook:

| Notebook | What It Reproduces | Recommended Hardware |
| :--- | :--- | :--- |
| [`notebooks/01_Pretrain_270M_2.5B.ipynb`](notebooks/01_Pretrain_270M_2.5B.ipynb) | Full 270M / 2.50B-token 6-domain pretrain (`economy_s`) with Drive `--resume` | Colab A100 (~9h) or L4 (~19h) |
| [`notebooks/02_SFT_6Domain_Chat.ipynb`](notebooks/02_SFT_6Domain_Chat.ipynb) | 6-domain SFT (48k dialogs), post-SFT heatmap & −75% pruning ablation | RTX 4060 8GB (~41m) or Colab L4 (~8m) |
| [`notebooks/03_TokenMoE_to_DoubleRouter_Retrofit.ipynb`](notebooks/03_TokenMoE_to_DoubleRouter_Retrofit.ipynb) | Unsupervised Hungarian Vertical Alignment + Self-Distillation (`PURE-KL` & `Anneal`) | Free Colab T4 / RTX 4060 (~10m) |
| [`notebooks/04_Inference_and_Pruning_Demo.ipynb`](notebooks/04_Inference_and_Pruning_Demo.ipynb) | Interactive Base & SFT inference, Expert HUD, and live −75% vs anti-pruning demo | Free Colab T4 / CPU / RTX 4060 |
| [`notebooks/05_Multilingual_MT_Distillation_Pilot.ipynb`](notebooks/05_Multilingual_MT_Distillation_Pilot.ipynb) | Multilingual `DoubleRouter-MT` SeqKD + offline Top-16 Logit-KL distillation from `NLLB-200-3.3B` | Colab A100 / L4 |

---

## Repository Layout

- `infer.py` — Standalone one-file BF16/Q4 inference engine with KV-cache, auto-calibrated Expert HUD, and live `/prune` & `/drop` (supports native Base/SFT DoubleRouter checkpoints, Granite-3.1 deltas, and **16B `Moonlight-16B-A3B-Instruct` Q4** with real `RAM → VRAM` vertical-column swapping).
- `retrofit_moonlight_audit.py`, `retrofit_moonlight_router.py`, `retrofit_moonlight_perlayer.py`, `retrofit_moonlight_v3_shared_lora.py`, `train_moonlight_v3_switchgate.py`, `benchmark_moonlight_speed.py` & `benchmark_v3_complete.py` — **16B Native Shared-Expert MoE** zero-shot audit, `v1` Global Vertical (`15.8 MB`), `v2` Per-Layer Hybrid (`28.6 MB`), **`v3` + Budget-Scaled Shared-Expert LoRA `r=16` + `PerLayerSwitchGateHead`** (`40.66 MB`, **`M=32: 4.171 [+9.2%]`, `M=48: 3.811 [−0.2%]`, `Switch: 8.19 → 5.74`**), and full **Triton W4A16 / `RAM → VRAM` / SSD** benchmarks (`results_moonlight/`).
- `retrofit_moe.py` — Unsupervised Hungarian Vertical Alignment + Self-Distillation retrofit suite (`results_retrofit/`).
- `retrofit_real_moe.py`, `retrofit_granite_distill.py`, `retrofit_granite_v2.py` & `retrofit_granite_v3.py` — Real 10T-token open-weights MoE alignment, v1 `PURE-KL` LoRA, v2 Pinned Super-Columns + `KL+CE`, and v3 Per-Layer Energy Pinning + **Pure Router-Only (`100%` frozen experts, `6.02 MB` delta)** on `Granite-3.1-1B-A400M` (`results_real_moe/`, `results_real_moe_v2/`, `results_real_moe_v3/`).
- `model.py` & `fast_double_router.py` — Iso-FLOP `Dense`, `Token-MoE`, `DoubleRouter` (v4), and `GQA + SWA` compatible variant.
- `prepare_data.py` / `prepare_en_topics.py` / `train_eval.py` / `analyze.py` / `analyze_en_topics.py` / `make_charts.py` — 50M local RTX 4060 research & benchmark suite (`results/`, `results_en/`).
- `train_phase1_gqa_swa.py` / `benchmark_phase1_cpu.py` / `make_phase1_chart.py` — GQA+SWA orthogonality verification (`results_phase1/`).
- `colab/train_colab.py` & `colab/sft_colab.py` — 270M/2.5B pretraining & 6-domain SFT trainers (`results_2.5b/`, `results_sft/`).
- `mt/` — Multilingual `DoubleRouter-MT` Encoder-Decoder (`model_mt.py`), lossless NLLB vocab pruner (`vocab_prune_nllb.py`), SeqKD + offline Top-16 KL distiller (`train_mt_distill.py`), real CPU FP32/INT8 benchmark (`eval_mt_cpu.py`), and interactive local translator (`translate_demo.py`) (`results_mt/`).
- `notebooks/` — End-to-end Jupyter/Colab reproduction recipes.
- `FUTURE_IDEAS.md` & `beta/` — Beta roadmap and local RTX 4060 experiments on Adaptive $M$ (`VRAM+RAM` hybrid GPU+CPU execution), mid-generation Shift Detection, and the 20M jointly trained Loss-Aware `SwitchGateHead` PoC.

---

## License

MIT License — see [LICENSE](LICENSE).
