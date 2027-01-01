# Future Ideas & Beta Experiments (Dynamic Multi-Domain Inference)

> **Status:** Beta / Research Roadmap (validated locally on RTX 4060 without Colab CU; not yet merged into the main training/inference pipeline).

## Problem Statement

In standard `DoubleRouterTransformer`, the Level-1 `CoarseRouter` locks Top-$M$ vertical columns **once at prompt prefill** for the entire response. For Encoder-Decoder translation (`DoubleRouter-MT`) this is ideal, because the target language never changes mid-sentence.

In open-ended autoregressive chat and long-horizon generation, however, a single response frequently crosses domain boundaries:
- **Hinted multi-domain prompts:** e.g. `"Привет, напиши Flappy Bird на Python"` → Russian conversational intro → Python code block → Russian explanation.
- **Many-domain / unhinted shifts:** long documents, agentic sessions, or multi-turn chats spanning 3–4+ domains (`A → B → C → D`) where the prompt does not mention all upcoming domains.
- **The offloading trap:** naively re-routing over all $E$ experts mid-generation risks picking cold experts on SSD, causing 170–1,000 ms decode stalls.

Below are three complementary **engine-level** and **architecture-level** upgrades explored and validated locally on RTX 4060 + Ryzen 5 3600 (DDR4).

---

## 1. Engine Idea: Adaptive $M$ + Simultaneous `VRAM + RAM` Active Pool

### Key Insight
Changing the number of loaded columns $M$ at inference time (`M = 4..32`) on a model trained strictly at `M = 8, K = 3` works **zero-shot** with **zero extra active FLOPs** (still only $K = 3$ active experts per token) and almost zero single-domain degradation:

- **270M Base (`economy_s`, trained at `M=8`, `E=32`, `K=3`):**
  - Pure 1-domain Val PPL: `M=6: 16.52`, **`M=8: 16.46`**, **`M=12: 16.48 (+0.1%)`**, **`M=16: 16.56 (+0.6%)`**, `M=32: 16.71 (+1.5%)`.
  - Unhinted Hard Switch (`A → B`) PPL: `M=8: 39.90` → `M=12: 36.66` → **`M=16: 33.95`** → `M=32: 27.47`.
- **270M SFT (5 hinted multi-domain chat prompts, e.g. `RU → Python → RU`):**
  - `Static M=8` (current): **`10.18`** (`Part2 CODE: 5.04`, `Part3 RU: 42.03`)
  - `Static M=12`: **`8.62` (−15.3%)** (`Part2 CODE: 3.94`)
  - **`Static M=16`**: **`8.31` (−18.4%)** (`Part2 CODE: 3.82`, `Part3 RU: 37.06`) — **matches `Static M=32` (`8.34`)** while still leaving 50% of weights on SSD!

### Simultaneous `VRAM + RAM` Execution (No Hot-Swap Lag!)
Instead of forcing tight VRAM budgets (`M_vram = 8`) to hot-swap columns mid-generation with sliding-window lag, the engine can keep **`M = M_vram + M_ram` active simultaneously**:
- Top-$M_{\text{vram}}$ columns (primary domain) live in **VRAM** → full GPU speed.
- Next $M_{\text{ram}}$ columns (secondary/reserve domain) live in **Host RAM** and execute directly on **CPU** (transferring only the tiny `d_model` activation vector ~1–4 KB between GPU↔CPU, KTransformers / `llama.cpp` style).
- Because `FineRouter` sees all $M_{\text{vram}} + M_{\text{ram}}$ columns simultaneously, switching between `RU` and `CODE` happens with **0-token lag** (`PPL 8.31` vs `9.56` for sliding-window hot-swap).
- Remaining `E - M` columns (50–75%+ of the model) **never leave SSD** — unlike classic Token-MoE where all 100% of experts must fit in `VRAM + RAM`.

**Real Hardware Micro-Benchmark (RTX 4060 8 GB + Ryzen 5 3600 DDR4, $K = 3$ MoE FFN only):**

| Scale | `3 VRAM + 0 RAM` | `2 VRAM + 1 RAM (CPU)` | `1 VRAM + 2 RAM (CPU)` | `0 VRAM + 3 RAM (CPU)` | PCIe Pinned Swap (1 col / 4 cols) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **270M** (`12L`, `14.2 MB/col` BF16) | 5.46 ms (183/s) | 5.87 ms (170/s, 1.07×) | 7.41 ms (135/s, 1.36×) | 6.45 ms (155/s, 1.18×) | 2.2 ms / 8.7 ms (6.5 GB/s) |
| **30B INT4** (`32L`, `128 MB/col`, `384 MB/tok`) | 5.35 ms (187/s) | 16.20 ms (**61.7/s**) | 22.50 ms (**44.4/s**) | 25.02 ms (**40.0/s**) | 20.7 ms / 82.7 ms (6.2 GB/s) |

*(Compare to NVMe SSD cold reads at 30B scale: `~964–1,000 ms` for 4 cols, `1.85–3.07 tok/s`. Real E2E 30B with Attention/KV + INT4 dequant on 3/3 CPU-RAM would be ~20–30 tok/s — still ~10× faster than SSD. Optional future upgrade: a simple `FineRouter` hit counter can lazily promote a hot RAM column to VRAM in ~20 ms on very long 200+ token blocks without needing a second router.)*

---

## 2. Engine + Architecture Idea: Mid-Generation Shift Detector + `CoarseRouter` Re-Selection

Simultaneous `VRAM + RAM` handles 1–2 domains cleanly, but a long generation or multi-turn session touching **3–4+ domains** (or unexpected switches not hinted in the prompt) still exceeds the loaded pool `M`.

### Two-Tier Combination
1. **Prefill:** Load adaptive `M = M_vram + M_ram` (0 lag on hinted 1–2 domain prompts).
2. **Decode Monitor:** A lightweight **Shift Detector** monitors whether generation has entered an uncovered domain outside the loaded `VRAM+RAM` pool.
3. **On Trigger Only:** `CoarseRouter` runs on a short causal window (`W = 16`) of the always-resident Layer-2 Dense hidden states `h_t` to select replacement columns; evicted columns stay warm in a Host RAM LRU cache.

### Zero-Shot Heuristic Stress-Test (270M Base, `seq_len = 512`, 0 Retraining)

| Method | Pure 1-Dom PPL | Pure False Trig | 2-Dom Switch PPL | 4-Dom (`A→B→C→D`) PPL | Detect Delay | Recall | Trig / 3 Switches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Static M=8` (baseline) | 17.04 | 0.00 | 35.15 | 52.56 | — | 0% | 0.00 |
| `Static M=16` (`VRAM+RAM`, no detector) | 17.14 | 0.00 | 29.95 | 45.90 | — | 0% | 0.00 |
| `Static M=32` (all experts, upper bound) | 17.29 | 0.00 | 23.27 | 37.27 | — | — | 0.00 |
| **`M=8 + CoarseOOP (th=0.45, W=16)`** | **17.02** | **1.28** | **23.28** | **39.06** | 23.0t | **96.1%** | 4.07 |
| **`M=16 + CoarseOOP (th=0.35, W=16)`** | **17.16** | **0.92** | **23.09** | **38.10** | 25.5t | 85.6% | **3.12** |
| `M=16 + FineOOP (raw softmax tail)`* | 17.15 | 14.17* | **22.78** | **37.18** | **9.7t** | **100%** | 15.23* |

*\*Note on `FineOOP`: summing raw softmax tails across all 16–24 unloaded experts over-triggered on pure text, yet demonstrated 6–9 token detection speed and actually beat `Static M=32`. Future engine refinement: replace raw softmax tail with `Top-K` miss rate across MoE layers (or cascade `FineOOP` alarm → `CoarseOOP` confirmation).*

---

## 3. Architecture Idea (Beta PoC Verified at 20M!): Jointly Trained Loss-Aware `SwitchGateHead`

### Why Heuristics Are Not Enough
Heuristic probability thresholds (`CoarseOOP` / `FineOOP`) cannot distinguish a **harmless brief cross-domain insertion** (e.g. `"вызови print('ok') и проверь"` inside Russian prose, where the shared + loaded experts handle it with `ΔCE ≈ 0`) from a **true sustained domain shift** where staying on old columns severely degrades loss.

### Unified Design: Router + Cost-Aware `SwitchGateHead`
Because the detector must know *which expert specializes in what* and *which experts are currently loaded*, we attach a tiny **`SwitchGateHead` (~28K params)** directly on top of `CoarseRouter`, fed with:
- `CoarseRouter`'s own pooled window representation (`pooled`),
- `CoarseRouter`'s current probabilities `p_t` split by the **currently loaded column mask** (`in_pool` vs `out_of_pool` Top-$M$ scores + gap & coverage stats).

### Exact Differentiable Training Objective: Counterfactual Loss-Gain (Zero RL, Zero Domain Labels!)
At a mid-sequence chunk boundary $t$, run the next chunk under both `keep` ($M_{\text{old}}$, `no_grad`) and `switch` ($M_{\text{new}}$) to obtain the exact counterfactual loss reduction $\Delta \mathcal{L} = \mathcal{L}_{\text{keep}} - \mathcal{L}_{\text{switch}}$, and train the switch probability $g_t \in (0, 1)$ directly against an explicit I/O cost tariff $\lambda_{\text{io}}$ (in nats of cross-entropy):

$$\mathcal{L}_{\text{gate}} = g_t \cdot \Big(\lambda_{\text{io}} - \text{sg}\big(\mathcal{L}_{\text{keep}} - \mathcal{L}_{\text{switch}}\big)\Big)$$

- Optimal solution: $g_t \to 1$ **if and only if** staying on old experts would increase CE loss by more than $\lambda_{\text{io}}$ nats (e.g. $\lambda_{\text{io}} = 0.12 \approx +12.7\%$ PPL); otherwise $g_t \to 0$.
- `stop_gradient` (`sg`) prevents the backbone from colluding to game the gate.

### Verified 20M Joint-Training Proof-of-Concept ([beta/exp_20m_loss_aware_switch.py](beta/exp_20m_loss_aware_switch.py))
Trained from scratch on the 4-domain corpus (`EN / RU / CODE / MATH`, `20.46M` total / `8.07M` active, `E=16, M=4, K=2`, `SwitchGateHead = 27.7K` params, `1,400` steps, **2.5 min on RTX 4060**, $\lambda_{\text{io}} = 0.12$). Evaluated on 3 held-out regimes (`360` seqs each), including a **causal 8-token foreign-insert trap** (`[0..127] A + [128..135] B + [136..255] A`, checked at `t=144`):

- **Vertical Specialization Fully Preserved:** `Val PPL = 90.15`, **`16/16` alive**, **`Purity = 0.628`**, **`BEST-4 (−75% prune) = −0.39%`**, **`WORST-4 (anti-prune) = +22.0%`**.
- **True Mean Loss Gain $\Delta\mathcal{L}$:** Pure `+0.0020` | **Trap `−0.0176`** *(switching hurts!)* | Real Switch **`+0.1607`**.

| Policy (`λ_io = 0.12`) | Pure Trig | **Trap Trig (8-tok insert)** | Real Switch Trig | Real Switch PPL | **Mixed Cost (`CE + λ·trig`) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Static M=4` (never switch) | 0.0% | 0.0% | 0.0% | 112.91 | 4.5970 |
| `Always Switch (100%)` | 100.0% | 100.0% | 100.0% | 96.15 | 4.6634 |
| `Heuristic CoarseOOP (>=0.50)` | 56.7% | **78.6%** | 97.5% | 96.22 | 4.6336 |
| `Heuristic CoarseOOP (>=0.75)` | 15.0% | **32.8%** | 86.9% | 97.00 | 4.5977 |
| **`Learned SwitchGate (27.7K)`** | **0.8%** | **1.1%** | **38.6%** | **101.41** | **`4.5757`** |
| *`Oracle (true ΔL > 0.12)`* | *1.4%* | *1.1%* | *49.7%* | *98.17* | *`4.5670`* |

**Takeaway:** Both heuristic thresholds were baited by the 8-token insert trap (`32.8%–78.6%` false switches) and scored *worse* on total cost than never switching (`4.5977` vs `4.5970`). The jointly trained `SwitchGateHead` matched the Oracle's false-positive rate (`1.1%` vs `1.1%` on the trap — **30× fewer false alarms than heuristic**), fired on **78% of oracle-profitable switches** (`38.6% / 49.7%`), and closed **71% of the total-cost gap to the theoretical Oracle** (`4.5970 → 4.5757` vs `4.5670`).

![20M Joint CoarseRouter & Loss-Aware SwitchGate Heatmaps](beta/results_20m_switch/heatmap_20m_switch.png)

*Panel A confirms crisp block-diagonal vertical specialization (`EN: C9/C10`, `RU: C4/C5`, `CODE: C8/C7`, `MATH: C1/C15`) survives joint `SwitchGate` training intact. Panels B & C show that `SwitchGate` learns the asymmetric economic map of domain transitions: firing `98–100%` on high-loss shifts (`→RU`, `ΔL = +0.37..+0.41`), `45–57%` near the `λ_io = 0.12` boundary (`→CODE`, `ΔL = +0.11..+0.13`), and staying nearly silent (`0–3%`) on same-domain continuations and low-penalty shifts (`→EN`, `ΔL < 0.12`).*

---

## 4. Next Steps When Scaling Up (Post-Beta)

1. **Tier-Aware Switch Threshold ($\lambda_{\text{ram}} < \lambda_{\text{ssd}}$):** Use a lower firing threshold when the target column is already warm in Host RAM (~20–80 ms PCIe) and a strict higher threshold when it must be fetched cold from SSD (~500–1,000 ms), preventing SSD stalls on marginal shifts.
2. **Dual-Horizon RAM Prefetch Head:** Train an auxiliary multi-label head at prefill (self-supervised from the union of columns active across all future chunks of the training sequence) so the RAM pool preloads *upcoming* domains even before explicit keywords appear.
3. **Async `SSD → RAM` Background Prefetch (Zero Hard Freeze):** When `SwitchGateHead` approaches its firing threshold (e.g., `g_t ∈ [0.35, 0.70]`) and a needed column is cold on SSD, start non-blocking `SSD → RAM` reads in the background while continuing decode on the currently loaded `VRAM+RAM` pool, activating the new column as soon as I/O finishes.
4. **Engine Integration in `infer.py`:** Add `--adaptive-m`, `--vram-cols / --ram-cols` hybrid GPU+CPU execution, Host RAM LRU across turns, and live `VRAM / RAM / SSD` indicators in the Terminal Expert HUD.
