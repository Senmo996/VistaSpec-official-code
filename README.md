<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/vistaspec-logo-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/vistaspec-logo.png" />
    <img src="assets/vistaspec-logo.png" width="380" alt="VistaSpec" />
  </picture>
</p>

<h3>Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents</h3>

<p>
  <strong>Hengjie Zhu</strong>, Bo Wang, Dayan Wu, Xinze Liu, Peng Xu, Peng Fu, Zheng Lin, Weiping Wang
</p>

<p>
  <a href="https://arxiv.org/abs/2612.14598">
    <img src="https://img.shields.io/badge/arXiv-2612.14598-B31B1B?style=for-the-badge" alt="arXiv 2612.14598" />
  </a>
  <a href="https://huggingface.co/HengjieZhu/VistaSpec">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-VistaSpec%20Checkpoints-FFD21E?style=for-the-badge" alt="Hugging Face VistaSpec Checkpoints" />
  </a>
  <img src="https://img.shields.io/badge/Speedup-Up%20to%205.79%C3%97%20Lossless-10B981?style=for-the-badge" alt="Up to 5.79x Lossless Speedup" />
  <img src="https://img.shields.io/badge/Draft%20KV-%E2%88%9290%25%20to%20%E2%88%9292%25-0EA5E9?style=for-the-badge" alt="Draft KV Reduction" />
  <img src="https://img.shields.io/badge/Models-Qwen2.5--VL%20%C2%B7%20Qwen3--VL%20%C2%B7%20Gemma%204%20%C2%B7%20Qwen3.5-1E293B?style=for-the-badge" alt="Target Models" />
  <img src="https://img.shields.io/badge/Drafters-HiViS%20%C2%B7%20MSD%20%C2%B7%20EAGLE--3%20%C2%B7%20DFlash%20%C2%B7%20MMFlash-F59E0B?style=for-the-badge" alt="Drafters" />
</p>

<p>
  <a href="#live-demo"><strong>Live Demo</strong></a> &nbsp;·&nbsp;
  <a href="#highlights"><strong>Highlights</strong></a> &nbsp;·&nbsp;
  <a href="#method"><strong>Method</strong></a> &nbsp;·&nbsp;
  <a href="#results"><strong>Results</strong></a> &nbsp;·&nbsp;
  <a href="#structure"><strong>Repo Structure</strong></a> &nbsp;·&nbsp;
  <a href="#checkpoints"><strong>Checkpoints</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start"><strong>Quick Start</strong></a> &nbsp;·&nbsp;
  <a href="#citation"><strong>Citation</strong></a>
</p>

</div>

---

<a id="live-demo"></a>

## 🎬 Live 5-Way Demo

> **Synchronized real-GPU decode comparison on Gemma 4 12B** across a solved **40-turn** BALROG MiniHack `CorridorBattle` trajectory (`34,000` peak context tokens, `3,833` generated tokens). Every frame, token burst, and environment transition is driven strictly by real per-cycle CUDA timestamps—zero synthetic pacing.

<div align="center">

<a href="assets/ReTurn-Demo-Gemma4-CorridorBattle.mp4">
  <img src="assets/return-demo-preview.gif" width="96%" alt="VistaSpec 5-Way Synchronized Speculative Decoding Demo on Gemma 4 12B (BALROG MiniHack CorridorBattle, 40 Turns)" />
</a>

<br />

<p>
  <a href="assets/ReTurn-Demo-Gemma4-CorridorBattle.mp4">
    <img src="https://img.shields.io/badge/%E2%96%B6%20Watch%20Full%201080p%20HD%20MP4-CorridorBattle%20(40%20Turns%20%C2%B7%203.0%C3%97)-10B981?style=for-the-badge" alt="Watch 1080p HD CorridorBattle MP4" />
  </a>
</p>

</div>

### Real-GPU Trace Summary (`Gemma 4 12B` · `CorridorBattle-Dark`, 40 Turns, Peak Context `34,000`)

| Method | Drafter Type | Total Decode Time | Throughput | Overall Speedup | Peak Draft KV | Action Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Autoregressive** | Baseline | `317.4 s` | `12.1 tok/s` | `1.00×` | — | `40/40 (100%)` |
| **Native EAGLE-3** | Chain (Full KV) | `149.4 s` | `25.5 tok/s` | `2.12×` | `34,000` | `38/40 (95%)` |
| **EAGLE-3 + VistaSpec (Ours)** | **Chain + VistaSpec** | **`112.1 s`** | **`34.1 tok/s`** | **`2.83×` (+33.5%)** | **`2,716 (−92.0%)`** | **`40/40 (100%)`** |
| **Native DFlash** | Block (Full KV) | `112.4 s` | `34.0 tok/s` | `2.82×` | `34,000` | `38/40 (95%)` |
| **DFlash + VistaSpec (Ours)** | **Block + VistaSpec** | **`96.3 s`** | **`39.3 tok/s`** | **`3.30×` (+17.0%)** | **`2,716 (−92.0%)`** | **`39/40 (98%)`** |

> [!TIP]
> **Watch the long-horizon divergence in action:** In late turns (`Turns 35–39`, `30k–33k` context), **VistaSpec** pushes chain-based `EAGLE-3` up to **`4.85×–4.96×`** (overtaking full-KV `Native DFlash` overall!) and `DFlash + VistaSpec` up to **`4.99×–5.01×`**, saving **221 seconds** over autoregressive decoding on a single quest.

---

<a id="highlights"></a>

## ✨ Key Highlights

> [!IMPORTANT]
> **Why existing speculative decoding degrades in multimodal agents:** Across **600 held-out long-horizon trajectories** (`50–64` turns, contexts growing from `2.2k` to `40k+` tokens), native speculative decoding suffers steady speedup erosion—some drafters even fall *below `1.0×` autoregressive parity* (`0.75×–0.85×`). VistaSpec diagnoses and eliminates both root causes **without modifying target or drafter weights**.

1. **Dual Root-Cause Diagnosis**:
   - **Drafter KV Bloat & Attention Dilution**: Unpruned multi-turn images and text cause linear per-cycle drafter latency growth and dilute attention mass away from recent turns.
   - **Cross-Turn Visual Feature Shift**: Even after pruning old turns from the drafter, the *full-history target model* still attends to earlier images, shifting hidden states $h_t$ relative to what the compacted drafter expects and flipping narrow logit margins.
2. **Turn-Aware Context Compaction ($O(1)$ Overhead)**:
   - Retains the system prompt, the most recent $K$ complete interaction turns, and the current multimodal observation inside the drafter KV cache, with **gap-free contiguous positions** $0, 1, \dots, L_K - 1$—cutting peak drafter KV by **89.7%–92.0%** with zero attention-score tracking overhead.
3. **Visually Gated Feature Rectification**:
   - A lightweight **rank-64 residual adapter** (`0.47M–0.53M` parameters) gated by the target's standardized hidden-history image/text attention log-masses $z$, trained offline with **multi-depth / parallel-block cross-entropy** while keeping both target and drafter weights completely frozen.
   - Both raw hidden-history attention masses equal zero identically when no history is hidden—preserving single-turn VQA (`ScienceQA`, `AI2D`) performance with zero degradation.
4. **Universal Lossless Acceleration**:
   - Because VistaSpec modifies only drafter inputs while the target model verifies every candidate under the full multimodal history $x_T$, greedy verification remains **strictly token-for-token lossless** across all evaluated target architectures and drafters.

---

<a id="method"></a>

## 🔬 Problem & Method

### 1. Problem Overview & VistaSpec Solution

<div align="center">
  <img src="assets/figures/fig1-intro-teaser.png" width="520" alt="VistaSpec problem overview, speedup erosion across agent turns, and compaction plus rectification solution" />
  <p><sub><strong>Figure 1.</strong> <strong>(a) Current Paradigm:</strong> standard multi-turn speculative decoding carries an unpruned draft KV cache with rotary gaps while reading past-image-shifted target features. <strong>(b) Problem:</strong> across 50 held-out trajectories per benchmark on Qwen2.5-VL-7B, native MSD falls below 1× parity on 3/4 tasks in late turns and native HiViS drops 47% to 1.14×. <strong>(c) Our Solution:</strong> VistaSpec compacts recent turns contiguously (<em>K</em> = 2) and gates feature rectification on omitted-history attention <em>z</em>, verifying losslessly against the full trajectory.</sub></p>
</div>

### 2. VistaSpec Architecture

<div align="center">
  <img src="assets/figures/fig5-method-overview.png" width="98%" alt="VistaSpec Architecture Overview across chain, tree, and parallel block drafters" />
  <p><sub><strong>Figure 2.</strong> End-to-end <strong>VistaSpec</strong> pipeline across chain, tree, and parallel block drafters. The frozen target model (snowflake) always prefills and verifies against the complete multimodal history <em>x</em><sub><em>T</em></sub>, exposing target features <em>h</em><sub><em>t</em></sub> and hidden-history attention log-masses <em>z</em>. <strong>(a)</strong> Visually gated feature rectification trains only a lightweight rank-64 residual adapter <em>r</em>(<em>h</em><sub><em>t</em></sub>, <em>z</em>) (flame) under multi-step cross-entropy ℒ<sub>CE</sub>. <strong>(b)</strong> Turn-aware context compaction prunes older turns into a gap-free contiguous cache <em>C</em><sub><em>K</em></sub> at positions 0, …, <em>L</em><sub><em>K</em></sub> − 1 for frozen chain, tree, or block drafters while keeping verified output <em>y</em><sub><em>t</em></sub> strictly lossless.</sub></p>
</div>

| Component | Target Bottleneck | Mechanism | Key Property |
| :--- | :--- | :--- | :--- |
| **3.1 Turn-Aware Context Compaction** | Linear KV latency & attention dilution | Prune turns $1 \dots T-K-1$ from draft KV; reassign contiguous positions $0 \dots L_K - 1$ | $O(1)$ boundary slicing; **−90% Draft KV**; zero score tracking |
| **3.2 Visually Gated Feature Rectification** | Cross-turn target-to-drafter feature shift | Rank-64 residual $r_\theta(h_t, z) = U(g(z) \odot V\,\mathrm{LN}(h_t)) + g_0(z)\,c$, $\tilde{h}_t = h_t - r_\theta(h_t, z)$, trained with multi-depth / block CE | `0.47M–0.53M` params; frozen target & drafter; **zero-mass safe** on single-turn VQA |

---

<a id="results"></a>

## 📊 Benchmark Results

### Main Results Across 3 Target Architectures, 5 Drafters & 4 Agent Benchmarks

> Evaluated over **50 held-out trajectories (400 stratified requests per pair)** across **BALROG**, **VAGEN Sokoban**, **Crafter**, and **OSWorld-Verified** (`K = 2` for full-attention drafters and `K = 8` for 4k sliding-window Qwen3.5 DFlash; cells show `Accepted Length / Decode Speedup`, baseline shows `AR tok/s / 1.00×`, bold marks the higher metric per pair).

| Target Model & Method | BALROG subset | VAGEN Sokoban | Crafter | OSWorld-Verified |
| :--- | :---: | :---: | :---: | :---: |
| ***Qwen2.5-VL-7B*** | | | | |
| Autoregressive | `8.84 tok/s / 1.00×` | `6.67 tok/s / 1.00×` | `7.76 tok/s / 1.00×` | `8.22 tok/s / 1.00×` |
| HiViS | `3.42 / 1.42×` | `2.83 / 1.31×` | `2.91 / 1.22×` | `2.73 / 1.42×` |
| **HiViS + VistaSpec** | **`5.40 / 2.63×`** | **`5.34 / 2.58×`** | **`5.50 / 2.65×`** | **`5.18 / 2.66×`** |
| MSD | `2.23 / 1.03×` | `1.48 / 0.83×` | `1.72 / 0.87×` | `1.99 / 1.13×` |
| **MSD + VistaSpec** | **`4.84 / 2.27×`** | **`4.92 / 2.37×`** | **`5.31 / 2.55×`** | **`4.87 / 2.51×`** |
| ***Gemma 4 12B*** | | | | |
| Autoregressive | `11.90 tok/s / 1.00×` | `11.49 tok/s / 1.00×` | `11.30 tok/s / 1.00×` | `11.87 tok/s / 1.00×` |
| EAGLE-3 | `5.68 / 2.25×` | **`5.85`** / `2.23×` | `5.85 / 1.84×` | **`3.62`** / `2.40×` |
| **EAGLE-3 + VistaSpec** | **`5.86 / 4.47×`** | `5.69` / **`4.33×`** | **`5.89 / 4.21×`** | `3.32` / **`2.67×`** |
| DFlash | `5.44 / 4.39×` | `5.29 / 4.10×` | `5.20 / 3.79×` | **`3.28`** / `3.14×` |
| **DFlash + VistaSpec** | **`5.77 / 5.79×`** | **`5.70 / 5.70×`** | **`5.70 / 5.34×`** | `2.83` / **`3.30×`** |
| ***Qwen3.5-9B*** | | | | |
| Autoregressive | `11.68 tok/s / 1.00×` | `9.01 tok/s / 1.00×` | `9.73 tok/s / 1.00×` | `10.36 tok/s / 1.00×` |
| EAGLE-3 | **`6.07`** / `2.42×` | **`5.50 / 2.18×`** | **`5.36`** / `1.89×` | **`4.91`** / `1.92×` |
| **EAGLE-3 + VistaSpec** | `6.05` / **`2.84×`** | `4.53 / 2.07×`* | `5.29` / **`2.53×`** | `4.76` / **`2.13×`** |
| DFlash | **`13.56`** / `4.99×` | **`11.51`** / `4.34×` | `11.00 / 3.69×` | `10.06 / 3.50×` |
| **DFlash + VistaSpec** | `13.53` / **`5.52×`** | `11.22` / **`4.65×`** | **`11.26 / 4.38×`** | **`10.07 / 3.94×`** |
| MMFlash | `7.69 / 2.11×` | `5.77 / 1.70×` | `5.82 / 1.65×` | `5.77 / 1.63×` |
| **MMFlash + VistaSpec** | **`12.22 / 4.52×`** | **`6.29 / 2.35×`**\* | **`9.47 / 3.54×`** | **`8.17 / 2.92×`** |

<sub>*On Qwen3.5-9B Sokoban, expanding retention to cover 3–7-turn repeats lifts <strong>MMFlash + VistaSpec</strong> (<em>K</em>=4) to <strong><code>9.27 / 3.43×</code></strong> and <strong>EAGLE-3 + VistaSpec</strong> (<em>K</em>=8) to <strong><code>5.69 / 2.84×</code></strong>; DFlash uses <em>K</em>=8 aligned to its 4,096-token sliding window across all four benchmarks, beating native decode speedup on <strong>27 of 28</strong> pairs overall.</sub>

### Sustained Late-Horizon Speedup Recovery

<div align="center">
  <img src="assets/figures/fig6-turn-curve-return.png" width="94%" alt="Turn-by-turn decode speedup before and after VistaSpec across four benchmarks" />
  <p><sub><strong>Figure 3.</strong> Trajectory decode speedup across eight depth strata before (dashed) and after <strong>VistaSpec</strong> (solid). While native drafters steadily erode over long horizons, VistaSpec sustains <strong>2.40×–5.61×</strong> speedups all the way to episode completion.</sub></p>
</div>

<details>
<summary><strong>📋 Equal-Budget Drafter-Side KV Compression Baselines (StreamingLLM, H2O, SnapKV, DLite vs. VistaSpec)</strong></summary>

<br />

Averaged across all 4 benchmarks on **Qwen2.5-VL-7B + HiViS** (96 stratified held-out requests, identical per-request draft KV budget $L_K = 1,312$ with contiguous positions and zero scoring overhead):

| Policy | Draft KV | Acc. Len. | Decode Speedup |
| :--- | :---: | :---: | :---: |
| Native HiViS (Full History) | `12,721` | `3.11` | `1.43×` |
| DLite-style ($K = 0$) | `598` | `2.24` | `1.38×` |
| StreamingLLM-style | `1,312` | `4.55` | `2.32×` |
| H2O-style | `1,312` | `4.63` | `2.35×` |
| SnapKV-style | `1,312` | `4.01` | `2.10×` |
| VistaSpec Compaction ($K = 2$) | `1,312` | `4.59` | `2.33×` |
| **Full VistaSpec (Ours)** | **`1,312 (−89.7%)`** | **`5.34`** | **`2.63×`** |

</details>

<details>
<summary><strong>🧪 Progressive Ablation, Zero-Shot LOBO Generalization & Single-Turn VQA Safety</strong></summary>

<br />

Progressive ablation on **Qwen2.5-VL-7B + HiViS** (24 tasks, 760 requests):

| Variant | BALROG subset | VAGEN Sokoban | Crafter | OSWorld-Verified |
| :--- | :---: | :---: | :---: | :---: |
| Native HiViS | `4.39 / 1.89×` | `2.74 / 1.29×` | `2.98 / 1.23×` | `2.74 / 1.43×` |
| + Turn-aware pruning | `4.97 / 2.51×` | `3.66 / 1.91×` | `4.08 / 2.08×` | `4.26 / 2.23×` |
| + Turn-aware context compaction | `5.07 / 2.57×` | `3.98 / 2.04×` | `4.64 / 2.32×` | `4.84 / 2.50×` |
| + Feature rectifier (MSE fit) | `5.20 / 2.62×` | `4.42 / 2.23×` | `4.71 / 2.36×` | `4.82 / 2.50×` |
| + Feature rectifier (single-depth CE) | `4.81 / 2.46×` | `4.53 / 2.29×` | `4.36 / 2.20×` | `4.96 / 2.55×` |
| **+ Feature rectifier (VistaSpec multi-depth CE)** | **`5.57 / 2.78×`** | **`5.26 / 2.55×`** | **`5.53 / 2.66×`** | **`5.19 / 2.66×`** |

<div align="center">
  <img src="assets/figures/fig7-rectifier-depth-lobo.png" width="540" alt="Multi-depth survival, LOBO zero-shot generalization, and single-turn VQA safety" />
  <p><sub><strong>Figure 4.</strong> (a) Multi-depth CE sustains draft survival through depths 1–6 over 760 requests. (b) Four-fold leave-one-benchmark-out (LOBO) zero-shot generalization and 200-request single-turn VQA (ScienceQA / AI2D) safety.</sub></p>
</div>

</details>

<details>
<summary><strong>🪟 Architecture & Sliding-Window Horizon Trade-Offs (Qwen3.5-9B)</strong></summary>

<br />

<div align="center">
  <img src="assets/figures/fig8-qwen35-horizon.png" width="580" alt="Qwen3.5-9B compaction window K trade-offs across MMFlash, DFlash, and EAGLE-3" />
  <p><sub><strong>Figure 5.</strong> Full-attention drafters (MMFlash, HiViS, MSD, Gemma EAGLE-3/DFlash) peak at <em>K</em> = 2–4, whereas sliding-window drafters (Qwen3.5 DFlash with 4,096-token local windows) benefit from aligning <em>K</em> with the window span (<em>K</em> = 8).</sub></p>
</div>

</details>

---

<a id="structure"></a>

## 📁 Repository Structure

```text
VistaSpec-official-code/
├── assets/                       # Logo, demo video (1080p MP4), GIF preview & paper figures
│   ├── vistaspec-logo.png
│   ├── vistaspec-logo-dark.png
│   ├── ReTurn-Demo-Gemma4-CorridorBattle.mp4
│   ├── return-demo-preview.gif
│   └── figures/                  # Publication figures (teaser, architecture, turn curves, ablations)
├── sdbench/                      # Unified speculative decoding engine, backends & agent controllers
│   ├── backends/                 # Qwen2.5-VL (HiViS/MSD), Qwen3-VL, Gemma 4, Qwen3.5 + VistaSpec
│   ├── balrog_games.py           # BALROG (BabyAI, Baba Is You, MiniHack, Crafter) adapter
│   ├── sokoban_agent.py          # VAGEN FrozenSokoban multi-turn environment controller
│   └── osworld_replay.py         # OSWorld-Verified replay benchmark loader
├── scripts/
│   ├── method/                   # VistaSpec compaction, rectifier training, formal evals & demo recorders
│   └── cause_analysis/           # Root-cause probing (attention dilution, feature shift, position gaps)
├── configs/                      # Frozen benchmark profiles and model evaluation configs
├── repro/                        # Pinned dependency locks and upstream drafter patches
├── models/manifest.json          # Upstream target & drafter model revisions (weights on Hugging Face)
├── third_party/manifest.json     # Upstream speculative decoding repository revisions
└── tests/                        # Unit tests for lossless rollback caches, compaction & rectifiers
```

---

<a id="checkpoints"></a>

## 🤗 Pretrained Rectifier Checkpoints

All **8 official main-table visually gated rank-64 feature rectifier checkpoints** (`0.47M–0.53M` parameters each, `16.2 MB` total, SHA-256 verified) are hosted on Hugging Face at **[`HengjieZhu/VistaSpec`](https://huggingface.co/HengjieZhu/VistaSpec)**:

| Target Model | Drafter | Checkpoint Path on [`HengjieZhu/VistaSpec`](https://huggingface.co/HengjieZhu/VistaSpec) | Params (Size) |
| :--- | :--- | :--- | :---: |
| `Qwen/Qwen2.5-VL-7B-Instruct` | `HiViS` | `qwen2.5-vl-7b/hivis/visual-rectifier.pt` | `466K` (1.87 MB) |
| `Qwen/Qwen2.5-VL-7B-Instruct` | `MSD` | `qwen2.5-vl-7b/msd/visual-rectifier.pt` | `466K` (1.87 MB) |
| `Qwen/Qwen3-VL-8B-Instruct` | `EAGLE-3 (MNN)` | `qwen3-vl-8b/eagle3-mnn/visual-rectifier.pt` | `533K` (2.14 MB) |
| `google/gemma-4-12B-it` | `EAGLE-3` | `gemma-4-12b-it/eagle3/visual-rectifier.pt` | `496K` (1.99 MB) |
| `google/gemma-4-12B-it` | `DFlash` | `gemma-4-12b-it/dflash/visual-rectifier.pt` | `496K` (1.99 MB) |
| `Qwen/Qwen3.5-9B` | `EAGLE-3` | `qwen3.5-9b/eagle3/visual-rectifier.pt` | `530K` (2.12 MB) |
| `Qwen/Qwen3.5-9B` | `DFlash` | `qwen3.5-9b/dflash/visual-rectifier.pt` | `530K` (2.12 MB) |
| `Qwen/Qwen3.5-9B` | `MMFlash` | `qwen3.5-9b/mmflash/visual-rectifier.pt` | `530K` (2.12 MB) |

```python
from huggingface_hub import hf_hub_download, snapshot_download

# Download a single rectifier checkpoint
ckpt_path = hf_hub_download(
    repo_id="HengjieZhu/VistaSpec",
    filename="gemma-4-12b-it/dflash/visual-rectifier.pt",
)

# Or download all 8 main-table checkpoints + manifest.json
local_dir = snapshot_download(repo_id="HengjieZhu/VistaSpec")
```

---

<a id="quick-start"></a>

## 🚀 Quick Start

### 1. Environment & Resource Pinning
Dependency locks and upstream drafter patches are pinned under [`repro/`](repro/), upstream codebase revisions in [`third_party/manifest.json`](third_party/manifest.json), and base target/drafter model revisions in [`models/manifest.json`](models/manifest.json). Pretrained VistaSpec rectifier checkpoints are hosted at [`HengjieZhu/VistaSpec`](https://huggingface.co/HengjieZhu/VistaSpec).

```bash
# Run unit tests for VistaSpec compaction, rollback KV cache, and rectifier math
pytest tests/
```

### 2. Run Main VistaSpec Benchmarks

```bash
# Qwen2.5-VL-7B + HiViS: Equal-budget KV compression baselines (DLite, StreamingLLM, H2O, SnapKV vs VistaSpec)
python scripts/method/qwen25_kv_baselines_eval.py --help

# Gemma 4 12B (AR / EAGLE-3 / EAGLE-3+VistaSpec / DFlash / DFlash+VistaSpec): Temperature & batch evaluation
python scripts/method/gemma_batch_temp_eval.py --help

# Qwen3.5-9B (EAGLE-3 / DFlash / MMFlash + VistaSpec): Horizon & compaction sweep
python scripts/method/qwen35_main.py --help
```

### 3. Record Real-GPU 5-Way Demo Traces

```bash
# Live BALROG rollout + 5-way exact per-cycle GPU trace recording on Gemma 4 12B
python scripts/method/gemma_balrog_demo.py --mode record --episode-dir <EPISODE_DIR> --out-dir <OUT_DIR>
python scripts/method/gemma_balrog_demo.py --mode merge  --episode-dir <EPISODE_DIR> --out-dir <OUT_DIR>
```

---

<a id="citation"></a>

## 📖 Citation

If you find **VistaSpec** useful in your research, please consider citing our work:

```bibtex
@misc{zhu2026vistaspecpreventingspeculativedecoding,
  title         = {VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents},
  author        = {Hengjie Zhu and Bo Wang and Dayan Wu and Xinze Liu and Peng Xu and Peng Fu and Zheng Lin and Weiping Wang},
  year          = {2026},
  eprint        = {2612.14598},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.14598},
}
```

## 🙏 Acknowledgments

This project builds upon open-source multimodal agent environments (**BALROG**, **VAGEN**, **Crafter**, **OSWorld**, **ScienceQA**, **AI2D**) and speculative decoding frameworks (**EAGLE-3**, **DFlash**, **HiViS**, **MSD**, **MMFlash**), along with **Qwen2.5-VL**, **Gemma 4**, and **Qwen3.5**. Upstream models, datasets, and third-party libraries remain subject to their respective licenses.
