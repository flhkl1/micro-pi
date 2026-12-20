# `micro_pi` — The $\pi_1$ Recipe from Scratch in Pure PyTorch

`micro_pi` is a minimal (~1.55M–2.00M parameter), pure-PyTorch implementation of Physical Intelligence's [$\pi_1$](https://www.pi.website/pi1) **action-native** vision-language-action (VLA) recipe inside a fast vectorized 2D tabletop world. A scratch `ViT` (`d_vit=96`) feeds three Mixture-of-Transformers towers—a Prefix-LM `BackboneLM` (`d_model=128`), a flow-matching action/future-video `GenerationExpert` (`d_expert=96`), and a distributional C51 `ValueExpert` (`d_value=96`)—that have **separate weights trained simultaneously** in a single joint pretraining loop. Built as a calibrated, falsifiable closed-loop probe, `micro_pi` isolates *why* each $\pi_1$ mechanism works at ~2M scale on 60%-flawed demonstrations where behavior cloning fails.

> *Independent learning project, not affiliated with Physical Intelligence. MIT Licensed.*

![micro_pi demo](assets/demo.gif)
*6 unpicked episodes (`seed=7`; top: seen instructions, bottom: zero-shot held-out instructions) — **6/6 solved** in 28–43 steps by our 2.00M-parameter 3-tower $\pi_1$ (`q = 0.90`) trained on 60%-flawed mixed demos (40% `good`, 15% each `slow`, `wander`, `fumble`, `wrong`).*

## Quickstart & Repository Map

```bash
uv venv && source .venv/bin/activate && uv pip install "torch>=2.4" pillow pytest matplotlib jupyter
pytest -q && python main.py test
python main.py train --value --reasoning --video --multiview --visual-mem --aux-grounding --optimizer muon --q-mode weighted --solver euler
python main.py play --ckpt checkpoints/micro_pi.pt && python main.py sweep --ckpt checkpoints/micro_pi.pt
python main.py ablate --steps 3000 --seeds 0 1 2 --csv results.csv
```

```text
model/
  config.py   ModelConfig & TrainConfig (128/96 MoT widths, shared 4x32 heads, ablation switches)
  block.py    Pre-RMSNorm SwiGLU block, QK-Norm + learnable temp, 1D/2D Axial RoPE, adaLN-Zero
  vit.py      Scratch ViT: pixel centering, CoordConv, ConvStem, 2D spatial-softmax keypoints, RoboViT aux
  llm.py      Prefix-LM BackboneLM over [images, proprio, prompt, (q), (task/motion reasoning), answer]
  expert.py   MicroPi, insulated action + asymmetric future-video GenerationExpert, tiered C51 ValueExpert
  world.py    Batched 2D tabletop physics, wrist/memory cameras, 5-mode flawed teacher, 7-cat VLM tasks
  train.py    Spectral-muP MuonWithAuxAdam, HL-Gauss, C51 Bellman TD, unbiased superlevel q, eval & tests
main.py                       CLI entrypoint (test | train | play | sweep | ablate)
1_learn_micro_pi.ipynb        First-principles guide (preserves & completes the SO(2)^(d/2) Lie group -> RoPE derivation)
2_benchmark_and_ablate.ipynb  Multi-seed calibration, q-sweep, 7-category VLM benchmark & results.csv suite
```

## Architecture & First-Principles Design Decisions

```text
  Overhead / Wrist / t-4 Views      [images | proprio | prompt] ──► [q] ──► [task + motion reasoning] ──► [64-bin answer]
               │                                 │                                      │
     ┌─────────▼─────────┐             ┌─────────▼──────────────────────────────────────▼─────────┐
     │    Scratch ViT    │ ──16 kps──► │             Prefix-LM BackboneLM (d = 128)               │ ──► Text / VQA / HL-Gauss
     │     (d = 96)      │  per view   └─────────────┬──────────────────────────────┬─────────────┘
     └───────────────────┘        detached KV [:n_val_prefix]        detached KV [:n_act_prefix]
                                       ┌─────────────▼────────────┐   ┌─────────────▼────────────────┐
                                       │   ValueExpert (d = 96)   │   │  GenerationExpert (d = 96)   │
                                       │ Tiered [V, a_{1:H}, Q]   │   │  Action + 8x8x2 Video Flow   │
                                       │ 51-bin C51 Bellman -> q  │   │  Asymmetric action-/->video  │
                                       └──────────────────────────┘   └──────────────────────────────┘
```

Every non-obvious choice was derived **pre-hoc** from an analytical bottleneck before 3,000-step controlled verification:

| Mechanism (`model/`) | Pre-Hoc Mathematical / Optimization Necessity | Empirical Verification (`3,000` steps) |
|---|---|---|
| **Scratch ViT** (`Centering` + `CoordConv` + `ConvStem` + `2D RoPE` + `QK-Temp` + `Spatial-Softmax Lin/Fourier/Rel Keypoints` + Sec 3.1 `RoboViT` aux) | Uniform tabletop pixels (~88% background) collapse raw patch tokens to rank-1 DC bias, while QK-Norm caps attention logits at $\sqrt{d_h}$. Explicit $(u,v)$ grids, learnable post-QK log-scale, and differentiable 2D keypoint expectation preserve linear order (`left of`) and sub-patch location (`find`) at zero inference overhead. | Oracle seen control **`4.3% → 91.3%`** (`95.0%` held-out); `pointing` **`27.1% → 99.5%`**; `left of` **`50.8% → 97.3%`**. |
| **`Prefix-LM` + `HL-Gauss` 64-Bin Soft CE** ($\sigma = 0.75$, shared `4×32` heads) | Strict causal masking starves early visual tokens of prompt context; bidirectional `[images, state, prompt]` enables prompt-conditioned grounding, while truncated Gaussian bin targets encode ordinal locality instead of orthogonal one-hot classes. Matching `heads=4, head_dim=32` across `128`/`96` towers gives projection-free KV sharing. | Disabling discrete action-bin supervision collapses control **`91.3% → 4.3%`** and `pointing` **`99.5% → 67.3%`**. |
| **Spectral-$\mu$P `MuonWithAuxAdam` + WSD (`1-sqrt`) + Power-Warmup EMA** | Heterogeneous `128 / 96 / 384` projections learn at mismatched rates under scalar-LR AdamW. 5-step Newton-Schulz orthogonalization scaled by $\sqrt{d_{\text{out}}/d_{\text{in}}}$ equalizes RMS operator updates across rectangular towers, while $\beta(s)=\min(0.9985, 1-(1+s)^{-0.75})$ eliminates cold-init EMA drag. | Oracle seen / held-out: **`91.3% / 95.0%`** (`Muon+WSD`) vs **`57.3% / 53.7%`** (`AdamW+Cosine`) vs **`42.7% / 43.3%`** (`muP-AdamW+WSD`, `41.3%` Midpoint-4). |
| **`Euler-8` vs `Midpoint-4` Flow Solver** (equal `NFE = 8`) | Binary gripper transitions (`a_z > 0`) concentrate curvature near $\tau \to 1$. Coarse $\Delta\tau = 0.25$ midpoint predictors overshoot late-$\tau$ sign flips, whereas uniform $\Delta\tau = 0.125$ Euler steps resolve $\tau \in [0.75, 1)$ twice as finely. | `Euler-8` won **8/8** paired seen/held-out checks across all 4 Gate-1 runs (**`+1.3` to `+7.0` pts**; e.g. `89.0% → 91.3%` on `Muon`, `46.7% → 53.7%` on `AdamW`). |
| **Unbiased Superlevel / Importance-Weighted Advantage $q$** | Querying $q = x$ asks for the superlevel policy $p(a \mid s, q_{\text{raw}} \ge x)$. Naive $q_{\text{in}} \sim U(0, q_{\text{raw}})$ induces a $1/q_{\text{raw}}$ Bayes density penalty against optimal $q_{\text{raw}} \to 1$ chunks; weighting losses by $w = q_{\text{raw}}$ cancels $1/q_{\text{raw}}$ exactly (paired with a 15% $q=0$ BC anchor in `superlevel`). | Mixed-demo control without reasoning jumps **`18.0% → 64.7%`** seen (`61.3%` held-out; vs `14.0–15.3%` pure BC), reaching **`99.3% / 99.3%`** in full $\pi_1$. |

## Key Results

### 1. $\pi_1$ Fig. 17 Micro-Calibration (`mixed` demos, 60% flawed, 3,000 steps)

![Ablations](assets/ablations.png)

Every mechanism's directional gain over its ablation matches $\pi_1$ Fig. 17, breaking past the ~85% wrong-tray BC ceiling:

| Variant (`mixed` demos, 3,000 robot steps) | Params | Seen Success | Held-Out Success | Median Steps (Seen / Held-Out) |
|---|---:|---:|---:|---:|
| **Full $\pi_1$** (3 towers + reasoning + video + 3 views, `q = 0.90`) | 2.00M | **99.3%** | **99.3%** | **43 / 44** |
| **No Future Video** (`use_video=False`, `q = 0.90`) | 2.00M | 98.7% | 97.7% | 43 / 43 |
| **VLM-First, Then Actions** (1,500 VLM steps → matched 3,000 robot steps) | 2.00M | 96.0% | 97.0% | 43 / 43 |
| **No Advantage Conditioning** (`use_value=False`, reasoning + video + 3 views) | 1.56M | 88.3% | 87.0% | 46 / 46 |
| **No Task/Motion Reasoning** (`use_reasoning=False`, value + video + 3 views) | 2.00M | 10.0% | 9.0% | 57 / 64 |
| **Pure BC Baseline** (1 view, no value / reasoning / video; Midpoint-4 / Euler-8) | 1.55M | 14.0% / 15.3% | 12.3% / 13.7% | 62–65 / 73 |

### 2. Value Expert Calibration & `q`-Sweep (`assets/q_sweep.png`)

![q-sweep](assets/q_sweep.png)

`ValueExpert` (`w3_full_pi1_s0`) cleanly ranks all 5 teacher modes by 1-chunk advantage $A = \mathbb{E}[Q] - \mathbb{E}[V]$ and quantile $q$:

| Teacher Mode | Mix Share | Demo Solve % (Mean Len) | $\mathbb{E}[V(s)]$ | $\mathbb{E}[Q(s, a)]$ | Advantage $A$ | Mean Quantile $q$ |
|---|---:|---:|---:|---:|---:|---:|
| `good` (optimal direct) | 40% | 100.0% (45s) | 0.600 | 0.631 | **+0.031** | **0.611** |
| `fumble` (8% drop + re-grasp) | 15% | 100.0% (49s) | 0.607 | 0.632 | **+0.025** | 0.593 |
| `wander` (random waypoint detour) | 15% | 99.8% (80s) | 0.554 | 0.552 | -0.002 | 0.504 |
| `slow` (40% speed cap) | 15% | 96.8% (96s) | 0.585 | 0.557 | **-0.028** | 0.387 |
| `wrong` (opposite tray goal) | 15% | 0.0% (45s) | 0.274 | 0.191 | **-0.083** | 0.393 |

Without reasoning, importance-weighted advantage conditioning lifts mixed-demo control from **`14.0–15.3%`** (Pure BC) and **`18.0%`** (naive $U(0,q)$) to **`64.7%` seen / `61.3%` held-out**. On Full $\pi_1$, sweeping test-time `q` from `0.00` (BC) to `0.75–0.90` lifts seen success **`97.7% → 99.3%`** (`99.0% → 99.3%` held-out) while tightening median execution **`44 → 43` steps**:

| Test-Time Quantile `q` (Full $\pi_1$) | `0.00` (BC) | `0.25` | `0.50` | `0.75` | `0.90` | `0.95` |
|---|---:|---:|---:|---:|---:|---:|
| **Seen / Held-Out Success** | 97.7% / 99.0% | 98.0% / 99.0% | 99.0% / 99.0% | **99.3% / 99.3%** | **99.3% / 99.3%** | 99.0% / 99.3% |
| **Seen / Held-Out Median Steps** | 44 / 44 | 44 / 44 | 43 / 44 | **43 / 44** | **43 / 44** | 43 / 44 |

### 3. Core Architecture Ablations (`good` demos, 3,000 steps) & Non-Markovian Memory

| Ablation (`good` demos, 1.55M params) | Seen / Held-Out Control | Pointing (`2.5%`) | State (`54.2%`) | Spatial (`50.2%`) | Planning (`23.0%`) | Takeaway at 1.55M Scratch Scale |
|---|---:|---:|---:|---:|---:|---|
| **Oracle Baseline** | **91.3% / 95.0%** (42s) | 99.5% | 99.8% | **97.3%** | 100.0% | Single-view VLM + insulated action flow. |
| **No Action Bins** (`bins=False`) | **4.3% / 3.0%** (82s) | **67.3%** | 70.7% | 93.7% | 100.0% | Insulated backbone gets zero action gradient; control collapses. |
| **No VQA Co-Training** (`questions=False`) | **18.3% / 11.7%** (42s) | 0.0%* | 0.0%* | 0.0%* | 0.0%* | VQA grounds object-color KV features needed for zero-shot control. |
| **No Stage-1 Text Pretrain** (`pretrain=False`) | 95.3% / 96.3% (41s) | 100.0% | 99.3% | **77.3%** | 99.8% | Control holds in a 112-word vocab, but relational `left of` drops `-20.0` pts. |
| **No Knowledge Insulation** (`insulate=False`) | **98.7% / 99.0%** (40s) | 99.2% | 99.3% | 97.5% | 100.0% | **Honest scale effect:** scratch 2D models have no pretrained web VLM knowledge to protect, so flow gradients sharpen task KV features. |

*\*`No VQA` never sees question prompts during training (`0.0%` by construction).*

- **Non-Markovian Memory Tasks** (`"put red in left tray then move back to right tray"`, 2,000 steps): When a single frame cannot distinguish phase 1 from phase 2, refreshing **task-level** and **motion-level** + phase-memory reasoning boosts closed-loop success from **`21.5%` seen / `6.5%` held-out** (`53 / 66` steps) to **`57.0%` seen / `57.0%` held-out** (`44 / 48` steps).

### 4. 7-Category Embodied VLM Micro-Benchmark (`w6_expanded_7cat`, 3 views, 2,500 steps)

| Category | Micro Probe (`model/world.py`) | Seen Acc (Chance) | Compositional Held-Out Acc (Chance) |
|---|---|---:|---:|
| **Pointing & grounding** | `"find the {c} block"` → `(x, y)` ($\le 5\%$ bin error) | **92.3%** (2.5%) | **0.7%** (1.7%) — unseen `find blue` binding |
| **State estimation** | `"holding"` → color or `nothing` | **100.0%** (54.2%) | **100.0%** (52.8%) |
| **Spatial understanding** | `"is {a} left of {b}"` → `yes / no` | **69.7%** (50.2%) | **49.7%** (53.0%) — unseen color pairs |
| **Task planning** | `"next"` + 2-step instruction → next subgoal | **99.8%** (23.0%) | **48.3%** (38.2%) — 4 unseen task combos |
| **Multi-view reasoning** | `"wrist near block"` (overhead + zoomed wrist view) | **96.8%** (27.7%) | **97.2%** (25.3%) |
| **Embodied QA over video** | `"which block moved last"` ($x_t - x_{t-4}$ visual memory) | **99.8%** (28.8%) | **100.0%** (28.5%) |
| **Composite** | `"holding and is {a} left of {b}"` (2-token joint query) | **70.0%** (27.2%) | **49.0%** (26.8%) |

Multi-view fusion (`97.2%`) and temporal difference memory (`100.0%`) generalize zero-shot, whereas held-out VQA color-role bindings (`find blue` `0.7%`, unseen `left of` pairs `49.7%`) expose an honest scratch-scale boundary: without web pretraining, a 1.55M model memorizes prompt-specific VQA bindings unless all colors co-occur in that prompt template (as in `act` prompts, which transfer `99.3%` zero-shot).

## Scope Boundaries, Interpretations & Credits

- **Omitted from 8B $\pi_1$:**
  - Frontier 8B Qwen3 + ViT-g/16 scale and dense per-layer ViT auxiliary heads (distilled here to one Sec 3.1 2D spatial-softmax head).
  - Frozen Wan 3D video VAE and video self-flow loss (replaced by $8\times 8$ RGB patch flow with asymmetric action-blind-to-video masking).
  - Camera-pose mRoPE (replaced by shared per-view RoPE + view embeddings), reasoning-effort tokens, DFlash speculative decoding, async serving, and physical robot evaluation.
  - All empirical claims apply strictly to *whether each mechanism works at ~1.5M–2.0M scale*, not to 8B scaling laws.
- **`micro_pi` Sec 3.4 Interpretations** *(design choices not specified in the $\pi_1$ report)*:
  - 51-bin step-to-solve return $R_t = 0.98^{t_{\text{solve}}-t}$ on $[0, 1]$ trained via expectation-preserving C51 Bellman projection + HL-Gauss targets.
  - Single-pass tiered `[V, a_{1:H}, Q]` value attention mask and running-RMS standardized advantage quantile $q_{\text{raw}} = \Phi((\mathbb{E}[Q]-\mathbb{E}[V])/\sigma_A)$.
  - Importance-weighted superlevel sampling ($w = q_{\text{raw}}$ + 15% $q=0$ BC anchor) and post-prompt `[q]` placement so `ValueExpert` reads `[:n_val_prefix]` while reasoning and `GenerationExpert` read `[q]` causally without circularity.
- **Lineage & Related Micro-VLAs:**
  - $\pi_1$ synthesizes prior work on **action-native** pretraining (**FAR-1**), RL/advantage-conditioned pretraining (**$\pi^*_{0.6}$ / RECAP**, **$\pi_{0.7}$**), **task-level** and **motion-level** reasoning (**EgoLAP**), multi-frame visual memory (**MEM**), and **Knowledge Insulation** (Driess et al.); our training stack additionally builds on **Muon** (Jordan et al.) and **HL-Gauss** (Farebrother et al.).
  - Related micro-scale VLA repos: [`varununayak/microvla`](https://github.com/varununayak/microvla) (RT-2/`microgpt`-style), [`KhushiJ2911/microVLA`](https://github.com/KhushiJ2911/microVLA) ($\pi_{0.5}$ on LIBERO), and [`KhushiJ2911/microVLA-RL`](https://github.com/KhushiJ2911/microVLA-RL) (whose muted RL gains on saturated LIBERO demos motivated our controlled 60%-flawed 2D probe).
