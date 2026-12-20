# `micro_pi` — Minimal Standalone Downscaling of $\pi_1$ in Pure PyTorch

`micro_pi` is a clean, standalone (~1.55M–2.00M parameter), pure-PyTorch implementation of Physical Intelligence's [$\pi_1$](https://www.pi.website/pi1) Mixture-of-Transformers VLA architecture paired with a fast vectorized 2D tabletop environment.

It is intentionally kept free of experiment harnesses, ablation matrices, and custom RL conditioning rules so downstream experiments can import `MicroPi` directly as a base model and plug in their own advantage/conditioning rules cleanly.

> *Independent project, not affiliated with Physical Intelligence. MIT Licensed.*

![micro_pi demo](assets/demo.gif)

## Architecture

```text
  Overhead / Wrist / t-4 Views      [images | proprio | prompt] ──► [q] ──► [task + motion reasoning] ──► [64-bin answer]
               │                                 │                                      │
     ┌─────────▼─────────┐             ┌─────────▼──────────────────────────────────────▼─────────┐
     │    Scratch ViT    │ ──16 kps──► │             Prefix-LM BackboneLM (d = 128)               │ ──► Text / VQA / Action Bins
     │     (d = 96)      │  per view   └─────────────┬──────────────────────────────┬─────────────┘
     └───────────────────┘        detached KV [:n_val_prefix]        detached KV [:n_act_prefix]
                                       ┌─────────────▼────────────┐   ┌─────────────▼────────────────┐
                                       │   ValueExpert (d = 96)   │   │  GenerationExpert (d = 96)   │
                                       │ Tiered [V, a_{1:H}, Q]   │   │  Action + 8x8x2 Video Flow   │
                                       │ 51-bin C51 Bellman       │   │  Asymmetric action-/->video  │
                                       └──────────────────────────┘   └──────────────────────────────┘
```

- **Shared `4 × 32` attention heads** across all three towers (`d_model=128`, `d_expert=96`, `d_value=96`) enable projection-free cross-tower KV sharing.
- **Knowledge Insulation (`insulate=True`)**: backbone KV caches are detached before entering `GenerationExpert` and `ValueExpert`.
- **Asymmetric Future Video (`use_video=True`)**: video flow tokens attend to `[prefix, actions, video]`; action flow tokens never attend to video.
- **Tiered Distributional Value (`use_value=True`)**: `ValueExpert` reads `[:n_val_prefix]` (never seeing `q` or post-prompt tokens) and predicts 51-bin `V(s)` and `Q(s, a)` in one forward pass, exposing raw logits, expectations, and raw advantage `A = E[Q] - E[V]`.

## Repository Layout

```text
micro_pi/
  config.py   ModelConfig & TrainConfig (presets: ModelConfig.minimal(), ModelConfig.full())
  block.py    Pre-RMSNorm SwiGLU block, QK-Norm, 1D/2D Axial RoPE, KV-memory, adaLN-Zero
  vit.py      Scratch ViT: CoordConv, ConvStem, 2D RoPE, spatial-softmax keypoints, RoboViT aux
  llm.py      Prefix-LM BackboneLM over [images, state, prompt, (q), (reasoning), answer]
  expert.py   MicroPi, GenerationExpert (action + future video flow), ValueExpert (V/Q)
  world.py    Batched 2D tabletop simulator, multi-view renderer, mixed demos, VQA queries
  train.py    2-stage training loop (Muon + WSD, HL-Gauss, C51 TD) with pluggable advantage hooks
  cli.py      Minimal CLI (train | eval), also exposed via `main.py` and `micro-pi`
tests/        Architectural invariance, teacher demo, hook, and smoke-train tests
```

## Install & Quickstart

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,viz]"
pytest -q

# Train full 3-tower, 3-view MicroPi and evaluate
python main.py train --multiview --visual-mem --steps 3000 --save checkpoints/micro_pi.pt --gif assets/demo.gif

# Evaluate a saved checkpoint
python main.py eval --ckpt checkpoints/micro_pi.pt
```

## Importing as a Base Model & Plugging in Custom Rules

`MicroPi` and `ValueExpert` are intentionally rule-agnostic. External experiments can import the model directly and inject custom advantage-to-quantile (`quantile_fn`) or conditioning (`q_condition_fn`) rules into `train(...)` without modifying `micro_pi`:

```python
import math
import torch
from micro_pi import MicroPi, ModelConfig, TrainConfig, collect, evaluate, train

cfg = ModelConfig.full()
demos = collect(4000)

# Example: plug in an external A / std(A) advantage-scaling rule
def std_advantage_quantile(v_logits, q_logits, model):
    adv = model.value.advantage(v_logits, q_logits)
    sigma = adv.std(unbiased=False).clamp(min=1e-2)
    return (0.5 * (1.0 + torch.erf(adv / (sigma * math.sqrt(2.0))))).clamp(0.0, 1.0)

def weighted_superlevel(q_raw):
    q_act = torch.rand_like(q_raw) * q_raw
    weights = (q_raw / (q_raw.mean() + 1e-4)).detach()
    return q_act, weights

model, history = train(
    demos,
    cfg=cfg,
    train_cfg=TrainConfig(steps=3000),
    quantile_fn=std_advantage_quantile,
    q_condition_fn=weighted_superlevel,
)
evaluate(model, q=0.9)
```

Or use `MicroPi` standalone as a pure `nn.Module`:

```python
from micro_pi import MicroPi, ModelConfig

model = MicroPi(ModelConfig.full())
# model.understand(img, state, tokens, q=q)
# model.evaluate_value(cache, valid, action)
# model.velocity(noisy_act, t_act, cache, valid, noisy_vid, t_vid)
# model.act(img, state, prompt, q=q)
```

## Scope & Credits

- **Downscaled from 8B $\pi_1$**: omits 8B backbone scale, frozen 3D video VAE / self-flow loss (uses 8×8 RGB patch flow), camera-pose mRoPE, speculative decoding, async serving, and physical robot evaluation.
- **Lineage**: builds on $\pi_1$ (Physical Intelligence), FAR-1, $\pi^*_{0.6}$/RECAP, $\pi_{0.7}$, EgoLAP, MEM, Knowledge Insulation (Driess et al.), Muon (Jordan et al.), and HL-Gauss (Farebrother et al.).
- **Related micro-VLAs**: [`varununayak/microvla`](https://github.com/varununayak/microvla), [`KhushiJ2911/microVLA`](https://github.com/KhushiJ2911/microVLA), [`KhushiJ2911/microVLA-RL`](https://github.com/KhushiJ2911/microVLA-RL).
