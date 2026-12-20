from dataclasses import dataclass
import os
import torch

device = (
    os.environ.get("MICRO_PI_DEVICE")
    or ("cuda" if torch.cuda.is_available() else None)
    or ("mps" if torch.backends.mps.is_available() else None)
    or "cpu"
)


@dataclass
class ModelConfig:
    """Architecture configuration for MicroPi (downscaled pi_1 Mixture-of-Transformers)."""

    # Tower widths and depth (shared heads * head_dim enables projection-free KV sharing)
    d_model: int = 128
    d_vit: int = 96
    d_expert: int = 96
    d_value: int = 96
    heads: int = 4
    head_dim: int = 32
    layers: int = 4
    vit_layers: int = 3

    # Input / output shapes
    img_size: int = 32
    patch_size: int = 4
    state_dim: int = 3
    action_dim: int = 3
    horizon: int = 8
    bins: int = 64
    vocab_size: int = 128
    t_prompt: int = 20
    t_reason: int = 8

    # pi_1 architectural components
    insulate: bool = True           # Knowledge Insulation: detach backbone KV into experts
    use_value: bool = True          # Sec 3.4: ValueExpert (V/Q) + causal advantage token q
    value_bins: int = 51            # Distributional value support on [0, 1]
    use_reasoning: bool = True      # Sec 3.5: task-level + motion-level reasoning tokens
    use_video: bool = True          # Sec 3.3: asymmetric future-video flow prediction
    video_size: int = 8
    video_frames: int = 2
    use_multiview: bool = False     # Sec 5: close-up wrist gripper camera view
    use_visual_mem: bool = False    # Sec 3.2: t-4 visual memory view
    vit_aux_grounding: bool = True  # Sec 3.1: 2D spatial-softmax auxiliary grounding head

    @classmethod
    def full(cls, **overrides) -> "ModelConfig":
        """Full 3-tower, 3-view pi_1 configuration."""
        return cls(use_value=True, use_reasoning=True, use_video=True,
                   use_multiview=True, use_visual_mem=True, **overrides)

    @classmethod
    def minimal(cls, **overrides) -> "ModelConfig":
        """Minimal single-view VLM + flow-matching action expert (no value/reasoning/video)."""
        return cls(use_value=False, use_reasoning=False, use_video=False,
                   use_multiview=False, use_visual_mem=False, **overrides)

    @property
    def n_img_per_view(self) -> int:
        return (self.img_size // self.patch_size // 2) ** 2

    @property
    def n_views(self) -> int:
        return 1 + int(self.use_multiview) + int(self.use_visual_mem)

    @property
    def n_img(self) -> int:
        return self.n_img_per_view * self.n_views

    @property
    def n_val_prefix(self) -> int:
        """[images, state, prompt]: ValueExpert stops here so it never sees q or answer."""
        return self.n_img + 1 + self.t_prompt

    @property
    def n_act_prefix(self) -> int:
        """[images, state, prompt, (q), (reasoning)]: GenerationExpert stops before answer."""
        return self.n_val_prefix + int(self.use_value) + (self.t_reason if self.use_reasoning else 0)

    @property
    def n_video_tokens(self) -> int:
        return self.video_frames * (self.video_size // 2) ** 2 if self.use_video else 0

    @property
    def video_patch_dim(self) -> int:
        return 3 * 2 * 2  # 2x2 RGB patch


@dataclass
class TrainConfig:
    """Minimal training hyperparameters for MicroPi."""

    text_steps: int = 600
    steps: int = 3000
    n_demos: int = 4000
    n_act: int = 64
    n_ask: int = 16
    n_text: int = 8
    lr: float = 1.5e-3
    lr_muon: float = 0.02
    weight_decay: float = 0.01
    ema_decay: float = 0.9985
    gamma: float = 0.98
    video_weight: float = 0.2
    value_weight: float = 1.0
    ask_weight: float = 0.5
    text_weight: float = 0.1
    aux_ground_weight: float = 5.0
    pretrain: bool = True
    use_td: bool = True
    use_ema_eval: bool = True
    mc_warmup_steps: int = 1000
    log_every: int = 500
