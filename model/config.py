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
    d_model: int = 128
    d_vit: int = 96
    d_expert: int = 96
    d_value: int = 96
    heads: int = 4
    head_dim: int = 32
    layers: int = 4
    vit_layers: int = 3
    img_size: int = 32
    patch_size: int = 4
    state_dim: int = 3
    action_dim: int = 3
    horizon: int = 8
    bins: int = 64
    vocab_size: int = 128
    t_prompt: int = 20
    t_reason: int = 8
    # pi_1 recipe switches
    insulate: bool = True
    use_value: bool = False       # Sec 3.4: 3rd tower (V/Q) + advantage conditioning q
    value_bins: int = 51          # distributional value support on [0, 1]
    use_reasoning: bool = False   # Sec 3.5: task-level + motion-level reasoning tokens
    use_video: bool = False       # Sec 3.3: future-video (8x8 x 2) flow prediction
    video_size: int = 8
    video_frames: int = 2
    use_multiview: bool = False   # Sec 5: close-up gripper camera view
    use_visual_mem: bool = False  # Sec 3.2: previous frame visual memory
    # First-principles SoTA architectural toggles (all ablatable)
    center_img: bool = True         # standardize (img - 0.85) * 4.0 to remove rank-1 tabletop DC bias
    use_coordconv: bool = True      # append analytic (u, v) in [-1, 1]^2 channels (Liu et al. 2018)
    conv_stem: bool = True          # 2-layer overlapping Conv3x3 s=2 stem (Xiao et al. 2021)
    vit_2d_rope: bool = True        # 2D axial RoPE + 2D sin-cos patch_pos (Heo et al. 2024)
    vit_learn_temp: bool = True     # learnable post-QK-Norm log-scale temp (SwinV2 2022)
    spatial_pool: bool = True       # differentiable 2D spatial-softmax keypoints + Lin/Fourier/Rel geo
    vit_aux_grounding: bool = True  # Sec 3.1 RoboViT 2D spatial-softmax aux head (0 inference cost)
    vis_mem_diff: bool = True       # Sec 3.2 (x_cur - x_prev) motion residual before ViT merge
    prefix_lm: bool = True          # PaliGemma / pi_0 bidirectional mask on [img, state, prompt]
    mup_init: bool = True           # muP Form A zero-init readouts + std=0.25 embed scale alignment
    shared_view_rope: bool = True   # shared 0..N-1 RoPE positions across views (mRoPE alignment)
    flow_solver: str = "euler"      # "euler" (8-step = 8 NFE, won 4/4 vs midpoint) | "midpoint"
    cfg_scale: float = 1.0          # CFGRL guidance scale w >= 1.0 against unconditional q=-1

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
        # 2x2 patchified RGB tokens per video frame: (video_size // 2)^2 * video_frames
        return self.video_frames * (self.video_size // 2) ** 2 if self.use_video else 0

    @property
    def video_patch_dim(self) -> int:
        return 3 * 2 * 2  # 2x2 RGB patch = 12


@dataclass
class TrainConfig:
    text_steps: int = 600
    steps: int = 6000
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
    # Ablation & first-principles optimization switches
    pretrain: bool = True
    bins: bool = True
    questions: bool = True
    vlm_first: bool = False
    vlm_first_steps: int = 1500
    use_td: bool = True
    use_ema_eval: bool = True
    ema_power_warmup: bool = True   # beta(s) = min(ema_decay, 1 - (1 + s)^-0.75)
    optimizer: str = "muon"         # "adamw" | "mup_adamw" (128/fan_in) | "muon" (NS5 + AuxAdamW)
    schedule: str = "wsd"           # "wsd" (warmup-stable-1-sqrt-decay) | "cosine"
    per_tower_clip: bool = True     # independent grad-norm clip (1.0) per insulated tower
    hl_gauss_bins: bool = True      # HL-Gauss soft CE (sigma=0.75) on continuous (x,y)/(dx,dy) bins
    q_mode: str = "superlevel"      # "superlevel" (unbiased BC+q>=x) | "dropout" | "weighted" | "naive"
    q_drop_prob: float = 0.15
    c51_td: bool = True             # distributional C51 Bellman backup p_next @ M_gammaH
    hl_gauss_val: bool = True       # HL-Gauss (sigma=0.75/(K-1)) scalar value target projection
    mw_quantile: bool = False       # False => standardized 1-chunk adv quantile Phi((Q-V)/sigma_A)
    mc_warmup_steps: int = 1000     # MC warmup steps before enabling TD bootstrap
    log_every: int = 500
