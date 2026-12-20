#Start with neural net imports
from dataclasses import dataclass

import torch
import os


device = (
    os.environ.get("MICRO_PI_DEVICE")
    or ("cuda" if torch.cuda.is_available() else None)
    or ("mps" if torch.backends.mps.is_available() else None)
    or "cpu"
)

#The start of a model implementation within a single file.

@dataclass
class ModelConfig:
    d_model: int = 128 #model dimension. LLM backbone carries language, vision and planning so it is wide-dimensioned.
    #We can totally ablate these, but we would like to keep the action expert leaner for faster closed-loop control
    d_vit: int = 96   #Want per-frame vision fast. we can't also match pi_1 arch (~400M ViT feeding 8B LLM being a 20x reduction)
    d_expert: int = 96 
    #Want leaner and faster ViT and action experts, as opposed to a heavier LLM backbone. We choose 32 * 3 = 96 for RoPE and fast matmuls.
    heads: int = 4 #4 attention heads <=> 4 separate softmax distributions.
    head_dim: int = 32 # * 32 head_dim = d_model
    #We want heads * head_dim = d_model, because 4 attention heads * each attention head being of dimension 32 means when you concatenate them it is the dimension of the model 
    #We choose 4 specifically because if we chose heads to be 8 or higher, then head_dim would be something like 16 or less -> not high-dim enough to cleanly match complex features.
    vit_layers: int = 3 #3 vision transformer layers 
    img_size: int = 32
    patch_size:int = 4 #turns 32x32 down to 8x8 = 64 patch grid 
    action_dim: int = 3 #(dx,dy,gripper_close)
    horizon: int = 8 #Predict an action chunk of 8 steps at once ((8,3))

@dataclass
class OptimizerConfig:
    lr: float = 1e-6


@dataclass
class TrainingRun:
    epochs: int = 10000