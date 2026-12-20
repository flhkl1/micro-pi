import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.block import Block
from model.config import ModelConfig


def _sincos_2d(grid: int, dim: int) -> torch.Tensor:
    """Rank-full 2D sinusoidal positional prior (1, grid^2, dim) scaled to 0.1 RMS."""
    d4 = dim // 4
    omega = 10000.0 ** (-torch.arange(d4, dtype=torch.float32) / max(1, d4))
    g = torch.arange(grid, dtype=torch.float32)
    r, c = torch.meshgrid(g, g, indexing="ij")
    ar, ac = r.reshape(-1, 1) * omega, c.reshape(-1, 1) * omega
    pe = torch.cat([ar.sin(), ar.cos(), ac.sin(), ac.cos()], dim=-1)
    return F.pad(pe, (0, dim - pe.shape[-1]))[None] * 0.1


def _xy_enc(xy: torch.Tensor) -> torch.Tensor:
    """Linear [-1, 1] (for monotonic comparisons) + 4-band Fourier (for fine localization) -> 18 dims."""
    freqs = torch.tensor([1.0, 2.0, 4.0, 8.0], device=xy.device, dtype=xy.dtype) * math.pi
    a = xy.unsqueeze(-1) * freqs
    return torch.cat([xy * 2.0 - 1.0, a.sin().flatten(-2), a.cos().flatten(-2)], dim=-1)


class ViT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.grid = cfg.img_size // cfg.patch_size
        self.d_vit = cfg.d_vit
        self.n_views = cfg.n_views
        c_in = 3 + 2 * int(cfg.use_coordconv)
        if cfg.use_coordconv:
            c = (torch.arange(cfg.img_size, dtype=torch.float32) + 0.5) / cfg.img_size * 2.0 - 1.0
            vg, ug = torch.meshgrid(c, c, indexing="ij")
            self.register_buffer("coord_grid", torch.stack([ug, vg], dim=0)[None], persistent=False)
        if cfg.conv_stem and cfg.patch_size == 4:
            mid = cfg.d_vit // 2
            self.patch = nn.Sequential(
                nn.Conv2d(c_in, mid, 3, stride=2, padding=1),
                nn.GroupNorm(math.gcd(8, mid), mid),
                nn.SiLU(),
                nn.Conv2d(mid, cfg.d_vit, 3, stride=2, padding=1),
            )
        else:
            self.patch = nn.Conv2d(c_in, cfg.d_vit, cfg.patch_size, cfg.patch_size)
        self.patch_pos = nn.Parameter(
            _sincos_2d(self.grid, cfg.d_vit) if cfg.vit_2d_rope else torch.randn(1, self.grid ** 2, cfg.d_vit) * 0.02
        )
        g = torch.arange(self.grid, dtype=torch.float32)
        rg, cg = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("grid_row", rg.flatten(), persistent=False)
        self.register_buffer("grid_col", cg.flatten(), persistent=False)
        self.register_buffer(
            "patch_xy",
            torch.stack([(cg.flatten() + 0.5) / self.grid, (rg.flatten() + 0.5) / self.grid], dim=-1),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            Block(cfg.d_vit, cfg.heads, cfg.head_dim, learnable_temp=cfg.vit_learn_temp) for _ in range(cfg.vit_layers)
        )
        if cfg.spatial_pool:
            # Differentiable 2D spatial-softmax keypoint readout + Linear/Fourier world & gripper-relative geometry.
            self.kp_attn = nn.Linear(cfg.d_vit, cfg.n_img_per_view)
            self.kp_feat = nn.Sequential(nn.RMSNorm(cfg.d_vit, eps=1e-6), nn.Linear(cfg.d_vit, cfg.d_model))
            self.kp_xy = nn.Sequential(nn.Linear(36, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
            self.kp_id = nn.Parameter(torch.randn(1, cfg.n_img_per_view, cfg.d_model) * 0.2)
        else:
            if cfg.vit_aux_grounding:
                self.aux_spatial = nn.Linear(cfg.d_vit, 4)
            self.merge = nn.Sequential(nn.RMSNorm(4 * cfg.d_vit, eps=1e-6), nn.Linear(4 * cfg.d_vit, cfg.d_model))
        self._last_aux_xy = None
        if self.n_views > 1:
            self.view_embed = nn.Parameter(torch.randn(1, self.n_views, 1, cfg.d_model) * 0.02)

    def forward(self, imgs: torch.Tensor, return_aux: bool = False) -> torch.Tensor:
        if imgs.ndim == 4:
            imgs = imgs[:, None].expand(-1, self.n_views, -1, -1, -1)
        B, V, C, H, W = imgs.shape
        assert V == self.n_views, f"expected {self.n_views} views, got {V}"
        px = imgs.reshape(B * V, C, H, W)
        px = (px - 0.85) * 4.0 if self.cfg.center_img else (px * 2.0 - 1.0)
        if self.cfg.use_coordconv:
            px = torch.cat([px, self.coord_grid.to(px.dtype).expand(B * V, -1, -1, -1)], dim=1)
        x = self.patch(px).flatten(2).transpose(1, 2) + self.patch_pos
        pos = (self.grid_row, self.grid_col) if self.cfg.vit_2d_rope else torch.zeros(x.shape[1], device=x.device)
        for block in self.blocks:
            x, _ = block(x, pos)

        if self.cfg.spatial_pool:
            w = self.kp_attn(x).transpose(1, 2).softmax(dim=-1)
            xy = w @ self.patch_xy.to(w.dtype)
            feat = w @ x
            self._last_aux_xy = xy.view(B, V, -1, 2)[:, 0, :4] if (self.cfg.vit_aux_grounding and (self.training or return_aux)) else None
            rel = (xy - xy[:, 3:4]) * 0.5 + 0.5
            if self.cfg.use_visual_mem and self.cfg.vis_mem_diff and V >= 2:
                fv, xv, rv = feat.view(B, V, -1, self.d_vit), xy.view(B, V, -1, 2), rel.view(B, V, -1, 2)
                feat = torch.cat([fv[:, :-1], fv[:, :1] - fv[:, -1:]], dim=1).reshape(B * V, -1, self.d_vit)
                rel = torch.cat([rv[:, :-1], (xv[:, :1] - xv[:, -1:]) * 0.5 + 0.5], dim=1).reshape(B * V, -1, 2)
            x = (self.kp_feat(feat) + self.kp_xy(torch.cat([_xy_enc(xy), _xy_enc(rel)], dim=-1)) + self.kp_id).view(B, V, -1, self.cfg.d_model)
        else:
            if self.cfg.vit_aux_grounding and (self.training or return_aux):
                attn = self.aux_spatial(x.view(B, V, -1, self.d_vit)[:, 0]).transpose(1, 2).softmax(dim=-1)
                self._last_aux_xy = attn @ self.patch_xy.to(attn.dtype)
            else:
                self._last_aux_xy = None
            if self.cfg.use_visual_mem and self.cfg.vis_mem_diff and V >= 2:
                xv = x.view(B, V, -1, self.d_vit)
                x = torch.cat([xv[:, :-1], xv[:, :1] - xv[:, -1:]], dim=1).reshape(B * V, -1, self.d_vit)
            g = self.grid // 2
            x = self.merge(x.view(B * V, g, 2, g, 2, self.d_vit).transpose(2, 3).reshape(B * V, g * g, 4 * self.d_vit)).view(B, V, g * g, -1)

        if self.n_views > 1:
            x = x + self.view_embed
        return x.flatten(1, 2)

    def forward_with_aux(self, imgs: torch.Tensor):
        return self(imgs, return_aux=True), self._last_aux_xy
