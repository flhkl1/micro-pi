import math
import torch
import torch.nn as nn
from model.block import Block
from model.config import ModelConfig
from model.llm import BackboneLM
from model.vit import ViT


class GenerationExpert(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.act_in = nn.Linear(cfg.action_dim, cfg.d_expert)
        self.act_out = nn.Linear(cfg.d_expert, cfg.action_dim)
        nn.init.zeros_(self.act_out.weight)
        if cfg.use_video:
            self.vid_in = nn.Linear(cfg.video_patch_dim, cfg.d_expert)
            self.vid_out = nn.Linear(cfg.d_expert, cfg.video_patch_dim)
            self.vid_pos = nn.Parameter(torch.randn(1, cfg.n_video_tokens, cfg.d_expert) * 0.02)
            nn.init.zeros_(self.vid_out.weight)
        self.blocks = nn.ModuleList(Block(cfg.d_expert, cfg.heads, cfg.head_dim) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.d_expert)
        self.time = nn.Sequential(nn.Linear(64, cfg.d_expert), nn.SiLU(), nn.Linear(cfg.d_expert, 4 * cfg.d_expert))
        self.time_offset = nn.Parameter(torch.zeros(cfg.layers, 4 * cfg.d_expert))

    def _time_emb(self, t: torch.Tensor) -> torch.Tensor:
        freq = torch.exp(torch.linspace(0, math.log(1000), 32, device=t.device, dtype=t.dtype))
        wave = t.reshape(-1, 1) * freq
        return self.time(torch.cat([wave.sin(), wave.cos()], dim=-1))

    def forward(self, noisy_act, t_act, cache, valid, noisy_vid=None, t_vid=None):
        B, H, _ = noisy_act.shape
        P = min(cache[0][0].shape[2], self.cfg.n_act_prefix)
        x = self.act_in(noisy_act)
        t_emb = self._time_emb(t_act)[:, None].expand(-1, H, -1)
        if noisy_vid is None:
            mask = torch.cat([valid[:, :P], valid.new_ones(B, H)], dim=1)[:, None, None]
        else:
            V = noisy_vid.shape[1]
            x = torch.cat([x, self.vid_in(noisy_vid) + self.vid_pos[:, :V]], dim=1)
            t_v = t_act if t_vid is None else t_vid
            t_emb = torch.cat([t_emb, self._time_emb(t_v)[:, None].expand(-1, V, -1)], dim=1)
            # Asymmetric mask (Sec 3.3): actions never see video; video sees prefix + actions + video.
            act_m = torch.cat([valid[:, :P], valid.new_ones(B, H), valid.new_zeros(B, V)], dim=1)[:, None].expand(-1, H, -1)
            vid_m = torch.cat([valid[:, :P], valid.new_ones(B, H + V)], dim=1)[:, None].expand(-1, V, -1)
            mask = torch.cat([act_m, vid_m], dim=1)[:, None]

        pos = P + torch.arange(x.shape[1], device=x.device)
        for i, block in enumerate(self.blocks):
            k, v = cache[i]
            memory = (k[:, :, :P], v[:, :, :P])
            if self.cfg.insulate:
                memory = (memory[0].detach(), memory[1].detach())
            mod = (t_emb + self.time_offset[i]).chunk(4, dim=-1)
            x, _ = block(x, pos, mask, memory, mod)
        x = self.norm(x)
        if noisy_vid is None:
            return self.act_out(x)
        return self.act_out(x[:, :H]), self.vid_out(x[:, H:])


class ValueExpert(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.v_tok = nn.Parameter(torch.randn(1, 1, cfg.d_value) * 0.02)
        self.q_tok = nn.Parameter(torch.randn(1, 1, cfg.d_value) * 0.02)
        self.act_in = nn.Linear(cfg.action_dim, cfg.d_value)
        self.blocks = nn.ModuleList(Block(cfg.d_value, cfg.heads, cfg.head_dim) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.d_value)
        self.v_head = nn.Linear(cfg.d_value, cfg.value_bins)
        self.q_head = nn.Linear(cfg.d_value, cfg.value_bins)
        if cfg.mup_init:
            for h in (self.v_head, self.q_head):
                nn.init.zeros_(h.weight)
                nn.init.zeros_(h.bias)
        self.register_buffer("support", torch.linspace(0.0, 1.0, cfg.value_bins))
        self.register_buffer("adv_rms", torch.tensor(0.05))
        self._c51_gamma = 0.98
        self.register_buffer("c51_proj", self.to_two_hot((0.98 ** cfg.horizon) * self.support))

    def forward(self, cache, valid, action=None):
        B = valid.shape[0]
        P = min(cache[0][0].shape[2], self.cfg.n_val_prefix)
        if action is None:
            x = self.v_tok.expand(B, -1, -1)
            mask = torch.cat([valid[:, :P], valid.new_ones(B, 1)], dim=1)[:, None, None]
        else:
            H = action.shape[1]
            x = torch.cat([self.v_tok.expand(B, -1, -1), self.act_in(action), self.q_tok.expand(B, -1, -1)], dim=1)
            tier = torch.tensor([0] + [1] * H + [2], device=x.device)
            local = (tier[:, None] >= tier[None, :])[None].expand(B, -1, -1)
            mask = torch.cat([valid[:, None, :P].expand(-1, H + 2, -1), local], dim=-1)[:, None]

        pos = P + torch.arange(x.shape[1], device=x.device)
        for i, block in enumerate(self.blocks):
            k, v = cache[i]
            memory = (k[:, :, :P].detach(), v[:, :, :P].detach())
            x, _ = block(x, pos, mask, memory)
        x = self.norm(x)
        if action is None:
            return self.v_head(x[:, 0])
        return self.v_head(x[:, 0]), self.q_head(x[:, -1])

    def expected(self, logits: torch.Tensor) -> torch.Tensor:
        return (logits.softmax(-1) * self.support).sum(-1)

    def quantile(self, v_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
        p = v_logits.softmax(-1)
        cdf = p.cumsum(-1) - 0.5 * p
        K = p.shape[-1]
        u = self.expected(q_logits).clamp(0.0, 1.0) * (K - 1)
        lo = u.long().clamp(0, K - 2)
        w = u - lo.float()
        c_lo = cdf.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
        c_hi = cdf.gather(-1, (lo + 1).unsqueeze(-1)).squeeze(-1)
        return (c_lo + w * (c_hi - c_lo)).clamp(0.0, 1.0)

    def mann_whitney_quantile(self, v_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
        """Full-distribution Mann-Whitney advantage P(Z_Q > Z_V) + 0.5 P(Z_Q == Z_V) in [0, 1]."""
        p_v, p_q = v_logits.softmax(-1), q_logits.softmax(-1)
        return (p_q * (p_v.cumsum(-1) - 0.5 * p_v)).sum(-1).clamp(0.0, 1.0)

    def adv_quantile(self, v_logits: torch.Tensor, q_logits: torch.Tensor, update_rms: bool = False) -> torch.Tensor:
        """Standardized 1-chunk advantage quantile Phi((E[Q] - E[V]) / sigma_A) in [0, 1]."""
        adv = self.expected(q_logits) - self.expected(v_logits)
        if update_rms and adv.numel() > 1:
            rms = adv.detach().pow(2).mean().sqrt().clamp(min=0.01)
            self.adv_rms.mul_(0.98).add_(rms, alpha=0.02)
        z = adv / (self.adv_rms.clamp(min=0.01) * math.sqrt(2.0))
        return (0.5 * (1.0 + torch.erf(z))).clamp(0.0, 1.0)

    def to_two_hot(self, target: torch.Tensor) -> torch.Tensor:
        K = self.support.shape[0]
        u = target.clamp(0.0, 1.0) * (K - 1)
        lo = u.long().clamp(0, K - 2)
        w_hi = (u - lo.float()).unsqueeze(-1)
        out = torch.zeros(*target.shape, K, device=target.device, dtype=u.dtype)
        out.scatter_(-1, lo.unsqueeze(-1), 1.0 - w_hi)
        out.scatter_(-1, (lo + 1).unsqueeze(-1), w_hi)
        return out

    def to_hl_gauss(self, target: torch.Tensor, sigma: float | None = None) -> torch.Tensor:
        """Truncated HL-Gauss target projection (Farebrother et al. ICML 2024; default sigma = 0.75 / (K - 1))."""
        K = self.support.shape[0]
        w = 1.0 / (K - 1)
        sig = (0.75 * w if sigma is None else sigma) * math.sqrt(2.0)
        edges = torch.linspace(-0.5 * w, 1.0 + 0.5 * w, K + 1, device=target.device, dtype=self.support.dtype)
        cdf = torch.erf((edges - target.clamp(0.0, 1.0).unsqueeze(-1)) / sig)
        p = cdf[..., 1:] - cdf[..., :-1]
        return p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def bellman_proj(self, gamma: float = 0.98) -> torch.Tensor:
        """Expectation-preserving C51 Bellman shift matrix (K, K) mapping support z_j -> gamma^H * z_j."""
        if abs(gamma - self._c51_gamma) > 1e-8:
            self.c51_proj.copy_(self.to_two_hot((gamma ** self.cfg.horizon) * self.support))
            self._c51_gamma = gamma
        return self.c51_proj


class MicroPi(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = ModelConfig() if cfg is None else cfg
        self.vit = ViT(self.cfg)
        self.backbone = BackboneLM(self.cfg)
        self.expert = GenerationExpert(self.cfg)
        if self.cfg.use_value:
            self.value = ValueExpert(self.cfg)

    def understand(self, img, state, tokens, q=None, has_img=None):
        img_tokens = None if img is None else self.vit(img)
        return self.backbone(img_tokens, state, tokens, q=q, has_img=has_img)

    def token_logits(self, logits: torch.Tensor, L: int, start: int = 1) -> torch.Tensor:
        return self.backbone.token_logits(logits, L, start)

    def token_loss(self, logits: torch.Tensor, tokens: torch.Tensor, whole_text: bool = False, start: int | None = None) -> torch.Tensor:
        return self.backbone.token_loss(logits, tokens, whole_text=whole_text, start=start)

    def velocity(self, noisy_act, t_act, cache, valid, noisy_vid=None, t_vid=None):
        return self.expert(noisy_act, t_act, cache, valid, noisy_vid=noisy_vid, t_vid=t_vid)

    def evaluate_value(self, cache, valid, action=None):
        return self.value(cache, valid, action=action)

    def _decode_reasoning(self, img_tokens, state, prompt, q=None):
        tokens = prompt
        for _ in range(self.cfg.t_reason):
            logits, _, _ = self.backbone(img_tokens, state, tokens, q=q)
            next_tok = logits[:, -1, 1:].argmax(-1, keepdim=True) + 1
            tokens = torch.cat([tokens, next_tok], dim=1)
        return tokens[:, prompt.shape[1]:]

    @torch.no_grad()
    def generate_reasoning(self, img, state, prompt, q=None):
        if not self.cfg.use_reasoning:
            return prompt[:, :0]
        if self.cfg.use_value and q is None:
            q = torch.ones(len(prompt), device=prompt.device)
        img_tokens = None if img is None else self.vit(img)
        return self._decode_reasoning(img_tokens, state, prompt, q=q)

    def _flow_sample(self, img_tokens, state, tokens, q=None, steps: int | None = None,
                     solver: str | None = None, cfg_scale: float | None = None):
        B, d = len(tokens), tokens.device
        solver = self.cfg.flow_solver if solver is None else solver
        w = self.cfg.cfg_scale if cfg_scale is None else cfg_scale
        steps = (4 if solver == "midpoint" else 8) if steps is None else steps
        dt = 1.0 / steps
        _, cache, valid = self.backbone(img_tokens, state, tokens, q=q)
        u_cache = u_valid = None
        if self.cfg.use_value and w > 1.0:
            _, u_cache, u_valid = self.backbone(img_tokens, state, tokens, q=torch.full((B,), -1.0, device=d))

        def vel(x, t_s: float):
            t = torch.full((B,), t_s, device=d, dtype=x.dtype)
            vc = self.velocity(x, t, cache, valid)
            if u_cache is None:
                return vc
            vu = self.velocity(x, t, u_cache, u_valid)
            return vu + w * (vc - vu)

        a = torch.randn(B, self.cfg.horizon, self.cfg.action_dim, device=d)
        for i in range(steps):
            if solver == "midpoint":
                a = a + dt * vel(a + 0.5 * dt * vel(a, i * dt), (i + 0.5) * dt)
            elif solver == "euler":
                a = a + dt * vel(a, i * dt)
            else:
                raise ValueError(f"Unknown flow solver: {solver}")
        return a

    @torch.no_grad()
    def act(self, img, state, prompt, q=None, reasoning=None, steps: int | None = None,
            solver: str | None = None, cfg_scale: float | None = None):
        B, d = len(prompt), prompt.device
        if self.cfg.use_value and q is None:
            q = torch.ones(B, device=d)
        img_tokens = None if img is None else self.vit(img)
        if self.cfg.use_reasoning and reasoning is None:
            reasoning = self._decode_reasoning(img_tokens, state, prompt, q=q)
        tokens = torch.cat([prompt, reasoning], dim=1) if reasoning is not None and reasoning.shape[1] > 0 else prompt
        return self._flow_sample(img_tokens, state, tokens, q=q, steps=steps, solver=solver, cfg_scale=cfg_scale)
