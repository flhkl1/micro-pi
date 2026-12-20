import torch
import torch.nn as nn
import torch.nn.functional as F
from model.block import Block
from model.config import ModelConfig


class BackboneLM(nn.Module):
    """Causal LM over [img (n_img), state (1), prompt (t_prompt), (q (1)), post (reasoning + answer)].

    Token offsets in sequence x / logits:
      - token i < t_prompt is at n_img + 1 + i (predicted by logits[:, n_img + i])
      - when use_value and L >= t_prompt, q sits at n_img + 1 + t_prompt == cfg.n_val_prefix
      - token i >= t_prompt is at n_img + 1 + int(use_value) + i
        (predicted by logits[:, n_img + int(use_value) + i]; in particular tokens[:, t_prompt]
        is predicted from the q position when use_value=True, or tokens[:, t_prompt - 1] otherwise).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # muP residual scale alignment: std=0.25 matches O(1) RMSNorm vision tokens; zero-init readout head.
        nn.init.normal_(self.embed.weight, std=0.25 if cfg.mup_init else 0.02)
        if cfg.use_value:
            self.q_proj = nn.Sequential(
                nn.Linear(1, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model)
            )
            self.q_null = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.blocks = nn.ModuleList(Block(cfg.d_model, cfg.heads, cfg.head_dim) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.mup_init:
            nn.init.zeros_(self.head.weight)

    def forward(self, img_tokens, state, tokens, q=None, has_img=None):
        B, L = tokens.shape
        tp = self.cfg.t_prompt
        tok = self.embed(tokens)
        if img_tokens is None:
            vis = tok.new_zeros(B, self.cfg.n_img + 1, self.cfg.d_model)
            has_img = torch.zeros(B, dtype=torch.bool, device=tokens.device)
        else:
            vis = torch.cat([img_tokens, self.state_proj(state)[:, None]], dim=1)
            has_img = (
                torch.ones(B, dtype=torch.bool, device=tokens.device)
                if has_img is None
                else has_img.to(dtype=torch.bool, device=tokens.device)
            )

        vis_valid = has_img[:, None].expand(-1, self.cfg.n_img + 1)
        tok_valid = tokens != 0
        if self.cfg.use_value and L >= tp:
            if img_tokens is None:
                q_emb = tok.new_zeros(B, 1, self.cfg.d_model)
            else:
                q_in = tok.new_zeros(B, 1) if q is None else q.reshape(B, 1).to(dtype=tok.dtype, device=tok.device)
                q_val = torch.where(q_in[:, :, None] < 0, self.q_null.to(tok.dtype), self.q_proj(q_in)[:, None])
                q_emb = torch.where(has_img[:, None, None], q_val, 0.0)
            x = torch.cat([vis, tok[:, :tp], q_emb, tok[:, tp:]], dim=1)
            valid = torch.cat([vis_valid, tok_valid[:, :tp], has_img[:, None], tok_valid[:, tp:]], dim=1)
        else:
            x = torch.cat([vis, tok], dim=1)
            valid = torch.cat([vis_valid, tok_valid], dim=1)

        T = x.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        if self.cfg.prefix_lm and img_tokens is not None:
            # PaliGemma / pi_0 Prefix-LM: bidirectional over [img, state, prompt], strict causal on [q, reason, ans].
            p_bi = min(T, self.cfg.n_val_prefix)
            causal[:p_bi, :p_bi] = True
        mask = (causal & valid[:, None]) | torch.eye(T, dtype=torch.bool, device=x.device)
        if self.cfg.shared_view_rope and self.cfg.n_views > 1:
            pos = torch.cat([
                torch.arange(self.cfg.n_img_per_view, device=x.device).repeat(self.cfg.n_views),
                torch.arange(self.cfg.n_img, T, device=x.device),
            ])
        else:
            pos = torch.arange(T, device=x.device)
        cache = []
        for block in self.blocks:
            x, kv = block(x, pos, mask[:, None])
            cache.append(kv)
        return self.head(self.norm(x)), cache, valid

    def token_logits(self, logits: torch.Tensor, L: int, start: int = 1) -> torch.Tensor:
        """Slice logits to align 1-to-1 with targets tokens[:, start:L] for any use_value / start."""
        n, tp = self.cfg.n_img, self.cfg.t_prompt
        if not (self.cfg.use_value and L >= tp):
            return logits[:, n + start : n + L]
        if start >= tp:
            return logits[:, n + 1 + start : n + 1 + L]
        return torch.cat([logits[:, n + start : n + tp], logits[:, n + 1 + tp : n + 1 + L]], dim=1)

    def token_loss(self, logits: torch.Tensor, tokens: torch.Tensor, whole_text: bool = False, start: int | None = None) -> torch.Tensor:
        s = (1 if whole_text else self.cfg.t_prompt) if start is None else start
        pred = self.token_logits(logits, tokens.shape[1], s)
        return F.cross_entropy(pred.flatten(0, 1), tokens[:, s:].flatten(), ignore_index=0)
