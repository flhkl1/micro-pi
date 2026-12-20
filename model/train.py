"""Training, distributional TD value learning, evaluation, 7-category VLM benchmark, ablations, and tests."""
import copy, csv, dataclasses, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.config import ModelConfig, TrainConfig, device
from model.expert import MicroPi
from model.world import (
    ALL_CATEGORIES, BASE_CATEGORIES, BIN0, BINS, HELD_OUT, MEM_HELD_OUT, MEM_PROMPTS, MEM_TASKS, PROMPTS, QUALITY,
    TASKS, T_MAX, VOCAB, WORDS, World, ask, chance_levels, collect, make_reasoning, patchify_video, proprio,
    render, render_wrist, text_batch, to_bins,
)


def active_categories(cfg: ModelConfig, expanded_bench: bool = False) -> dict[str, str]:
    extra = ([("multi-view", ALL_CATEGORIES["multi-view"])] if cfg.use_multiview else []) + (
        [("video qa", ALL_CATEGORIES["video qa"])] if cfg.use_visual_mem else []) + (
        [("composite", ALL_CATEGORIES["composite"])] if expanded_bench else [])
    return {**BASE_CATEGORIES, **dict(extra)}


def build_obs_img(cfg: ModelConfig, grip, closed, blocks, prev_grip=None, prev_closed=None, prev_blocks=None):
    views = [render(grip, closed, blocks, cfg.img_size)]
    if cfg.use_multiview:
        views.append(render_wrist(grip, closed, blocks, cfg.img_size))
    if cfg.use_visual_mem:
        views.append(render(grip if prev_grip is None else prev_grip, closed if prev_closed is None else prev_closed,
                            blocks if prev_blocks is None else prev_blocks, cfg.img_size))
    return views[0] if cfg.n_views == 1 else torch.stack(views, dim=1)


def _obs_at(demos, cfg: ModelConfig, e, t):
    tp = (t - 4).clamp(min=0)
    prev = (demos["grip"][e, tp], demos["closed"][e, tp], demos["blocks"][e, tp]) if cfg.use_visual_mem else ()
    return build_obs_img(cfg, demos["grip"][e, t], demos["closed"][e, t], demos["blocks"][e, t], *prev), proprio(demos["grip"][e, t], demos["closed"][e, t])


def robot_batch(demos, cfg: ModelConfig, n_act: int, n_ask: int, use_td: bool = True,
                memory_mode: bool = False, expanded_bench: bool = False):
    B, N = n_act + n_ask, len(demos["len"])
    e = torch.randint(N, (B,), device=device)
    t = (torch.rand(B, device=device) * demos["len"][e]).long()
    grip, closed, blocks, held, task_id = (*(demos[k][e, t] for k in ("grip", "closed", "blocks", "held")), demos["task_id"][e])
    img, state = _obs_at(demos, cfg, e, t)
    rows, action, ret, next_img, next_state, next_prompt, solved_in_chunk, at_end, future_vid = [], *([None] * 8)
    if n_act > 0:
        ea, ta = e[:n_act], t[:n_act]
        ahead = (ta[:, None] + torch.arange(cfg.horizon, device=device)).clamp(max=T_MAX - 1)
        action, ret = demos["action"][ea[:, None], ahead], demos["ret"][ea, ta]
        solved_in_chunk, at_end = demos["first_solved"][ea] < (ta + cfg.horizon), (ta + cfg.horizon) >= demos["len"][ea]
        p_act = (MEM_PROMPTS["act"] if memory_mode else PROMPTS["act"])[task_id[:n_act], torch.randint(4, (n_act,), device=device)]
        mid = ([make_reasoning(blocks[:n_act], grip[:n_act], closed[:n_act], held[:n_act],
                               task_id[:n_act], demos["phase1"][ea, ta], memory_mode)] if cfg.use_reasoning else [])
        rows.append(torch.cat([p_act, *mid, to_bins(action, -1, 1).flatten(1)], dim=1))
        if cfg.use_value and use_td:
            next_img, next_state = _obs_at(demos, cfg, ea, (ta + cfg.horizon).clamp(max=T_MAX - 1))
            next_prompt = p_act
        if cfg.use_video:
            vt = (ta[:, None] + cfg.horizon * torch.arange(1, cfg.video_frames + 1, device=device)).clamp(max=T_MAX - 1)
            vf = render(demos["grip"][ea[:, None], vt].flatten(0, 1), demos["closed"][ea[:, None], vt].flatten(0, 1),
                        demos["blocks"][ea[:, None], vt].flatten(0, 1), cfg.video_size)
            future_vid = patchify_video(vf.view(n_act, cfg.video_frames, 3, cfg.video_size, cfg.video_size))
    if n_ask > 0:
        cats = list(active_categories(cfg, expanded_bench))
        off = int(torch.randint(len(cats), (1,)).item())
        for i, kind in enumerate(cats[off:] + cats[:off]):
            lo, hi = n_act + n_ask * i // len(cats), n_act + n_ask * (i + 1) // len(cats)
            if hi > lo:
                m = slice(lo, hi)
                p_q, a_q = ask(kind, {"blocks": blocks[m], "held": held[m], "grip": grip[m], "task_id": task_id[m],
                                      "last_moved": demos["last_moved"][e[m], t[m]], "phase1": demos["phase1"][e[m], t[m]],
                                      "memory_mode": memory_mode})
                rows.append(torch.cat([p_q, *([p_q.new_zeros(hi - lo, cfg.t_reason)] if cfg.use_reasoning else []), a_q], dim=1))
    return {"img": img, "state": state, "tokens": torch.cat(rows, dim=0), "action": action, "ret": ret,
            "next_img": next_img, "next_state": next_state, "next_prompt": next_prompt,
            "solved_in_chunk": solved_in_chunk, "at_end": at_end, "future_vid": future_vid,
            "gt_xy": torch.cat([blocks, grip[:, None]], dim=1)}


def hl_gauss_token_loss(model: MicroPi, logits: torch.Tensor, tokens: torch.Tensor, start: int,
                        hl_gauss: bool = True, is_act_ans: bool = False,
                        weights: torch.Tensor | None = None) -> torch.Tensor:
    """Token CE with truncated HL-Gauss (sigma=0.75 bins) on continuous (x,y)/(dx,dy) bins only."""
    pred, tgt = model.token_logits(logits, tokens.shape[1], start), tokens[:, start:]
    valid = tgt != 0
    if not valid.any():
        return pred.sum() * 0.0
    ce = F.cross_entropy(pred.transpose(1, 2), tgt, ignore_index=0, reduction="none")
    if hl_gauss:
        cont = tgt >= BIN0
        if is_act_ans:
            cont = cont & ((torch.arange(tgt.shape[1], device=tgt.device) % model.cfg.action_dim) != 2)[None]
        if cont.any():
            edges = torch.arange(BINS + 1, device=tgt.device, dtype=pred.dtype) - 0.5
            cdf = torch.erf((edges - (tgt[cont] - BIN0).unsqueeze(-1).to(pred.dtype)) / (0.75 * math.sqrt(2.0)))
            p = cdf[:, 1:] - cdf[:, :-1]
            p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            ce = ce.clone()
            ce[cont] = -(p * F.log_softmax(pred[cont], dim=-1)[:, BIN0 : BIN0 + BINS]).sum(dim=-1)
    if weights is None:
        return ce[valid].mean()
    return (((ce * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)) * weights).mean()


def flow_loss(model: MicroPi, action, cache, valid, future_vid=None, video_weight: float = 0.2,
              weights: torch.Tensor | None = None):
    n = len(action)
    sub_cache, sub_valid = [(k[:n], v[:n]) for k, v in cache], valid[:n]
    t_act = 0.999 * (1.0 - torch.rand(n, device=action.device) ** (1.0 / 1.5))
    act_noise = torch.randn_like(action)
    noisy_act = t_act[:, None, None] * action + (1.0 - t_act[:, None, None]) * act_noise
    mse_a = lambda pred, tgt: F.mse_loss(pred, tgt) if weights is None else ((pred - tgt).pow(2).mean((1, 2)) * weights).mean()
    if model.cfg.use_video and future_vid is not None:
        t_vid = 0.999 * (1.0 - torch.rand(n, device=action.device) ** (1.0 / 4.0))
        vid_noise = torch.randn_like(future_vid)
        noisy_vid = t_vid[:, None, None] * future_vid + (1.0 - t_vid[:, None, None]) * vid_noise
        v_act, v_vid = model.velocity(noisy_act, t_act, sub_cache, sub_valid, noisy_vid, t_vid)
        return mse_a(v_act, action - act_noise), F.mse_loss(v_vid, future_vid - vid_noise)
    return mse_a(model.velocity(noisy_act, t_act, sub_cache, sub_valid), action - act_noise), action.new_zeros(())


def value_loss(model: MicroPi, target_model: MicroPi | None, cache, valid, action, ret,
               next_img, next_state, next_prompt, solved_in_chunk, at_end=None, gamma: float = 0.98,
               use_td: bool = True, c51_td: bool = True, hl_gauss_val: bool = True, mw_quantile: bool = True):
    n = len(action)
    v_logits, q_logits = model.evaluate_value([(k[:n], v[:n]) for k, v in cache], valid[:n], action)
    enc = model.value.to_hl_gauss if hl_gauss_val else model.value.to_two_hot
    if use_td and target_model is not None and next_img is not None:
        with torch.no_grad():
            _, n_cache, n_valid = target_model.understand(next_img, next_state, next_prompt)
            next_logits = target_model.evaluate_value(n_cache, n_valid)
        if c51_td:
            p_boot = next_logits.softmax(dim=-1) @ model.value.bellman_proj(gamma)
            if at_end is not None:
                p_boot = torch.where(at_end[:, None], enc(torch.zeros_like(ret)), p_boot)
            tgt_dist = torch.where(solved_in_chunk[:, None], enc(ret.clamp(0.0, 1.0)), p_boot)
        else:
            boot = (gamma ** model.cfg.horizon) * target_model.value.expected(next_logits)
            boot = torch.where(at_end, torch.zeros_like(boot), boot) if at_end is not None else boot
            tgt_dist = enc(torch.where(solved_in_chunk, ret, boot).clamp(0.0, 1.0))
    else:
        tgt_dist = enc(ret.clamp(0.0, 1.0))
    ce = lambda lg: -(tgt_dist * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
    q_raw = (model.value.mann_whitney_quantile(v_logits.detach(), q_logits.detach())
             if mw_quantile else model.value.adv_quantile(v_logits.detach(), q_logits.detach(), update_rms=model.training))
    return ce(v_logits) + ce(q_logits), q_raw


READOUT_HEADS = {"backbone.head", "expert.act_out", "expert.vid_out", "value.v_head", "value.q_head", "vit.aux_spatial", "vit.kp_attn"}
IN_PROJS = {"backbone.state_proj", "backbone.q_proj.0", "expert.act_in", "expert.vid_in", "expert.time.0", "value.act_in", "vit.kp_xy.0"}


def _zeropower_ns5(G: torch.Tensor) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if G.size(0) > G.size(1) else X).to(G.dtype)


class MuonWithAuxAdam(torch.optim.Optimizer):
    """5-step Newton-Schulz Nesterov Muon with Spectral-muP sqrt(d_out/d_in) on hidden 2D matrices + Aux-AdamW."""

    def __init__(self, param_groups):
        super().__init__(param_groups, dict(lr=1e-3, weight_decay=0.0, momentum=0.95, betas=(0.9, 0.95), eps=1e-8, is_muon=False))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            lr, wd = g["lr"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if g.get("is_muon", False):
                    buf = st.setdefault("momentum_buffer", torch.zeros_like(p))
                    buf.lerp_(p.grad, 1.0 - g["momentum"])
                    u = _zeropower_ns5(p.grad.lerp(buf, g["momentum"]))
                    p.mul_(1.0 - lr * wd).add_(u, alpha=-lr * math.sqrt(p.size(0) / p.size(1)))
                else:
                    b1, b2 = g["betas"]
                    st["step"] = st.get("step", 0) + 1
                    m = st.setdefault("exp_avg", torch.zeros_like(p))
                    v = st.setdefault("exp_avg_sq", torch.zeros_like(p))
                    m.lerp_(p.grad, 1.0 - b1)
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                    bc1, bc2 = 1.0 - b1 ** st["step"], 1.0 - b2 ** st["step"]
                    p.mul_(1.0 - lr * wd).addcdiv_(m, v.sqrt().div_(math.sqrt(bc2)).add_(g["eps"]), value=-lr / bc1)


def clip_grads(model: MicroPi, per_tower: bool = True, max_norm: float = 1.0):
    if not per_tower:
        nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        return
    groups = [[*model.vit.parameters(), *model.backbone.parameters()], list(model.expert.parameters())]
    if model.cfg.use_value:
        groups.append(list(model.value.parameters()))
    for params in groups:
        active = [p for p in params if p.grad is not None]
        if active:
            nn.utils.clip_grad_norm_(active, max_norm)


def make_optimizer(model: nn.Module, lr: float, steps: int, weight_decay: float = 0.01,
                   optimizer: str = "mup_adamw", schedule: str = "wsd", lr_muon: float = 0.015):
    modules = dict(model.named_modules())
    buckets: dict[tuple[bool, float, float], list[nn.Parameter]] = {}
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        mname, _, attr = pname.rpartition(".")
        mod = modules[mname]
        is_readout = mname in READOUT_HEADS and attr == "weight"
        is_hidden_2d = isinstance(mod, nn.Linear) and attr == "weight" and not is_readout and mname not in IN_PROJS
        is_conv_w = isinstance(mod, nn.Conv2d) and attr == "weight"
        wd = weight_decay if (is_hidden_2d or is_conv_w) else 0.0
        use_muon = optimizer == "muon" and is_hidden_2d
        if use_muon:
            glr = lr_muon
        elif optimizer in ("mup_adamw", "muon") and (is_hidden_2d or is_readout):
            glr = lr * (128.0 / p.size(1))
        else:
            glr = lr
        buckets.setdefault((use_muon, round(glr, 12), wd), []).append(p)
    groups = [{"params": ps, "lr": glr, "weight_decay": wd, "is_muon": um} for (um, glr, wd), ps in buckets.items()]
    if optimizer == "muon":
        opt = MuonWithAuxAdam(groups)
    elif optimizer in ("adamw", "mup_adamw"):
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    T = max(1, steps)
    if schedule == "wsd":
        warm, cool = max(1, int(round(0.033 * T))), int(round(0.80 * T))
        cool_len = max(1, T - cool)
        shape = lambda s: (min(1.0, (s + 1) / warm) if s < warm else
                           1.0 if s < cool else 0.01 + 0.99 * (1.0 - math.sqrt(min(1.0, (s - cool + 1) / cool_len))))
    elif schedule == "cosine":
        warm = max(1, min(200, T))
        shape = lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / T))))
    else:
        raise ValueError(f"Unknown schedule: {schedule}")
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, shape)


def save_checkpoint(model: MicroPi, path: str, memory_mode: bool = False):
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"cfg": dataclasses.asdict(model.cfg), "memory_mode": memory_mode, "model": model.state_dict()}, path)


def load_checkpoint(path: str, cfg: ModelConfig | None = None) -> MicroPi:
    raw = torch.load(path, map_location=device, weights_only=True)
    is_pkg = isinstance(raw, dict) and "model" in raw and "cfg" in raw
    if cfg is None:
        m_fields = {f.name for f in dataclasses.fields(ModelConfig)}
        cfg = ModelConfig(**{k: v for k, v in raw["cfg"].items() if k in m_fields}) if is_pkg else ModelConfig()
    model = MicroPi(cfg).to(device)
    model.load_state_dict(raw["model"] if is_pkg else raw)
    model.memory_mode = bool(raw.get("memory_mode", False)) if is_pkg else False
    return model.eval()


def train(demos, cfg: ModelConfig | None = None, train_cfg: TrainConfig | None = None,
          save: str | None = None, memory_mode: bool = False, expanded_bench: bool = False,
          mc_warmup_steps: int | None = None):
    cfg, tcfg = (ModelConfig() if cfg is None else cfg), (TrainConfig() if train_cfg is None else train_cfg)
    mc_warm = tcfg.mc_warmup_steps if mc_warmup_steps is None else mc_warmup_steps
    model = MicroPi(cfg).to(device)
    ans_start = cfg.t_prompt + (cfg.t_reason if cfg.use_reasoning else 0)
    mk_opt = lambda n_steps: make_optimizer(model, tcfg.lr, n_steps, tcfg.weight_decay, tcfg.optimizer, tcfg.schedule, tcfg.lr_muon)

    if tcfg.pretrain and tcfg.text_steps > 0:
        opt, sched = mk_opt(tcfg.text_steps)
        for _ in range(tcfg.text_steps):
            tok = text_batch(128, memory_mode=memory_mode)
            loss = model.token_loss(model.understand(None, None, tok)[0], tok, whole_text=True)
            opt.zero_grad(); loss.backward(); clip_grads(model, tcfg.per_tower_clip); opt.step(); sched.step()
        print(f"stage 1 (text only): loss {loss.item():.3f}", flush=True)

    if tcfg.vlm_first and tcfg.vlm_first_steps > 0:
        opt, sched = mk_opt(tcfg.vlm_first_steps)
        n_vlm = max(tcfg.n_act, tcfg.n_ask, 32)
        q_z = torch.zeros(n_vlm, device=device) if cfg.use_value else None
        for _ in range(tcfg.vlm_first_steps):
            b = robot_batch(demos, cfg, 0, n_vlm, use_td=False, memory_mode=memory_mode, expanded_bench=expanded_bench)
            lg_v = model.understand(b["img"], b["state"], b["tokens"], q=q_z)[0]
            l_ask = hl_gauss_token_loss(model, lg_v, b["tokens"], ans_start, hl_gauss=tcfg.hl_gauss_bins)
            l_aux = (tcfg.aux_ground_weight * F.smooth_l1_loss(model.vit._last_aux_xy, b["gt_xy"])
                     if cfg.vit_aux_grounding and model.vit._last_aux_xy is not None else l_ask.new_zeros(()))
            tok = text_batch(tcfg.n_text, memory_mode=memory_mode)
            loss = l_ask + l_aux + tcfg.text_weight * model.token_loss(model.understand(None, None, tok)[0], tok, whole_text=True)
            opt.zero_grad(); loss.backward(); clip_grads(model, tcfg.per_tower_clip); opt.step(); sched.step()
        print(f"stage 1b (vlm-first): ask {l_ask.item():.3f}", flush=True)

    target_model = None
    if cfg.use_value or tcfg.use_ema_eval:
        target_model = MicroPi(cfg).to(device).eval()
        target_model.load_state_dict(model.state_dict())
        for p in target_model.parameters():
            p.requires_grad_(False)
    opt, sched = mk_opt(tcfg.steps)
    n_act, n_ask, history, t0 = tcfg.n_act, (tcfg.n_ask if tcfg.questions else 0), [], time.time()
    for s in range(tcfg.steps):
        td_now = tcfg.use_td and s >= mc_warm
        b = robot_batch(demos, cfg, n_act, n_ask, use_td=td_now, memory_mode=memory_mode, expanded_bench=expanded_bench)
        img_tok = model.vit(b["img"])
        l_aux = (tcfg.aux_ground_weight * F.smooth_l1_loss(model.vit._last_aux_xy, b["gt_xy"])
                 if cfg.vit_aux_grounding and model.vit._last_aux_xy is not None else img_tok.new_zeros(()))
        q_all, pol_w, l_val = None, None, img_tok.new_zeros(())
        if cfg.use_value:
            with torch.no_grad():
                _, v_cache, v_valid = model.backbone(img_tok[:n_act], b["state"][:n_act], b["tokens"][:n_act, :cfg.t_prompt])
            l_val, q_raw = value_loss(
                model, target_model, v_cache, v_valid, b["action"], b["ret"], b["next_img"],
                b["next_state"], b["next_prompt"], b["solved_in_chunk"], b["at_end"], tcfg.gamma,
                use_td=td_now, c51_td=tcfg.c51_td, hl_gauss_val=tcfg.hl_gauss_val, mw_quantile=tcfg.mw_quantile,
            )
            if tcfg.q_mode == "superlevel":
                # Exact unbiased pi_1 superlevel conditioning: p_drop unweighted q=0 BC anchor,
                # else q_in ~ U(0, q_raw) weighted by q_raw (cancels 1/q Bayes distortion -> exact p(a|s, q>=x)).
                is_bc = torch.rand_like(q_raw) < tcfg.q_drop_prob
                q_act = torch.where(is_bc, torch.zeros_like(q_raw), torch.rand_like(q_raw) * q_raw)
                raw_w = torch.where(is_bc, torch.ones_like(q_raw), q_raw)
                pol_w = (raw_w / (raw_w.mean() + 1e-4)).detach()
            elif tcfg.q_mode == "dropout":
                q_act = torch.where(torch.rand_like(q_raw) < tcfg.q_drop_prob, torch.full_like(q_raw, -1.0), q_raw)
            elif tcfg.q_mode == "weighted":
                q_act = torch.rand_like(q_raw) * q_raw
                pol_w = (q_raw / (q_raw.mean() + 1e-4)).detach()
            elif tcfg.q_mode == "naive":
                q_act = torch.rand_like(q_raw) * q_raw
            else:
                raise ValueError(f"Unknown q_mode: {tcfg.q_mode}")
            q_all = torch.cat([q_act, q_act.new_zeros(n_ask)]) if n_ask > 0 else q_act
        logits, cache, valid = model.backbone(img_tok, b["state"], b["tokens"], q=q_all)
        l_act = hl_gauss_token_loss(model, logits[:n_act], b["tokens"][:n_act], ans_start,
                                    hl_gauss=tcfg.hl_gauss_bins, is_act_ans=True, weights=pol_w)
        l_reason = (hl_gauss_token_loss(model, logits[:n_act], b["tokens"][:n_act, :ans_start], cfg.t_prompt,
                                        hl_gauss=False, weights=pol_w) if cfg.use_reasoning else logits.new_zeros(()))
        l_ask = (hl_gauss_token_loss(model, logits[n_act:], b["tokens"][n_act:], ans_start,
                                     hl_gauss=tcfg.hl_gauss_bins) if n_ask > 0 else logits.new_zeros(()))
        l_flow, l_vid = flow_loss(model, b["action"], cache, valid, b["future_vid"], tcfg.video_weight, weights=pol_w)
        tok = text_batch(tcfg.n_text, memory_mode=memory_mode) if (tcfg.n_text > 0 and tcfg.text_weight > 0) else None
        l_txt = model.token_loss(model.understand(None, None, tok)[0], tok, whole_text=True) if tok is not None else logits.new_zeros(())
        loss = (tcfg.bins * l_act + l_reason + l_flow + tcfg.video_weight * l_vid
                + tcfg.value_weight * l_val + tcfg.questions * tcfg.ask_weight * l_ask + tcfg.text_weight * l_txt + l_aux)
        opt.zero_grad(); loss.backward(); clip_grads(model, tcfg.per_tower_clip); opt.step(); sched.step()
        if target_model is not None:
            ema_b = min(tcfg.ema_decay, 1.0 - (1.0 + s) ** (-0.75)) if tcfg.ema_power_warmup else tcfg.ema_decay
            with torch.no_grad():
                for tp, mp in zip(target_model.parameters(), model.parameters()):
                    tp.lerp_(mp, 1.0 - ema_b)
                for tb, mb in zip(target_model.buffers(), model.buffers()):
                    tb.copy_(mb)
        if (s + 1) % tcfg.log_every == 0 or s == 0:
            rec = {"step": s + 1, "act": l_act.item(), "reason": l_reason.item(), "ask": l_ask.item(),
                   "flow": l_flow.item(), "vid": l_vid.item(), "val": l_val.item(), "aux": l_aux.item()}
            history.append(rec)
            extra = ((f" | reason {rec['reason']:.3f}" if cfg.use_reasoning else "")
                     + (f" | val {rec['val']:.3f}" if cfg.use_value else "")
                     + (f" | vid {rec['vid']:.3f}" if cfg.use_video else "")
                     + (f" | aux {rec['aux']:.3f}" if cfg.vit_aux_grounding else ""))
            print(f"stage 2 step {s + 1:5d} | bins {rec['act']:.3f} | ask {rec['ask']:.3f} | flow {rec['flow']:.3f}{extra} | {time.time() - t0:.0f}s", flush=True)
            if save:
                save_checkpoint(target_model if (tcfg.use_ema_eval and target_model is not None) else model, save, memory_mode)
    out_model = target_model if (tcfg.use_ema_eval and target_model is not None) else model
    if save:
        save_checkpoint(out_model, save, memory_mode)
    return out_model, history


@torch.no_grad()
def rollout(model: MicroPi, task_ids, execute: int = 4, q=None, record: bool = False, memory_mode: bool = False, reason_every: int = 8):
    was_train, cfg = model.training, model.cfg
    model.eval()
    task_ids = torch.as_tensor(task_ids, dtype=torch.long, device=device)
    w = World(torch.tensor(MEM_TASKS if memory_mode else TASKS, device=device)[task_ids], memory_mode=memory_mode)
    prompt = (MEM_PROMPTS["act"] if memory_mode else PROMPTS["act"])[task_ids, torch.randint(4, (w.n,), device=device)]
    q_vec = None if not cfg.use_value else torch.ones(w.n, device=device) if q is None else torch.as_tensor(q, dtype=torch.float, device=device).expand(w.n)
    hist = [(w.grip.clone(), w.closed.clone(), w.blocks.clone())] * 4
    finished, frames, reasoning, last_closed = torch.full((w.n,), T_MAX, device=device), [], None, w.closed.clone()
    for t in range(T_MAX):
        if t % execute == 0:
            obs, st = build_obs_img(cfg, w.grip, w.closed, w.blocks, *(hist[-4] if cfg.use_visual_mem else ())), proprio(w.grip, w.closed)
            if not cfg.use_reasoning:
                chunk = model.act(obs, st, prompt, q=q_vec)
            else:
                img_tok = model.vit(obs)
                if reasoning is None or t % reason_every == 0 or (w.closed != last_closed).any():
                    reasoning, last_closed = model._decode_reasoning(img_tok, st, prompt, q=q_vec), w.closed.clone()
                else:
                    toks = torch.cat([prompt, reasoning[:, :2]], dim=1)
                    for _ in range(cfg.t_reason - 2):
                        toks = torch.cat([toks, model.backbone(img_tok, st, toks, q=q_vec)[0][:, -1, 1:].argmax(-1, keepdim=True) + 1], dim=1)
                    reasoning = toks[:, prompt.shape[1]:]
                chunk = model._flow_sample(img_tok, st, torch.cat([prompt, reasoning], dim=1), q=q_vec)
        if record:
            frames.append((w.grip.clone(), w.closed.clone(), w.blocks.clone()))
        if cfg.use_visual_mem:
            hist = hist[-3:] + [(w.grip.clone(), w.closed.clone(), w.blocks.clone())]
        w.step(chunk[:, t % execute])
        finished = torch.where(w.solved() & (finished == T_MAX), t + 1, finished)
    model.train(was_train)
    return {"success": w.solved(), "progress": w.placed().float().mean(1), "steps": finished, "frames": frames, "prompt": prompt}


def evaluate(model: MicroPi, n: int = 400, seed: int = 1234, q=None, memory_mode: bool = False, execute: int = 4):
    torch.manual_seed(seed)
    pool, ho = (MEM_TASKS, MEM_HELD_OUT) if memory_mode else (TASKS, HELD_OUT)
    out = {}
    for name, ids in (("seen", [i for i in range(len(pool)) if i not in ho]), ("held-out", list(ho))):
        r = rollout(model, [ids[i % len(ids)] for i in range(n)], execute=execute, q=q, memory_mode=memory_mode)
        ok = r["success"]
        med = r["steps"][ok].float().cpu().median().item() if ok.any() else float("nan")
        out[name] = (ok.float().mean().item(), r["progress"].mean().item(), med)
        print(f"{name:9s} | success {out[name][0]:6.1%} | progress {out[name][1]:6.1%} | median steps {med:.0f}", flush=True)
    return out


def q_sweep(model: MicroPi, qs=(0.0, 0.25, 0.5, 0.75, 0.9, 0.95), n: int = 400, seed: int = 1234, memory_mode: bool = False, execute: int = 2):
    out = {}
    for qv in qs:
        print(f"--- q = {qv:.2f}", flush=True)
        out[qv] = evaluate(model, n=n, seed=seed, q=qv, memory_mode=memory_mode, execute=execute)
    return out


@torch.no_grad()
def value_calibration(model: MicroPi, demos, n: int = 512, memory_mode: bool = False):
    assert model.cfg.use_value, "value_calibration requires model.cfg.use_value=True"
    model.eval()
    cfg, out, act_tbl = model.cfg, {}, (MEM_PROMPTS["act"] if memory_mode else PROMPTS["act"])
    for qi, qname in enumerate(QUALITY):
        ep = (demos["quality"] == qi).nonzero()[:, 0]
        if len(ep) == 0:
            continue
        e = ep[torch.randint(len(ep), (n,), device=device)]
        t = (torch.rand(n, device=device) * demos["len"][e]).long()
        obs, st = _obs_at(demos, cfg, e, t)
        pr = act_tbl[demos["task_id"][e], torch.randint(4, (n,), device=device)]
        act = demos["action"][e[:, None], (t[:, None] + torch.arange(cfg.horizon, device=device)).clamp(max=T_MAX - 1)]
        vl, ql = model.evaluate_value(*model.understand(obs, st, pr)[1:], act)
        out[qname] = {"V": model.value.expected(vl).mean().item(), "Q": model.value.expected(ql).mean().item(),
                      "q": model.value.adv_quantile(vl, ql, update_rms=False).mean().item()}
        print(f"cal {qname:7s} | V {out[qname]['V']:.3f} | E[Q] {out[qname]['Q']:.3f} | q {out[qname]['q']:.3f}", flush=True)
    return out


@torch.no_grad()
def benchmark(model: MicroPi, n: int = 1000, seed: int = 4321, categories=None,
              held_out_only: bool = False, memory_mode: bool = False, expanded_bench: bool = False):
    model.eval()
    torch.manual_seed(seed)
    cfg, pool = model.cfg, (MEM_TASKS if memory_mode else TASKS)
    demos, ids = collect(n, "good", range(len(pool)), memory_mode=memory_mode), torch.arange(n, device=device)
    t = (torch.rand(n, device=device) * demos["len"]).long()
    s = {**{k: demos[k][ids, t] for k in ("grip", "closed", "blocks", "held", "last_moved", "phase1")},
         "task_id": demos["task_id"], "memory_mode": memory_mode}
    obs, st = _obs_at(demos, cfg, ids, t)
    img_tok = model.vit(obs)
    cats = (active_categories(cfg, expanded_bench) if categories is None
            else categories if isinstance(categories, dict) else {k: ALL_CATEGORIES.get(k, k) for k in categories})
    ans_start, q_z, out = cfg.t_prompt + (cfg.t_reason if cfg.use_reasoning else 0), (torch.zeros(n, device=device) if cfg.use_value else None), {}
    for kind, name in cats.items():
        prompt, answer = ask(kind, s, held_out_only=held_out_only)
        toks = torch.cat([prompt, prompt.new_zeros(n, cfg.t_reason)], dim=1) if cfg.use_reasoning else prompt
        for _ in range(2):
            toks = torch.cat([toks, model.backbone(img_tok, st, toks, q=q_z)[0][:, -1, 1:].argmax(-1, keepdim=True) + 1], dim=1)
        said, truth = toks[:, ans_start:], answer[:, :2]
        right = ((said - truth).abs() <= 0.05 * BINS).all(1) if kind == "find" else ((said == truth) | (truth == 0)).all(1)
        out[name] = right.float().mean().item()
    chance = chance_levels(cats, n=min(n, 2000), seed=seed, held_out_only=held_out_only)
    print("benchmark: " + " | ".join(f"{k} {v:.1%} ({chance[k]:.0%})" for k, v in out.items()), flush=True)
    return out, chance


def demo_gif(model: MicroPi, path: str = "assets/demo.gif", seed: int = 7, size: int = 192, q=None, memory_mode: bool = False):
    from PIL import Image, ImageDraw
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.manual_seed(seed)
    r = rollout(model, [0, 2, 3, 1, 4, 5] if memory_mode else [0, 7, 18] + HELD_OUT[:3], q=q, record=True, memory_mode=memory_mode)
    words = [" ".join(WORDS[i] for i in p if i > 1) for p in r["prompt"].tolist()]
    pages, last = [], int(min(T_MAX, r["steps"].max().item() + 8))
    for grip, closed, blocks in r["frames"][:last]:
        tiles = (render(grip, closed, blocks, size) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        page = Image.new("RGB", (3 * (size + 12) + 12, 2 * (size + 52) + 8), "white")
        draw = ImageDraw.Draw(page)
        for i, tile in enumerate(tiles):
            x, y = 12 + i % 3 * (size + 12), 8 + i // 3 * (size + 52)
            page.paste(Image.fromarray(tile), (x, y))
            line, lines = "", []
            for word in words[i].split():
                if len(line) + len(word) > 32:
                    lines.append(line); line = ""
                line = f"{line} {word}".strip()
            draw.multiline_text((x, y + size + 4), "\n".join(lines + [line]), fill=(40, 40, 40))
        pages.append(page.quantize(64))
    pages[0].save(path, save_all=True, append_images=pages[1:], duration=[70] * (len(pages) - 1) + [1500], loop=0)
    print(f"wrote {path}: {int(r['success'].sum())} of 6 solved", flush=True)


DEFAULT_ABLATIONS = {
    "baseline": {}, "no_pretrain": {"pretrain": False}, "no_insulate": {"insulate": False},
    "no_bins": {"bins": False}, "no_questions": {"questions": False}, "vlm_first": {"vlm_first": True},
    "plus_value": {"use_value": True}, "plus_reasoning": {"use_reasoning": True},
    "plus_video": {"use_video": True}, "plus_multiview": {"use_multiview": True},
    "full_pi1": {"use_value": True, "use_reasoning": True, "use_video": True, "use_multiview": True, "use_visual_mem": True},
}


def ablate(variants: dict | None = None, steps: int = 6000, seeds=(0, 1, 2), csv_path: str = "results.csv"):
    variants, cat_cols = (DEFAULT_ABLATIONS if variants is None else variants), list(ALL_CATEGORIES.values())
    header = ["variant", "seed", "seen_success", "seen_progress", "seen_steps", "held_out_success", "held_out_progress", "held_out_steps", *cat_cols]
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            done = {(row["variant"], int(row["seed"])) for row in csv.DictReader(f)}
    else:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(header)
    m_fields, t_fields = {x.name for x in dataclasses.fields(ModelConfig)}, {x.name for x in dataclasses.fields(TrainConfig)}
    for name, sw in variants.items():
        for seed in seeds:
            if (name, int(seed)) in done:
                print(f"skip {name} seed {seed} (already in {csv_path})", flush=True); continue
            print(f"\n--- {name} | seed {seed}", flush=True)
            torch.manual_seed(seed)
            cfg = ModelConfig(**{k: v for k, v in sw.items() if k in m_fields})
            tcfg = TrainConfig(steps=steps, **{k: v for k, v in sw.items() if k in t_fields})
            model, _ = train(collect(tcfg.n_demos, gamma=tcfg.gamma), cfg, tcfg)
            ctrl, (vlm, _) = evaluate(model, q=0.9 if cfg.use_value else None), benchmark(model)
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([name, seed, *ctrl["seen"], *ctrl["held-out"], *(vlm.get(c, "") for c in cat_cols)])


def run_tests():
    torch.manual_seed(0)
    demos = collect(120)
    cfg = ModelConfig(use_value=True, use_reasoning=True, use_video=True, use_multiview=True,
                      use_visual_mem=True, vit_aux_grounding=True)
    model = MicroPi(cfg).to(device)
    for w in (model.expert.act_out.weight, model.expert.vid_out.weight,
              model.backbone.head.weight, model.value.v_head.weight, model.value.q_head.weight):
        nn.init.normal_(w, std=0.1)
    nn.init.normal_(model.backbone.q_null, std=0.1)
    b, ans_s, q_half = robot_batch(demos, cfg, 8, 6), cfg.t_prompt + cfg.t_reason, torch.full((14,), 0.5, device=device)
    sub = lambda c, v: ([(k[:8], val[:8]) for k, val in c], v[:8])

    logits, cache, valid = model.understand(b["img"], b["state"], b["tokens"], q=q_half)
    assert model.vit._last_aux_xy is not None and model.vit._last_aux_xy.shape == (14, 4, 2)
    l_af, l_vf = flow_loss(model, b["action"], cache, valid, b["future_vid"])
    (l_af + 0.2 * l_vf).backward()
    touched = [n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert touched and all(n.startswith("expert.") for n in touched), f"flow leaked: {touched}"
    model.zero_grad(); print("ok  1/8 knowledge insulation: action + video flow send zero grad to backbone/ViT/value")

    na, nv, ta, tv = torch.randn_like(b["action"]), torch.randn_like(b["future_vid"]), torch.rand(8, device=device), torch.rand(8, device=device)
    va0, vv0 = model.velocity(na, ta, *sub(cache, valid), nv, tv)
    swapped = b["tokens"].clone(); swapped[:, ans_s:] = BIN0
    va1, vv1 = model.velocity(na, ta, *sub(*model.understand(b["img"], b["state"], swapped, q=q_half)[1:]), nv, tv)
    assert torch.allclose(va0, va1, atol=1e-4) and torch.allclose(vv0, vv1, atol=1e-4)
    print("ok  2/8 no peeking: changing discretized answer does not affect expert velocity")

    assert torch.allclose(va0, model.velocity(na, ta, *sub(*model.understand(b["img"], b["state"], b["tokens"][:, :ans_s], q=q_half)[1:]), nv, tv)[0], atol=1e-4)
    print("ok  3/8 prefix caching: inference prefix matches full training sequence")

    assert not torch.allclose(va0, model.velocity(na, ta, *sub(*model.understand(b["img"].flip(0), b["state"], b["tokens"], q=q_half)[1:]), nv, tv)[0], atol=1e-4)
    print("ok  4/8 visual grounding: expert output depends on visual views")

    value_loss(model, model, cache, valid, b["action"], b["ret"], b["next_img"], b["next_state"], b["next_prompt"], b["solved_in_chunk"], b["at_end"])[0].backward()
    vtouched = [n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert vtouched and all(n.startswith("value.") for n in vtouched), f"value leaked: {vtouched}"
    model.zero_grad()
    vl0, ql0 = model.evaluate_value(*sub(cache, valid), b["action"])
    alt_tok = b["tokens"].clone(); alt_tok[:, cfg.t_prompt:] = VOCAB["red"]
    vl1, ql1 = model.evaluate_value(*sub(*model.understand(b["img"], b["state"], alt_tok, q=torch.ones(14, device=device))[1:]), b["action"])
    assert torch.allclose(vl0, vl1, atol=1e-4) and torch.allclose(ql0, ql1, atol=1e-4)
    print("ok  5/8 value insulation: zero grad leak & invariant to q, reasoning, and answer")

    vl_only = model.evaluate_value(*sub(cache, valid))
    vl_alt, ql_alt = model.evaluate_value(*sub(cache, valid), -b["action"] + 1.0)
    assert torch.allclose(vl0, vl_only, atol=1e-4) and torch.allclose(vl0, vl_alt, atol=1e-4) and not torch.allclose(ql0, ql_alt, atol=1e-4)
    print("ok  6/8 tiered value mask: V(s) is invariant to action while Q(s, a) responds to action")

    assert torch.allclose(va0, model.velocity(na, ta, *sub(cache, valid), -nv + 1.0, 1.0 - tv)[0], atol=1e-4)
    assert not torch.allclose(vv0, model.velocity(-na + 1.0, ta, *sub(cache, valid), nv, tv)[1], atol=1e-4)
    print("ok  7/8 asymmetric video mask: actions ignore video tokens; video attends to actions")

    lg0, cq0, vq0 = model.understand(b["img"], b["state"], b["tokens"], q=torch.zeros(14, device=device))
    lg1, cq1, vq1 = model.understand(b["img"], b["state"], b["tokens"], q=torch.ones(14, device=device))
    lgn, _, _ = model.understand(b["img"], b["state"], b["tokens"], q=torch.full((14,), -1.0, device=device))
    L = b["tokens"].shape[1]
    assert torch.allclose(model.token_logits(lg0, L, 1)[:, :cfg.t_prompt - 1], model.token_logits(lg1, L, 1)[:, :cfg.t_prompt - 1], atol=1e-4)
    assert torch.allclose(model.token_logits(lg0, L, 1)[:, :cfg.t_prompt - 1], model.token_logits(lgn, L, 1)[:, :cfg.t_prompt - 1], atol=1e-4)
    assert not torch.allclose(model.token_logits(lg0, L, cfg.t_prompt), model.token_logits(lg1, L, cfg.t_prompt), atol=1e-4)
    assert not torch.allclose(model.token_logits(lg0, L, cfg.t_prompt), model.token_logits(lgn, L, cfg.t_prompt), atol=1e-4)
    assert not torch.allclose(model.velocity(na, ta, *sub(cq0, vq0)), model.velocity(na, ta, *sub(cq1, vq1)), atol=1e-4)
    lg_pref = model.understand(b["img"], b["state"], b["tokens"][:, :cfg.t_prompt], q=torch.ones(14, device=device))[0]
    assert torch.allclose(lg_pref[:, -1], model.token_logits(lg1, L, cfg.t_prompt)[:, 0], atol=1e-4)
    # Stage-1 text-only causality check even when prefix_lm=True
    tok_t = text_batch(8)
    tok_t2 = tok_t.clone(); tok_t2[:, 10:] = VOCAB["red"]
    assert torch.allclose(model.understand(None, None, tok_t)[0][:, :cfg.n_img + 10],
                          model.understand(None, None, tok_t2)[0][:, :cfg.n_img + 10], atol=1e-4)
    print("ok  8/8 causal q conditioning, null-q token, Stage-1 causality & 1-to-1 logit alignment")

    good, wrong = collect(200, "good"), collect(200, "wrong")
    assert good["success"].float().mean() > 0.95 and wrong["success"].float().mean() < 0.05
    print("ok  teacher solves good demos (>95%) and fails wrong demos (<5%)")

    smoke_base = dict(text_steps=2, steps=5, n_act=8, n_ask=4, n_text=4, mc_warmup_steps=1, log_every=5)
    legacy_cfg = ModelConfig(use_value=True, center_img=False, use_coordconv=False, conv_stem=False,
                             vit_2d_rope=False, vit_learn_temp=False, vis_mem_diff=False, prefix_lm=False,
                             mup_init=False, shared_view_rope=False, flow_solver="euler")
    cases = [
        ("baseline", ModelConfig(), TrainConfig(**smoke_base)),
        ("value", ModelConfig(use_value=True), TrainConfig(**smoke_base, q_mode="weighted")),
        ("reasoning", ModelConfig(use_reasoning=True), TrainConfig(**smoke_base, optimizer="adamw", schedule="cosine")),
        ("video", ModelConfig(use_video=True), TrainConfig(**smoke_base)),
        ("legacy_toggles", legacy_cfg, TrainConfig(**smoke_base, optimizer="adamw", schedule="cosine",
                                                   hl_gauss_bins=False, c51_td=False, hl_gauss_val=False,
                                                   mw_quantile=False, q_mode="naive", ema_power_warmup=False, per_tower_clip=False)),
        ("full_muon", ModelConfig(**{**dataclasses.asdict(cfg), "cfg_scale": 1.5}), TrainConfig(**smoke_base, optimizer="muon", q_mode="dropout")),
    ]
    for cname, mcfg, tcfg in cases:
        m, hist = train(demos, mcfg, tcfg)
        assert hist and all(math.isfinite(v) for v in hist[-1].values()), f"NaN in {cname}: {hist}"
    assert m.eval().vit(b["img"][:2]).shape == (2, cfg.n_img, cfg.d_model) and m.vit._last_aux_xy is None
    assert m.act(b["img"][:2], b["state"][:2], b["tokens"][:2, :cfg.t_prompt], solver="euler").shape == (2, cfg.horizon, cfg.action_dim)
    r, (acc, _) = rollout(m, [0, 1], q=0.9), benchmark(m, n=16, expanded_bench=True)
    assert r["success"].shape == (2,) and len(acc) == 7
    print("ok  5-step smoke train (mup_adamw, muon, adamw, wsd, cosine, aux, CFG, midpoint/euler, legacy) + 7-cat benchmark passed", flush=True)
