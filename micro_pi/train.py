"""Minimal 2-stage pi_1 training loop, rollout, evaluation, and pluggable advantage hooks."""
from collections.abc import Callable
import dataclasses
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from micro_pi.config import ModelConfig, TrainConfig, device
from micro_pi.expert import MicroPi
from micro_pi.world import (
    BIN0, BINS, HELD_OUT, PROMPTS, TASKS, T_MAX, WORDS, World,
    ask, make_reasoning, patchify_video, proprio, render, render_wrist, text_batch, to_bins,
)

QuantileFn = Callable[[torch.Tensor, torch.Tensor, MicroPi], torch.Tensor]
QConditionFn = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]


def active_vqa_kinds(cfg: ModelConfig) -> list[str]:
    kinds = ["find", "holding", "left of", "next"]
    if cfg.use_multiview:
        kinds.append("multi-view")
    if cfg.use_visual_mem:
        kinds.append("video qa")
    return kinds


def build_obs_img(cfg: ModelConfig, grip, closed, blocks, prev_grip=None, prev_closed=None, prev_blocks=None) -> torch.Tensor:
    views = [render(grip, closed, blocks, cfg.img_size)]
    if cfg.use_multiview:
        views.append(render_wrist(grip, closed, blocks, cfg.img_size))
    if cfg.use_visual_mem:
        views.append(render(
            grip if prev_grip is None else prev_grip,
            closed if prev_closed is None else prev_closed,
            blocks if prev_blocks is None else prev_blocks,
            cfg.img_size,
        ))
    return views[0] if cfg.n_views == 1 else torch.stack(views, dim=1)


def _obs_at(demos, cfg: ModelConfig, e, t):
    tp = (t - 4).clamp(min=0)
    prev = (demos["grip"][e, tp], demos["closed"][e, tp], demos["blocks"][e, tp]) if cfg.use_visual_mem else ()
    return build_obs_img(cfg, demos["grip"][e, t], demos["closed"][e, t], demos["blocks"][e, t], *prev), proprio(demos["grip"][e, t], demos["closed"][e, t])


def robot_batch(demos, cfg: ModelConfig, n_act: int, n_ask: int, use_td: bool = True) -> dict:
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
        solved_in_chunk = demos["first_solved"][ea] < (ta + cfg.horizon)
        at_end = (ta + cfg.horizon) >= demos["len"][ea]
        p_act = PROMPTS["act"][task_id[:n_act], torch.randint(4, (n_act,), device=device)]
        mid = [make_reasoning(blocks[:n_act], grip[:n_act], closed[:n_act], held[:n_act], task_id[:n_act])] if cfg.use_reasoning else []
        rows.append(torch.cat([p_act, *mid, to_bins(action, -1, 1).flatten(1)], dim=1))
        if cfg.use_value and use_td:
            next_img, next_state = _obs_at(demos, cfg, ea, (ta + cfg.horizon).clamp(max=T_MAX - 1))
            next_prompt = p_act
        if cfg.use_video:
            vt = (ta[:, None] + cfg.horizon * torch.arange(1, cfg.video_frames + 1, device=device)).clamp(max=T_MAX - 1)
            vf = render(
                demos["grip"][ea[:, None], vt].flatten(0, 1),
                demos["closed"][ea[:, None], vt].flatten(0, 1),
                demos["blocks"][ea[:, None], vt].flatten(0, 1),
                cfg.video_size,
            )
            future_vid = patchify_video(vf.view(n_act, cfg.video_frames, 3, cfg.video_size, cfg.video_size))

    if n_ask > 0:
        kinds = active_vqa_kinds(cfg)
        off = int(torch.randint(len(kinds), (1,)).item())
        for i, kind in enumerate(kinds[off:] + kinds[:off]):
            lo, hi = n_act + n_ask * i // len(kinds), n_act + n_ask * (i + 1) // len(kinds)
            if hi > lo:
                m = slice(lo, hi)
                p_q, a_q = ask(kind, {
                    "blocks": blocks[m], "held": held[m], "grip": grip[m],
                    "task_id": task_id[m], "last_moved": demos["last_moved"][e[m], t[m]],
                })
                rows.append(torch.cat([p_q, *([p_q.new_zeros(hi - lo, cfg.t_reason)] if cfg.use_reasoning else []), a_q], dim=1))

    return {
        "img": img, "state": state, "tokens": torch.cat(rows, dim=0), "action": action, "ret": ret,
        "next_img": next_img, "next_state": next_state, "next_prompt": next_prompt,
        "solved_in_chunk": solved_in_chunk, "at_end": at_end, "future_vid": future_vid,
        "gt_xy": torch.cat([blocks, grip[:, None]], dim=1),
    }


def hl_gauss_token_loss(
    model: MicroPi, logits: torch.Tensor, tokens: torch.Tensor, start: int,
    is_act_ans: bool = False, weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Token cross-entropy with truncated HL-Gauss (sigma=0.75 bins) on continuous coordinate/action bins."""
    pred, tgt = model.token_logits(logits, tokens.shape[1], start), tokens[:, start:]
    valid = tgt != 0
    if not valid.any():
        return pred.sum() * 0.0
    ce = F.cross_entropy(pred.transpose(1, 2), tgt, ignore_index=0, reduction="none")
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


def flow_loss(model: MicroPi, action, cache, valid, future_vid=None, weights: torch.Tensor | None = None):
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


def value_loss(
    model: MicroPi, target_model: MicroPi | None, cache, valid, action, ret,
    next_img, next_state, next_prompt, solved_in_chunk, at_end=None,
    gamma: float = 0.98, use_td: bool = True, quantile_fn: QuantileFn | None = None,
):
    """Distributional C51 Bellman TD + HL-Gauss loss for ValueExpert; returns (loss, q_raw)."""
    n = len(action)
    v_logits, q_logits = model.evaluate_value([(k[:n], v[:n]) for k, v in cache], valid[:n], action)
    enc = model.value.to_hl_gauss
    if use_td and target_model is not None and next_img is not None:
        with torch.no_grad():
            _, n_cache, n_valid = target_model.understand(next_img, next_state, next_prompt)
            next_logits = target_model.evaluate_value(n_cache, n_valid)
        p_boot = next_logits.softmax(dim=-1) @ model.value.bellman_proj(gamma)
        if at_end is not None:
            p_boot = torch.where(at_end[:, None], enc(torch.zeros_like(ret)), p_boot)
        tgt_dist = torch.where(solved_in_chunk[:, None], enc(ret.clamp(0.0, 1.0)), p_boot)
    else:
        tgt_dist = enc(ret.clamp(0.0, 1.0))
    ce = lambda lg: -(tgt_dist * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
    with torch.no_grad():
        q_raw = (
            model.value.quantile(v_logits.detach(), q_logits.detach())
            if quantile_fn is None
            else quantile_fn(v_logits.detach(), q_logits.detach(), model)
        )
    return ce(v_logits) + ce(q_logits), q_raw


def default_q_condition(q_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Default superlevel conditioning: sample q_in ~ U(0, q_raw) with no extra loss reweighting."""
    return torch.rand_like(q_raw) * q_raw, None


READOUT_HEADS = {"backbone.head", "expert.act_out", "expert.vid_out", "value.v_head", "value.q_head", "vit.kp_attn"}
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
    """5-step Newton-Schulz Nesterov Muon with Spectral-muP scaling on hidden 2D matrices + Aux-AdamW."""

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


def clip_grads(model: MicroPi, max_norm: float = 1.0):
    groups = [[*model.vit.parameters(), *model.backbone.parameters()], list(model.expert.parameters())]
    if model.cfg.use_value:
        groups.append(list(model.value.parameters()))
    for params in groups:
        active = [p for p in params if p.grad is not None]
        if active:
            nn.utils.clip_grad_norm_(active, max_norm)


def make_optimizer(model: nn.Module, lr: float, steps: int, weight_decay: float = 0.01, lr_muon: float = 0.02):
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
        glr = lr_muon if is_hidden_2d else (lr * (128.0 / p.size(1)) if is_readout else lr)
        buckets.setdefault((is_hidden_2d, round(glr, 12), wd), []).append(p)
    groups = [{"params": ps, "lr": glr, "weight_decay": wd, "is_muon": um} for (um, glr, wd), ps in buckets.items()]
    opt = MuonWithAuxAdam(groups)

    T = max(1, steps)
    warm, cool = max(1, int(round(0.033 * T))), int(round(0.80 * T))
    cool_len = max(1, T - cool)
    shape = lambda s: (
        min(1.0, (s + 1) / warm) if s < warm else
        1.0 if s < cool else
        0.01 + 0.99 * (1.0 - math.sqrt(min(1.0, (s - cool + 1) / cool_len)))
    )
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, shape)


def save_checkpoint(model: MicroPi, path: str):
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"cfg": dataclasses.asdict(model.cfg), "model": model.state_dict()}, path)


def load_checkpoint(path: str, cfg: ModelConfig | None = None) -> MicroPi:
    raw = torch.load(path, map_location=device, weights_only=True)
    is_pkg = isinstance(raw, dict) and "model" in raw and "cfg" in raw
    if cfg is None:
        m_fields = {f.name for f in dataclasses.fields(ModelConfig)}
        cfg = ModelConfig(**{k: v for k, v in raw["cfg"].items() if k in m_fields}) if is_pkg else ModelConfig()
    model = MicroPi(cfg).to(device)
    model.load_state_dict(raw["model"] if is_pkg else raw)
    return model.eval()


def train(
    demos,
    cfg: ModelConfig | None = None,
    train_cfg: TrainConfig | None = None,
    save: str | None = None,
    quantile_fn: QuantileFn | None = None,
    q_condition_fn: QConditionFn | None = None,
) -> tuple[MicroPi, list[dict]]:
    """Train MicroPi in two stages: (1) text pretraining, (2) joint vision-language-action-value-video.

    Args:
        quantile_fn: Optional hook (v_logits, q_logits, model) -> q_raw in [0, 1].
            Defaults to ValueExpert.quantile (CDF of V at E[Q]).
        q_condition_fn: Optional hook (q_raw) -> (q_act, loss_weights).
            Defaults to default_q_condition (q_act ~ U(0, q_raw), unweighted).
    """
    cfg = ModelConfig() if cfg is None else cfg
    tcfg = TrainConfig() if train_cfg is None else train_cfg
    q_cond = default_q_condition if q_condition_fn is None else q_condition_fn
    model = MicroPi(cfg).to(device)
    ans_start = cfg.t_prompt + (cfg.t_reason if cfg.use_reasoning else 0)
    mk_opt = lambda n_steps: make_optimizer(model, tcfg.lr, n_steps, tcfg.weight_decay, tcfg.lr_muon)

    if tcfg.pretrain and tcfg.text_steps > 0:
        opt, sched = mk_opt(tcfg.text_steps)
        for _ in range(tcfg.text_steps):
            tok = text_batch(128)
            loss = model.token_loss(model.understand(None, None, tok)[0], tok, whole_text=True)
            opt.zero_grad(); loss.backward(); clip_grads(model); opt.step(); sched.step()
        print(f"stage 1 (text only): loss {loss.item():.3f}", flush=True)

    target_model = None
    if cfg.use_value or tcfg.use_ema_eval:
        target_model = MicroPi(cfg).to(device).eval()
        target_model.load_state_dict(model.state_dict())
        for p in target_model.parameters():
            p.requires_grad_(False)

    opt, sched = mk_opt(tcfg.steps)
    n_act, n_ask, history, t0 = tcfg.n_act, tcfg.n_ask, [], time.time()
    for s in range(tcfg.steps):
        td_now = tcfg.use_td and s >= tcfg.mc_warmup_steps
        b = robot_batch(demos, cfg, n_act, n_ask, use_td=td_now)
        img_tok = model.vit(b["img"])
        l_aux = (
            tcfg.aux_ground_weight * F.smooth_l1_loss(model.vit._last_aux_xy, b["gt_xy"])
            if cfg.vit_aux_grounding and model.vit._last_aux_xy is not None
            else img_tok.new_zeros(())
        )
        q_all, pol_w, l_val = None, None, img_tok.new_zeros(())
        if cfg.use_value:
            with torch.no_grad():
                _, v_cache, v_valid = model.backbone(img_tok[:n_act], b["state"][:n_act], b["tokens"][:n_act, :cfg.t_prompt])
            l_val, q_raw = value_loss(
                model, target_model, v_cache, v_valid, b["action"], b["ret"], b["next_img"],
                b["next_state"], b["next_prompt"], b["solved_in_chunk"], b["at_end"],
                gamma=tcfg.gamma, use_td=td_now, quantile_fn=quantile_fn,
            )
            q_act, pol_w = q_cond(q_raw)
            q_all = torch.cat([q_act, q_act.new_zeros(n_ask)]) if n_ask > 0 else q_act

        logits, cache, valid = model.backbone(img_tok, b["state"], b["tokens"], q=q_all)
        l_act = hl_gauss_token_loss(model, logits[:n_act], b["tokens"][:n_act], ans_start, is_act_ans=True, weights=pol_w)
        l_reason = (
            hl_gauss_token_loss(model, logits[:n_act], b["tokens"][:n_act, :ans_start], cfg.t_prompt, weights=pol_w)
            if cfg.use_reasoning else logits.new_zeros(())
        )
        l_ask = hl_gauss_token_loss(model, logits[n_act:], b["tokens"][n_act:], ans_start) if n_ask > 0 else logits.new_zeros(())
        l_flow, l_vid = flow_loss(model, b["action"], cache, valid, b["future_vid"], weights=pol_w)
        tok = text_batch(tcfg.n_text) if (tcfg.n_text > 0 and tcfg.text_weight > 0) else None
        l_txt = model.token_loss(model.understand(None, None, tok)[0], tok, whole_text=True) if tok is not None else logits.new_zeros(())

        loss = (
            l_act + l_reason + l_flow + tcfg.video_weight * l_vid
            + tcfg.value_weight * l_val + tcfg.ask_weight * l_ask + tcfg.text_weight * l_txt + l_aux
        )
        opt.zero_grad(); loss.backward(); clip_grads(model); opt.step(); sched.step()

        if target_model is not None:
            ema_b = min(tcfg.ema_decay, 1.0 - (1.0 + s) ** (-0.75))
            with torch.no_grad():
                for tp, mp in zip(target_model.parameters(), model.parameters()):
                    tp.lerp_(mp, 1.0 - ema_b)
                for tb, mb in zip(target_model.buffers(), model.buffers()):
                    tb.copy_(mb)

        if (s + 1) % tcfg.log_every == 0 or s == 0:
            rec = {
                "step": s + 1, "act": l_act.item(), "reason": l_reason.item(), "ask": l_ask.item(),
                "flow": l_flow.item(), "vid": l_vid.item(), "val": l_val.item(), "aux": l_aux.item(),
            }
            history.append(rec)
            extra = (
                (f" | reason {rec['reason']:.3f}" if cfg.use_reasoning else "")
                + (f" | val {rec['val']:.3f}" if cfg.use_value else "")
                + (f" | vid {rec['vid']:.3f}" if cfg.use_video else "")
            )
            print(f"stage 2 step {s + 1:5d} | bins {rec['act']:.3f} | ask {rec['ask']:.3f} | flow {rec['flow']:.3f}{extra} | {time.time() - t0:.0f}s", flush=True)
            if save:
                save_checkpoint(target_model if (tcfg.use_ema_eval and target_model is not None) else model, save)

    out_model = target_model if (tcfg.use_ema_eval and target_model is not None) else model
    if save:
        save_checkpoint(out_model, save)
    return out_model, history


@torch.no_grad()
def rollout(model: MicroPi, task_ids, execute: int = 4, q=None, record: bool = False, reason_every: int = 8) -> dict:
    was_train, cfg = model.training, model.cfg
    model.eval()
    task_ids = torch.as_tensor(task_ids, dtype=torch.long, device=device)
    w = World(torch.tensor(TASKS, device=device)[task_ids])
    prompt = PROMPTS["act"][task_ids, torch.randint(4, (w.n,), device=device)]
    q_vec = None if not cfg.use_value else torch.ones(w.n, device=device) if q is None else torch.as_tensor(q, dtype=torch.float, device=device).expand(w.n)
    hist = [(w.grip.clone(), w.closed.clone(), w.blocks.clone())] * 4
    finished, frames, reasoning, last_closed = torch.full((w.n,), T_MAX, device=device), [], None, w.closed.clone()

    for t in range(T_MAX):
        if t % execute == 0:
            obs = build_obs_img(cfg, w.grip, w.closed, w.blocks, *(hist[-4] if cfg.use_visual_mem else ()))
            st = proprio(w.grip, w.closed)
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


def evaluate(model: MicroPi, n: int = 400, seed: int = 1234, q=None, execute: int = 4) -> dict:
    torch.manual_seed(seed)
    out = {}
    for name, ids in (("seen", [i for i in range(len(TASKS)) if i not in HELD_OUT]), ("held-out", list(HELD_OUT))):
        r = rollout(model, [ids[i % len(ids)] for i in range(n)], execute=execute, q=q)
        ok = r["success"]
        med = r["steps"][ok].float().cpu().median().item() if ok.any() else float("nan")
        out[name] = (ok.float().mean().item(), r["progress"].mean().item(), med)
        print(f"{name:9s} | success {out[name][0]:6.1%} | progress {out[name][1]:6.1%} | median steps {med:.0f}", flush=True)
    return out


def demo_gif(model: MicroPi, path: str = "assets/demo.gif", seed: int = 7, size: int = 192, q=None):
    from PIL import Image, ImageDraw
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.manual_seed(seed)
    r = rollout(model, [0, 7, 18] + HELD_OUT[:3], q=q, record=True)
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
