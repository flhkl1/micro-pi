import math
import torch
import torch.nn as nn
from micro_pi import (
    MicroPi,
    ModelConfig,
    TrainConfig,
    collect,
    device,
    flow_loss,
    load_checkpoint,
    robot_batch,
    rollout,
    save_checkpoint,
    train,
    value_loss,
)
from micro_pi.world import BIN0, VOCAB, text_batch


def test_architectural_invariances():
    torch.manual_seed(0)
    cfg = ModelConfig.full()
    m = MicroPi(cfg).to(device)
    for w in (
        m.expert.act_out.weight,
        m.expert.vid_out.weight,
        m.backbone.head.weight,
        m.value.v_head.weight,
        m.value.q_head.weight,
    ):
        nn.init.normal_(w, std=0.1)

    b = robot_batch(collect(120), cfg, 8, 6)
    ans_s = cfg.t_prompt + cfg.t_reason
    qh = torch.full((14,), 0.5, device=device)
    sub = lambda c, v: ([(k[:8], val[:8]) for k, val in c], v[:8])
    eq = lambda x, y: torch.allclose(x, y, atol=1e-4)

    # 1. Knowledge insulation & ViT aux spatial grounding
    _, cache, valid = m.understand(b["img"], b["state"], b["tokens"], q=qh)
    assert m.vit._last_aux_xy is not None and m.vit._last_aux_xy.shape == (14, 4, 2)
    l_af, l_vf = flow_loss(m, b["action"], cache, valid, b["future_vid"])
    (l_af + 0.2 * l_vf).backward()
    touched = [n for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert touched and all(n.startswith("expert.") for n in touched)
    m.zero_grad()

    # 2. No peeking, prefix caching, and visual grounding
    na = torch.randn_like(b["action"])
    nv = torch.randn_like(b["future_vid"])
    ta = torch.rand(8, device=device)
    tv = torch.rand(8, device=device)
    va0, vv0 = m.velocity(na, ta, *sub(cache, valid), nv, tv)

    swapped = b["tokens"].clone()
    swapped[:, ans_s:] = BIN0
    va1, vv1 = m.velocity(na, ta, *sub(*m.understand(b["img"], b["state"], swapped, q=qh)[1:]), nv, tv)
    assert eq(va0, va1) and eq(vv0, vv1)
    assert eq(va0, m.velocity(na, ta, *sub(*m.understand(b["img"], b["state"], b["tokens"][:, :ans_s], q=qh)[1:]), nv, tv)[0])
    assert not eq(va0, m.velocity(na, ta, *sub(*m.understand(b["img"].flip(0), b["state"], b["tokens"], q=qh)[1:]), nv, tv)[0])

    # 3. Value insulation, tiered [V, a_{1:H}, Q] mask, and asymmetric video mask
    value_loss(
        m, m, cache, valid, b["action"], b["ret"], b["next_img"],
        b["next_state"], b["next_prompt"], b["solved_in_chunk"], b["at_end"],
    )[0].backward()
    vtouched = [n for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert vtouched and all(n.startswith("value.") for n in vtouched)
    m.zero_grad()

    alt = b["tokens"].clone()
    alt[:, cfg.t_prompt:] = VOCAB["red"]
    vl0, ql0 = m.evaluate_value(*sub(cache, valid), b["action"])
    vl1, ql1 = m.evaluate_value(*sub(*m.understand(b["img"], b["state"], alt, q=torch.ones(14, device=device))[1:]), b["action"])
    vl_alt, ql_alt = m.evaluate_value(*sub(cache, valid), -b["action"] + 1.0)
    assert eq(vl0, vl1) and eq(ql0, ql1)
    assert eq(vl0, m.evaluate_value(*sub(cache, valid)))
    assert eq(vl0, vl_alt) and not eq(ql0, ql_alt)
    assert eq(va0, m.velocity(na, ta, *sub(cache, valid), -nv + 1.0, 1.0 - tv)[0])
    assert not eq(vv0, m.velocity(-na + 1.0, ta, *sub(cache, valid), nv, tv)[1])

    # 4. Causal q conditioning, Stage-1 text causality, and 1-to-1 logit alignment
    lg0, cq0, vq0 = m.understand(b["img"], b["state"], b["tokens"], q=torch.zeros(14, device=device))
    lg1, cq1, vq1 = m.understand(b["img"], b["state"], b["tokens"], q=torch.ones(14, device=device))
    L = b["tokens"].shape[1]
    assert eq(m.token_logits(lg0, L, 1)[:, :cfg.t_prompt - 1], m.token_logits(lg1, L, 1)[:, :cfg.t_prompt - 1])
    assert not eq(m.token_logits(lg0, L, cfg.t_prompt), m.token_logits(lg1, L, cfg.t_prompt))
    assert not eq(m.velocity(na, ta, *sub(cq0, vq0)), m.velocity(na, ta, *sub(cq1, vq1)))
    lg_pref = m.understand(b["img"], b["state"], b["tokens"][:, :cfg.t_prompt], q=torch.ones(14, device=device))[0]
    assert eq(lg_pref[:, -1], m.token_logits(lg1, L, cfg.t_prompt)[:, 0])

    t1 = text_batch(8)
    t2 = t1.clone()
    t2[:, 10:] = VOCAB["red"]
    assert eq(m.understand(None, None, t1)[0][:, :cfg.n_img + 10], m.understand(None, None, t2)[0][:, :cfg.n_img + 10])


def test_teacher_demos():
    torch.manual_seed(0)
    assert collect(200, "good")["success"].float().mean() > 0.95
    assert collect(200, "wrong")["success"].float().mean() < 0.05


def test_smoke_train_pluggable_hooks_and_checkpoint(tmp_path):
    torch.manual_seed(0)
    demos = collect(120)
    tcfg = TrainConfig(text_steps=2, steps=4, n_act=8, n_ask=4, n_text=4, mc_warmup_steps=1, log_every=4)

    # Custom advantage rule injected externally without modifying MicroPi
    seen_calls = []

    def custom_quantile(v_logits, q_logits, model):
        adv = model.value.advantage(v_logits, q_logits)
        std = adv.std(unbiased=False).clamp(min=1e-3)
        q_raw = 0.5 * (1.0 + torch.erf(adv / (std * math.sqrt(2.0))))
        seen_calls.append(q_raw.shape)
        return q_raw.clamp(0.0, 1.0)

    def custom_condition(q_raw):
        q_act = torch.rand_like(q_raw) * q_raw
        weights = (q_raw / (q_raw.mean() + 1e-4)).detach()
        return q_act, weights

    ckpt_path = str(tmp_path / "micro_pi.pt")
    for cfg in (ModelConfig.minimal(), ModelConfig.full()):
        m, hist = train(demos, cfg, tcfg, save=ckpt_path, quantile_fn=custom_quantile, q_condition_fn=custom_condition)
        assert hist and all(math.isfinite(v) for v in hist[-1].values())
        loaded = load_checkpoint(ckpt_path)
        assert loaded.cfg == cfg
        r = rollout(loaded, [0, 1], q=0.9 if cfg.use_value else None)
        assert r["success"].shape == (2,)
    assert len(seen_calls) == tcfg.steps
