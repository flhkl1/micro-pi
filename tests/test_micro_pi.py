import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch, torch.nn as nn
from model.config import ModelConfig, device
from model.expert import MicroPi
from model.train import flow_loss, robot_batch, value_loss
from model.world import BIN0, VOCAB, collect, text_batch


def test_architectural_invariances():
    torch.manual_seed(0)
    cfg = ModelConfig(use_value=True, use_reasoning=True, use_video=True, use_multiview=True, use_visual_mem=True, vit_aux_grounding=True)
    m = MicroPi(cfg).to(device)
    for w in (m.expert.act_out.weight, m.expert.vid_out.weight, m.backbone.head.weight, m.value.v_head.weight, m.value.q_head.weight, m.backbone.q_null):
        nn.init.normal_(w, std=0.1)
    b, ans_s, qh = robot_batch(collect(120), cfg, 8, 6), cfg.t_prompt + cfg.t_reason, torch.full((14,), 0.5, device=device)
    sub, eq = (lambda c, v: ([(k[:8], val[:8]) for k, val in c], v[:8])), (lambda x, y: torch.allclose(x, y, atol=1e-4))

    # 1. Knowledge insulation & ViT aux spatial grounding
    _, cache, valid = m.understand(b["img"], b["state"], b["tokens"], q=qh)
    assert m.vit._last_aux_xy is not None and m.vit._last_aux_xy.shape == (14, 4, 2)
    l_af, l_vf = flow_loss(m, b["action"], cache, valid, b["future_vid"])
    (l_af + 0.2 * l_vf).backward()
    touched = [n for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert touched and all(n.startswith("expert.") for n in touched)
    m.zero_grad()

    # 2-4. No peeking, prefix caching, visual grounding
    na, nv, ta, tv = torch.randn_like(b["action"]), torch.randn_like(b["future_vid"]), torch.rand(8, device=device), torch.rand(8, device=device)
    va0, vv0 = m.velocity(na, ta, *sub(cache, valid), nv, tv)
    swapped, alt = b["tokens"].clone(), b["tokens"].clone()
    swapped[:, ans_s:], alt[:, cfg.t_prompt:] = BIN0, VOCAB["red"]
    va1, vv1 = m.velocity(na, ta, *sub(*m.understand(b["img"], b["state"], swapped, q=qh)[1:]), nv, tv)
    assert eq(va0, va1) and eq(vv0, vv1)
    assert eq(va0, m.velocity(na, ta, *sub(*m.understand(b["img"], b["state"], b["tokens"][:, :ans_s], q=qh)[1:]), nv, tv)[0])
    assert not eq(va0, m.velocity(na, ta, *sub(*m.understand(b["img"].flip(0), b["state"], b["tokens"], q=qh)[1:]), nv, tv)[0])

    # 5-7. Value insulation, tiered value mask, asymmetric video mask
    value_loss(m, m, cache, valid, b["action"], b["ret"], b["next_img"], b["next_state"], b["next_prompt"], b["solved_in_chunk"], b["at_end"])[0].backward()
    vtouched = [n for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert vtouched and all(n.startswith("value.") for n in vtouched)
    m.zero_grad()
    vl0, ql0 = m.evaluate_value(*sub(cache, valid), b["action"])
    vl1, ql1 = m.evaluate_value(*sub(*m.understand(b["img"], b["state"], alt, q=torch.ones(14, device=device))[1:]), b["action"])
    vl_alt, ql_alt = m.evaluate_value(*sub(cache, valid), -b["action"] + 1.0)
    assert eq(vl0, vl1) and eq(ql0, ql1) and eq(vl0, m.evaluate_value(*sub(cache, valid))) and eq(vl0, vl_alt) and not eq(ql0, ql_alt)
    assert eq(va0, m.velocity(na, ta, *sub(cache, valid), -nv + 1.0, 1.0 - tv)[0]) and not eq(vv0, m.velocity(-na + 1.0, ta, *sub(cache, valid), nv, tv)[1])

    # 8. Causal q conditioning, null-q token, Stage-1 causality & 1-to-1 logit alignment
    lg0, cq0, vq0 = m.understand(b["img"], b["state"], b["tokens"], q=torch.zeros(14, device=device))
    lg1, cq1, vq1 = m.understand(b["img"], b["state"], b["tokens"], q=torch.ones(14, device=device))
    lgn = m.understand(b["img"], b["state"], b["tokens"], q=torch.full((14,), -1.0, device=device))[0]
    L, t1 = b["tokens"].shape[1], text_batch(8)
    t2 = t1.clone(); t2[:, 10:] = VOCAB["red"]
    assert eq(m.token_logits(lg0, L, 1)[:, :cfg.t_prompt - 1], m.token_logits(lg1, L, 1)[:, :cfg.t_prompt - 1])
    assert eq(m.token_logits(lg0, L, 1)[:, :cfg.t_prompt - 1], m.token_logits(lgn, L, 1)[:, :cfg.t_prompt - 1])
    assert not eq(m.token_logits(lg0, L, cfg.t_prompt), m.token_logits(lg1, L, cfg.t_prompt)) and not eq(m.token_logits(lg0, L, cfg.t_prompt), m.token_logits(lgn, L, cfg.t_prompt))
    assert not eq(m.velocity(na, ta, *sub(cq0, vq0)), m.velocity(na, ta, *sub(cq1, vq1)))
    assert eq(m.understand(b["img"], b["state"], b["tokens"][:, :cfg.t_prompt], q=torch.ones(14, device=device))[0][:, -1], m.token_logits(lg1, L, cfg.t_prompt)[:, 0])
    assert eq(m.understand(None, None, t1)[0][:, :cfg.n_img + 10], m.understand(None, None, t2)[0][:, :cfg.n_img + 10])


def test_teacher_demos():
    torch.manual_seed(0)
    assert collect(200, "good")["success"].float().mean() > 0.95 and collect(200, "wrong")["success"].float().mean() < 0.05
