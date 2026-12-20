"""CLI entrypoint for modular micro_pi (pi_1 recipe: value, reasoning, future video, multi-view, visual memory)."""
import argparse
import torch
from model.config import ModelConfig, TrainConfig, device
from model.train import (
    DEFAULT_ABLATIONS, ablate, benchmark, demo_gif, evaluate,
    load_checkpoint, q_sweep, run_tests, train, value_calibration,
)
from model.world import QUALITY, collect


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="micro_pi: minimal PyTorch implementation of the pi_1 recipe")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("test", help="Run architectural invariance tests and multi-config smoke trains")

    tr = sub.add_parser("train", help="Collect mixed-quality demos, train MicroPi, evaluate, and render GIF")
    tr.add_argument("--value", action="store_true", help="Enable ValueExpert + advantage conditioning q (Sec 3.4)")
    tr.add_argument("--reasoning", action="store_true", help="Enable task + motion reasoning tokens (Sec 3.5)")
    tr.add_argument("--video", action="store_true", help="Enable future-video flow prediction (Sec 3.3)")
    tr.add_argument("--multiview", action="store_true", help="Add wrist gripper camera view (Sec 5)")
    tr.add_argument("--visual-mem", action="store_true", help="Add t-4 visual memory frame (Sec 3.2)")
    tr.add_argument("--aux-grounding", action="store_true", help="Enable Sec 3.1 RoboViT spatial-softmax aux head")
    tr.add_argument("--memory-mode", action="store_true", help="Use history-dependent move-and-return tasks")
    tr.add_argument("--vlm-first", action="store_true", help="Pre-train on VLM questions before Stage 2")
    tr.add_argument("--no-td", action="store_true", help="Use Monte-Carlo return target instead of TD")
    tr.add_argument("--ema-eval", dest="ema_eval", action="store_true", default=True, help="Evaluate and save EMA target weights (default: True)")
    tr.add_argument("--no-ema-eval", dest="ema_eval", action="store_false", help="Disable EMA target evaluation weights")
    tr.add_argument("--optimizer", type=str, default="mup_adamw", choices=("adamw", "mup_adamw", "muon"))
    tr.add_argument("--schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    tr.add_argument("--q-mode", type=str, default="dropout", choices=("dropout", "weighted", "naive"))
    tr.add_argument("--solver", type=str, default="midpoint", choices=("midpoint", "euler"))
    tr.add_argument("--cfg-scale", type=float, default=1.0)
    tr.add_argument("--expanded-bench", action="store_true", help="Include composite VLM questions")
    tr.add_argument("--demos", type=int, default=4000)
    tr.add_argument("--text-steps", type=int, default=600)
    tr.add_argument("--steps", type=int, default=6000)
    tr.add_argument("--eval-n", type=int, default=400)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--q", type=float, default=0.9, help="Advantage quantile q used at eval time when --value is set")
    tr.add_argument("--save", type=str, default="checkpoints/micro_pi.pt")
    tr.add_argument("--gif", type=str, default="assets/demo.gif")

    pl = sub.add_parser("play", help="Load checkpoint, evaluate closed-loop control + VLM benchmark, and save GIF")
    pl.add_argument("--ckpt", type=str, default="checkpoints/micro_pi.pt")
    pl.add_argument("--n", type=int, default=400)
    pl.add_argument("--q", type=float, default=0.9)
    pl.add_argument("--memory-mode", action="store_true")
    pl.add_argument("--expanded-bench", action="store_true")
    pl.add_argument("--gif", type=str, default="assets/demo.gif")
    pl.add_argument("--seed", type=int, default=1234)

    sw = sub.add_parser("sweep", help="Load a --value checkpoint and run q_sweep + value_calibration")
    sw.add_argument("--ckpt", type=str, default="checkpoints/micro_pi.pt")
    sw.add_argument("--n", type=int, default=400)
    sw.add_argument("--qs", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 0.9, 0.95])
    sw.add_argument("--memory-mode", action="store_true")
    sw.add_argument("--seed", type=int, default=1234)

    ab = sub.add_parser("ablate", help="Run resumable multi-seed ablation suite to CSV")
    ab.add_argument("--steps", type=int, default=6000)
    ab.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ab.add_argument("--csv", type=str, default="results.csv")
    ab.add_argument("--variants", type=str, nargs="*", default=None)
    return p


def main():
    args = build_parser().parse_args()
    if args.cmd == "test":
        run_tests()
    elif args.cmd == "train":
        torch.manual_seed(args.seed)
        cfg = ModelConfig(use_value=args.value, use_reasoning=args.reasoning, use_video=args.video,
                          use_multiview=args.multiview, use_visual_mem=args.visual_mem,
                          vit_aux_grounding=args.aux_grounding, flow_solver=args.solver, cfg_scale=args.cfg_scale)
        tcfg = TrainConfig(text_steps=args.text_steps, steps=args.steps, n_demos=args.demos,
                           vlm_first=args.vlm_first, use_td=not args.no_td, use_ema_eval=args.ema_eval,
                           optimizer=args.optimizer, schedule=args.schedule, q_mode=args.q_mode)
        demos = collect(tcfg.n_demos, gamma=tcfg.gamma, memory_mode=args.memory_mode)
        for i, name in enumerate(QUALITY):
            m = demos["quality"] == i
            if m.any():
                print(f"demos {name:7s} {int(m.sum()):5d} | success {demos['success'][m].float().mean().item():6.1%} | "
                      f"mean len {demos['len'][m].float().mean().item():.0f}", flush=True)
        model, _ = train(demos, cfg, tcfg, save=args.save, memory_mode=args.memory_mode,
                         expanded_bench=args.expanded_bench)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{n_params:.2f}M parameters trained on {device}", flush=True)
        q_eval = args.q if cfg.use_value else None
        evaluate(model, n=args.eval_n, q=q_eval, memory_mode=args.memory_mode)
        benchmark(model, n=1000 if args.eval_n == 400 else max(16, args.eval_n),
                  memory_mode=args.memory_mode, expanded_bench=args.expanded_bench)
        if cfg.use_value:
            value_calibration(model, demos, n=min(512, max(16, args.eval_n)), memory_mode=args.memory_mode)
        if args.gif:
            demo_gif(model, path=args.gif, q=q_eval, memory_mode=args.memory_mode)
    elif args.cmd == "play":
        model = load_checkpoint(args.ckpt)
        mem = args.memory_mode or getattr(model, "memory_mode", False)
        q_eval = args.q if model.cfg.use_value else None
        evaluate(model, n=args.n, seed=args.seed, q=q_eval, memory_mode=mem)
        benchmark(model, n=1000 if args.n == 400 else max(16, args.n),
                  memory_mode=mem, expanded_bench=args.expanded_bench)
        if args.gif:
            demo_gif(model, path=args.gif, q=q_eval, memory_mode=mem)
    elif args.cmd == "sweep":
        model = load_checkpoint(args.ckpt)
        assert model.cfg.use_value, f"Checkpoint {args.ckpt} was trained without --value"
        mem = args.memory_mode or getattr(model, "memory_mode", False)
        q_sweep(model, qs=args.qs, n=args.n, seed=args.seed, memory_mode=mem)
        value_calibration(model, collect(512, memory_mode=mem), memory_mode=mem)
    elif args.cmd == "ablate":
        variants = ({k: DEFAULT_ABLATIONS[k] for k in args.variants}
                    if args.variants else DEFAULT_ABLATIONS)
        ablate(variants=variants, steps=args.steps, seeds=args.seeds, csv_path=args.csv)


if __name__ == "__main__":
    main()
