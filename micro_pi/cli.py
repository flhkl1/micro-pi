"""Minimal CLI for training and evaluating standalone MicroPi."""
import argparse
import torch
from micro_pi import ModelConfig, TrainConfig, collect, demo_gif, device, evaluate, load_checkpoint, train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="micro_pi: minimal standalone PyTorch downscaling of pi_1")
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Collect demos, train MicroPi, evaluate, and optionally render demo GIF")
    tr.add_argument("--no-value", action="store_true", help="Disable ValueExpert + advantage conditioning q")
    tr.add_argument("--no-reasoning", action="store_true", help="Disable task + motion reasoning tokens")
    tr.add_argument("--no-video", action="store_true", help="Disable future-video flow prediction")
    tr.add_argument("--multiview", action="store_true", help="Enable wrist gripper camera view")
    tr.add_argument("--visual-mem", action="store_true", help="Enable t-4 visual memory view")
    tr.add_argument("--demos", type=int, default=4000)
    tr.add_argument("--text-steps", type=int, default=600)
    tr.add_argument("--steps", type=int, default=3000)
    tr.add_argument("--eval-n", type=int, default=400)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--q", type=float, default=0.9)
    tr.add_argument("--save", type=str, default="checkpoints/micro_pi.pt")
    tr.add_argument("--gif", type=str, default="")

    ev = sub.add_parser("eval", help="Load a checkpoint, evaluate closed-loop control, and optionally render GIF")
    ev.add_argument("--ckpt", type=str, default="checkpoints/micro_pi.pt")
    ev.add_argument("--n", type=int, default=400)
    ev.add_argument("--q", type=float, default=0.9)
    ev.add_argument("--seed", type=int, default=1234)
    ev.add_argument("--gif", type=str, default="")
    return p


def main():
    args = build_parser().parse_args()
    if args.cmd == "train":
        torch.manual_seed(args.seed)
        cfg = ModelConfig(
            use_value=not args.no_value,
            use_reasoning=not args.no_reasoning,
            use_video=not args.no_video,
            use_multiview=args.multiview,
            use_visual_mem=args.visual_mem,
        )
        tcfg = TrainConfig(text_steps=args.text_steps, steps=args.steps, n_demos=args.demos)
        demos = collect(tcfg.n_demos, gamma=tcfg.gamma)
        model, _ = train(demos, cfg, tcfg, save=args.save)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"{n_params:.2f}M parameters trained on {device}", flush=True)
        q_eval = args.q if cfg.use_value else None
        evaluate(model, n=args.eval_n, q=q_eval)
        if args.gif:
            demo_gif(model, path=args.gif, q=q_eval)
    elif args.cmd == "eval":
        model = load_checkpoint(args.ckpt)
        q_eval = args.q if model.cfg.use_value else None
        evaluate(model, n=args.n, seed=args.seed, q=q_eval)
        if args.gif:
            demo_gif(model, path=args.gif, q=q_eval)


if __name__ == "__main__":
    main()
