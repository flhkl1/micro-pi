"""Batched 2D tabletop world, multi-view renderer, mixed-quality demos, and tokenization."""
import torch
import torch.nn.functional as F
from micro_pi.config import device

COLORS, SIDES = ["red", "green", "blue"], ["left", "right"]
STEP, REACH = 0.05, 0.06
TRAY_X, TRAY_Y, TRAY_W, TRAY_H = (0.10, 0.90), 0.5, 0.10, 0.20
T_MAX, WRIST_ZOOM, WRIST_NEAR = 120, 0.35, 0.10

# 24 two-step pick-and-place tasks; 4 held out of demos for zero-shot instruction eval
TASKS = [((a, s), (b, u)) for a in range(3) for b in range(3) if a != b for s in range(2) for u in range(2)]
HELD_OUT = [1, 10, 15, 20]


class World:
    """Vectorized 2D tabletop: 3 colored blocks, 2 trays, 1 gripper, two-step instructions."""

    def __init__(self, task: torch.Tensor):
        """task: (n, 2, 2) long tensor of two (block_idx, tray_idx) goals."""
        n, d = len(task), task.device
        self.task, self.n = task, n
        self.grip = torch.rand(n, 2, device=d) * 0.8 + 0.1
        self.closed = torch.zeros(n, dtype=torch.bool, device=d)
        self.held = torch.full((n,), -1, dtype=torch.long, device=d)
        self.last_moved = torch.full((n,), -1, dtype=torch.long, device=d)
        lo, size = torch.tensor([0.28, 0.10], device=d), torch.tensor([0.44, 0.80], device=d)
        self.blocks = torch.rand(n, 3, 2, device=d) * size + lo
        for _ in range(60):
            gap = torch.stack([(self.blocks[:, i] - self.blocks[:, j]).norm(dim=-1) for i, j in ((0, 1), (0, 2), (1, 2))])
            self.blocks = torch.where((gap.amin(0) < 0.16)[:, None, None], torch.rand(n, 3, 2, device=d) * size + lo, self.blocks)

    def placed(self, task: torch.Tensor | None = None) -> torch.Tensor:
        """(n, 2) bool: whether each goal block rests inside its target tray."""
        task = self.task if task is None else task
        pos = self.blocks.gather(1, task[:, :, :1].expand(-1, -1, 2))
        tray_x = torch.tensor(TRAY_X, device=pos.device)[task[:, :, 1]]
        return (((pos[..., 0] - tray_x).abs() < TRAY_W) & ((pos[..., 1] - TRAY_Y).abs() < TRAY_H)) & (self.held[:, None] != task[:, :, 0])

    def solved(self, task: torch.Tensor | None = None) -> torch.Tensor:
        return self.placed(task).all(1)

    def step(self, action: torch.Tensor):
        """action: (n, 3) in [-1, 1] = (dx, dy, close_gripper if > 0)."""
        prev = self.blocks
        self.grip = (self.grip + action[:, :2].clamp(-1, 1) * STEP).clamp(0, 1)
        self.closed = action[:, 2] > 0
        near, which = (self.blocks - self.grip[:, None]).norm(dim=-1).min(dim=1)
        self.held = torch.where(self.closed, torch.where(self.closed & (self.held < 0) & (near < REACH), which, self.held), -1)
        carried = torch.arange(3, device=self.held.device)[None] == self.held[:, None]
        self.blocks = torch.where(carried[..., None], self.grip[:, None], self.blocks)
        moved = (self.blocks - prev).norm(dim=-1) > 1e-6
        self.last_moved = torch.where(moved.any(1), moved.long().argmax(1), self.last_moved)


PALETTE = torch.tensor([[0.86, 0.20, 0.18], [0.18, 0.62, 0.28], [0.16, 0.38, 0.85]])


def _draw(x, y, scale, grip, closed, blocks):
    d = grip.device
    cover = lambda sd: (0.5 - sd * scale).clamp(0, 1)
    paint = lambda img, mask, col: img + mask[:, None] * (col.view(1, 3, 1, 1) - img)
    img = torch.full((len(grip), 3, *x.shape[-2:]), 0.88, device=d)
    img = paint(img, cover(torch.maximum((x - 0.5).abs() - 0.5, (y - 0.5).abs() - 0.5)), torch.tensor([0.96, 0.96, 0.96], device=d))
    for tx in TRAY_X:
        img = paint(img, cover(torch.maximum((x - tx).abs() - TRAY_W, (y - TRAY_Y).abs() - TRAY_H)), torch.tensor([0.78, 0.76, 0.72], device=d))
    for b in range(3):
        box = torch.maximum((x - blocks[:, b, 0, None, None]).abs(), (y - blocks[:, b, 1, None, None]).abs())
        img = paint(img, cover(box - 0.05), PALETTE[b].to(d))
    r = ((x - grip[:, 0, None, None]) ** 2 + (y - grip[:, 1, None, None]) ** 2).sqrt()
    return paint(img, cover((r - torch.where(closed, 0.025, 0.065)[:, None, None]).abs() - 0.013), torch.tensor([0.1, 0.1, 0.1], device=d))


def render(grip, closed, blocks, size: int = 32) -> torch.Tensor:
    """Overhead table view -> (n, 3, size, size) in [0, 1]."""
    c = (torch.arange(size, device=grip.device) + 0.5) / size
    y, x = torch.meshgrid(c, c, indexing="ij")
    return _draw(x[None], y[None], size, grip, closed, blocks)


def render_wrist(grip, closed, blocks, size: int = 32, zoom: float = WRIST_ZOOM) -> torch.Tensor:
    """Close-up camera centered on gripper -> (n, 3, size, size) in [0, 1]."""
    c = ((torch.arange(size, device=grip.device) + 0.5) / size - 0.5) * zoom
    dy, dx = torch.meshgrid(c, c, indexing="ij")
    return _draw(grip[:, 0, None, None] + dx, grip[:, 1, None, None] + dy, size / zoom, grip, closed, blocks)


def patchify_video(frames: torch.Tensor) -> torch.Tensor:
    """(B, F, 3, S, S) -> (B, F * (S//2)^2, 12) 2x2 RGB patches."""
    B, F_, C, S, _ = frames.shape
    g = S // 2
    return frames.view(B, F_, C, g, 2, g, 2).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, F_ * g * g, C * 4)


def unpatchify_video(patches: torch.Tensor, size: int = 8) -> torch.Tensor:
    """(B, F * (S//2)^2, 12) -> (B, F, 3, S, S)."""
    B, N, _ = patches.shape
    g = size // 2
    return patches.view(B, N // (g * g), g, g, 3, 2, 2).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, -1, 3, size, size)


def proprio(grip: torch.Tensor, closed: torch.Tensor) -> torch.Tensor:
    return torch.cat([grip * 2 - 1, closed[:, None].float() * 2 - 1], dim=-1)


# ---------------------------------------------------------------------------------------
# Scripted mixed-quality demonstrations & discounted return logging
# ---------------------------------------------------------------------------------------
QUALITY = ["good", "slow", "wander", "fumble", "wrong"]
MIX = [0.40, 0.15, 0.15, 0.15, 0.15]


def teacher(w: World, goal, speed, way, seen) -> torch.Tensor:
    ids = torch.arange(w.n, device=w.grip.device)
    placed = w.placed(goal)
    k = (~placed).long().argmax(1)
    block, tray = goal[ids, k, 0], goal[ids, k, 1]
    holding = w.held == block
    slot = torch.stack([torch.tensor(TRAY_X, device=ids.device)[tray], TRAY_Y - 0.09 + 0.18 * k], dim=-1)
    target = torch.where(holding[:, None], slot, w.blocks[ids, block])
    leg = 2 * k + holding.long()
    detour = ~seen[ids, leg]
    delta = torch.where(detour[:, None], way[ids, leg], target) - w.grip
    dist = delta.norm(dim=-1)
    seen[ids, leg] |= dist < 0.05
    there = (dist < 0.025) & ~detour
    move = (delta / STEP) * (speed / (delta / STEP).norm(dim=-1).clamp(min=1e-6)).clamp(max=1)[:, None]
    close, done = torch.where(holding, ~there, there), placed.all(1)
    return torch.cat([torch.where(done[:, None], 0.0, move), torch.where(close & ~done, 1.0, -1.0)[:, None]], dim=-1)


def collect(n: int, quality=None, tasks=None, mix=None, gamma: float = 0.98) -> dict[str, torch.Tensor]:
    """Roll out n scripted demonstrations and log discounted step-to-solve return gamma**(t_sol - t)."""
    tasks = [i for i in range(len(TASKS)) if i not in HELD_OUT] if tasks is None else list(tasks)
    task_id = torch.tensor(tasks, device=device)[torch.randint(len(tasks), (n,), device=device)]
    w = World(torch.tensor(TASKS, device=device)[task_id])
    q = (
        torch.multinomial(torch.tensor(MIX if mix is None else mix, dtype=torch.float, device=device), n, replacement=True)
        if quality is None
        else torch.full((n,), QUALITY.index(quality) if isinstance(quality, str) else int(quality), device=device)
    )
    speed = torch.where(q == 1, 0.4, 1.0)
    way = torch.rand(n, 4, 2, device=device) * 0.8 + 0.1
    seen = (q != 2)[:, None].repeat(1, 4)
    goal = w.task.clone()
    wrong = (q == 4).nonzero()[:, 0]
    flip = torch.randint(2, (n,), device=device)
    goal[wrong, flip[wrong], 1] = 1 - goal[wrong, flip[wrong], 1]

    keys = ("grip", "closed", "held", "blocks", "action", "last_moved", "true_solved", "done")
    log = {k: [] for k in keys}
    for _ in range(T_MAX):
        a = teacher(w, goal, speed, way, seen)
        a[:, 2] = torch.where((q == 3) & (w.held >= 0) & (torch.rand(n, device=device) < 0.08), -1.0, a[:, 2])
        for k, v in zip(keys, (w.grip, w.closed, w.held, w.blocks, a, w.last_moved, w.solved(), w.solved(goal))):
            log[k].append(v.clone())
        w.step(a + torch.cat([torch.randn(n, 2, device=device) * 0.15, torch.zeros(n, 1, device=device)], dim=-1))

    demos = {k: torch.stack(v, 1) for k, v in log.items()}
    done, steps = demos.pop("done"), torch.arange(T_MAX, device=device).expand(n, -1)
    next_sol = torch.where(demos["true_solved"], steps, T_MAX).flip(1).cummin(1).values.flip(1)
    demos["ret"] = torch.where(next_sol < T_MAX, gamma ** (next_sol - steps).float(), 0.0)
    demos["first_solved"], demos["solved_ever"] = next_sol[:, 0], next_sol[:, 0] < T_MAX
    demos["len"] = torch.where(done.any(1), done.long().argmax(1) + 4, T_MAX).clamp(max=T_MAX)
    demos.update(task_id=task_id, quality=q, success=w.solved())
    return demos


# ---------------------------------------------------------------------------------------
# Shared vocabulary, prompts, reasoning targets, and VQA co-training queries
# ---------------------------------------------------------------------------------------
H, BINS, T_PROMPT, T_REASON, T_ANSWER = 8, 64, 20, 8, 24

WORDS = (
    "<pad> act find plan holding put move the block in tray to then and first next finally , place pick "
    "gripper nothing red green blue left right is of yes no "
    "back stay up down near mid far close open done wrist which moved last good bad"
).split()
VOCAB = {word: i for i, word in enumerate(WORDS)}
BIN0, N_VOCAB = len(WORDS), len(WORDS) + BINS

TEMPLATES = [
    "put the {a} block in the {s} tray then put the {b} block in the {u} tray",
    "first move {a} to the {s} and then move {b} to the {u}",
    "{a} to the {s} tray , next {b} to the {u} tray",
    "move the {a} block {s} , finally place the {b} block {u}",
]

encode = lambda text: [VOCAB[w] for w in text.split()]
decode = lambda ids: " ".join(WORDS[i] if i < BIN0 else f"b{i - BIN0}" for i in ids if i > 0)
pad_left = lambda ids, n: [0] * (n - len(ids)) + ids
to_bins = lambda x, lo, hi: ((x - lo) / (hi - lo) * BINS).long().clamp(0, BINS - 1) + BIN0
from_bins = lambda b, lo, hi: ((b - BIN0).clamp(0, BINS - 1).float() + 0.5) / BINS * (hi - lo) + lo
instruction = lambda task, j: TEMPLATES[j].format(
    a=COLORS[task[0][0]], s=SIDES[task[0][1]], b=COLORS[task[1][0]], u=SIDES[task[1][1]]
)
plan = lambda task: f"pick {COLORS[task[0][0]]} place {SIDES[task[0][1]]} pick {COLORS[task[1][0]]} place {SIDES[task[1][1]]}"
_table = lambda kind: torch.tensor(
    [[pad_left(encode(f"{kind} " + instruction(t, j)), T_PROMPT) for j in range(4)] for t in TASKS], device=device
)

PROMPTS = {
    "act": _table("act"),
    "plan": _table("plan"),
    "next": _table("next"),
    "find": torch.tensor([pad_left(encode(f"find the {c} block"), T_PROMPT) for c in COLORS], device=device),
    "holding": torch.tensor([pad_left(encode("holding"), T_PROMPT)], device=device),
    "left of": torch.tensor([[pad_left(encode(f"is {a} left of {b}"), T_PROMPT) for b in COLORS] for a in COLORS], device=device),
    "multi-view": torch.tensor([pad_left(encode("wrist near block"), T_PROMPT)], device=device),
    "video qa": torch.tensor([pad_left(encode("which block moved last"), T_PROMPT)], device=device),
}
PLANS = torch.tensor([encode(plan(t)) for t in TASKS], device=device)
COLOR_WORD = torch.tensor([VOCAB[c] for c in COLORS], device=device)
SIDE_WORD = torch.tensor([VOCAB[s] for s in SIDES], device=device)
HELD_WORD = torch.tensor([VOCAB["nothing"]] + [VOCAB[c] for c in COLORS], device=device)
COLOR_PAIRS = [(a, b) for a in range(3) for b in range(3) if a != b]
YES, NO = VOCAB["yes"], VOCAB["no"]


def text_batch(n: int) -> torch.Tensor:
    t, j = torch.randint(len(TASKS), (n,), device=device), torch.randint(4, (n,), device=device)
    return torch.cat([PROMPTS["plan"][t, j], F.pad(PLANS[t], (0, T_ANSWER - PLANS.shape[1]))], dim=1)


def make_reasoning(blocks, grip, closed, held, task_id) -> torch.Tensor:
    """(n, T_REASON=8) tokens: [task_verb, task_arg, dir_x, dir_y, dist, grip_cmd, phase_state, block0]."""
    n, d = len(held), blocks.device
    ids = torch.arange(n, device=d)
    w = World.__new__(World)
    w.task, w.blocks, w.held = torch.tensor(TASKS, device=d)[task_id], blocks, held
    placed = w.placed()
    done, k = placed.all(1), (~placed).long().argmax(1)
    block, tray = w.task[ids, k, 0], w.task[ids, k, 1]
    holding, c_word, s_word = held == block, COLOR_WORD.to(d), SIDE_WORD.to(d)
    t0 = torch.where(done, VOCAB["done"], torch.where(holding, VOCAB["place"], VOCAB["pick"]))
    t1 = torch.where(done, VOCAB["nothing"], torch.where(holding, s_word[tray], c_word[block]))
    slot = torch.stack([torch.tensor(TRAY_X, device=d)[tray], TRAY_Y - 0.09 + 0.18 * k], dim=-1)
    delta = torch.where(done[:, None], 0.0, torch.where(holding[:, None], slot, blocks[ids, block]) - grip)
    dist = delta.norm(dim=-1)
    dx = torch.where(delta[:, 0] < -0.025, VOCAB["left"], torch.where(delta[:, 0] > 0.025, VOCAB["right"], VOCAB["stay"]))
    dy = torch.where(delta[:, 1] < -0.025, VOCAB["up"], torch.where(delta[:, 1] > 0.025, VOCAB["down"], VOCAB["stay"]))
    md = torch.where(dist < REACH, VOCAB["near"], torch.where(dist < 0.25, VOCAB["mid"], VOCAB["far"]))
    gc = torch.where(torch.where(holding, dist >= 0.025, (dist < 0.025) & (held < 0)) & ~done, VOCAB["close"], VOCAB["open"])
    return torch.stack([t0, t1, dx, dy, md, gc, torch.where(placed[:, 0], VOCAB["done"], VOCAB["first"]), c_word[w.task[:, 0, 0]]], dim=1)


def ask(kind: str, scene: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate VQA co-training (prompt, answer) pairs from simulator state."""
    blocks, held, task_id = scene["blocks"], scene["held"], scene["task_id"]
    n, d = len(held), blocks.device
    ids, held_w = torch.arange(n, device=d), HELD_WORD.to(d)
    if kind == "find":
        c = torch.randint(3, (n,), device=d)
        prompt, answer = PROMPTS["find"].to(d)[c], to_bins(blocks[ids, c], 0, 1)
    elif kind == "holding":
        prompt, answer = PROMPTS["holding"].to(d)[0].expand(n, -1), held_w[held + 1][:, None]
    elif kind == "left of":
        pairs = torch.tensor(COLOR_PAIRS, device=d)
        ab = pairs[torch.randint(len(COLOR_PAIRS), (n,), device=d)]
        yn = torch.where(blocks[ids, ab[:, 0], 0] < blocks[ids, ab[:, 1], 0], YES, NO)
        prompt, answer = PROMPTS["left of"].to(d)[ab[:, 0], ab[:, 1]], yn[:, None]
    elif kind == "multi-view":
        dist, which = (blocks - scene["grip"][:, None]).norm(dim=-1).min(dim=1)
        prompt, answer = PROMPTS["multi-view"].to(d)[0].expand(n, -1), held_w[torch.where(dist < WRIST_NEAR, which + 1, 0)][:, None]
    elif kind == "video qa":
        prompt, answer = PROMPTS["video qa"].to(d)[0].expand(n, -1), held_w[scene.get("last_moved", held) + 1][:, None]
    elif kind == "next":
        w = World.__new__(World)
        w.task, w.blocks, w.held = torch.tensor(TASKS, device=d)[task_id], blocks, held
        placed = w.placed()
        k = (~placed).long().argmax(1)
        step = PLANS.to(d)[task_id].view(n, 2, 2, 2)[ids, k, (held == w.task[ids, k, 0]).long()]
        prompt = PROMPTS["next"].to(d)[task_id, torch.randint(4, (n,), device=d)]
        answer = torch.where(placed.all(1)[:, None], torch.tensor([VOCAB["nothing"], 0], device=d), step)
    else:
        raise ValueError(f"Unknown question kind: {kind}")
    return prompt, F.pad(answer, (0, T_ANSWER - answer.shape[1]))
