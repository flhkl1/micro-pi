"""2D tabletop world, multi-view renderer, mixed-quality demos, reasoning, and 7-category VLM benchmark."""
import torch
import torch.nn.functional as F
from model.config import device

# ---------------------------------------------------------------------------------------
# 1. WORLD & RENDERING. Everything is batched: n independent tables step together.
# ---------------------------------------------------------------------------------------
COLORS, SIDES = ["red", "green", "blue"], ["left", "right"]
STEP, REACH = 0.05, 0.06
TRAY_X, TRAY_Y, TRAY_W, TRAY_H = (0.10, 0.90), 0.5, 0.10, 0.20
T_MAX, WRIST_ZOOM, WRIST_NEAR = 120, 0.35, 0.10

TASKS = [((a, s), (b, u)) for a in range(3) for b in range(3) if a != b for s in range(2) for u in range(2)]
HELD_OUT = [1, 10, 15, 20]
MEM_TASKS = [((c, s), (c, 1 - s)) for c in range(3) for s in range(2)]  # move c to s, then back to 1-s
MEM_HELD_OUT = [1, 4]


class World:
    def __init__(self, task, memory_mode=False):
        """task: (n, 2, 2) long, the two (block, tray) goals."""
        n, d = len(task), task.device
        self.task, self.n, self.memory_mode = task, n, memory_mode
        self.grip = torch.rand(n, 2, device=d) * 0.8 + 0.1
        self.closed, self.phase1_done = torch.zeros(n, dtype=torch.bool, device=d), torch.zeros(n, dtype=torch.bool, device=d)
        self.held, self.last_moved = torch.full((n,), -1, dtype=torch.long, device=d), torch.full((n,), -1, dtype=torch.long, device=d)
        lo, size = torch.tensor([0.28, 0.10], device=d), torch.tensor([0.44, 0.80], device=d)
        self.blocks = torch.rand(n, 3, 2, device=d) * size + lo
        for _ in range(60):  # resample tables whose blocks overlap
            gap = torch.stack([(self.blocks[:, i] - self.blocks[:, j]).norm(dim=-1) for i, j in ((0, 1), (0, 2), (1, 2))])
            self.blocks = torch.where((gap.amin(0) < 0.16)[:, None, None], torch.rand(n, 3, 2, device=d) * size + lo, self.blocks)

    def _placed_raw(self, task=None):
        task = self.task if task is None else task
        pos = self.blocks.gather(1, task[:, :, :1].expand(-1, -1, 2))
        tray_x = torch.tensor(TRAY_X, device=pos.device)[task[:, :, 1]]
        return (((pos[..., 0] - tray_x).abs() < TRAY_W) & ((pos[..., 1] - TRAY_Y).abs() < TRAY_H)) & (self.held[:, None] != task[:, :, 0])

    def placed(self, task=None, phase1=None):
        """(n, 2) bool: completion of subgoal 0 and subgoal 1."""
        raw = self._placed_raw(task)
        if not self.memory_mode:
            return raw
        p1 = self.phase1_done if phase1 is None else phase1
        return torch.stack([p1, p1 & raw[:, 1]], dim=1)

    def solved(self, task=None, phase1=None):
        return self.placed(task, phase1).all(1)

    def step(self, action):
        """action: (n, 3) in [-1, 1] = (dx, dy, close gripper if > 0)."""
        prev = self.blocks
        self.grip = (self.grip + action[:, :2].clamp(-1, 1) * STEP).clamp(0, 1)
        self.closed = action[:, 2] > 0
        near, which = (self.blocks - self.grip[:, None]).norm(dim=-1).min(dim=1)
        self.held = torch.where(self.closed, torch.where(self.closed & (self.held < 0) & (near < REACH), which, self.held), -1)
        carried = torch.arange(3, device=self.held.device)[None] == self.held[:, None]
        self.blocks = torch.where(carried[..., None], self.grip[:, None], self.blocks)
        moved = (self.blocks - prev).norm(dim=-1) > 1e-6
        self.last_moved = torch.where(moved.any(1), moved.long().argmax(1), self.last_moved)
        if self.memory_mode:
            self.phase1_done |= self._placed_raw()[:, 0]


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


def render(grip, closed, blocks, size=32):
    """Overhead table view -> (n, 3, size, size) in [0, 1]."""
    c = (torch.arange(size, device=grip.device) + 0.5) / size
    y, x = torch.meshgrid(c, c, indexing="ij")
    return _draw(x[None], y[None], size, grip, closed, blocks)


def render_wrist(grip, closed, blocks, size=32, zoom=WRIST_ZOOM):
    """Close-up camera centered on gripper (grip +/- zoom/2) -> (n, 3, size, size) in [0, 1]."""
    c = ((torch.arange(size, device=grip.device) + 0.5) / size - 0.5) * zoom
    dy, dx = torch.meshgrid(c, c, indexing="ij")
    return _draw(grip[:, 0, None, None] + dx, grip[:, 1, None, None] + dy, size / zoom, grip, closed, blocks)


def patchify_video(frames):
    """(B, F, 3, S, S) -> (B, F * (S//2)^2, 12) 2x2 RGB patches."""
    B, F_, C, S, _ = frames.shape
    g = S // 2
    return frames.view(B, F_, C, g, 2, g, 2).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, F_ * g * g, C * 4)


def unpatchify_video(patches, size=8):
    """(B, F * (S//2)^2, 12) -> (B, F, 3, S, S)."""
    B, N, _ = patches.shape
    g = size // 2
    return patches.view(B, N // (g * g), g, g, 3, 2, 2).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, -1, 3, size, size)


def proprio(grip, closed):
    return torch.cat([grip * 2 - 1, closed[:, None].float() * 2 - 1], dim=-1)


# ---------------------------------------------------------------------------------------
# 2. DEMOS. Scripted mixed-quality teacher + true discounted return logging (sec 3.4).
# ---------------------------------------------------------------------------------------
QUALITY = ["good", "slow", "wander", "fumble", "wrong"]
MIX = [0.40, 0.15, 0.15, 0.15, 0.15]


def teacher(w, goal, speed, way, seen, phase1=None):
    ids = torch.arange(w.n, device=w.grip.device)
    placed = w.placed(goal, phase1)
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


def collect(n, quality=None, tasks=None, mix=None, gamma=0.98, memory_mode=False):
    """Roll out n demos; logs true task completion and discounted return gamma**(t_sol - t)."""
    pool, ho = (MEM_TASKS, MEM_HELD_OUT) if memory_mode else (TASKS, HELD_OUT)
    tasks = [i for i in range(len(pool)) if i not in ho] if tasks is None else list(tasks)
    task_id = torch.tensor(tasks, device=device)[torch.randint(len(tasks), (n,), device=device)]
    w = World(torch.tensor(pool, device=device)[task_id], memory_mode=memory_mode)
    q = (torch.multinomial(torch.tensor(MIX if mix is None else mix, dtype=torch.float, device=device), n, replacement=True)
         if quality is None else torch.full((n,), QUALITY.index(quality) if isinstance(quality, str) else int(quality), device=device))
    speed, way, seen = torch.where(q == 1, 0.4, 1.0), torch.rand(n, 4, 2, device=device) * 0.8 + 0.1, (q != 2)[:, None].repeat(1, 4)
    goal, wrong, flip = w.task.clone(), (q == 4).nonzero()[:, 0], torch.randint(2, (n,), device=device)
    if memory_mode:
        goal[wrong, :, 1] = 1 - goal[wrong, :, 1]
    else:
        goal[wrong, flip[wrong], 1] = 1 - goal[wrong, flip[wrong], 1]
    goal_p1 = torch.zeros(n, dtype=torch.bool, device=device)
    keys = ("grip", "closed", "held", "blocks", "action", "last_moved", "phase1", "true_solved", "done")
    log = {k: [] for k in keys}
    for _ in range(T_MAX):
        a = teacher(w, goal, speed, way, seen, goal_p1 if memory_mode else None)
        a[:, 2] = torch.where((q == 3) & (w.held >= 0) & (torch.rand(n, device=device) < 0.08), -1.0, a[:, 2])
        p1_now = w.phase1_done if memory_mode else w.placed()[:, 0]
        for k, v in zip(keys, (w.grip, w.closed, w.held, w.blocks, a, w.last_moved, p1_now, w.solved(), w.solved(goal, goal_p1))):
            log[k].append(v.clone())
        w.step(a + torch.cat([torch.randn(n, 2, device=device) * 0.15, torch.zeros(n, 1, device=device)], dim=-1))
        if memory_mode:
            goal_p1 |= w._placed_raw(goal)[:, 0]
    demos = {k: torch.stack(v, 1) for k, v in log.items()}
    done, steps = demos.pop("done"), torch.arange(T_MAX, device=device).expand(n, -1)
    next_sol = torch.where(demos["true_solved"], steps, T_MAX).flip(1).cummin(1).values.flip(1)
    demos["ret"] = torch.where(next_sol < T_MAX, gamma ** (next_sol - steps).float(), 0.0)
    demos["first_solved"], demos["solved_ever"] = next_sol[:, 0], next_sol[:, 0] < T_MAX
    demos["len"] = torch.where(done.any(1), done.long().argmax(1) + 4, T_MAX).clamp(max=T_MAX)
    demos.update(task_id=task_id, quality=q, success=w.solved())
    return demos


# ---------------------------------------------------------------------------------------
# 3. TOKENS, REASONING & 7-CATEGORY VLM BENCHMARK.
# ---------------------------------------------------------------------------------------
H, BINS, T_PROMPT, T_REASON, T_ANSWER = 8, 64, 20, 8, 24

WORDS = ("<pad> act find plan holding put move the block in tray to then and first next finally , place pick "
         "gripper nothing red green blue left right is of yes no "
         "back stay up down near mid far close open done wrist which moved last good bad").split()
VOCAB = {word: i for i, word in enumerate(WORDS)}
BIN0, N_VOCAB = len(WORDS), len(WORDS) + BINS

TEMPLATES = ["put the {a} block in the {s} tray then put the {b} block in the {u} tray",
             "first move {a} to the {s} and then move {b} to the {u}",
             "{a} to the {s} tray , next {b} to the {u} tray",
             "move the {a} block {s} , finally place the {b} block {u}"]
MEM_TEMPLATES = ["put the {a} block in the {s} tray then move back to the {u} tray",
                 "first move {a} to the {s} and then back to the {u}",
                 "{a} to the {s} tray , next back to the {u} tray",
                 "move the {a} block {s} , finally move {b} back {u}"]

encode = lambda text: [VOCAB[w] for w in text.split()]
decode = lambda ids: " ".join(WORDS[i] if i < BIN0 else f"b{i - BIN0}" for i in ids if i > 0)
pad_left = lambda ids, n: [0] * (n - len(ids)) + ids
to_bins = lambda x, lo, hi: ((x - lo) / (hi - lo) * BINS).long().clamp(0, BINS - 1) + BIN0
from_bins = lambda b, lo, hi: ((b - BIN0).clamp(0, BINS - 1).float() + 0.5) / BINS * (hi - lo) + lo
instruction = lambda task, j, mem=False: (MEM_TEMPLATES if mem else TEMPLATES)[j].format(
    a=COLORS[task[0][0]], s=SIDES[task[0][1]], b=COLORS[task[1][0]], u=SIDES[task[1][1]])
plan = lambda task: f"pick {COLORS[task[0][0]]} place {SIDES[task[0][1]]} pick {COLORS[task[1][0]]} place {SIDES[task[1][1]]}"
_table = lambda kind, mem=False: torch.tensor(
    [[pad_left(encode(f"{kind} " + instruction(t, j, mem)), T_PROMPT) for j in range(4)] for t in (MEM_TASKS if mem else TASKS)], device=device)

PROMPTS = {"act": _table("act"), "plan": _table("plan"), "next": _table("next"),
           "find": torch.tensor([pad_left(encode(f"find the {c} block"), T_PROMPT) for c in COLORS], device=device),
           "holding": torch.tensor([pad_left(encode("holding"), T_PROMPT)], device=device),
           "left of": torch.tensor([[pad_left(encode(f"is {a} left of {b}"), T_PROMPT) for b in COLORS] for a in COLORS], device=device),
           "multi-view": torch.tensor([pad_left(encode("wrist near block"), T_PROMPT)], device=device),
           "video qa": torch.tensor([pad_left(encode("which block moved last"), T_PROMPT)], device=device),
           "composite": torch.tensor([[pad_left(encode(f"holding and is {a} left of {b}"), T_PROMPT) for b in COLORS] for a in COLORS], device=device)}
MEM_PROMPTS = {k: _table(k, True) for k in ("act", "plan", "next")}
PLANS = torch.tensor([encode(plan(t)) for t in TASKS], device=device)
MEM_PLANS = torch.tensor([encode(plan(t)) for t in MEM_TASKS], device=device)
COLOR_WORD, SIDE_WORD = torch.tensor([VOCAB[c] for c in COLORS], device=device), torch.tensor([VOCAB[s] for s in SIDES], device=device)
HELD_WORD = torch.tensor([VOCAB["nothing"]] + [VOCAB[c] for c in COLORS], device=device)
YES, NO = VOCAB["yes"], VOCAB["no"]


def text_batch(n, memory_mode=False):
    pool, prompts, plans = (MEM_TASKS, MEM_PROMPTS["plan"], MEM_PLANS) if memory_mode else (TASKS, PROMPTS["plan"], PLANS)
    t, j = torch.randint(len(pool), (n,), device=device), torch.randint(4, (n,), device=device)
    return torch.cat([prompts[t, j], F.pad(plans[t], (0, T_ANSWER - plans.shape[1]))], dim=1)


def make_reasoning(blocks, grip, closed, held, task_id, phase1=None, memory_mode=None):
    """(n, T_REASON=8) tokens: [task_verb, task_arg, dir_x, dir_y, dist, grip_cmd, mem_state, mem_block]."""
    n, d = len(held), blocks.device
    ids, mem = torch.arange(n, device=d), ((phase1 is not None) if memory_mode is None else memory_mode)
    w = World.__new__(World)
    w.task, w.blocks, w.held, w.memory_mode = torch.tensor(MEM_TASKS if mem else TASKS, device=d)[task_id], blocks, held, mem
    w.phase1_done = torch.zeros(n, dtype=torch.bool, device=d) if phase1 is None else phase1
    placed = w.placed()
    p1 = w.phase1_done if mem else (placed[:, 0] if phase1 is None else phase1)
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
    return torch.stack([t0, t1, dx, dy, md, gc, torch.where(p1, VOCAB["done"], VOCAB["first"]), c_word[w.task[:, 0, 0]]], dim=1)


BASE_CATEGORIES = {"find": "pointing and grounding", "holding": "state estimation",
                   "left of": "spatial understanding", "next": "task planning"}
ALL_CATEGORIES = {**BASE_CATEGORIES, "multi-view": "multi-view reasoning",
                  "video qa": "embodied qa over video", "composite": "composite"}
CATEGORY = ALL_CATEGORIES
SEEN_FIND, HELD_OUT_FIND = [0, 1], [2]
SEEN_PAIRS, HELD_OUT_PAIRS = [(0, 1), (0, 2), (1, 0), (2, 1)], [(1, 2), (2, 0)]


def ask(kind, scene, held_out_only=False):
    """scene: dict with blocks, held, task_id (+ grip for multi-view, last_moved for video qa)."""
    blocks, held, task_id = scene["blocks"], scene["held"], scene["task_id"]
    n, d = len(held), blocks.device
    ids, pick, held_w = torch.arange(n, device=d), (lambda k: torch.randint(k, (n,), device=d)), HELD_WORD.to(d)
    if kind == "find":
        pool = torch.tensor(HELD_OUT_FIND if held_out_only else SEEN_FIND, device=d)
        c = pool[pick(len(pool))]
        prompt, answer = PROMPTS["find"].to(d)[c], to_bins(blocks[ids, c], 0, 1)
    elif kind == "holding":
        prompt, answer = PROMPTS["holding"].to(d)[0].expand(n, -1), held_w[held + 1][:, None]
    elif kind in ("left of", "composite"):
        pairs = torch.tensor(HELD_OUT_PAIRS if held_out_only else SEEN_PAIRS, device=d)
        ab = pairs[pick(len(pairs))]
        a, b = ab[:, 0], ab[:, 1]
        yn = torch.where(blocks[ids, a, 0] < blocks[ids, b, 0], YES, NO)
        prompt = PROMPTS[kind].to(d)[a, b]
        answer = yn[:, None] if kind == "left of" else torch.stack([held_w[held + 1], yn], dim=1)
    elif kind == "multi-view":
        dist, which = (blocks - scene["grip"][:, None]).norm(dim=-1).min(dim=1)
        prompt, answer = PROMPTS["multi-view"].to(d)[0].expand(n, -1), held_w[torch.where(dist < WRIST_NEAR, which + 1, 0)][:, None]
    elif kind == "video qa":
        prompt, answer = PROMPTS["video qa"].to(d)[0].expand(n, -1), held_w[scene.get("last_moved", held) + 1][:, None]
    elif kind == "next":
        mem = bool(scene.get("memory_mode", False))
        if held_out_only:
            ho = torch.tensor(MEM_HELD_OUT if mem else HELD_OUT, device=d)
            task_id = torch.where(torch.isin(task_id, ho), task_id, ho[pick(len(ho))])
        w = World.__new__(World)
        w.task, w.blocks, w.held, w.memory_mode = torch.tensor(MEM_TASKS if mem else TASKS, device=d)[task_id], blocks, held, mem
        w.phase1_done = scene.get("phase1", torch.zeros(n, dtype=torch.bool, device=d))
        placed = w.placed()
        k = (~placed).long().argmax(1)
        step = (MEM_PLANS if mem else PLANS).to(d)[task_id].view(n, 2, 2, 2)[ids, k, (held == w.task[ids, k, 0]).long()]
        prompt = (MEM_PROMPTS["next"] if mem else PROMPTS["next"]).to(d)[task_id, pick(4)]
        answer = torch.where(placed.all(1)[:, None], torch.tensor([VOCAB["nothing"], 0], device=d), step)
    else:
        raise ValueError(f"Unknown question kind: {kind}")
    return prompt, F.pad(answer, (0, T_ANSWER - answer.shape[1]))


def chance_levels(categories=None, n=2000, seed=4321, held_out_only=False):
    """Exact majority-class / median constant-predictor accuracy on the benchmark split."""
    torch.manual_seed(seed)
    demos, ids = collect(n, "good", range(len(TASKS))), torch.arange(n, device=device)
    t = (torch.rand(n, device=device) * demos["len"]).long()
    s = {k: demos[k][ids, t] for k in ("grip", "closed", "blocks", "held", "last_moved")}
    s["task_id"] = demos["task_id"]
    cats = CATEGORY if categories is None else (categories if isinstance(categories, dict) else {k: CATEGORY.get(k, k) for k in categories})
    out = {}
    for kind, name in cats.items():
        truth = ask(kind, s, held_out_only=held_out_only)[1][:, :2]
        if kind == "find":
            out[name] = ((truth.median(0).values - truth).abs() <= 0.05 * BINS).all(1).float().mean().item()
        else:
            out[name] = truth.cpu().unique(dim=0, return_counts=True)[1].max().item() / n
    return out
